"""B39: preserve sampled UTC coverage and reject unsupported interpolation."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch032_raster_nearest_daily_station import V, TAKE, fixture, node, run
from test_batch035_native_daily_station_successors import model, V as SITE, NE, LI


def test_nearest_daily_keeps_real_mask_and_original_utc_bounds():
    d,c=model()
    labels=d.time.values[[3,7,16]]
    a,b=node("a",NE,"source:0"),node("b","temporal.raster_nearest","a")
    c=replace(c,parameters=dict(c.parameters,raster_target_times=list(map(str,labels))))
    f=run(c,a,b)
    np.testing.assert_array_equal(f[SITE+"__recovered"].values.ravel(),[0,1,0])
    np.testing.assert_array_equal(f.time_bounds,d.time_bounds.sel(time=labels))
    changed=d.copy(deep=True);changed[SITE].values[6,0,0]+=.75
    ff=run(replace(c,sources=(EcoDataBundle(changed),)),a,b)
    np.testing.assert_allclose((ff[SITE]-f[SITE]).values.ravel(),[0.,.75,0.])
    with xr.open_dataset(BytesIO(f.to_netcdf())) as saved:
        np.testing.assert_array_equal(saved[SITE+"__recovered"],f[SITE+"__recovered"])
    off=dict(c.parameters,raster_target_times=[str(labels[1]+np.timedelta64(6,"h"))])
    with pytest.raises(DAGError,match="cannot move an interval"):
        run(replace(c,parameters=off),a,b)


def test_raster_idw_never_creates_a_regional_field_from_a_single_located_site():
    d,c=model()
    region_y=(34.,34.2,34.4); region_x=(-120.,-119.8,-119.6)
    c=replace(c,target_lat=region_y,target_lon=region_x)
    a=node("a",LI,"source:0")
    day=node("day","bridge.select_time","a",timestamps=[str(d.time.values[7])])
    b=node("b","raster_task.fusion.idw","day")
    with pytest.raises(DAGError,match="cannot manufacture.*single located station"):
        run(c,a,day,b)
    grid,cc=fixture("12:00")
    cc=replace(cc,sources=(EcoDataBundle(grid.isel(time=1,drop=False)),),parameters={})
    assert np.isfinite(run(cc,node("b",b["algorithm"],"source:0"))[V]).all().item()


def test_native_24h_spatial_median_only_computes_complete_planes():
    d,c=fixture("12:00")
    a=node("a","spatial.median_filter","source:0")
    sx=node("station",TAKE,"a",series_kind="daily_precipitation")
    b=node("b","reconstruction.daily_nearest","station")
    h=run(c,a)
    np.testing.assert_array_equal(h.time_bounds,d.time_bounds)
    assert h[V].isel(time=2).isnull().all().item()
    assert h[V].attrs["source_role"]=="model_estimate"
    v=run(c,a,sx,b)
    donor=d.copy(deep=True)
    donor[V].values[1]+=1.2
    donor[V].values[1,1,1]-=1.2
    alt=replace(c,sources=(EcoDataBundle(donor),))
    assert run(alt,a,sx,b)[V].isel(time=2).item()-v[V].isel(time=2).item()>.09
    direct=dict(sx,parents=["source:0"])
    np.testing.assert_allclose(run(c,direct,b)[V],run(alt,direct,b)[V])
    bad=d.copy(deep=True);bad[V].values[1,0,0]=np.nan
    with pytest.raises(DAGError,match="not partially"):
        run(replace(c,sources=(EcoDataBundle(bad),)),a,sx,b)
    bad=d.copy(deep=True);bad.attrs["split"]="holdout"
    with pytest.raises(DAGError,match="Protected evaluation"):
        run(replace(c,sources=(EcoDataBundle(bad),)),a,sx,b)


def test_dqm_regions_linearly_interpolate_only_verified_bracketed_instants():
    from test_batch031_qdm_exact_raster_clock import bound_two,physical_grid,VAR
    from test_batch021_history_output_directions import graph,run as from_graph
    from test_raster_pchip_scoped_interval import ctx
    app=physical_grid("2025-07-01",44,instantaneous=True)
    old=physical_grid("2022-06-01",240,instantaneous=True)
    observed=physical_grid("2022-06-01",240,instantaneous=True,reference=True)
    a=("a","bias.xsdba_dqm",["source:0"],dict(nquantiles=10,adjustment_kind="+"))
    b=("b","temporal.raster_linear",["a"],{})
    target=app.time.values[7]+np.timedelta64(30,"m")
    earlier=bound_two(app,old,observed)
    c=replace(ctx(app),parameters=dict(earlier,raster_target_times=[str(target)]))
    f=from_graph(c,graph(a,b)).data.dataset
    before=from_graph(c,graph(a)).data.dataset
    np.testing.assert_allclose(f[VAR].isel(time=0),(before[VAR].isel(time=7)+before[VAR].isel(time=8))/2)
    wrong=dict(c.parameters,raster_target_times=[str(app.time.values[0]-np.timedelta64(30,"m"))])
    with pytest.raises(DAGError,match="anchors bracketing"):
        from_graph(replace(c,parameters=wrong),graph(a,b))
