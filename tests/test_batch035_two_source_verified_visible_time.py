from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_batch034_temporal_bounded_raster_footprint import grid
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


def fixture(nearest):
    f=grid(7).drop_vars("time_bounds")
    f.time.attrs.pop("bounds")
    f.attrs.update(source_id="original-fine-model",source_role="simulation")
    f[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean",physical_definition="true modeled surface temperature")
    low=f.drop_vars(["lat_bounds","lon_bounds"]).interp(
        lat=np.linspace(29.85,32.15,4),lon=np.linspace(109.85,112.15,4),kwargs={"fill_value":"extrapolate"})
    lowest=290+.5*np.arange(7)[:,None,None]+np.zeros((7,4,4))
    low[VAR].values=lowest
    for axis in ("lat","lon"):
        low[axis].attrs.pop("bounds",None)
    low.attrs["source_id"]="independent-coarse-model"
    t=f.time.values
    if nearest:f[VAR].values[2,2,2]=np.nan
    else:f=f.isel(time=[0,2,4,6])
    a=dict(id="A",algorithm="baseline.temporal_nearest",parents=["source:0"],parameters={})
    visible=dict(id="V",algorithm="fusion.visible_anchor_residual",parents=["A" if nearest else "source:0","source:1"],
                 parameters={"fine_index":0,"residual_strength":.7})
    b=dict(id="B",algorithm="baseline.temporal_linear",parents=["V"],
           parameters={"raster_successor_target_timestamps":[str(t[2]+np.timedelta64(20,"m"))]})
    g=dict(nodes=[a,visible] if nearest else [visible,b],output="V" if nearest else "B")
    wanted=t[1:5]+np.timedelta64(30,"m") if nearest else t
    c=replace(ctx(f),sources=(EcoDataBundle(f),EcoDataBundle(low)),target_lat=tuple(f.lat.values),
              target_lon=tuple(f.lon.values),parameters={"raster_target_times":list(map(str,wanted))})
    return c,g,t


def execute(c,g):
    return pipe().run_graph(c,g,auto_bridge=False,allow_method_replanning=False)


def test_native_nearest_fine_donor_and_independent_coarse_reach_new_visible_estimate():
    c,g,t=fixture(True)
    out=execute(c,g).data.dataset
    mean0=out[VAR].values.copy()
    assert out.visible_nearest_original_recovered_cells.sum().item()==1
    assert out.visible_nearest_recovered_anchor_contribution.sum().item()==2
    source,coarse=c.sources
    f=source.dataset.copy(deep=True)
    f[VAR].values[1,2,2]+=2.4
    mod=execute(replace(c,sources=(EcoDataBundle(f),coarse)),g).data.dataset
    np.testing.assert_allclose((mod[VAR].values-mean0)[:,2,2],[1.68,.84,0.,0.],atol=1.e-9)
    dup=coarse.dataset.copy(deep=True)
    dup.attrs["source_id"]=source.dataset.attrs["source_id"]
    with pytest.raises(DAGError,match="independently identified"):
        execute(replace(c,sources=(source,EcoDataBundle(dup))),g)
    raw,_,_=export_dataset_as(out,"actual-recovered-fine-anchor","NetCDF",VAR)
    with xr.open_dataset(BytesIO(raw)) as ds:
        assert ds[ds[VAR].attrs["visible_nearest_contribution_mask"]].sum().item()==2
        assert ds[ds[VAR].attrs["visible_nearest_input_mask"]].sum().item()==1
        assert "recovery_mask" not in ds[VAR].attrs


def test_visible_two_current_actual_sources_have_distinct_new_linear_query():
    c,g,t=fixture(False)
    actual=execute(c,g).data.dataset
    np.testing.assert_array_equal(actual.time,[t[2]+np.timedelta64(20,"m")])
    f,coarse=c.sources
    changed=f.dataset.copy(deep=True);changed[VAR].values[1,2,2]+=3.4
    ff=execute(replace(c,sources=(EcoDataBundle(changed),coarse)),g).data.dataset
    np.testing.assert_allclose((ff[VAR]-actual[VAR]).values[0,2,2],3.4*.7*5/6,atol=1.e-9)
    changed=coarse.dataset.copy(deep=True);changed[VAR].values[3]+=2.7
    cf=execute(replace(c,sources=(f,EcoDataBundle(changed))),g).data.dataset
    np.testing.assert_allclose((cf[VAR]-actual[VAR]).values[0,2,2],.9,atol=1.e-9)
    assert actual[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    outside=replace(c,parameters={"raster_target_times":[str(t[0]-np.timedelta64(1,"h")),*map(str,t)]})
    with pytest.raises(DAGError,match="bracketed by both actual"):
        execute(outside,g)
