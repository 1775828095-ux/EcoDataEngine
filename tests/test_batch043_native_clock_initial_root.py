"""Controlled physical tests for selected exact registered B43 pairs."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,VAR
from test_batch040_residual_nearest_gap_units import _sites
from test_batch041_qa_affine_distinct_measurements import setup as qa, T
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_raster_pchip_scoped_interval import hour

def log(**kwargs):
    print(json.dumps(kwargs),flush=True)


@pytest.mark.parametrize("i",[5,29])
def test_native_single_real_clock_skips_repeating_nearest(i):
    if i==29:
        c,*_=qa()
        t=T.to_datetime64()
        a=("A","fusion.quality_aware",["source:0","source:1"],{})
    else:
        d=hour(1).drop_vars("time_bounds")
        d.time.attrs.pop("bounds")
        d[VAR].attrs.update(temporal_semantics="instantaneous")
        t=d.time.values[0]
        sites=[(30.07,110.07),(30.07,111.93),(31.93,110.07),(31.93,111.93),(30.35,110.86),(31.58,111.25)]
        ob=pd.DataFrame(dict(latitude=[a for a,b in sites],longitude=[b for a,b in sites],time=pd.Timestamp(t),
               station_id=[f"independent-sampled-site-{j}" for j in range(len(sites))],
               value=[281.2,282.3,283.1,285.5,282.8,284.],split="train",qc_flag="VALID",unit="K",variable="air_temperature"))
        ob.attrs.update(source_id="independent-located-sites",source_role="measured",time_basis="UTC",
                        temporal_semantics="instantaneous",crs="EPSG:4326")
        c=replace(ctx(d),observations=ob,parameters={"observation_crs":"EPSG:4326","observation_time_basis":"UTC"})
        a=("A","station.metpy_cressman",["source:0"],{})
    c=replace(c,parameters={**c.parameters,"raster_target_times":[str(t)]})
    b=("B","temporal.raster_nearest",["A"],{})
    one=run(c,graph(a)).data.dataset
    assert np.isfinite(one[c.variable]).all() and one.time.values==t
    with pytest.raises(DAGError) as caught:
        run(c,graph(a,b))
    assert caught.value.details.get("kind")=="no_new_information",caught.value
    assert caught.value.trace[-1]["executed"] is False
    for q in ([str(t+np.timedelta64(1,"m"))],[str(t),str(t)],[str(t)+"+01:00"]):
        with pytest.raises(DAGError) as blocked:
            run(replace(c,parameters={**c.parameters,"raster_target_times":q}),graph(a,b))
        assert blocked.value.details.get("kind")!="no_new_information"
    netcdf(one,c.variable)
    log(case=i,complete_live_UTC_snapshot=True,actual_repeat_skipped=True,wrong_clock_always_refused=True,netcdf=True)


def test_013_actual_original_linear_fill_to_distinct_nearest_native_query():
    raw=genuine_spatial_bounds(physical_grid("2025-03-20T01",7,instantaneous=True))
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    raw[VAR].attrs.update(spatial_semantics="cell_mean")
    raw[VAR].values[2,2,2]=np.nan
    when=raw.time.values[[1,2,4]]+np.timedelta64(20,"m")
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,when))})
    a=("A","baseline.temporal_linear",["source:0"],{})
    b=("B","temporal.raster_nearest",["A"],{})
    time=raw.time.values
    A=run(c,graph(a)).data.dataset
    B=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(B[VAR],A[VAR].values[[1,2,4]],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(B.raster_nearest_original_utc_donor,time[[1,2,4]])
    assert B.native_linear_input_recovered_cells.sum().item()==1
    assert B.native_linear_recovered_anchor_contribution.sum().item()==1
    assert "recovery_mask" not in B[VAR].attrs
    assert A[VAR].values[2,2,2]==pytest.approx((raw[VAR].values[1,2,2]+raw[VAR].values[3,2,2])/2)
    x=raw.copy(deep=True);x[VAR].values[1,2,2]+=.6
    y=run(replace(c,sources=(EcoDataBundle(x),)),graph(a,b)).data.dataset
    np.testing.assert_allclose((y[VAR]-B[VAR]).values[:,2,2],[.6,.3,0],atol=1e-10,rtol=0)
    with pytest.raises(ValueError):
        run(replace(c,parameters={"raster_target_times":[*map(str,when),str(time[-1]+np.timedelta64(1,"m"))]}),graph(a,b))
    netcdf(B,VAR)
    log(case=13,real_model_native_donors_only_K=[.6,.3,0],no_outside_UTC_clamping=True,netcdf=True)


def test_002_residual_uses_raw_measurements_then_nearest_only_if_new_gap():
    raw=genuine_spatial_bounds(physical_grid("2025-02-11T06",5,instantaneous=True))
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    from ecodata.io.structures import table_dataset
    from ecodata.algorithms.workflow_station_ports import checked_observation_parent
    rows=[]
    for k,t in enumerate(raw.time.values):
        for j,(y,x) in enumerate(((0,0),(0,-1),(-1,0),(-1,-1))):
            rows.append(dict(latitude=raw.lat.values[y],longitude=raw.lon.values[x],
                station_id=f"outside-at-real-model-corner-{j}",time=pd.Timestamp(t).isoformat()+"Z",
                variable=raw[VAR].attrs["physical_variable"],unit="K",qc_flag="VALID",split="train",
                source_role="measured",value=281.5+.61*np.sin(.59*k)+.17*j))
    table=table_dataset(pd.DataFrame(rows),crs="EPSG:4326").assign_attrs(
        source_id="independent-model-corner-measurements",source_role="measured",crs="EPSG:4326",time_basis="UTC",
        temporal_semantics="instantaneous",ecodata_resource_role="observations",
        ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR)
    observations=checked_observation_parent(table,field_metadata={})
    c=replace(ctx(raw),sources=(EcoDataBundle(raw),EcoDataBundle(observations)),
              parameters={"grid_gap_recovery":True})
    a=("A","fusion.residual",["source:0","source:1"],{})
    b=("B","reconstruction.grid_gap_nearest",["A"],{})
    first=run(c,graph(a)).data.dataset
    assert np.isfinite(first[VAR]).all()
    p=raw.copy(deep=True);p[VAR].values[2,2,2]+=.81
    delta=run(replace(c,sources=(EcoDataBundle(p),c.sources[1])),graph(a)).data.dataset[VAR]-first[VAR]
    assert float(abs(delta).max())>.8
    identity=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(identity[VAR],first[VAR])
    n=raw.copy(deep=True);n[VAR].values[2,2,2]=np.nan
    q=replace(c,sources=(EcoDataBundle(n),c.sources[1]))
    hole=run(q,graph(a)).data.dataset
    assert hole[VAR].isnull().sum().item()==1 and np.isnan(hole[VAR].values[2,2,2])
    out=run(q,graph(a,b)).data.dataset
    assert np.isfinite(out[VAR]).all()
    defined=np.isfinite(hole[VAR].values)
    np.testing.assert_array_equal(out[VAR].values[defined],hole[VAR].values[defined])
    moved=n.copy(deep=True)
    for y,x in ((1,2),(3,2),(2,1),(2,3)):
        moved[VAR].values[2,y,x]+=.73
    v=run(replace(q,sources=(EcoDataBundle(moved),c.sources[1])),graph(a,b)).data.dataset
    change=float((v[VAR]-out[VAR]).values[2,2,2])
    assert change==pytest.approx(.73)
    netcdf(out,VAR)
    log(case=2,separately_measured_residual_value_changed=True,B_no_hole_same_values=True,
        real_original_gap_B_changed_K=change,netcdf=True)
