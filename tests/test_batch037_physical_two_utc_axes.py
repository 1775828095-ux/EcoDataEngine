from dataclasses import replace

import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch034_temporal_bounded_raster_footprint import grid
from test_raster_pchip_scoped_interval import VAR,ctx,pipe


def runner(c,*g):
    return pipe().run_graph(c,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset


def native(n=7):
    d=grid(n).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    d.attrs.update(source_role="simulation",source_id="actual-native-original-grid")
    return d


def test_two_nearest_clocks_trace_original_and_derived_donor():
    full=native()
    original=full.isel(time=[0,2,4,6])
    actual=full.time.values
    t=actual[1]+np.timedelta64(10,"m")
    params={"raster_target_times":list(map(str,actual))}
    c=replace(ctx(original),parameters=params)
    a=dict(id="A",algorithm="temporal.raster_nearest",parents=["source:0"],parameters={})
    key="raster_successor_target_timestamps"
    b=dict(id="B",algorithm="baseline.temporal_nearest",parents=["A"],parameters={key:[str(t)]})
    out=runner(c,a,b)
    np.testing.assert_array_equal(out.baseline_nearest_anchor_time,[actual[1]])
    np.testing.assert_array_equal(out.baseline_nearest_original_utc_donor,[actual[0]])
    np.testing.assert_array_equal(out[VAR].values[0],original[VAR].values[0])
    moved=original.copy(deep=True);moved[VAR].values[0,2,2]+=2.
    next=runner(replace(c,sources=(EcoDataBundle(moved),)),a,b)
    np.testing.assert_allclose((next[VAR]-out[VAR]).values[0,2,2],2.)
    assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    with pytest.raises(DAGError,match="bracketed"):
        runner(c,a,dict(b,parameters={key:[str(actual[-1]+np.timedelta64(1,"h"))]}))
    with pytest.raises(DAGError,match="true instantaneous|interval mean/total"):
        runner(replace(c,sources=(EcoDataBundle(grid(7).isel(time=[0,2,4,6])),)),a,b)
    with pytest.raises(DAGError) as duplicate:
        runner(c,a,dict(b,parameters={key:list(map(str,actual))}))
    assert duplicate.value.details["kind"]=="no_new_information"


def test_pm_clipping_then_new_raster_time_is_not_uncontrolled_endpoint_use():
    d=native(5)
    d[VAR].values-=270
    d[VAR].attrs.update(physical_variable="mass_concentration_of_pm2p5_ambient_aerosol_in_air",units="ug m-3")
    d[VAR].values[1,2,2]=-.3
    d[VAR].values[3,0,0]=-.7
    times=d.time.values
    target=times[1]+np.timedelta64(30,"m")
    c=replace(ctx(d),parameters={"raster_target_times":[str(target)]},model_constraints={"unit":"ug m-3","nonnegative":True})
    a=dict(id="A",algorithm="constraint.series_nonnegative",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.raster_linear",parents=["A"],parameters={})
    out=runner(c,a,b)
    d2=d.copy(deep=True);d2[VAR].values[1,2,2]=2.2
    newer=runner(replace(c,sources=(EcoDataBundle(d2),)),a,b)
    np.testing.assert_allclose((newer[VAR]-out[VAR]).values[0,2,2],1.1)
    with pytest.raises(DAGError,match="bracketing"):
        runner(replace(c,parameters={"raster_target_times":[str(times[0]-np.timedelta64(1,"h"))]}),a,b)
