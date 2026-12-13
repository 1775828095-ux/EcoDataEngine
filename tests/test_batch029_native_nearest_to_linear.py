"""Neither false interval interpolation nor duplicate output counts as new work."""

from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


@pytest.mark.parametrize("method",["nearest","ffill"])
def test_native_nearest_genuine_irregular_utc_queries_use_actual_recovered_anchor_and_keep_roles(method):
    raw=hour(6).drop_vars("time_bounds")
    raw.time.attrs.pop("bounds")
    raw[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    raw.attrs["source_id"]="actual-native-simulation"
    for axis in ("lat","lon"):
        coord=raw[axis].values
        dx=coord[1]-coord[0]
        raw[axis+"_bounds"]=((axis,"bound"),coord[:,None]+dx*np.array([-.5,.5]))
        raw[axis].attrs["bounds"]=axis+"_bounds"
    raw[VAR].values[2,2,2]=np.nan
    times=raw.time.values
    query=[times[0],times[2]+np.timedelta64(30,"m"),times[-1]]
    engine=pipe()
    a=dict(id="A",algorithm=f"baseline.temporal_{method}",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="temporal.raster_linear",parents=["A"],parameters={})
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,query))})
    def run(context, *g):
        return engine.run_graph(context,dict(nodes=list(g),output=g[-1]["id"]),
                                auto_bridge=False,allow_method_replanning=False)
    upstream=run(c,a).data.dataset
    out=run(c,a,b).data.dataset
    assert out.time.attrs["time_basis"]=="UTC"
    np.testing.assert_array_equal(out.time,query)
    np.testing.assert_allclose(out[VAR].values[1], (upstream[VAR].values[2]+upstream[VAR].values[3])/2)
    actual=out[VAR].attrs["native_recovered_anchor_contribution_mask"]
    assert out[actual].sum().item()==1 and out[actual][1,2,2].item()
    assert "recovery_mask" not in out[VAR].attrs
    np.testing.assert_array_equal(out.native_recovery_anchor_time, times)
    np.testing.assert_array_equal(out.lat_bounds,raw.lat_bounds)
    np.testing.assert_array_equal(out.lon_bounds,raw.lon_bounds)
    moved=raw.copy(deep=True)
    moved[VAR].values[1,2,2]+=3.
    delta=run(replace(c,sources=(EcoDataBundle(moved),)),a,b).data.dataset[VAR]-out[VAR]
    assert delta.values[1,2,2]==pytest.approx(1.5) and np.count_nonzero(abs(delta.values)>1e-10)==1
    def choose(t):
        return replace(c,parameters={"raster_target_times":list(map(str,t))})
    with pytest.raises(DAGError,match="bracketed"):
        run(choose([times[0]-np.timedelta64(1,"m")]),a,b)
    with pytest.raises(DAGError,match="exact time selector"):
        run(choose(times[1:-1]),a,b)
    with pytest.raises(DAGError) as skip:
        run(choose(times),a,b)
    assert skip.value.details["kind"]=="no_new_information"
    assert skip.value.details["no_operation"]["executed"] is False
    assert skip.value.details["no_operation"]["reason_code"]==f"NATIVE_{method.upper()}_GRID_ALREADY_AT_ALL_REQUESTED_UTC_TIMES"
    assert skip.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
