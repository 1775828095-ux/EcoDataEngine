"""The two genuine requested UTC axes may differ without inventing measurements."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


@pytest.mark.parametrize("method,expected_delta",[("nearest",1.7),("linear",1.275),("ffill",1.7)])
def test_actual_raster_then_baseline_new_times_and_exact_same_axis_noop(method,expected_delta):
    full=hour(6).drop_vars("time_bounds")
    full.time.attrs.pop("bounds")
    full[VAR].attrs.update(temporal_semantics="instantaneous",spatial_semantics="cell_mean")
    full.attrs["source_id"]="genuine-original-native-anchors"
    for axis in ("lat","lon"):
        v=full[axis].values
        full[axis+"_bounds"]=((axis,"edges"),v[:,None]+(v[1]-v[0])*np.array([-.5,.5]))
        full[axis].attrs["bounds"]=axis+"_bounds"
    t=full.time.values
    d=full.isel(time=[0,1,3,5])
    wanted=[t[2]+np.timedelta64(15,"m"),t[3]+np.timedelta64(15,"m")]
    key="raster_successor_target_timestamps"
    c=replace(ctx(d),parameters={"raster_target_times":list(map(str,t))})
    a=dict(id="A",algorithm="temporal.raster_linear",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="baseline.temporal_"+method,parents=["A"],parameters={key:list(map(str,wanted))})
    p=pipe()
    def run(c,*g):
        return p.run_graph(c,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False).data.dataset
    res=run(c,a,b)
    edited=d.copy(deep=True)
    edited[VAR].values[1,2,2]+=3.4
    other=run(replace(c,sources=(EcoDataBundle(edited),)),a,b)
    change=(other[VAR]-res[VAR]).values
    assert change[0,2,2]==pytest.approx(expected_delta) and np.count_nonzero(abs(change)>1e-10)==1
    assert res[VAR].attrs["source_role"]=="model_estimate" and res.time.attrs["time_basis"]=="UTC"
    np.testing.assert_array_equal(res.lat_bounds,d.lat_bounds)
    np.testing.assert_array_equal(res.time,wanted)
    with pytest.raises(DAGError,match="bracketed"):
        run(c,a,dict(b,parameters={key:[str(t[0]-np.timedelta64(1,"m"))]}))
    with pytest.raises(DAGError,match="actual verified"):
        run(c,dict(b,parents=["source:0"]))
    with pytest.raises(DAGError,match="strict native subset"):
        run(c,a,dict(b,parameters={key:list(map(str,t[1:-1]))}))
    with pytest.raises(DAGError) as skip:
        run(c,a,dict(b,parameters={key:list(map(str,t))}))
    assert skip.value.details["kind"]=="no_new_information" and skip.value.details["no_operation"]["executed"] is False
