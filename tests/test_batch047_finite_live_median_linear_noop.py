from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import ctx,hour,pipe,VAR

def test_actual_native_one_hour_median_has_no_cells_for_linear_gap():
    d=hour(1)
    d[VAR].values[0,2,2]+=10.
    c=replace(ctx(d),target_lat=None,target_lon=None)
    a=dict(id="a",algorithm="spatial.median_filter",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="reconstruction.grid_gap_linear",parents=["a"],parameters={"grid_gap_recovery":True})
    def run(c,*nodes):
        return pipe().run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    got=run(c,a).data.dataset
    assert got.time.ndim==0 and np.isfinite(got[VAR]).all() and float(got[VAR].values[2,2])<d[VAR].values[0,2,2]
    with pytest.raises(DAGError) as skipped:
        run(c,a,b)
    details=skipped.value.details["no_operation"]
    assert details["executed"] is False and details["cells_to_reconstruct"]==0 and details["actual_bounds_preserved"]
    for target in (dict(target_lat=tuple(d.lat.values+.05)),
                   dict(parameters={"raster_target_times":[str(got.time.values+np.timedelta64(1,"h"))]})):
        with pytest.raises(DAGError) as wrong:
            run(replace(c,**target),a,b)
        assert wrong.value.details.get("kind")!="no_new_information"
    with pytest.raises(DAGError) as detached:
        run(replace(c,sources=(EcoDataBundle(got),)),dict(b,parents=["source:0"]))
    assert detached.value.details.get("kind")!="no_new_information"
