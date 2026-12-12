"""A real complete interval result does not request a rerun of spatial gap fitting."""
from dataclasses import replace
import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe

@pytest.mark.parametrize("operation,recovery,span,params",[
    ("temporal.semantic","nearest",6,{"target_time_frequency":"2h"}),
    ("raster_task.spatial.nearest","cubic",1,{}),
    ("raster_task.spatial.xarray_cubic","cubic",1,{})
])
def test_complete_semantic_and_nearest_actual_utc_rasters_are_typed_noop(operation,recovery,span,params):
    d=hour(span)
    c=replace(ctx(d),parameters={"grid_gap_recovery":True})
    a=dict(id="A",algorithm=operation,parents=["source:0"],parameters=params)
    b=dict(id="B",algorithm="reconstruction.grid_gap_"+recovery,parents=["A"],parameters={"grid_gap_recovery":True})
    p=pipe()
    def run(ctx,*g):
        return p.run_graph(ctx,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    x=run(c,a).data.dataset
    assert np.isfinite(x[VAR]).all() and "time_bounds" in x
    with pytest.raises(DAGError) as e:
        run(c,a,b)
    assert e.value.details["kind"]=="no_new_information"
    result=e.value.details["no_operation"]
    assert result["executed"] is False and result["kept_values"]==x[VAR].size and result["actual_bounds_preserved"]
    if span>1:
        assert result["verified_continuous_intervals"]==3
    assert e.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    # B still executes when a separate native grid actually contains a gap.
    independent=hour(2)
    independent[VAR].values[1,2,2]=np.nan
    actual=run(replace(c,sources=(EcoDataBundle(independent),)),dict(b,parents=["source:0"]))
    assert np.isfinite(actual.data.dataset[VAR]).all()
    assert actual.report["trace"][-1]["status"]=="PASS"
