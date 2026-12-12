
"""Executed verified complete UTC snapshots do not need a second gap repair."""
from dataclasses import replace
import numpy as np
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR, ctx, hour


@pytest.mark.parametrize("a_id,b_id",[
    ("raster_task.station.metpy_linear","reconstruction.grid_gap_nearest"),
    ("spatial.median_filter","reconstruction.grid_gap_cubic"),
])
def test_042_062_actual_complete_utc_snapshot_retained_not_repaired(a_id,b_id):
    pipeline=UnifiedAlgorithmPipeline(platform_registry())
    raw=hour(1)
    c=ctx(raw)
    A=dict(id="A",algorithm=a_id,parents=["source:0"],parameters={})
    B=dict(id="B",algorithm=b_id,parents=["A"],parameters={"grid_gap_recovery":True})
    def run(c,*ns):
        return pipeline.run_graph(c,dict(nodes=list(ns),output=ns[-1]["id"]),
                                  auto_bridge=False,allow_method_replanning=False).data.dataset
    real=run(c,A)
    assert real[VAR].dims==("lat","lon") and real.time.ndim==0 and np.isfinite(real[VAR]).all()
    np.testing.assert_array_equal(real.time_bounds.values,raw.time_bounds.values[0])
    with pytest.raises(DAGError,match="no remaining cells") as skipped:
        run(c,A,B)
    assert skipped.value.details["no_operation"]["reason_code"]=="FINITE_EXECUTED_SINGLE_RASTER_WITH_NO_GAP"
    assert skipped.value.details["no_operation"]["actual_bounds_preserved"] is True
    assert skipped.value.trace[-1]["executed"] is False
    local=dict(B,parents=["source:0"])
    with pytest.raises(DAGError,match="Timed two-dimensional rectilinear fields required") as rejected:
        run(replace(c,sources=(EcoDataBundle(real),)),local)
    assert rejected.value.details["kind"]!="no_new_information"
    region=hour(3)
    region[VAR].values[1,2,2]=np.nan
    recovered=run(ctx(region),local)
    assert np.isfinite(recovered[VAR]).all()
    np.testing.assert_array_equal(recovered.time_bounds,region.time_bounds)
