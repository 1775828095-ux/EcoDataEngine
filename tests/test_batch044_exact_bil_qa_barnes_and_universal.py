"""Repeat requests after known current finite background or a verified UTC scalar."""
from dataclasses import replace
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch043_verified_finite_operation_noops import test_true_station_cohort_completed_grid_has_no_second_result as check
from test_batch041_qa_affine_distinct_measurements import setup,T,QA
from test_areal_support_boundaries import operation,run
from test_raster_pchip_scoped_interval import ctx,hour,pipe
import numpy as np


@pytest.mark.parametrize("A,B,skip_clock",[
    ("station.pykrige_universal","reconstruction.grid_gap_nearest",False),
    ("station.metpy_barnes","temporal.raster_linear",True),
])
def test_live_station_producer_has_no_second_exact_job(A,B,skip_clock):
    check(A,B,skip_clock)


def test_instantaneous_quality_fusion_never_synthesizes_second_linear_clock():
    c,_,_,_=setup()
    a=operation("A",QA,["source:0","source:1"])
    b=operation("B","temporal.raster_linear",["A"])
    result=run(c,a)
    c=replace(c,parameters=dict(c.parameters,raster_target_times=[str(T.to_datetime64())]))
    with pytest.raises(DAGError) as e:
        run(c,a,b)
    assert e.value.details["no_operation"]["reason_code"]=="RASTER_LINEAR_ALREADY_AT_VERIFIED_QUALITY_UTC"
    assert e.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed rectilinear"):
        run(replace(c,sources=(EcoDataBundle(result),)),dict(b,parents=["source:0"]))


def test_verified_bilinear_complete_original_interval_does_not_train_forest():
    d=hour(1);c=replace(ctx(d),parameters={"grid_gap_recovery":True})
    a=operation("A","raster_task.spatial.bilinear",["source:0"])
    b=operation("B","reconstruction.prior_grid_forest",["A"],grid_predictor_features=["known"])
    p=pipe()
    def go(*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    y=go(a).data.dataset
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError,match="no remaining cells") as e:
        go(a,b)
    assert e.value.details["no_operation"]["actual_bounds_preserved"] is True
    assert e.value.trace[-1]["executed"] is False
