"""Scoped no-ops preserve actually run results but cannot synthesize clocks or a height."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation,run
from test_selected_kriging_level_consumers import O3,base
from test_workflow_spatial_gap49 import TIME
from test_batch041_qa_affine_distinct_measurements import QA,V,T,setup
from test_raster_pchip_scoped_interval import ctx,hour,pipe,VAR


@pytest.mark.parametrize("method",["nearest","linear"])
def test_live_ordinary_exact_clock_keeps_all_actual_height_planes(method):
    c,_=base()
    c=replace(c,parameters=dict(c.parameters,target_z=[150.,350.],raster_target_times=[str(TIME)]))
    a=operation("a",O3,["source:0"])
    b=operation("b",f"temporal.raster_{method}",["a"])
    y=run(c,a)
    assert y.x.dims==("z","lat","lon") and y.time.values==TIME
    with pytest.raises(DAGError) as skip:
        run(c,a,b)
    assert skip.value.details["no_operation"]["retained_heights_m"]==[150.,350.]
    assert skip.value.details["no_operation"]["reason_code"]==f"RASTER_{method.upper()}_ALREADY_AT_VERIFIED_ORDINARY3D_UTC"
    assert skip.value.trace[-1]["executed"] is False
    for wrong in ([str(TIME+np.timedelta64(1,"h"))],[str(TIME),str(TIME)],[str(TIME)+"+05:00"]):
        with pytest.raises(DAGError,match="Timed rectilinear"):
            run(replace(c,parameters=dict(c.parameters,raster_target_times=wrong)),a,b)
    with pytest.raises(DAGError,match="Timed rectilinear"):
        run(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))


def test_live_approved_QA_same_exact_UTC_selection_no_new():
    c,_,_,_=setup()
    a=operation("A",QA,["source:0","source:1"])
    b=operation("B","bridge.select_time",["A"],timestamps=[str(T.to_datetime64())])
    y=run(c,a)
    with pytest.raises(DAGError) as skip:
        run(c,a,b)
    assert skip.value.details["no_operation"]["reason_code"]=="EXACT_SINGLE_UTC_QUALITY_FUSION_SNAPSHOT"
    assert skip.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="labelled time"):
        run(c,a,dict(b,parameters={"timestamps":[str((T+pd.Timedelta(minutes=5)).to_datetime64())]}))
    with pytest.raises(DAGError,match="labelled time"):
        run(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))


@pytest.mark.parametrize("method",["nearest","linear"])
def test_actual_metpy_bounded_snapshot_only_skips_matching_source_interval(method):
    d=hour(1)
    t=d.time.values[0]
    c=replace(ctx(d),parameters={"raster_target_times":[str(t)]})
    a=operation("A","raster_task.station.metpy_linear",["source:0"])
    b=operation("B","temporal.raster_"+method,["A"])
    p=pipe()
    def execute(c,*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                           allow_method_replanning=False).data.dataset
    y=execute(c,a)
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError) as skip:
        execute(c,a,b)
    assert skip.value.details["no_operation"]["preserved_original_interval"] is True
    assert skip.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed rectilinear"):
        execute(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))
