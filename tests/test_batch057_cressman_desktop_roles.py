"""Ordinary approved Scanner–Verify–Select Cressman scope, never acceptance fit."""
from contextlib import ExitStack
import inspect
import numpy as np
import pytest

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_rf_pchip_background import CRESSMAN_NAME,RESOURCE
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch057_cressman_independent_rf import A,B,V,input_tables
import test_batch053_independent_idw_background_rf as desktop

def setup_desktop():
    # Reuse the exact existing public test-entry flow with only the
    # algorithm and live receipt replaced, no manual graph roles.
    namespace={**desktop.__dict__,"A":A,"B":B,"input_tables":input_tables,"IDW_NAME":CRESSMAN_NAME}
    exec(inspect.getsource(desktop.proposal),namespace)
    exec(inspect.getsource(desktop.product).replace("actual_distinct_IDW_station_cohorts","actual_distinct_Cressman_station_cohorts"),namespace)
    return namespace["proposal"],namespace["product"]

def test_real_scanner_verify_select_same_native_point_method_and_allowed_resources(tmp_path):
    proposal,product=setup_desktop()
    scan,option,raw=proposal(tmp_path/"base")
    assert {(s["node"],s["role"]) for s in option["automatic_connections"]}=={("A","observations"),("B",RESOURCE)}
    assert not any(s["parameters"] for s in option["graph"]["nodes"])
    aa,report=product(scan,option,raw)
    assert option["sample_plan"]["status"]=="native_trial_only"
    assert "formal_acceptance" not in report
    first,_=product(*proposal(tmp_path/"changed-A",edit="A"))
    second,_=product(*proposal(tmp_path/"changed-B",edit="B"))
    assert np.max(abs(first-aa))>.20 and np.max(abs(second-aa))>.14
    for fault in ("missing","ambiguous"):
        with pytest.raises(ValueError,match="未找到唯一"):proposal(tmp_path/fault,fault=fault)
    with ExitStack() as stack,pytest.raises(ValueError,match="冻结验收分区"):
        bind_workflow_inputs(scan,option["field_bindings"],option["graph"],stack,resources=option["resource_bindings"],
          variable=V,registry=platform_registry(),sample_phase="acceptance")
