"""Non-counting ordinary Desktop exercise for exact two-cohort RF→affine."""
from contextlib import ExitStack
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import os
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

import test_batch049_desktop_auto_background_rf_edk as shared
from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from ecodata.desktop.workflow_gp_station_roles import RF_AFFINE_RESOURCE

EDGE=("B","bias.station_affine",["A"],{})

def proposal(p, **opts):
    # The fixture function supplies the original model, two originally
    # named measured files, and the raw dynamic co-variate. No manual ports.
    with patch.multiple(shared,RESOURCE=RF_AFFINE_RESOURCE,RB=EDGE):
        return shared.proposal(p,**opts)

def run(p,**opts):
    scan,option,raw=proposal(p,**opts)
    assert {(x["node"],x["role"]) for x in option["automatic_connections"]}=={
        ("A","observations"),("A","auxiliary"),("B",RF_AFFINE_RESOURCE)}
    verify(scan,[option])
    assert option["field_trial_passed"],option.get("field_trials")
    assert option["sample_plan"]["status"]=="native_trial_only"
    assert option["_workflow_snapshot_graph"]["resources"]==option["resource_bindings"]
    work=selected_result(scan,option)
    report,=work["original_report"]
    assert report["quality"]=="QUALITY_ACCEPTED" and report["output_read_back"] and "formal_acceptance" not in report
    t=next(step for step in report["trace"] if step["operation"]==EDGE[1])
    audit=next(p["metadata"]["report"] for p in t["outputs"].values() if "report" in p["metadata"])
    assert audit["verified_disjoint_live_background_rf_affine"] and audit["training_count"]==16
    payload=work["files"][0][1]
    if path:=os.getenv("ECODATA_B56_RF_AFFINE_NC"):
        name=opts.get("edit","baseline")
        (Path(path)/f"native-ordinary-rf-affine-{name}.nc").write_bytes(payload)
        print("NC_SHA",name,sha256(payload).hexdigest())
    with xr.open_dataset(BytesIO(payload)) as reread:
        assert reread.time.values==raw.time.values and reread.time.ndim==0
        return reread[shared.VAR].values.copy()

def test_separate_ordinary_actual_verify_select_and_independent_sources(tmp_path):
    v=run(tmp_path/"base")
    va=run(tmp_path/"changed-only-original-A-stations",edit="A")
    vb=run(tmp_path/"changed-only-B-stations",edit="B")
    a,b=[float(np.abs(y-v).max()) for y in (va,vb)]
    assert min(a,b)>.04
    print("B56-061 NONCOUNT ordinary A-only µg/m³",a,"B-only µg/m³",b)

@pytest.mark.parametrize("fault,reason",[
    ("wrong_time","actual model UTC"),("same_id","disjoint"),("same_site","disjoint"),
    ("same_source","separately named"),("held_B","保护行"),("bad_qc","不能静默过滤"),
])
def test_rejects_wrongly_labeled_or_same_fitting_source_before_select(tmp_path,fault,reason):
    scan,option,_=proposal(tmp_path/fault,fault=fault)
    verify(scan,[option])
    assert not option["field_trial_passed"]
    assert reason in option["field_trials"][-1]["failure"]["reason"],option["field_trials"]

def test_acceptance_cannot_enter_the_single_actual_snapshot_fit(tmp_path):
    scan,option,_=proposal(tmp_path/"accepted-not")
    with (ExitStack() as stack, patch("ecodata.desktop.workflow_inputs._workflow_measured_parent",
             side_effect=AssertionError("Formal acceptance must reject before opening either fitting network")),
          pytest.raises(ValueError,match="冻结验收分区")):
        bind_workflow_inputs(scan,option["field_bindings"],option["graph"],stack,resources=option["resource_bindings"],
                           variable=shared.VAR,registry=platform_registry(),sample_phase="acceptance")

def test_select_detects_changes_to_the_independent_scanned_station_file(tmp_path):
    root=tmp_path/"source-directory"
    scan,option,_=proposal(root);verify(scan,[option]);assert option["field_trial_passed"]
    with (root/"c-measured-B.nc").open("ab") as f:f.write(b"changed after Verify")
    with pytest.raises(ValueError,match="变化|changed|重新"):
        selected_result(scan,option)
