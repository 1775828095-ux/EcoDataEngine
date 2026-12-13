"""An exact measured-area holdout is read only for the frozen graph's score."""
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import field_workflows,workflow_sampling
from test_remediation001_spatial_quantile_prior import AREA,VAR,datasets,checked_desktop


def prepare(folder,a,h,m,held):
    folder.mkdir()
    scan,row=checked_desktop(folder,a,h,m,held,AREA)
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert lock.reference is not None and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    return scan,row,lock


def observe_only_numeric_held_reads(monkeypatch):
    hook=workflow_sampling.read_window
    calls=[]
    def monitored(source,field,stack,window,*,reference=False):
        if reference:
            calls.append(tuple(window.members))
        return hook(source,field,stack,window,reference=reference)
    monkeypatch.setattr(workflow_sampling,"read_window",monitored)
    return calls


@pytest.mark.parametrize("variant",[0,1])
def test_actual_same_area_held_measurements_change_score_not_output_or_fit(tmp_path,monkeypatch,variant):
    a,h,m,held=datasets(AREA,variant)
    calls=observe_only_numeric_held_reads(monkeypatch)
    p=prepare(tmp_path/"original",a,h,m,held)
    moved=held.copy(deep=True)
    moved[VAR].values[:]+=1.17
    q=prepare(tmp_path/"independent-sensitivity",a,h,m,moved)
    assert calls==[]
    raw=field_workflows.selected_result(*p[:2])
    other=field_workflows.selected_result(*q[:2])
    assert len(calls)==2 and calls[0]==p[-1].days and calls[1]==q[-1].days
    nominal=raw["original_report"][0]["formal_acceptance"]["score"]
    sensitivity=other["original_report"][0]["formal_acceptance"]["score"]
    assert nominal["status"]==sensitivity["status"]=="scored" and nominal["pairs"]==sensitivity["pairs"]
    assert nominal["bias"]-sensitivity["bias"]==pytest.approx(1.17,abs=1e-10)
    # Changing only the true held values must not change any produced model
    # value, selected dates, or output area support.
    with xr.open_dataset(BytesIO(raw["files"][0][1])) as left, xr.open_dataset(BytesIO(other["files"][0][1])) as right:
        # xsdba embeds the execution wall clock in history; compare exact
        # values, coordinates and physical labels, not that telemetry.
        xr.testing.assert_equal(left[VAR],right[VAR])
        for name in ("units","physical_variable","spatial_semantics","temporal_semantics"):
            assert left[VAR].attrs[name]==right[VAR].attrs[name]
        for ax in ("lat_bnds","lon_bnds","time_bounds"):
            xr.testing.assert_identical(left[ax],right[ax])
    print(json.dumps(dict(variant=variant,case="declared_independent_measured_area",
          actual_scored_pairs=nominal["pairs"],held_bias_delta=nominal["bias"]-sensitivity["bias"],
          qualified_held_payload_reads=len(calls),numerical_prediction_unchanged=True,readback=True)))


@pytest.mark.parametrize("fault,reason",[
    ("unverified","明确声明独立实测来源"),("model_proxy","明确声明独立实测来源"),
    ("contradictory_field","明确声明独立实测来源"),("training_identity","必须独立于既有训练及应用来源"),
    ("application_identity","必须独立于既有训练及应用来源"),
    ("shifted_centres","完全相同的实际目标面积"),("same_centres_wrong_area","Declared spatial bounds disagree|相同的实际目标面积"),
    ("same_centres_area_proxy","完全相同的实际目标面积"),("wrong_hours","相同实际 UTC 日均时段"),
])
def test_formal_locked_score_rejects_proxy_identity_reuse_or_wrong_footprint(tmp_path,monkeypatch,fault,reason):
    a,h,m,held=datasets(AREA,1)
    calls=observe_only_numeric_held_reads(monkeypatch)
    if fault=="unverified":held.attrs.pop("ecodata_resource_provenance")
    if fault=="model_proxy":held.attrs["ecodata_resource_provenance"]="model_estimate"
    if fault=="contradictory_field":held[VAR].attrs["ecodata_resource_provenance"]="synthetic_proxy"
    if fault=="training_identity":held.attrs["source_id"]=m.attrs["source_id"]
    if fault=="application_identity":held.attrs["source_id"]=a.attrs["source_id"]
    if fault=="shifted_centres":
        held=held.assign_coords(lat=held.lat+.013)
        held.lat.attrs["bounds"]="lat_bnds"
        held.lat_bnds.values[:]+=.013
    if fault=="same_centres_wrong_area":
        held.lat_bnds.values[0,0]-=.013
    if fault=="same_centres_area_proxy":
        held[VAR].attrs["areal_support_status"]="unverified_centre_estimate"
    if fault=="wrong_hours":
        held.time_bounds.values[:,1]-=np.timedelta64(1,"h")
    scan,row,lock=prepare(tmp_path/"ref",a,h,m,held)
    assert calls==[]
    with pytest.raises(workflow_sampling.SamplePlanError,match=reason) as rejected:
        field_workflows.selected_result(scan,row)
    assert rejected.value.workflow_trials[-1]["phase"] == "acceptance"
    assert rejected.value.workflow_trials[-1]["status"] == "FAILED"
    headers={"unverified","model_proxy","contradictory_field","training_identity","application_identity"}
    assert calls==([] if fault in headers else [lock.days])
