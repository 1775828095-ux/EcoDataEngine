"""Exact daily selection, bounded physical range and model-only nonnegative routes."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
import test_remediation50_cycle005_calendar as selector
import test_remediation50_cycle004_range_replay as clipping
import test_remediation50_cycle003_projection_station as original_nonnegative

AFFINE="fusion.station_grid_affine"
RATIO="fusion.station_grid_ratio"


@pytest.mark.parametrize("alt",[False,True])
def test_06028_affine_selection_replays_actual_each_clock_has_no_value_effect(tmp_path,alt):
    base=selector.selected(tmp_path/"complete-native",AFFINE,alt=alt)
    included=selector.selected(tmp_path/"A-input-selected-value",AFFINE,alt=alt,model_change=.63)
    ignored=selector.selected(tmp_path/"A-input-excluded-value",AFFINE,alt=alt,unused_change=6.4)
    independent=selector.selected(tmp_path/"own-earlier-station-B",AFFINE,alt=alt,prior_change=.11)
    bypass=selector.selected(tmp_path/"identical-raw-subset-no-A",AFFINE,alt=alt,bypass=True)
    assert np.flatnonzero(abs(included-base)>1.e-8).tolist()==[6]
    assert np.flatnonzero(abs(independent-base)>1.e-8).tolist()==[6,21,33]
    np.testing.assert_allclose(ignored,base,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(bypass,base,atol=1.e-10,rtol=0)
    print(json.dumps(dict(original_id="06-028",alt=alt,selected_original_value_changes_B=float(abs(included-base).max()),
        separate_prior_observation_only=float(abs(independent-base).max()),
        no_A_numerical_change_when_raw_subset_already_matches=True,A_outside_selection_zero=True,NC=True,desktop=True)))


@pytest.mark.parametrize("problem,why",[
    ("unselected","actual application station"),("wrong-app","actual application station"),
    ("held","Missing checked earlier"),("wrong-time","interval"),
    ("wrong-role","original finite modeled"),("bad-nativity","time_basis"),
])
def test_06028_affine_selection_rejects_false_cohorts_and_labels(tmp_path,problem,why):
    s,row,_=selector.file_plan(tmp_path/"no",AFFINE,fault=problem)
    verify(s,[row])
    assert not row["field_trial_passed"] and why in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


@pytest.mark.parametrize("alt",[False,True])
def test_06093_desktop_replays_only_the_same_declared_physical_model_range_for_ratio(tmp_path,alt):
    base,receipt=clipping.execute(tmp_path/"declared",RATIO,alt=alt)
    changed,_=clipping.execute(tmp_path/"same_raw_only_A_model_limit_moves",RATIO,alt=alt,declared_cap=30.)
    fallback,_=clipping.execute(tmp_path/"no-A-model-clip",RATIO,alt=alt,bypass=True)
    Bonly,_=clipping.execute(tmp_path/"only-older-raw-gauge",RATIO,alt=alt,only_prior=.07)
    rawclip,_=clipping.execute(tmp_path/"only-live-model-at-one-gap",RATIO,alt=alt,only_a=-9.)
    for d in (changed,fallback,Bonly,rawclip):
        assert abs(d-base).max()>.5
    assert np.flatnonzero(abs(Bonly-base)>1.e-8).tolist()==[7,21,42]
    assert np.flatnonzero(abs(rawclip-base)>1.e-8).tolist()==[7]
    assert set(np.flatnonzero(abs(changed-base)>1.e-8))<={7,21,42}
    print(json.dumps(dict(original_id="06-093",alt=alt,
        only_A_approved_range_changes_new_B=float(abs(changed-base).max()),
        no_A_output_difference=float(abs(fallback-base).max()),
        only_B_independent_earlier_gauge_changes_new_B=float(abs(Bonly-base).max()),
        same_native_daily_prior_count=receipt["training_pairs"],NC=True,desktop=True)))


@pytest.mark.parametrize("fault,expected",[
    ("not-matching-range","identical approved physical validity range"),("not-matching-basis","same physical validity basis"),
    ("held-history","Missing checked earlier"),("clock","interval"),
    ("unapproved-limit","identical approved physical validity range"),("measured-input","original model provenance"),
])
def test_06093_ratio_cannot_treat_observations_or_unverified_old_state_as_original_model(tmp_path,fault,expected):
    s,row,*_=clipping.scenario(tmp_path/"bad",RATIO,fault=fault)
    verify(s,[row])
    assert not row["field_trial_passed"] and expected in row["field_trials"][-1]["failure"]["reason"],row["field_trials"][-1]


def test_06093_precalibrated_earlier_grid_cannot_stand_in_for_replaying_original_model(tmp_path):
    folder=tmp_path/"already-corrected-history"
    _,row,*_=clipping.scenario(folder,RATIO)
    path=folder/"c-older-grid.nc"
    with xr.open_dataset(path) as opened:
        wrong=opened.load()
    wrong.attrs["calibration_signature"]="unverified_old_daily_correction"
    wrong.to_netcdf(path)
    fresh,_=Scanner().scan(folder)
    ids={row["name"]:next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"]==clipping.V)
         for i,row in enumerate(fresh["rows"],1)}
    protocol=make_field_workflow_protocol(fresh,{"fields":list(ids.values())},{},{})
    g=dict(nodes=[dict(id="A",algorithm=clipping.A,parents=[ids["a-grid.nc"]],parameters={"target_valid_range":[0.,clipping.CAP]}),
                  dict(id="B",algorithm=RATIO,parents=["A"],parameters={})],output="B")
    candidate=field_workflow_option(dict(graph=g),
           dict(id="unverified-old-correction-is-not-history-for-a-new-fit",field_workflow_protocol=protocol))
    verify(fresh,[candidate])
    assert not candidate["field_trial_passed"]
    assert "must start from the original uncalibrated model grid" in candidate["field_trials"][-1]["failure"]["reason"]


def nonnegative(folder,*,alt=False,move=0.,previous_gauge=0.):
    s,w,original,_=original_nonnegative.scenario(folder,alt=alt,change=move,obs_change=previous_gauge)
    digest=sha256((folder/"b-gauge-app.nc").read_bytes()).digest()
    verify(s,[w]);assert w["field_trial_passed"],w["field_trials"]
    result=selected_result(s,w);rep,=result["original_report"]
    assert rep["output_read_back"] and not rep.get("formal_acceptance")
    meta=rep["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert not meta["reference_used"] and meta["training_pairs"]==(366 if alt else 365)
    hist=meta["historical_replay"]
    assert hist["operations"]==[original_nonnegative.A] and not hist["application_labels_used_for_fitting"]
    assert hist["identical_nonnegative_projection"]["current_cells_projected"]>0 or move>0
    assert hist["identical_nonnegative_projection"]["earlier_cells_projected"]>0
    with xr.open_dataset(folder/"c-older-grid.nc") as h,xr.open_dataset(folder/"d-gauge-history.nc") as b:
        ratio=float(b["precip"].values[:,0,0].sum()/np.maximum(h["precip"].values[:,1,1],0.).sum())
    with xr.open_dataset(BytesIO(result["files"][0][1])) as nc,xr.open_dataset(folder/"a-grid.nc") as x:
        y=nc["precip"].values[:,0,0].copy()
        a=original["precip"].values[:,0,0]
        np.testing.assert_array_equal(y[np.isfinite(a)],a[np.isfinite(a)])
        np.testing.assert_array_equal(np.flatnonzero(nc["precip__recovered"]),[7,21,42])
        np.testing.assert_array_equal(nc.time_bounds,original.time_bounds)
        np.testing.assert_allclose(y[[7,21,42]],np.maximum(x["precip"].values[[7,21,42],1,1],0.)*ratio,atol=1.e-10,rtol=0)
    assert sha256((folder/"b-gauge-app.nc").read_bytes()).digest()==digest
    return y


@pytest.mark.parametrize("alt",[False,True])
def test_07030_series_nonnegative_uses_actual_negative_at_gap_and_independent_earlier_ratio(tmp_path,monkeypatch,alt):
    monkeypatch.setattr(original_nonnegative,"B",RATIO)
    base=nonnegative(tmp_path/"genuine",alt=alt)
    a=nonnegative(tmp_path/"only-current-actual-A",alt=alt,move=4.5)
    b=nonnegative(tmp_path/"only-earlier-gauge",alt=alt,previous_gauge=.66)
    assert np.flatnonzero(abs(a-base)>1.e-9).tolist()==[7]
    assert np.flatnonzero(abs(b-base)>1.e-9).tolist()==[21,42]
    assert base[7]==0. and a[7]>2.3
    s,w,*_=original_nonnegative.scenario(tmp_path/"no-A-negative-bypass-is-invalid",alt=alt,bypass=True)
    verify(s,[w])
    assert not w["field_trial_passed"] and "Invalid daily precipitation input" in w["field_trials"][-1]["failure"]["reason"]
    print(json.dumps(dict(original_id="07-030",alt=alt,
         actual_A_clip_then_ratio_new_B=float(a[7]-base[7]),independent_B_history_change=float(abs(b-base).max()),
         raw_negative_bypass_refused=True,calendar_pairs=366 if alt else 365,NC=True,desktop=True)))


@pytest.mark.parametrize("fault",["unknown-model","held-history","shifted-clock","no-bounds","offsite","role-reuse"])
def test_07030_not_same_site_model_and_physical_day_fails_closed(tmp_path,monkeypatch,fault):
    monkeypatch.setattr(original_nonnegative,"B",RATIO)
    s,w,*_=original_nonnegative.scenario(tmp_path/"blocked",fault=fault)
    verify(s,[w])
    reason=w["field_trials"][-1]["failure"]["reason"].lower()
    assert not w["field_trial_passed"] and any(word in reason for word in
            ("model provenance","checked earlier","interval","geometry","station identity")),reason
