"""Station gap is not a reused area label; fit the earlier two scopes separately."""
import json

import numpy as np
import pytest

from ecodata.desktop.field_workflows import verify
import test_remediation50_cycle002_station_grid_prior as prior


@pytest.mark.parametrize("alt",[False,True])
def test_real_old_areal_state_then_independent_gauge_ratio_changes_new_missing_days(tmp_path,monkeypatch,alt):
    monkeypatch.setattr(prior,"BA",prior.BR)
    before,receipt,row=prior.selected(tmp_path/"original",prior.AFFINE,alt=alt,dry=True)
    a_delta,_,_=prior.selected(tmp_path/"only-A-labelled-areal-fit-pairs",prior.AFFINE,alt=alt,dry=True,a_fit_change=.31)
    b_delta,_,_=prior.selected(tmp_path/"only-earlier-measured-gauge",prior.AFFINE,alt=alt,dry=True,prior_obs=.21)
    raw,_,_=prior.selected(tmp_path/"bypass-A",prior.AFFINE,alt=alt,dry=True,raw_bypass=True)
    assert any(x["role"]=="earlier_fixed_areal_affine_state" for x in row["automatic_connections"])
    history=receipt["historical_replay"]
    assert history["operations"]==[prior.AFFINE] and not history["application_labels_used_for_fitting"]
    proof=history["verified_independent_areal_affine_precalibration"]
    assert proof["distinct_areal_model_and_reference_and_station"]
    assert min(proof["affected_missing_station_days"],proof["affected_training_station_days"])>0
    delta=np.flatnonzero(abs(a_delta-before)>1.e-8)
    assert 0<len(delta)<=3 and set(delta)<=set([9,25,31])
    for other in (a_delta,b_delta,raw):
        assert float(abs(other-before).max())>.1
    print(json.dumps(dict(original_id="05-018",alt=alt,only_A_training_pairs_move_new_B=float(abs(a_delta-before).max()),
      only_B_training_measurements=float(abs(b_delta-before).max()),bypass=float(abs(raw-before).max()),
      actually_dry_missing_days=proof["affected_missing_station_days"],separate_earlier_area_cells=proof['prior_paired_cells'],
      prior_station_days=receipt["training_pairs"],NC=True,desktop=True)))


@pytest.mark.parametrize("fault,reason",[
   ("alias","independent earlier areal"),("held","independent earlier areal"),("wrong-area","spatial bounds"),
   ("shift-time","interval"),("opaque","not opaque"),("late","strictly before"),
   ("fake","coefficients"),("no-dry","physical dry projection"),
])
def test_area_state_is_never_a_second_unchecked_or_held_station_bias(tmp_path,monkeypatch,fault,reason):
    monkeypatch.setattr(prior,"BA",prior.BR)
    s,r,*_=prior.fixture(tmp_path/"negative",prior.AFFINE,dry=fault!="no-dry",bad=fault)
    verify(s,[r])
    assert not r["field_trial_passed"] and reason in r["field_trials"][-1]["failure"]["reason"],r["field_trials"][-1]
