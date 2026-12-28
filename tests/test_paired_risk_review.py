import json

import numpy as np
import pandas as pd
import pytest

from ecodata.desktop import paired_risk as risk, recipe_trials as rt
from ecodata.desktop.recommendations import recommend_regime_plan
from ecodata.desktop.sampling_risk import BAYESIAN_RULE, recipe_summary


def point(i, value, base=1., request=None):
    b = np.array([float(base)])
    return i, *rt.score(np.array([value]), b, np.zeros(1), "heldout_station_observations",
                        retained=b, request=request)


def audit(values, unit="independent_date"):
    return rt.audit(len(values), unit, lambda i:point(i, values[i]), seed=42)


def test_quantile_fraction_and_without_replacement():
    assert risk.cvar(np.arange(15)) == pytest.approx((14+13/2)/1.5)
    assert risk.cvar([2]) == pytest.approx(2)
    assert risk.capital(np.array([.5]*5), 7) == 1
    assert risk.capital(np.array([.75,.5]), 3) == pytest.approx(1.4*1.2)
    assert np.isinf(risk.capital(np.ones(5), 5))


def test_release_broad_gain_without_hiding_tail_or_pooled_loss():
    v = [.5]*16 + [1.02]*4
    # A little extra error on four low-baseline units should not dominate.
    def trial(i):
        return point(i, v[i], base=2. if i<16 else 1.)
    rep = rt.audit(20, "independent_date", trial, seed=13)
    r = rep["acceptance_sampling"]
    assert rep["status"] == "checked" and r["posterior_probability"] == 0
    assert r["posterior_diagnostic_only"] and r["risk"]["tail_ok"]
    assert rt.revision_feedback(rep)["posterior_diagnostic_only"]
    assert "成对" in recipe_summary(r)
    assert rt.audit(20, "other", trial, seed=13)["status"] == "failed"
    assert audit([.1]*19+[1.4])["status"]=="failed"
    assert audit([.1]*18+[1.15]*2)["status"]=="failed"
    assert audit([.4]*9+[1.04])["status"]=="failed"
    json.dumps(rep, allow_nan=False)


def test_early_evidence_or_inconclusive_and_never_unscoreable():
    s=audit([.5]*800)["acceptance_sampling"]
    assert s["status"]=="checked" and len(set(s["inspected_indices"]))==126
    assert not s["census"] and s["risk"]["gain_supported"]
    a=audit([.9999]*800)["acceptance_sampling"]
    assert a["status"]=="pending" and a["inspected"]==504
    assert audit([np.nan]*8)["status"]=="failed"
    miss=rt.audit(10,"independent_date",lambda i:(i,None,"insufficient_score_support"))
    assert miss["status"]=="pending" and miss["acceptance_sampling"]["feedback"]["action"]=="check_reference"


def test_non_rmse_and_revisions_keep_original_design():
    request=dict(reliable_selection=dict(weights={"RMSE":1.,"MAE":1.},scales={"RMSE":1.,"MAE":1.}))
    trial=lambda i:point(i,.8,request=request)
    assert rt.audit(20,"independent_date",trial,seed=3)["acceptance_sampling"]["acceptance_rule"]==BAYESIAN_RULE
    scope=dict(mode="census",population=8,previous=[0],development_new=[1],seed=5)
    assert rt.audit(8,"independent_date",lambda i:point(i,.8),scope=scope)["acceptance_sampling"]["census"]


def test_only_aggregate_slice_hint_and_localised_development():
    def trial(i):
        return point(i,4. if i>=20 else .4,base=2. if i>=20 else 1.)
    r=rt.audit(30,"independent_date",trial,seed=3)["acceptance_sampling"]
    assert r["status"]=="failed"
    assert r["feedback"]["action"]=="local_search"
    assert set(r["feedback"])=={"action","axis","band","method","support"}
    assert r["feedback"]["support"]==10


def test_sliceline_development_split_is_frozen_before_confirmation():
    a=np.tile(np.arange(24,dtype=float),100)
    days=np.repeat(np.arange(100),24)
    def run(offset):
        return recommend_regime_plan(pd.DataFrame(dict(hour=a)),dict(base=a,adjusted=a+1),
            a+(a>=9)+offset*(days>=75),days,task_id="paired_fusion",confirmation_mask=days>=75,
            refine_groups=True,review_unit="mm",baseline_id="base",seed=42,fixed_strata=np.zeros(len(a)))
    fitted=run(0)
    assert fitted["rule_origin"]=="sliceline_discovery"
    assert fitted["verdict"]=="DYNAMIC_VALIDATED"
    assert fitted["batch_review"]["acceptance_rule"]==risk.RULE
    assert set(fitted["active_candidates_on_confirmation"])=={"base","adjusted"}
    altered=run(-10)
    assert altered["frozen_tree"]==fitted["frozen_tree"]
    assert altered["verdict"]!="DYNAMIC_VALIDATED"

