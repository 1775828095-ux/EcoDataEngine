import numpy as np
import pytest
from ecodata.desktop import recipe_trials as rt
from ecodata.desktop.sampling_risk import recipe_summary


def compare(value, base=1., **kwargs):
    return rt.score(np.array([value]), np.array([base]), np.array([0.]), "test",
                    retained=np.array([0., 2.]), **kwargs)


def test_unit_margin_does_not_change_development_or_losses():
    reviewed, issue = compare(1.01)
    original, strict = compare(1.01, sampling=False)
    assert issue is None and strict == "recipe_score_below_single_source"
    assert reviewed["candidate_loss"] == original["candidate_loss"]
    assert reviewed["candidate"] == original["candidate"]
    assert compare(1.01001)[1] == strict
    assert compare(.0001, 0.)[1] == strict
    assert compare(np.nan)[1] == "recipe_output_missing_on_reference"
    assert compare(1., np.nan)[1] == "insufficient_score_support"


def test_physical_margin_uses_same_weighted_scale_as_loss():
    spec = dict(value=.02, unit="mm", evidence="test measurement resolution")
    request = dict(unit="mm", sampling_absolute_tolerance=spec,
                   reliable_selection=dict(weights={"RMSE":1., "MAE":1.}, scales={"RMSE":2., "MAE":4.}))
    row, issue = compare(.019, 0., request=request)
    assert issue is None and row["loss_tolerance"] == pytest.approx(.02 * .375)
    assert compare(.021, 0., request=request)[1] == "recipe_score_below_single_source"
    for invalid in [dict(unit="K"), dict(evidence=""), dict(value=-1.), dict(value=np.nan)]:
        request["sampling_absolute_tolerance"] = dict(spec, **invalid)
        with pytest.raises(ValueError):
            compare(.019, 0., request=request)


def test_local_margin_cannot_allow_overall_deterioration():
    def run(values):
        return rt.audit(len(values), "days", lambda i: (i, *compare(values[i])), seed=42)
    report = run([1.005] * 10)
    audit = report["acceptance_sampling"]
    assert audit["posterior_probability"] == 1 and audit["failed"] == 0
    assert report["status"] == "failed" and audit["pooled_error_increased"]
    assert "RMSE" in recipe_summary(audit)
    assert audit["feedback"]["action"] == "global_search"
    assert run([1.005, .9] * 5)["status"] == "checked"
    assert run([1.05, .9] * 5)["status"] == "failed"


def test_recheck_separates_gap_and_fusion_errors():
    def trial(i):
        return i, [dict(compare(v)[0], assessment=k) for k,v in
                   [("gap_fill", .1), ("fusion", 1.005)]], None
    scope = dict(mode="census", population=10, previous=[0], development_new=[1], seed=5)
    report = rt.audit(10, "days", trial, scope=scope)
    assert report["status"] == "failed"
    assert set(report["acceptance_sampling"]["pooled_rmse"]) == {"gap_fill", "fusion"}
