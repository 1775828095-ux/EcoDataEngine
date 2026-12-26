"""UTC-day checks preserve scoring and final delivery gates across audit designs."""
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import grid_preparation, independent_alignment, paired_risk, recipe_trials

DAYS = np.arange("2025-01-01", "2025-01-21", dtype="datetime64[D]")


def daily(day, candidate, baseline):
    # The first cell is masked by the actual gap trial; the remaining primary
    # cell is its median baseline and the other source supplies the estimate.
    attrs = dict(units="mm", physical_variable="precipitation", temporal_semantics="accumulation",
                 spatial_semantics="cell_mean", data_kind="continuous")
    return [xr.Dataset({"precipitation": (("time", "lat", "lon"),
                        np.array([[[value, baseline]]], float), attrs)},
                       coords=dict(time=[day], lat=[1.], lon=[1., 2.]), attrs=dict(source_id=str(index)))
            for index, value in enumerate((0., candidate))]


@pytest.mark.parametrize("extreme", [False, True])
def test_utc_masked_recovery_uses_paired_review_without_granting_external_accuracy(extreme):
    def read(day):
        if day < DAYS[16]:
            return daily(day, .5, 2.)
        return daily(day, 3. if extreme else 1.02, 1.)

    result = independent_alignment.review_recipe(DAYS, read, 0, {}, [recipe_trials.FILL])
    audit = result["acceptance_sampling"]
    assert audit["unit"] == "withheld_utc_day" and audit["acceptance_rule"] == paired_risk.RULE
    assert audit["inspected"] == result["sampled_days"] == result["fusion_score_groups"] == 20
    assert audit["failed"] == 4 and audit["posterior_diagnostic_only"]
    assert audit["posterior_probability"] == 0.
    assert result["status"] == ("failed" if extreme else "checked")
    assert audit["risk"]["peak_ok"] == (not extreme)
    assert result["output_valid_count"] == 40
    assert all(row["unit"] == row["day"] for row in result["sampled_scores"])
    external = recipe_trials.require_external_reference(result)
    assert external["status"] == "pending" and external["basis"] == "external_accuracy_reference_required"


def test_pooled_daily_rmse_still_vetoes_unequal_counts(monkeypatch):
    def trial(index, *args, **kwargs):
        n = 1000 if index == 19 else 1
        values = np.full(n, 1.1 if index == 19 else .1)
        base = np.full(n, 1. if index == 19 else 2.)
        metrics, failure = recipe_trials.score(values, base, np.zeros(n), "heldout", retained=base)
        return xr.Dataset(dict(precipitation=("cell", values))), dict(filled=0, unresolved=0), metrics, failure

    monkeypatch.setattr(grid_preparation, "trial_recipe", trial)
    result = independent_alignment.review_recipe(range(20), int, 0, {}, [])
    audit = result["acceptance_sampling"]
    assert audit["acceptance_rule"] == paired_risk.RULE
    assert audit["risk"]["gain_supported"] and audit["risk"]["tail_ok"] and audit["risk"]["peak_ok"]
    assert audit["pooled_error_increased"] and result["basis"] == "recipe_numeric_rejected"
    assert result["status"] == "failed"


@pytest.mark.parametrize("multi", [False, True])
def test_composite_or_multiple_measurements_do_not_duplicate_daily_counters(monkeypatch, multi):
    def trial(index, *args, **kwargs):
        request = {} if multi else dict(reliable_selection=dict(weights={"RMSE": 1., "MAE": 1.}))
        b = np.array([2.])
        metrics, failure = recipe_trials.score(np.array([1.]), b, np.zeros(1), "heldout", retained=b, request=request)
        if multi:
            metrics = [dict(metrics, assessment=kind) for kind in ("a", "b")]
        return xr.Dataset(dict(precipitation=("cell", b))), dict(filled=1, unresolved=0), metrics, failure

    monkeypatch.setattr(grid_preparation, "trial_recipe", trial)
    result = independent_alignment.review_recipe(range(8), int, 0, {}, [])
    assert result["status"] == "checked"
    assert result["sampled_days"] == result["output_valid_count"] == result["gap_filling"]["filled"] == 8
    assert result["count"] == (16 if multi else 8)
    assert result["fusion_score_groups"] == 8


def test_no_utc_reference_and_no_unseen_dates_never_pass(monkeypatch):
    def trial(index, *args, **kwargs):
        return (xr.Dataset(dict(precipitation=("cell", [1.]))),
                dict(filled=0, unresolved=0, evaluation_protocol={"support": "none"}),
                None, "insufficient_score_support")

    monkeypatch.setattr(grid_preparation, "trial_recipe", trial)
    result = independent_alignment.review_recipe(range(8), int, 0, {}, [])
    assert result["status"] == "pending" and result["basis"] == "recipe_scoring_reference_insufficient"
    assert len(result["unavailable_evaluation_protocols"]) == result["sampled_days"]
    assert result["acceptance_sampling"]["feedback"]["action"] == "check_reference"
    result = independent_alignment.review_recipe(range(8), int, 0, {}, [], excluded=tuple(range(8)))
    assert result["status"] == "pending" and result["sampled_days"] == 0


def test_revision_scope_keeps_days_phase_and_trace(monkeypatch):
    phases = {}

    def trial(index, *args, **kwargs):
        phases[index] = kwargs["mask_phase"], kwargs["mask_seed"]
        base = np.array([1.])
        score, reason = recipe_trials.score(base * .5, base, np.zeros(1), "heldout", retained=base)
        evidence = dict(filled=1, unresolved=0, graph_trace=[{"item": index}])
        return xr.Dataset(dict(precipitation=("cell", base))), evidence, score, reason

    monkeypatch.setattr(grid_preparation, "trial_recipe", trial)
    scope = dict(mode="development", population=8, unit="withheld_utc_day",
                 previous=[1, 4], development_new=[3], seed=9, mask_phase=2)
    result = independent_alignment.review_recipe(range(8), int, 0, {}, [], scope=scope, graph={})
    assert result["status"] == "pending"
    assert phases == {i: (2, i) for i in (1, 4, 3)}
    assert result["graph_execution"] and result["sampled_days"] == 3
    for entry in result["sampled_scores"]:
        assert entry["review_cohort"]
        assert entry["graph_trace"] == [{"item": int(entry["day"])}]
