"""The paired desktop entry must not pick a second default on the same dates."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import paired_regimes


def _run(folder, *, primary_passed=False, selection_gain=True, stable=True,
         protocol="blocked_confirmation_v1", rain=False, wet_selection=True,
         declared=False, limits=False, veto=False):
    folder.mkdir(exist_ok=True)
    dates = pd.date_range("2022-01-01", periods=240)
    if rain:
        # Only the heavy-rain group benefits from the second input.
        wet = np.arange(len(dates)) % 2 == 0
        base, candidate = np.where(wet, 13., 1.), np.where(wet, 10., 5.)
        truth = np.where(wet, 10., 1.)
        request = dict(variable="precipitation", unit="mm", nonnegative=True,
                       temporal_semantics="accumulation", initial_classification=dict(
                           node_id="root", condition=dict(feature="background", op="<", threshold=6.),
                           left=dict(node_id="low", candidate_id="original_background"),
                           right=dict(node_id="high", candidate_id="idw")))
    else:
        base = 280. + np.arange(len(dates)) % 7
        candidate, truth = base - 3., base - 4.
        request = dict(variable="air_temperature", unit="K", temporal_semantics="mean")
    if veto:
        truth[-60:] = base[-60:]
    frame = pd.DataFrame(dict(station="A", grid_time=dates, observed=truth, background=base))
    for name, values in (("application_input", base), ("candidate", candidate)):
        ds = xr.Dataset({request["variable"]: ("time", values[60:], {"units": request["unit"]})},
                        coords={"time": dates[60:]})
        ds.to_netcdf(folder / (name + ".nc"), engine="h5netcdf")
    if declared:
        request["accept_declared_block_risk"] = True
    if limits:
        request["review_risk_limits"] = dict(unit=request["unit"], basis="task", max_rmse_increase=.25)
    selection = dict(aggregate_gain=selection_gain, sufficient=True, stable_gain=stable,
                     local_risk=dict(status="WITHIN_DECLARED_LIMITS" if limits else "NO_OBSERVED_DEGRADATION"))
    review = dict(selection=selection, recommended=primary_passed)
    if rain:
        review["precipitation_response"] = dict(selection=dict(passed=wet_selection),
                                                confirmation=dict(passed=primary_passed))
    station = dict(station="A", evaluation_protocol=protocol, recommendation_review=review,
                   paired_protocol=dict(train_times=dates[:60], test_times=dates[-60:]),
                   candidate_product=folder / "candidate.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="idw", quality=dict(status="PASS")),
                   product=folder / ("candidate.nc" if primary_passed else "application_input.nc"),
                   delivery_status="ENHANCEMENT_RECOMMENDED" if primary_passed else "BASELINE_RETAINED",
                   post_mutation_acceptance=dict(recommended=primary_passed))
    return paired_regimes.evaluate(frame, station, request, folder, api_key=None)


@pytest.mark.parametrize("rain", [False, True])
@pytest.mark.parametrize("primary_passed", [False, True])
def test_only_the_primary_may_use_the_reserved_confirmation(tmp_path, rain, primary_passed):
    report, path = _run(tmp_path, rain=rain, primary_passed=primary_passed)
    if rain:
        assert report["verdict"] == "DYNAMIC_VALIDATED"
    assert report["confirmation_route"] == "incumbent"
    assert report["group_delivery_status"] == "COMPARISON_ONLY"
    assert path is None and "delivery_review" not in report
    assert not list(tmp_path.glob("regime_*.nc"))


def test_development_can_reserve_the_group_route_but_confirmation_can_only_veto(tmp_path):
    approved, path = _run(tmp_path / "approved", selection_gain=False, stable=False)
    assert approved["confirmation_route"] == "group"
    assert path and approved["delivery_review"]["recommended"]
    rejected, path = _run(tmp_path / "rejected", selection_gain=False, stable=False, veto=True)
    assert rejected["confirmation_route"] == "group"
    assert rejected["frozen_tree"] == approved["frozen_tree"]
    assert rejected["confirmation_fingerprint"] == approved["confirmation_fingerprint"]
    assert not path and "deployed_candidate_counts" not in rejected


@pytest.mark.parametrize("declared,limits,wet_selection,expected", [
    (True, True, True, "incumbent"),
    (False, True, True, "group"),
    (True, False, True, "group"),
    (True, True, False, "group"),
])
def test_rain_route_respects_declared_limits_and_development_occurrence(
        tmp_path, declared, limits, wet_selection, expected):
    report, path = _run(tmp_path, rain=True, stable=False, wet_selection=wet_selection,
                        declared=declared, limits=limits)
    assert report["confirmation_route"] == expected
    if expected == "group":
        assert path and report["delivery_review"]["recommended"]
        assert report["delivery_review"]["precipitation_response"]["confirmation"]["passed"]
    else:
        assert path is None and report["group_delivery_status"] == "COMPARISON_ONLY"


@pytest.mark.parametrize("protocol", [None, "legacy_single_v1"])
def test_unblocked_workflow_keeps_existing_behavior(tmp_path, protocol):
    report, path = _run(tmp_path, protocol=protocol)
    assert "confirmation_route" not in report
    assert path and report["delivery_review"]["recommended"]
