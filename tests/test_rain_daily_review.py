"""Daily amount review, date-aware vetoes and default product round trips."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import paired_regimes, recipe_trials
from ecodata.algorithms.rain_risk import peak_review


def daily(b, c, *, seed=13, semantics="accumulation", unit="independent_date", margin=.05):
    labels = pd.date_range("2019-01-01", periods=len(b)).strftime("%Y-%m-%d")
    request = dict(variable="precipitation", unit="mm", temporal_semantics=semantics)
    if margin is not None:
        request.update(sampling_absolute_tolerance=dict(unit="mm", value=margin, evidence="test resolution"))
    def score(i):
        base = np.array([float(b[i])])
        return labels[i], *recipe_trials.score(np.array([float(c[i])]), base, np.zeros(1),
                                               "held_out", retained=base, request=request)
    return recipe_trials.audit(len(b), unit, score, seed=seed, paired=True)["acceptance_sampling"]


@pytest.mark.parametrize("seed", [13, 1024])
def test_isolated_peak_and_consecutive_or_hard_veto(seed):
    b = np.full(60, 10.)
    c = np.full(60, 5.)
    c[[4, 18]] = 12.5
    rep = daily(b, c, seed=seed)
    assert rep["status"] == "checked"
    assert rep["risk"]["severe_blocks"] == 2 and rep["risk"]["isolated_budget"] == 3
    assert daily(b, c, semantics="instantaneous")["status"] == "failed"
    assert daily(b, c, unit="withheld_station")["status"] == "failed"
    c[5] = 12.5
    rep = daily(b, c, seed=seed)
    assert rep["status"] == "failed" and rep["risk"]["consecutive_severe"]
    c[5], c[4] = 5., 14.1
    rep = daily(b, c, seed=seed)
    assert rep["status"] == "failed" and rep["risk"]["hard_blocks"] == 1
    c[[4, 8, 24]] = 12.5
    assert daily(b, c)["status"] == "failed"


def test_missing_calendar_or_incomplete_inspection_does_not_earn_isolation_budget():
    b, c = np.ones(40), np.zeros(40)
    c[18] = 1.25
    for days, full in [(list(range(40)), True), (["2019-01-01"]*40, True),
                       (pd.date_range("2019-01-01", periods=40).strftime("%Y-%m-%d"), False)]:
        risk = peak_review(b, c, np.ones(40), days, .2, .05, census=full)
        assert not risk["peak_ok"] and risk["isolated_budget"] == 0


def test_practical_ties_do_not_change_raw_errors_or_mask_pooled_or_tail_regression():
    b = [0.]*50 + [1.]*10
    c = [.04]*50 + [.6]*10
    r = daily(b, c)
    assert r["status"] == "checked" and r["risk"]["practical_ties"] == 50
    assert r["pooled_rmse"]["overall"]["candidate"] == pytest.approx(np.sqrt(np.mean(np.square(c))))
    assert daily(b, c, margin=None)["risk"]["practical_ties"] == 0
    r = daily(b, [.04]*50+[1.]*10)
    assert r["status"] == "failed" and r["risk"]["stable_mse_gain"] < 0
    # One rainstorm gain cannot buy release over repeated small regressions.
    r = daily([10.]+[1.]*59, [0.]+[1.01]*59)
    assert r["risk"]["gain_supported"] and not r["risk"]["tail_ok"]
    assert r["status"] == "failed"
    r = daily([10.]*60, [11.]*6+[1.]*54)
    assert r["risk"]["stable_mse_gain"] > 0 and not r["risk"]["tail_ok"]
    json.dumps(r, allow_nan=False)


def station_product(folder, *, with_history, bad_confirmation=False):
    times = pd.date_range("2018-01-01", periods=240)
    wet = np.arange(240)%3 != 0
    bg = np.where(wet, 6., 0.)
    obs = np.where(wet, 3., 0.)
    if bad_confirmation:
        obs[-60:] = bg[-60:]
    frame = pd.DataFrame(dict(station="gauge", grid_time=times, background=bg, observed=obs))
    start = 0 if with_history else 60
    for name, values in [("application_input", bg), ("candidate", bg*.5)]:
        ds = xr.Dataset({"precipitation": ("time", values[start:], {"units": "mm"})},
                        coords={"time": times[start:]})
        ds.to_netcdf(folder/(name+".nc"), engine="h5netcdf")
    protocol = dict(train_times=times[:60], test_times=times[-60:])
    info = dict(station="gauge", paired_protocol=protocol, candidate_product=folder/"candidate.nc",
                candidate_frozen_before_confirmation=True, best=dict(key="idw", quality=dict(status="PASS")))
    req = dict(variable="precipitation", unit="mm", nonnegative=True, temporal_semantics="accumulation")
    return paired_regimes.evaluate(frame, info, req, folder, api_key=None)


@pytest.mark.parametrize("with_history", [False, True])
def test_verified_uniform_can_be_delivered_but_never_switched_on_sealed_failure(tmp_path, with_history):
    report, product = station_product(tmp_path, with_history=with_history)
    state = report["rain_regime_state"]
    assert state["fit_basis"] == ("paired_sources" if with_history else "primary_observations_only")
    assert state["training_count"] == 60
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert report["batch_review"]["risk"]["policy"] == "rain_daily_v1"
    assert report["delivery_review"]["recommended"] and product
    with xr.open_dataset(product) as ds:
        np.testing.assert_array_equal(ds.precipitation, np.where(np.arange(240 if with_history else 180)%3, 3., 0.))
    bad = tmp_path/"bad"
    bad.mkdir()
    blocked, path = station_product(bad, with_history=with_history, bad_confirmation=True)
    assert blocked["frozen_tree"] == report["frozen_tree"]
    assert blocked["rain_regime_state"] == state
    assert blocked["verdict"] == "GROUP_AUDIT_FAILED" and path is None
    assert not (bad/"regime_product.nc").exists()


def test_daily_two_leaf_product_contains_both_winners(tmp_path):
    # Positive path for genuinely different algorithms. The secondary is
    # systematically worse for light rain and better for heavy rain.
    times = pd.date_range("2018-01-01", periods=240)
    strong = np.arange(240) % 2 == 0
    bg = np.where(strong, 13., 1.)
    aux = np.where(strong, 10., 5.)
    observed = np.where(strong, 10., 1.)
    frame = pd.DataFrame(dict(station="site", grid_time=times, background=bg, observed=observed))
    for name, values in [("application_input", bg), ("candidate", aux)]:
        ds = xr.Dataset({"precipitation": ("time", values[60:], {"units": "mm"})},
                        coords={"time": times[60:]})
        ds.to_netcdf(tmp_path/(name+".nc"), engine="h5netcdf")
    info = dict(station="site", candidate_product=tmp_path/"candidate.nc",
                paired_protocol=dict(train_times=times[:60], test_times=times[-60:]),
                candidate_frozen_before_confirmation=True, best=dict(key="idw", quality=dict(status="PASS")))
    split = dict(node_id="root", condition=dict(feature="background", op="<", threshold=6.),
                 left=dict(node_id="low", candidate_id="original_background"),
                 right=dict(node_id="high", candidate_id="idw"))
    req = dict(variable="precipitation", unit="mm", nonnegative=True,
               initial_classification=split, temporal_semantics="accumulation")
    report, product = paired_regimes.evaluate(frame, info, req, tmp_path, api_key=None)
    assert report["verdict"] == "DYNAMIC_VALIDATED", report["pruned_log"]
    assert report["delivery_review"]["recommended"]
    assert report["deployed_candidate_counts"] == {"idw": 90, "original_background": 90}
    with xr.open_dataset(product) as ds:
        np.testing.assert_array_equal(ds.precipitation, observed[60:])
