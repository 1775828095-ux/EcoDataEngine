"""End-to-end capability test with two recurring, deliberately complementary signals."""
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms import pm25_local as local
from ecodata.desktop import paired_regimes


def _evaluate(tmp_path, *, change_confirmation=False, quiet=False, harm=False):
    days = np.arange(360)
    times = pd.date_range("2020-01-01", periods=len(days))
    bg = 10. + (days % 7) * .1
    # The original +.02 signal helps both cohorts. In the risk case the
    # second cohort has an adverse shift and the two background levels differ.
    if harm:
        bg[(days >= 60) & (days % 2 == 1)] -= .4
    alt = bg + np.where(days % 2, -0.16, -0.02 if harm else 0.02)
    observed = bg + np.where(days % 2, -.16, .16)
    observed[:60] = bg[:60] + 1.0 + .2*(days[:60]%2)
    if change_confirmation:
        observed[-60:] = bg[-60:]
    frame = pd.DataFrame(dict(station="A", grid_time=times, background=bg, observed=observed,
                              idw=alt, disagreement=2*np.abs(alt-bg)))
    frame.attrs["sites"] = [("A",(0.,0.)), ("B",(0.,1.)), ("C",(0.,-1.))]
    for name, values in (("application_input", bg), ("candidate", alt)):
        xr.Dataset({"PM25": ("time", values, {"units": "ug/m3"})},
                   coords={"time": times}).to_netcdf(tmp_path / (name + ".nc"), engine="h5netcdf")
    station = dict(station="A", paired_protocol=dict(train_times=times[:60], test_times=times[-60:]),
                   candidate_product=tmp_path / "candidate.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="idw", quality=dict(status="PASS")))
    request = dict(variable="PM25", unit="ug/m3", nonnegative=True, temporal_semantics="mean",
                   recommendation_isolation=dict(status="RESERVED"))
    if quiet:
        request["pm25_local_policy"] = "quiet_ceiling"
    report, path = paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
    return report, path, frame


def test_uniform_fusion_skips_all_partition_search_and_respects_confirmation(tmp_path, monkeypatch):
    from ecodata.algorithms import dynamic_regime_selection, group_optimization, pm25_fallback
    from ecodata.desktop import paired_risk, service

    def forbidden(*args, **kwargs):
        raise AssertionError("A stable station must not launch group search")

    for module, func in ((local, "propose_split"), (paired_risk, "propose"),
                         (dynamic_regime_selection, "propose_honest_sklearn_tree"),
                         (group_optimization, "optimize"), (pm25_fallback, "contrast_rescue"),
                         (service, "send")):
        monkeypatch.setattr(module, func, forbidden)
    other = tmp_path / "veto"
    other.mkdir()
    report, path, _ = _evaluate(tmp_path)
    rejected, rejected_path, _ = _evaluate(other, change_confirmation=True)
    assert path and report["verdict"] == "UNIFORM_VALIDATED"
    assert report["delivery_review"]["recommended"]
    key = report["frozen_uniform_candidate"]
    assert report["deployed_candidate_counts"] == {key: 360}
    guard = report["group_optimization"]["recipes"][key]
    assert guard["parents"] == [local.BASE, local.PREFIX + "idw"]
    with xr.open_dataset(path) as product:
        original = 10. + (np.arange(360) % 7) * .1
        assert np.max(np.abs(product.PM25.values - original)) <= guard["limit"] + 1.e-12
    assert report["uniform_routing"]["launch_groups"] is False
    assert report["group_optimization"]["groups"] == []
    assert report["three_way_confirmation"]["sklearn_honest_tree"] is None
    assert not rejected_path and rejected["verdict"] != "UNIFORM_VALIDATED"
    for key in ("uniform_routing", "frozen_tree", "confirmation_fingerprint"):
        assert report[key] == rejected[key]


def test_specialists_can_deliver_two_methods_and_replay_without_targets(tmp_path):
    report, path, frame = _evaluate(tmp_path, harm=True)
    idw, bias = local.PREFIX + "idw", local.PREFIX + "station.bias.holdout"
    assert report["uniform_routing"]["launch_groups"] is True
    assert path and report["verdict"] == report["three_way_verdict"] == "DYNAMIC_VALIDATED"
    assert report["delivery_review"]["recommended"]
    assert set(report["active_candidates_on_confirmation"]) == {idw, bias}
    assert report["deployed_candidate_counts"] == {idw: 180, bias: 180}
    assert report["initial_partition"]["feature"] == "pm25_source_delta"
    for row in report["group_optimization"]["groups"]:
        assert {idw, bias, local.PREFIX + "source_affine", "pm25.spatial_consensus"} <= row["graph_rmse"].keys()
    saved = {k: report[k] for k in ("pm25_state", "frozen_tree")}
    saved["group_optimization"] = {"recipes": report["group_optimization"]["recipes"]}
    saved = json.loads(json.dumps(saved, sort_keys=True))
    with xr.open_dataset(path) as product:
        for start in range(0, len(frame), 19):
            part = frame.iloc[start:start+19].reset_index(drop=True)
            values, methods = paired_regimes.apply_delivery_policy(
                saved, part[["background"]], {local.BASE: part.background.to_numpy(), "idw": part.idw.to_numpy()},
                pd.DatetimeIndex(part.grid_time))
            np.testing.assert_array_equal(values, product.PM25.values[start:start+19])
            assert np.all(values[methods == idw] < part.background.to_numpy()[methods == idw])
            assert np.all(values[methods == bias] > part.background.to_numpy()[methods == bias])


def test_changed_confirmation_can_veto_but_cannot_select_another_specialist(tmp_path):
    first, second = tmp_path / "reference", tmp_path / "changed"
    first.mkdir()
    second.mkdir()
    original, path, _ = _evaluate(first, harm=True)
    rejected, other, _ = _evaluate(second, change_confirmation=True, harm=True)
    assert path and not other
    for key in ("pm25_state", "frozen_tree", "initial_partition"):
        assert original[key] == rejected[key]
    assert original["group_optimization"]["recipes"] == rejected["group_optimization"]["recipes"]


def test_historical_only_source_does_not_claim_spatial_consensus():
    state = dict(contrast_source="unverified", local_specialists=True,
                 repair_sources={"source_affine": [1., .5]})
    assert not local.specialist_recipes(state)
    x = pd.DataFrame({"background": [10., 10.]})
    local.add_features(state, x, {local.BASE: [10., 10.], "unverified": [12., 8.]})
    np.testing.assert_array_equal(x.pm25_source_delta, [2., -2.])
    np.testing.assert_array_equal(x.pm25_source_gap, [2., 2.])


def test_leaf_search_is_local_and_never_ranks_from_validation():
    from types import SimpleNamespace
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode
    from ecodata.algorithms.group_optimization import optimize

    days = np.arange(80)
    discovery = days < 48
    low = days % 2 == 0
    features = pd.DataFrame({"pollutant_level": days % 2})
    tree = RegimeNode(node_id="root", condition=dict(feature="pollutant_level", op="<=", threshold=.5),
                      left=dict(node_id="low", candidate_id="idw"),
                      right=dict(node_id="high", candidate_id="idw"))
    for change_validation in (False, True):
        truth = np.full(80, 11.)
        if change_validation:
            truth[low & ~discovery] = 10.2
        pred = {local.BASE: np.full(80, 10.), "idw": np.full(80, 10.2)}
        offers = {"affine": np.where(low, 10.5, 10.1), "tiny": np.full(80, 10.201),
                  "transient": np.where(days < 24, 10.6, 10.1)}
        selected, report = optimize(
            tree, features, pred, truth, days, discovery, ~discovery, local.BASE,
            SimpleNamespace(min_leaf_samples=6, min_independent_units=2), .01, .5,
            peak_limit=.2, protect_station_groups=True, station_specialists=offers)
        left, right = report["groups"]
        assert report["global_candidate"] == "idw"
        assert left["trial_keys"] == ["affine"] and right["trial_keys"] == []
        assert left["specialist_trials"]["tiny"]["reason"] == "no_discovery_gain"
        assert left["specialist_trials"]["transient"]["reason"] == "not_repeatable"
        assert selected.right.candidate_id == "idw"
        assert selected.left.candidate_id == ("idw" if change_validation else "affine")


def test_tiny_recurring_edge_cannot_displace_the_incumbent():
    from types import SimpleNamespace

    days = np.arange(80)
    sign = days % 2 == 0
    frame = pd.DataFrame({"pm25_source_delta": np.where(sign, -1., 1.)})
    predictions = {local.BASE: np.full(80, 12.), "idw": np.where(sign, 10.99, 10.995),
                   "bias": np.where(sign, 10.995, 10.99)}
    budget = SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=2)
    diagnostic = {}
    assert local.propose_split(frame, predictions, np.full(80, 10.), days, budget,
                               gates=(.01, .5, .2), diagnostics=diagnostic) is None
    assert diagnostic["repeatable"] > 0 and diagnostic["supported"] == 0


def test_quiet_scale_weights_dates_once_and_never_expands_the_cap():
    days = np.arange(28)
    errors = np.where(days < 14, 1., 8.)
    x = np.full(len(days), 10.)
    value = local.quiet_scale(x, x + errors, days, 5.)
    assert value == 1.
    duplicate = np.r_[days, np.repeat(10, 50)]
    assert local.quiet_scale(x[duplicate], (x+errors)[duplicate], duplicate, 5.) == value
    assert local.quiet_scale(x, x+errors, days, .75) == .75


def test_early_consensus_requires_live_support_and_survives_json():
    from ecodata.algorithms.group_optimization import materialize
    from ecodata.desktop.result_summary import station_group_delivery

    state = dict(method=local.METHOD, parents=["idw"], scale=2., typical=1., upper=30.,
                 contrast_source="idw", verified_idw_source="idw", local_specialists=True,
                 repair_sources={"source_affine": [1., .5]})
    recipes = local.specialist_recipes(state)
    key, = recipes
    predictions = {local.BASE: np.array([10., 10.]), "idw": np.array([11., 9.])}
    values = dict(predictions)
    local.extend(state, values)
    materialize(values, recipes, recipes)
    assert 10. < values[key][0] <= 10.15 and values[key][1] == 10.
    report = dict(pm25_state=state, frozen_tree=dict(node_id="root", candidate_id=key),
                  group_optimization=dict(recipes=recipes), candidate_graph_key="idw",
                  reference_basis="synthetic", confirmation_metrics={},
                  deployed_candidate_counts={key: 2}, verdict="UNIFORM_VALIDATED")
    saved = json.loads(json.dumps(report, sort_keys=True))
    clock = pd.date_range("2020-01-01", periods=2)
    replay, _ = paired_regimes.apply_delivery_policy(
        saved, pd.DataFrame({"background": [10., 10.]}), predictions, clock)
    np.testing.assert_array_equal(replay, values[key])
    summary = station_group_delivery(saved, {"best": {"key":"idw"}}, "product.nc")
    assert {"spatial.idw", "source_affine", "pm25.agreement"} <= set(summary["steps"])


def test_quiet_ceiling_preserves_small_shifts_and_clips_large_ones():
    state = dict(method=local.METHOD, scale=5., upper=30.)
    x = np.array([10., 10., 10.])
    y = np.array([10.02, 15., 5.])
    original = local.apply(state, x, y)
    capped = local.apply(dict(state, correction_cap=.2), x, y)
    assert capped[0] == original[0]
    np.testing.assert_allclose(capped[1:], [10.2, 9.8])


def test_ceiling_is_a_separate_preselected_study(tmp_path):
    first, second = tmp_path / "default", tmp_path / "sensitivity"
    first.mkdir()
    second.mkdir()
    deployed, _, _ = _evaluate(first)
    study, _, _ = _evaluate(second, quiet=True)
    assert "correction_cap" not in deployed["pm25_state"]
    state = study["pm25_state"]
    assert 0 <= state["correction_cap"] <= local.CORRECTION_SHARE * state["scale"]
    assert deployed["confirmation_fingerprint"] == study["confirmation_fingerprint"]
