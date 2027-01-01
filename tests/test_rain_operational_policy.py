"""End-to-end checks for development-only retries and daily operational policy choice."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import precipitation_response
from ecodata.algorithms.dynamic_regime_selection import RegimeNode
from ecodata.algorithms.rain_delivery import assign_policy, freeze_policy
from ecodata.desktop import paired_regimes
from ecodata.desktop.group_graph_trials import GraphTrials, development_feedback, unary


def test_group_revision_executes_a_distinct_registered_graph_without_exposing_labels():
    attempts, seen = [], []
    n = 100
    features = pd.DataFrame({"background": np.full(n, 2.)})
    truth = np.r_[np.ones(60), np.full(40, 12567.)]
    values = {"base": np.full(n, 2.), "bad": np.full(n, 5.)}

    def provider(payload):
        attempts.append(payload)
        assert "12567" not in str(payload["group_evidence"])
        assert "bias.prior_series_ratio" in payload["shared_algorithm_catalogue"]
        if not payload["previous_attempts"]:
            return dict(graphs=[unary("unregistered.proposal")])
        return dict(graphs=[unary("bias.prior_series_ratio")])

    def execute(key, graph):
        seen.append(key)
        return np.ones(n), dict(training_pairs=60)

    trials = GraphTrials("precipitation", "mm", 1, execute, [], positive=True, provider=provider)
    log = development_feedback(features, values, truth, "base", np.arange(60),
                               SimpleNamespace(min_leaf_samples=6, trial_budget=4), trials)
    assert log["action"] == "global_search" and len(attempts) == 2
    assert log["graph_trials"][0]["status"] == "REJECTED"
    assert log["graph_trials"][1]["origin"] == "deepseek_revision"
    assert log["graph_trials"][1]["rmse"] == 0
    assert seen and len(seen) == len(set(seen))
    assert all(key in values for key in seen)


def test_verified_intervals_automatically_run_real_graphs(tmp_path):
    clock = pd.date_range("2018-01-01", periods=240)
    bg = np.tile([2., 3., 4., 5.], 60)
    obs = bg * .5
    table = pd.DataFrame(dict(station="gauge", grid_time=clock, background=bg, observed=obs,
                              latitude=40., longitude=115., interval_start=clock,
                              interval_end=clock+pd.Timedelta(days=1), temporal_semantics="accumulation"))
    for key, data in [("application_input", bg), ("candidate", bg * 3)]:
        xr.Dataset({"precipitation": ("time", data[60:], {"units":"mm"})},
                   coords={"time":clock[60:]}).to_netcdf(tmp_path/(key+".nc"),engine="h5netcdf")
    station = dict(station="gauge", paired_protocol=dict(train_times=clock[:60], test_times=clock[-60:],
                   temporal_semantics="accumulation", intervals_verified=True),
                   candidate_product=tmp_path/"candidate.nc", candidate_frozen_before_confirmation=True,
                   best=dict(key="secondary", quality=dict(status="PASS")))
    request = dict(variable="precipitation", unit="mm", nonnegative=True, temporal_semantics="accumulation")
    report, path = paired_regimes.evaluate(table, station, request, tmp_path, api_key=None)
    log = report["development_feedback"]
    assert log["action"] == "global_search", log
    assert log["added"] and report["graph_support"], log["graph_trials"]
    assert all(s["training_pairs"] == 60 for s in report["graph_support"].values())
    assert report["group_recommendation_calls"] == 0
    assert path and report["delivery_review"]["recommended"]
    with xr.open_dataset(path) as ds:
        np.testing.assert_allclose(ds.precipitation, obs[60:])


@pytest.mark.parametrize("status", ["TRIAL_AVAILABLE", "RECOMMENDED_WITHIN_OBSERVED_WINDOWS"])
def test_wet_failure_clears_trial_and_recommendation(status):
    clock = pd.date_range("2018-01-01", periods=6)
    baseline = xr.Dataset({"p": ("time", np.zeros(6))}, coords={"time":clock})
    gate = dict(status=status, recommended=status != "TRIAL_AVAILABLE", candidate_trial_available=True)
    precipitation_response.enforce_response(gate, baseline+1., baseline,
                                              [baseline.p[:3], baseline.p[3:]], "p")
    assert not gate["recommended"] and not gate["candidate_trial_available"]
    assert gate["status"] == "PRECIPITATION_OCCURRENCE_DEGRADED"
    assert gate["decision"] == "KEEP_BASELINE"


def test_fixed_strata_supported_quarters_only_and_no_confirmation_leakage():
    n = 180
    days = pd.date_range("2018-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
    stage = np.arange(n)//60
    strata = np.tile([1, 2], n//2)
    strata[stage == 2] = 3
    bg = np.full(n, 4.)
    feats = pd.DataFrame(dict(background=bg, quarter=strata))
    preds = dict(base=bg, a=np.where(strata==1,2.,6.), b=np.where(strata==2,2.,6.))
    def choose(sealed):
        truth = np.where(stage==2,sealed,2.)
        return freeze_policy(feats, preds, truth, days, stage==0, stage==1, "base",
            SimpleNamespace(min_leaf_samples=6,min_independent_units=3),
            RegimeNode(node_id="root", candidate_id="base"), None, [],
            list(preds), strata,
            dict(absolute=.05), .2, .01, .5, 2.)
    frozen = choose(100.)
    assert frozen == choose(0.)
    assert frozen["selected"] == dict(kind="fixed",default="base",strata={"1":"a","2":"b"})
    out, keys = assign_policy(frozen["selected"], feats, preds, strata)
    np.testing.assert_array_equal(out, np.where(stage==2,4.,2.))
    assert set(keys[stage==2]) == {"base"}


def test_global_callback_is_only_given_development_truth():
    class Capture:
        prior_action = None
        def regression_mask(self, candidate, background, truth):
            return np.ones_like(candidate, dtype=bool)
        def __call__(self, entry, features, mask, truth, current, budget):
            assert mask.sum() == 12
            assert np.isnan(truth[~mask]).all()
            np.testing.assert_array_equal(truth[mask], 1.)
            return {}
    data = np.ones(30)
    result = development_feedback(pd.DataFrame({"x": data}), {"base":data, "other":data*2},
                                  data, "base", np.arange(12), SimpleNamespace(), Capture())
    assert result["action"] == "global_search"


def test_station_cards_default_and_actual_export_share_the_approved_rule(tmp_path):
    from ecodata.desktop import output_review, result_summary
    from ecodata.algorithms.rain_regimes import SHRUNK
    from zipfile import ZipFile
    from io import BytesIO
    group = tmp_path/"approved.nc"
    initial = tmp_path/"preliminary.nc"
    for file, level in ((group, 2.), (initial, 4.)):
        xr.Dataset({"rain": ("time", np.full(4, level))}, coords={"time": np.arange(4)}).to_netcdf(
            file, engine="h5netcdf")
    metrics = dict(RMSE=.1, MAE=.08, count=60)
    station = dict(station="site", product=str(group), candidate_product=str(initial),
                   delivery_status="GROUP_POLICY_ACCEPTED",
                   recommendation_review=dict(recommended=False, status="TRIAL_AVAILABLE"),
                   best=dict(key="idw", metrics=dict(RMSE=2., MAE=1., count=45),
                             quality=dict(status="PASS"), trace=[dict(operation="spatial.idw")]),
                   independent_evaluation=dict(metrics))
    report = dict(deployed_candidate_counts={SHRUNK: 3, "original_background": 1},
                  candidate_graph_key="idw", delivery_policy=dict(kind="dynamic"),
                  confirmation_metrics=metrics, reference_basis="held_out_station_measurements")
    station["group_delivery"] = result_summary.station_group_delivery(report, station, group.name)
    result = dict(mode="selected_operations", original_report=[dict(task="C1: fusion", backend="station_grid",
                  report=[dict(mutation_search=station, methods=["spatial.idw"])])])
    cards = output_review.cards(result, dict(source_formats=["NetCDF"], target_format="NetCDF"))
    options = result_summary.candidate_options(result)
    chosen, = [row for row in cards if row["selected"]]
    exported, = [row for row in options if row["selected"]]
    assert chosen["metrics"] == exported["metrics"] == metrics
    assert chosen["steps"] == exported["steps"] == ["spatial.idw", SHRUNK]
    assert "动态分组" in chosen["title"] and exported["source_type"] == "融合"
    assert exported["product"] == str(group)
    destination = tmp_path/"verified.zip"
    result_summary.export_station_candidate(exported, destination)
    with ZipFile(destination) as archive:
        file, = [name for name in archive.namelist() if name.endswith(".nc")]
        with xr.open_dataset(BytesIO(archive.read(file)), engine="h5netcdf") as data:
            np.testing.assert_array_equal(data.rain, 2.)


def test_fixed_candidate_cannot_switch_to_validation_winner():
    days = pd.date_range("2018-01-01", periods=120).strftime("%Y-%m-%d").to_numpy()
    stage = np.arange(120)//60
    strata = np.tile([1, 2], 60)
    bg = np.full(120, 4.)
    features = pd.DataFrame(dict(background=bg, quarter=strata))
    # Algorithm a wins Q1 development but fails validation. b would win if
    # validation could be used for reselection. Q2 stays independently valid.
    preds = dict(base=bg, a=np.where(strata==1,2.,6.), b=np.where(strata==1,5.,2.))
    truth = np.where((strata == 1) & (stage == 1), 5., 2.)
    result = freeze_policy(features, preds, truth, days, stage==0, stage==1, "base",
        SimpleNamespace(min_leaf_samples=6,min_independent_units=3),
        RegimeNode(node_id="root",candidate_id="base"),None,[],list(preds),strata,
        dict(absolute=.05),.2,.01,.5,2.)
    assert result["stratum_vetoes"][0]["candidate"] == "a"
    assert result["selected"] == dict(kind="fixed", default="base", strata={"2":"b"})


def test_unseen_confirmation_group_reverts_before_scoring_and_preserves_other_group():
    from ecodata.desktop.recommendations import recommend_regime_plan
    days = pd.date_range("2019-01-01", periods=180)
    sealed = np.arange(180) >= 120
    band = np.where(sealed, 0, np.arange(180) % 2)
    features = pd.DataFrame({"band": band})
    preds = {"base":np.full(180,10.), "a":np.where(band,20.,2.), "b":np.where(band,2.,20.)}
    initial = dict(node_id="root", condition=dict(feature="band", op="<", threshold=1.),
                   left=dict(node_id="seen", candidate_id="a"), right=dict(node_id="absent", candidate_id="b"))
    def run(confirmation):
        return recommend_regime_plan(features, preds, np.where(sealed, confirmation, 2.),
            days.strftime("%Y-%m-%d").to_numpy(), baseline_id="base", task_id="paired_fusion",
            fixed_strata=np.asarray(days.quarter), initial_classification=initial, confirmation_mask=sealed,
            variable="precipitation", review_unit="mm", refine_groups=True, rain_local_search=dict(absolute=0.))
    verified = run(2.)
    assert verified["verdict"] == "DYNAMIC_VALIDATED"
    assert verified["frozen_tree"]["right"]["candidate_id"] == "b"
    policy = verified["delivery_policy"]
    assert policy["tree"]["right"]["candidate_id"] == "base"
    assert policy["tree"]["left"]["candidate_id"] == "a"
    assert policy == run(10.)["delivery_policy"]
    coverage = verified["daily_delivery"]["confirmation_feature_coverage"]
    assert any(r["group"] == "absent" and not r["confirmation_blocks"] for r in coverage)
