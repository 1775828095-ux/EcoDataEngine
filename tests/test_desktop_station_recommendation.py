import csv
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import catalog_decision, deepseek_transport, discovery, fallback_evidence
from ecodata.desktop import recommendations, release_gate, station_grid, station_recommendation
from ecodata.desktop.holdout_plan import export_field, exposures
from ecodata.desktop.sampling_plan import station_reserved
from ecodata.desktop.scan import Scanner


def station_input(folder, *, withheld, change_at=None, offset_times=False, missing_record=False, observed_value=282):
    dates = pd.date_range("2024-01-01", periods=96, freq="h")
    variable = "air_temperature"
    station = next(f"s{i}" for i in range(100) if station_reserved(f"s{i}"))
    xr.Dataset({variable: (("time", "lat", "lon"), np.full((96, 4, 4), 280.0),
                          {"units": "K", "standard_name": variable})},
               coords=dict(time=dates, lat=np.arange(4.), lon=np.arange(4.)),
               attrs={"crs": "EPSG:4326"}).to_netcdf(folder / "grid.nc", engine="scipy")
    with (folder / "sites.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station_id", "time_utc", "longitude", "latitude", variable))
        if missing_record:
            writer.writerow((station, dates[-withheld-1].strftime("%Y-%m-%dT%H:%M:%SZ"), 1., 2., ""))
        for i, date in enumerate(dates[-withheld:]):
            value = 278 if change_at is not None and i >= change_at else observed_value
            if offset_times and i < withheld - 1:
                date += pd.Timedelta(minutes=10)
            writer.writerow((station, date.strftime("%Y-%m-%dT%H:%M:%SZ"), 1., 2., value))
        # An unscorable raw row at a distinct timestamp does not count toward six.
        if withheld == 8:
            writer.writerow((station, dates[-9].strftime("%Y-%m-%dT%H:%M:%SZ"), 1., 2., ""))
    scan, _ = Scanner().scan(folder)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt
                              and item[2]["name"] == variable) for fmt in ("NetCDF", "CSV")]
    observation[2]["unit"] = "K"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity=variable)]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    for index, _, field in (grid, observation):
        assert export_field(scan, index, field, phase="field_probe")["basis"] == "station_review_reserved"
        assert not exposures(scan, index, field)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)
    assert gated["C1", "fusion"]["route"] == "station_grid"
    assert gated["C1", "fusion"]["locked_holdout"]["minimum_grid_index"] == 0
    return scan, approved, decisions, plan, gated


@pytest.mark.parametrize("choice,mandatory,observed", [
    ("retain_grid", False, 280), ("DS1", False, 280), ("retain_grid", True, 280),
    ("retain_grid", False, 282), ("DS1", False, 282),
])
def test_verified_station_baseline_is_selectable_and_fills_only_missing(tmp_path, monkeypatch, choice, mandatory, observed):
    from io import BytesIO
    from ecodata.desktop import issues, selected_processing

    scan, approved, decisions, plan, gated = station_input(tmp_path, withheld=25, missing_record=True, observed_value=observed)
    plan["tasks"][0]["engineering_requires_fusion"] = mandatory

    def fetch(request, opener, stage, digest, progress):
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        task, = payload["tasks"]
        if stage == "station_proposal":
            method = next(iter(task["time_matching_rules"]))
            reply = dict(proposals=[dict(task=task["id"], time_matching=method, correction=correction)
                                    for correction in (station_recommendation.UNCALIBRATED, station_grid.BIAS)])
        else:
            assert stage == "recommendation"
            reply = dict(recommendations=[dict(task=task["id"], recipe=choice, reason="保留原网格")])
        return dict(id="baseline-fixture", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, _ = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    row, = rows
    assert row["development_trials"][0]["blocked_comparison"]["range_comparison"]["phase"] == "selection"
    review = row["station_report"]["blocked_comparison"]["range_comparison"]
    assert review["phase"] == "screening" and not review["used_for_selection"]
    assert review["measured_blocks"] >= 2
    assert "RMSE 变化" in recommendations.explanation_text(row)
    if observed == 282:
        assert row["id"].startswith("local-fusion-") and not row.get("station_baseline")
        assert row["correction"] != station_recommendation.UNCALIBRATED
        assert row["previous_recommendation"]["recipe"] == choice
        assert row["local_fusion_trials"] and release_gate.allowed(row)
        return
    assert row["station_baseline"] and not recommendations.is_private_fusion_candidate(row)
    audit = row["station_report"]["acceptance_sampling"]
    # Seven of the 25 actual timestamps stay sealed for the later station
    # confirmation. The earlier independent recipe screen uses six.
    reservation, = gated["C1", "fusion"]["station_acceptance_plans"].values()
    assert sum(reservation["split"]["confirmation_counts"]) == 7
    assert audit["inspected"] == 6 and audit["failed"] == 0 and audit["posterior_probability"] == 1
    if mandatory:
        assert not release_gate.selectable(row)
        assert "工程明确要求完成融合" in issues.recommendation_checks(rows)[0]["problem"]
        return

    assert release_gate.selectable(row) and row["final_verified_recommendation"]
    task = dict(gated["C1", "fusion"], recipes=[row["steps"]], runtime_fields=row["execution_fields"])
    result = selected_processing.run(scan, [(row["task"], task)], tmp_path / "output", model_id="data_only")
    assert result["processing_completed"] and not result["grid_searches"], result["failed_tasks"]
    report, = result["original_report"][0]["report"]
    assert report["delivery_status"] == "BASELINE_RETAINED" and report["gap_filled"] == 1
    _, data = next((name, data) for name, data in result["files"] if name.endswith(".parquet"))
    table = pd.read_parquet(BytesIO(data))
    assert table.loc[table.observed.isna(), "selected"].tolist() == [280.]
    assert table.loc[table.observed.notna(), "selected"].tolist() == [float(observed)] * 25


def test_camx_wind_magnitude_is_scored_on_reserved_station_points(tmp_path):
    from netCDF4 import Dataset

    dates = pd.date_range("2024-01-01", periods=18, freq="h")
    tflag = np.repeat(np.column_stack((np.full(len(dates), 2024001), dates.hour * 10000))[:, None, :], 2, axis=1)
    path = tmp_path / "camx.nc"
    xr.Dataset(
        {"u10": (("time", "lat", "lon"), np.full((18, 3, 3), 3.),
                 {"units": "m/s", "long_name": "longitudinal wind at 10 m"}),
         "v10": (("time", "lat", "lon"), np.full((18, 3, 3), -4.),
                 {"units": "m/s", "long_name": "latitudinal wind at 10 m"}),
         "TFLAG": (("time", "VAR", "DATE-TIME"), tflag)},
        coords=dict(time=dates, lat=np.arange(3.), lon=np.arange(3.)),
        attrs={"CAMx_NAME": "2D METEOROLOGY", "ITZON": 0, "VAR-LIST": "u10 v10"},
    ).to_netcdf(path)
    with (tmp_path / "sites.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station_id", "time_utc", "longitude", "latitude", "wind_speed"))
        writer.writerows(("s0", date.strftime("%Y-%m-%dT%H:%M:%SZ"), 1., 1., 7.) for date in dates)

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "camx")
    fields, details = catalog_decision.local_fields(scan, summary)
    by_name = {field["name"]: (index, fid, field) for index, fid, field in fields.values()}
    grid, observation = by_name["v10"], by_name["wind_speed"]
    observation[2].update(unit="m/s", standard_name="wind_speed")
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "camx", details)
    approved = dict(summary, candidates=[pair])
    decisions = [{"candidate": "C1", "action": "fusion"}]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)
    task = gated["C1", "fusion"]
    assert task["wind_components"] == ("u10", "v10")
    for index, _, field in (by_name["u10"], grid, observation):
        assert export_field(scan, index, field, phase="recommendation")["basis"] == "station_review_reserved"
    trial, methods = station_recommendation.reserve_trial(scan, task)
    assert methods and len(trial.development) >= 3 and len(trial.formal) >= 6
    assert trial.formal.background.eq(5.).all()
    report = station_recommendation.formal_review(trial, {"correction": station_grid.BIAS}, {})
    score, = report["sampled_scores"]
    assert (score["candidate"]["RMSE"], score["baseline"]["RMSE"]) == (0., 2.)

    with Dataset(path, "r+") as dataset:
        dataset["TFLAG"][0, 1, 1] = 10000
        with pytest.raises(ValueError, match="风分量的时间标记不一致"):
            station_grid.wind_variables(dataset, task["wind_components"])


@pytest.mark.parametrize("withheld, expected", [(18, "released"), (18, "failed"), (8, "pending")],
                         ids=["six-formal-pass", "six-formal-reject", "insufficient"])
def test_deepseek_proposes_then_selects_before_independent_station_screen(tmp_path, monkeypatch, withheld, expected):
    source = tmp_path / "inputs"
    source.mkdir()
    scan, approved, decisions, plan, gated = station_input(
        source, withheld=withheld, change_at=6 if expected == "failed" else None, offset_times=expected == "released")
    calls = []
    report_calls = []
    formal_review = station_recommendation.formal_review

    def check_formal(trial, option, request, *, scope=None):
        assert calls[-1] == "recommendation"
        assert not set(trial.training.grid_time) & set(trial.development.grid_time)
        assert not set(trial.training.grid_time) & set(trial.formal.grid_time)
        assert not set(trial.development.grid_time) & set(trial.formal.grid_time)
        report_calls.append(len(trial.formal))
        return formal_review(trial, option, request, scope=scope)

    def fetch(request, opener, stage, digest, progress):
        calls.append(stage)
        messages = json.loads(request.data)["messages"]
        payload = json.loads(messages[1]["content"])
        assert stage != "bayesian_revision", "The six formal samples cannot confirm a revision twice."
        task, = payload["tasks"]
        assert "formal" not in json.dumps(payload)
        if stage == "station_proposal":
            assert "allowed_recipes" not in task
            assert set(task["source_sample_counts"].values()) == {3}
            assert "executable_components" not in task
            assert "components" not in task["graph_protocol"]
            assert station_recommendation.RATIO in payload["shared_algorithm_catalogue"]
            if expected == "released":
                assert list(task["time_matching_rules"]) == [station_grid.NEAREST]
            if "can_request_recommendation_evidence" in payload:
                output = dict(evidence_requests=[dict(task=task["id"], kind="field_metadata",
                                                     target=task["context"]["fields"][0])])
            else:
                assert payload["recommendation_evidence"][0]["status"] == "available"
                corrections = [station_recommendation.UNCALIBRATED, station_grid.BIAS, "unregistered"]
                if expected == "failed":
                    corrections.append(station_recommendation.RATIO)
                output = dict(proposals=[dict(task=task["id"], time_matching=station_grid.NEAREST,
                                             correction=method, reason="试跑不同的订正思路")
                                         for method in corrections])
                manifest=task['first_round_catalogue']
                assert set(task['time_matching_rules']) <= set(manifest['algorithm_ids'])
                assert station_grid.BIAS in manifest['algorithm_ids']
                assert station_recommendation.UNCALIBRATED not in manifest['algorithm_ids']
                output['task_algorithm_reviews']={task['id']:[dict(ids=manifest['algorithm_ids'],
                    decision='shortlist',reason='Compare candidate errors using the same reserved station-time pairs.')]}
        else:
            assert stage == "recommendation" and not report_calls
            assert "候选的本地试跑分数" not in messages[0]["content"]
            assert "在哪些退化" in messages[0]["content"]
            baseline, additive, *extra = task["development_trials"]
            assert baseline["count"] == additive["count"] == 3
            assert baseline["candidate"]["RMSE"] == additive["baseline"]["RMSE"] == 2
            assert additive["candidate"]["RMSE"] == 0
            assert [block["scored_points"] for block in additive["time_blocks"]] == [2, 1]
            assert all(block["rmse_change"] == -2 and block["baseline_bias_direction"] == "too_low"
                       and block["candidate_bias_direction"] == "near_zero" for block in additive["time_blocks"])
            selection = dict(task=task["id"], recipe=additive["recipe"], reason="按时间块选择订正")
            if payload.get("station_revision_review"):
                assert expected == "released" and task["previous_recommendation"]["recipe"] == additive["recipe"]
                assert "revision_components" not in task
                revised, = extra
                assert revised["recipe"] == "DS-revision" and revised["time_blocks"] == additive["time_blocks"]
                selection["recipe"] = revised["recipe"]
            elif expected == "released":
                assert not extra
                selection["revision"] = dict(time_matching=station_grid.NEAREST, correction=station_recommendation.RATIO,
                                             reason="用比例订正复测两个时间块")
            output = dict(recommendations=[selection])
        return dict(id=f"fixture-{len(calls)}", choices=[dict(message=dict(content=json.dumps(output)))])

    monkeypatch.setattr(station_recommendation, "formal_review", check_formal)
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    assert recommendations.finalize_recipes(plan, rows, mock=False, api_key="test-only", progress=None) is None
    row, = rows
    assert row["station_two_stage"] and row["execution_release"]["status"] == expected, row
    assert not fallback_evidence.eligible(row)
    assert release_gate.allowed(row) == (expected == "released")
    if expected == "pending":
        assert report_calls == []
        assert calls == []
        assert row["station_report"]["basis"] == "station_formal_minimum"
        assert row["station_report"]["count"] == 0 and row["station_report"]["available_formal_count"] == 0
    else:
        assert report_calls == [6]
        reports = receipt['catalogue_reviews']['proposal_evidence']
        assert all(r['met'] and r['declared_reviewed'] == r['denominator'] for r in reports.values())
        assert calls == ["station_proposal", "station_proposal", "recommendation"] + (
            ["recommendation"] if expected == "released" else [])
        if expected == "failed":
            # A paired revision needs at least one untouched formal unit.
            audit = row["station_report"]["acceptance_sampling"]
            assert audit["population"] == audit["failed"] == 6
            assert sorted(audit["inspected_indices"]) == list(range(6))
            assert row["bayesian_revision_status"] == "insufficient_untouched_evidence"
            scores = row["station_report"]["unit_scores"]
            assert len(scores) == 6
            assert all(r["candidate"]["RMSE"] == 4 and r["baseline"]["RMSE"] == 2 for r in scores)
        assert row["station_report"]["count"] == 6
        assert row["station_report"]["sampled_scores"][0]["candidate"]["RMSE"] == (0 if expected == "released" else 4)
    if expected == "released":
        from ecodata.desktop import selected_processing

        assert row["steps"][-1] == station_recommendation.RATIO
        task = dict(gated["C1", "fusion"], recipes=[row["steps"]], recommendation_origin=row["recommendation_origin"],
                    runtime_fields=row["execution_fields"])
        result = selected_processing.run(scan, [(row["task"], task)], tmp_path / "output", model_id="data_only")
        assert result["processing_completed"], result["failed_tasks"]
        run = result["original_report"][0]["report"][0]["mutation_search"]
        assert run["recommendation_validation"][0]["status"] == "PASS", run["recommendation_validation"]
        # This larger cohort includes six untouched confirmation times. The
        # constant offset improves both scored phases on every block.
        assert len(run["paired_protocol"]["test_times"]) == 6
        assert run["recommendation_isolation"]["status"] == "RESERVED"
        assert run["recommendation_review"]["recommended"] is True
        assert run["delivery_status"] == "ENHANCEMENT_RECOMMENDED"
    assert len(receipt["api_receipts"]) == len(calls)


def test_formal_review_does_not_count_missing_observations():
    frame = pd.DataFrame(dict(station="test", grid_time=pd.date_range("2024-01-01", periods=6, freq="h"),
                              background=280., observed=[np.nan, 282, 282, 282, 282, 282]))
    trial = station_recommendation.Trial(frame, frame, frame, {})
    report = station_recommendation.formal_review(trial, {"correction": station_recommendation.UNCALIBRATED}, {})
    assert report["basis"] == "station_formal_minimum" and report["count"] == 0


@pytest.mark.parametrize('count', [12, 13, 15])
def test_keep_local_confirmation_when_early_screen_has_too_few(tmp_path, count):
    scan, approved, decisions, plan, gated = station_input(tmp_path, withheld=count)
    rows, _ = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, mock=True)
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    task = gated["C1", "fusion"]
    saved, = task["station_acceptance_plans"].values()
    assert saved["confirmation_sealed"] == (count == 15)
    assert saved["partial_scores_reserved"] == (count < 15)
    assert saved["split"]["training_count"] == 3
    gaps = saved["split"]["selection_shortfalls"] + saved["split"]["confirmation_shortfalls"]
    assert sum(gaps) == 15 - count
    assert {ts for _, ts in task["station_screening_keys"]["observation"]}.isdisjoint(
        saved["observation_times"][saved["split"]["selection_end"]:])
    continuation, = [r for r in rows if r.get("id") == "station_reserved_search"]
    assert release_gate.selectable(continuation) and not release_gate.allowed(continuation)
    if count == 13:
        detail = station_grid.run(scan, continuation['task'], dict(
            task, recipes=[continuation['steps']], mutation_budget={
                'proposal_limit': 4, 'objective_limit': 4, 'total_call_limit': 8, 'wall_seconds': 40}),
            tmp_path / 'partial-run', 'data_only', None)
        station, = (r['mutation_search'] for r in detail['original_report'] if 'mutation_search' in r)
        protocol = station['paired_protocol']
        actual = [pd.Timestamp(t).isoformat() for phase in ('train_times', 'validation_times', 'test_times')
                  for t in protocol[phase]]
        assert actual == saved['times']
        assert detail['station_score_coverage']['trial_only'] == 1
        assert station['delivery_status'] == 'BASELINE_RETAINED'


def test_early_statistical_rejection_preserves_failure_and_search_admission(monkeypatch):
    frame = pd.DataFrame(dict(station="test", grid_time=pd.date_range("2024-01-01", periods=8, freq="h"),
                              background=280., observed=282.))
    trial = station_recommendation.Trial(frame, frame, frame, {})

    def early_rejection(population, unit, evaluate, *, scope=None, paired=False):
        assert paired
        assert population == 8 and unit == "withheld_station_times"
        assert evaluate(0)[1] is not None
        return dict(status="failed", basis="recipe_numeric_rejected", count=2, checks=[],
                    sampled_scores=[], acceptance_sampling=dict(
                        status="failed", scored=2, failed=1, inspected_indices=[0, 1],
                        posterior_probability=0.00248))

    monkeypatch.setattr(station_recommendation.recipe_trials, "audit", early_rejection)
    report = station_recommendation.formal_review(
        trial, {"correction": station_recommendation.UNCALIBRATED}, {})
    assert report["status"] == "failed" and report["basis"] == "recipe_numeric_rejected"
    assert report["count"] == 2 and "2 个留出实测点" in report["reason"]
    assert "6 个" not in report["reason"]
    row = dict(task="C1:fusion", steps=["fusion.series_missing_fallback"],
               allow_grouped_regime_mutation=True,
               search_admission=dict(protocol="rejected-recipe-search-v1", route="station_grid", status="SEARCH_ONLY"),
               execution_release=dict(status="failed", blockers=[dict(reason=report["basis"])]))
    assert not release_gate.allowed(row) and release_gate.selectable(row)


def test_development_returns_failure_and_cannot_select_a_worse_recipe():
    training = pd.DataFrame(dict(station="test", background=[1., 2., 3.], observed=[3., 4., 5.]))
    development = pd.DataFrame(dict(station="test", grid_time=pd.date_range("2024-01-01", periods=3, freq="h"),
                                    background=[10., 11., 12.], observed=[12., 13., 14.]))
    trial = station_recommendation.Trial(training, development, pd.DataFrame(), {})
    options = [dict(id="DS1", correction=station_recommendation.RATIO)]
    scores = station_recommendation.trial_scores(trial, options, {})
    assert scores[0]["failure_reason"] == "recipe_score_below_single_source"
    assert scores[0]["count"] == 3
    summary = dict(station_trial_selection=True, tasks=[dict(id="C1:fusion", allowed_recipes=options,
                                                             development_trials=scores)])
    with pytest.raises(ValueError, match="未收到有效推荐"):
        recommendations.validate(dict(recommendations=[dict(task="C1:fusion", recipe="DS1")]), summary)


def test_trial_samples_across_times_and_stations_before_formal_holdout():
    clocks = pd.date_range("2024-01-01", periods=90, freq="h")
    times = clocks.repeat(3)
    frame = pd.DataFrame(dict(station=np.tile(["a", "b", "c"], len(clocks)), grid_time=times,
                              background=20., observed=22., matched_observations=1))
    sparse = pd.DataFrame(dict(station="sparse", grid_time=clocks[[0, 1, 2, 34, 75]],
                               background=20., observed=22., matched_observations=1))
    frame = pd.concat([frame, sparse], ignore_index=True)
    trial = station_recommendation.partition({station_grid.NEAREST: frame})
    sampled = trial.development.grid_time.drop_duplicates().sort_values()
    assert len(sampled) == 6 and sampled.iloc[0] == clocks[30] and sampled.iloc[-1] == clocks[49]
    assert trial.training.grid_time.max() < sampled.iloc[0] < sampled.iloc[-1] < trial.formal.grid_time.min()
    blocks = station_recommendation.development_blocks(trial.development)
    assert clocks[34] in set(sampled)
    assert [(item["points"], item["stations"]) for item, _ in blocks] == [(7, 4), (6, 3), (6, 3)]


def test_masked_point_recovery_prompts_and_grouped_regime_escape(tmp_path, monkeypatch):
    from ecodata.desktop import service as desktop_service

    rec_req = desktop_service.preview(dict(stage="recommendation", tasks=[], target_model={"id": "swat_plus", "name": "SWAT+"}))
    rec_prompt = json.loads(rec_req.body)["messages"][0]["content"]
    assert "遮点恢复" in rec_prompt
    sel_req = desktop_service.preview(dict(
        stage="recommendation",
        station_trial_selection=True,
        tasks=[dict(id="C1:fusion", operation="fusion", allowed_recipes=[{"id": "DS1"}], development_trials=[])],
        target_model={"id": "swat_plus", "name": "SWAT+"},
    ))
    sel_prompt = json.loads(sel_req.body)["messages"][0]["content"]
    assert "遮点恢复" in sel_prompt and "在哪些退化" in sel_prompt

    # Construct a mixed-regime scenario (2 blocks slightly degrade for constant BIAS, 1 block improves),
    # ensuring station_recommendation enables allow_grouped_regime_mutation instead of locking station_baseline=True.
    dates = pd.date_range("2024-01-01", periods=96, freq="h")
    station = next(f"s{i}" for i in range(100) if station_reserved(f"s{i}"))
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.full((96, 4, 4), 280.0), {"units": "K", "standard_name": "air_temperature"})},
        coords=dict(time=dates, lat=np.arange(4.0), lon=np.arange(4.0)),
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid.nc", engine="scipy")
    with (tmp_path / "sites.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station_id", "time_utc", "longitude", "latitude", "air_temperature"))
        for i, date in enumerate(dates[-25:]):
            # Training early period has +2 bias, while middle/late periods flip between +2 and -2
            val = 282.0 if (i < 8 or i % 3 == 0) else 278.0
            writer.writerow((station, date.strftime("%Y-%m-%dT%H:%M:%SZ"), 1.0, 2.0, val))

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt
                              and item[2]["name"] == "air_temperature") for fmt in ("NetCDF", "CSV")]
    observation[2]["unit"] = "K"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="air_temperature")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)

    rows, _ = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, mock=True)
    row, = rows
    assert row.get("allow_grouped_regime_mutation") is True
    assert not row.get("station_baseline")


def test_station_trial_selection_recovers_when_deepseek_selects_failed_recipe(tmp_path, monkeypatch):
    from ecodata.desktop import deepseek_transport

    dates = pd.date_range("2024-01-01", periods=96, freq="h")
    station = next(f"s{i}" for i in range(100) if station_reserved(f"s{i}"))
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.full((96, 4, 4), 280.0), {"units": "K", "standard_name": "air_temperature"})},
        coords=dict(time=dates, lat=np.arange(4.0), lon=np.arange(4.0)),
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid.nc", engine="scipy")
    with (tmp_path / "sites.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station_id", "time_utc", "longitude", "latitude", "air_temperature"))
        for i, date in enumerate(dates[-25:]):
            val = 282.0 if (i < 8 or i % 3 == 0) else 278.0
            writer.writerow((station, date.strftime("%Y-%m-%dT%H:%M:%SZ"), 1.0, 2.0, val))

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt
                              and item[2]["name"] == "air_temperature") for fmt in ("NetCDF", "CSV")]
    observation[2]["unit"] = "K"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="air_temperature")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)

    calls = []

    def fetch(request, opener, stage, digest, progress):
        calls.append(stage)
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        if stage == "regime_partition":
            return dict(id="r", choices=[dict(message=dict(content=json.dumps({"groups": []})))])
        task, = payload["tasks"]
        if stage == "station_proposal":
            method = next(iter(task["time_matching_rules"]))
            reply = dict(proposals=[dict(task=task["id"], time_matching=method, correction=station_grid.BIAS)])
        else:
            # Simulate DS refusing retain_grid and picking a 'failed' recipe ID twice, which previously triggered STATION_PENDING.
            reply = dict(recommendations=[dict(task=task["id"], recipe="DS1", reason="坚持尝试融合")])
        return dict(id="repair-test", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    row, = rows
    assert receipt["status"] == "COMPLETED"
    assert not row.get("advisory_only")
    assert row.get("allow_grouped_regime_mutation") is True
    assert "recommendation" in calls


def test_grouped_proposals_recovery_never_collapses_to_station_pending(tmp_path, monkeypatch):
    from ecodata.desktop import deepseek_transport

    dates = pd.date_range("2024-01-01", periods=96, freq="h")
    station = next(f"s{i}" for i in range(100) if station_reserved(f"s{i}"))
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.full((96, 4, 4), 280.0), {"units": "K", "standard_name": "air_temperature"})},
        coords=dict(time=dates, lat=np.arange(4.0), lon=np.arange(4.0)),
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid.nc", engine="scipy")
    with (tmp_path / "sites.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("station_id", "time_utc", "longitude", "latitude", "air_temperature"))
        for i, date in enumerate(dates[-25:]):
            val = 282.0 if (i < 8 or i % 3 == 0) else 278.0
            writer.writerow((station, date.strftime("%Y-%m-%dT%H:%M:%SZ"), 1.0, 2.0, val))

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt
                              and item[2]["name"] == "air_temperature") for fmt in ("NetCDF", "CSV")]
    observation[2]["unit"] = "K"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="air_temperature")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)

    def fetch(request, opener, stage, digest, progress):
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        if stage == "regime_partition":
            return dict(id="r", choices=[dict(message=dict(content=json.dumps({
                "groups": [{"name": "early", "when": {"feature": "hour", "op": "<", "threshold": 12}}],
            })))])
        task, = payload["tasks"]
        if stage == "station_proposal":
            # Force every group proposal + repair to be invalid, exercising grouped fallback recovery.
            reply = dict(proposals=[dict(task=task["id"], time_matching="invalid_tm", correction="nonexistent_op")])
        else:
            reply = dict(recommendations=[dict(task=task["id"], recipe="retain_grid", reason="分组候选由本地继续")])
        return dict(id="grouped-fallback", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    row, = rows
    assert receipt["status"] == "COMPLETED"
    assert not row.get("advisory_only")
    assert row.get("allow_grouped_regime_mutation") is True


def test_paired_station_bindings_and_partition_unlock_monthly_and_xsdba(tmp_path):
    import numpy as np
    import pandas as pd
    from ecodata.algorithms import paired_station_search
    from ecodata.desktop import station_recommendation

    dates = pd.date_range("2020-01-01", "2023-06-30", freq="D")
    records = []
    for idx in range(11):
        sid = f"S{idx:02d}"
        month = dates.month.to_numpy()
        scale = 1.0 + 0.5 * np.sin(2.0 * np.pi * (month - 1) / 12.0)
        sim = 5.0 + 2.0 * np.cos(np.arange(len(dates)) / 7.0)
        obs = np.maximum(0.0, sim * scale + 0.05)
        for d, o, s in zip(dates, obs, sim):
            records.append((sid, d, d - pd.Timedelta(days=1), d, 30.0 + idx * 0.2, 110.0 + idx * 0.2, float(o), float(s), 1))
    # One ultra-sparse station (< 40 training timestamps) must not poison the cohort
    for d in dates[:6]:
        records.append(("SPARSE0", d, d - pd.Timedelta(days=1), d, 33.0, 113.0, 1.0, 2.0, 1))
    frame = pd.DataFrame(
        records,
        columns=["station", "grid_time", "interval_start", "interval_end", "lat", "lon", "observed", "background", "matched_observations"],
    )
    trial = station_recommendation.partition({"exact": frame})
    assert "SPARSE0" not in set(trial.training["station"])
    assert len(set(trial.training["station"])) == 11
    eval_bg = trial.development.drop(columns=["observed"])
    for algo in ("bias.prior_series_monthly_ratio", "bias.xsdba_scaling", "bias.xsdba_eqm"):
        graph = {
            "nodes": [
                {"id": "spike", "algorithm": "quality.robust_spike_mask", "parents": ["source:0"], "parameters": {}},
                {"id": "bias", "algorithm": algo, "parents": ["spike"], "parameters": {}},
                {"id": "nn", "algorithm": "constraint.series_nonnegative", "parents": ["bias"], "parameters": {}},
            ],
            "output": "nn",
        }
        res = paired_station_search.predict_partition(
            graph,
            trial.training,
            eval_bg,
            "precipitation",
            "mm",
            nonnegative=True,
            temporal_semantics="accumulation",
        )
        assert len(res) == len(eval_bg)
        assert bool((res.to_numpy() >= 0.0).all())
    from ecodata.desktop import recommendations
    protocol = dict(
        version="registered_graph_v1",
        source_count=1,
        components=recommendations.paired_station_graph_components(nonnegative=True),
        resources=("fitted_state", "training_observations"),
    )
    challengers = station_recommendation._library_challenger_options(
        {"id": "C1:fusion", "allowed_recipes": []},
        trial,
        {"variable": "precipitation", "unit": "mm", "nonnegative": True},
        protocol,
        "exact",
        1,
    )
    challenger_algos = {tuple(n["algorithm"] for n in opt["graph"]["nodes"]) for opt in challengers}
    assert any("bias.prior_series_monthly_ratio" in nodes for nodes in challenger_algos)
    assert any("bias.xsdba_eqm" in nodes for nodes in challenger_algos)


def test_proposal_trial_repair_loop_recovers_from_incompatible_station_graph(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pandas as pd
    import xarray as xr
    from ecodata.desktop import catalog_decision, deepseek_transport, discovery, recommendations
    from ecodata.desktop.scan import Scanner

    dates = pd.date_range("2024-01-01", periods=160, freq="D")
    grid_vals = np.broadcast_to((285.0 + np.sin(np.arange(len(dates)) / 10.0))[:, None, None], (len(dates), 4, 4)).copy()
    attrs = {
        "units": "K",
        "standard_name": "air_temperature",
        "physical_definition": "air temp",
        "spatial_semantics": "point",
        "temporal_semantics": "instantaneous",
    }
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), grid_vals, attrs)},
        coords={"time": dates, "lat": [30.0, 31.0, 32.0, 33.0], "lon": [110.0, 111.0, 112.0, 113.0]},
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid.nc", engine="h5netcdf")
    rows_csv = []
    # Include both open-partition stations and at least one reserved-hash station
    st_names = [next(f"s{k}" for k in range(100) if station_reserved(f"s{k}")), "ST0", "ST1", "ST2"]
    for s_idx, (sname, lat, lon) in enumerate(zip(st_names, [30.1, 31.1, 32.1, 32.9], [110.1, 111.1, 112.1, 112.9])):
        for i, d in enumerate(dates):
            sim = float(grid_vals[i, min(s_idx, 3), min(s_idx, 3)])
            rows_csv.append({
                "station_id": sname, "time_utc": d.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "latitude": lat, "longitude": lon,
                "air_temperature": 0.9 * (sim - 285.0) + 286.0,
            })
    pd.DataFrame(rows_csv).to_csv(tmp_path / "stations.csv", index=False)

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [
        next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt and item[2]["name"] == "air_temperature")
        for fmt in ("NetCDF", "CSV")
    ]
    observation[2]["unit"] = "K"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="air_temperature")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)

    proposal_calls = []

    def fetch(request, opener, stage, digest, progress):
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        if stage == "regime_partition":
            return dict(id="r", choices=[dict(message=dict(content=json.dumps({
                "groups": [{"name": "all", "when": {"feature": "hour", "op": ">=", "threshold": 0}}],
            })))])
        task, = payload["tasks"]
        if stage == "station_proposal":
            proposal_calls.append(payload.get("repair_feedback"))
            if len(proposal_calls) == 1:
                # Impossible algorithm for station_grid -> triggers repair_feedback round
                reply = dict(proposals=[dict(
                    id="P_BAD", task=task["id"], time_matching="exact", recipe="generated_graph",
                    graph={"nodes": [{"id": "n0", "algorithm": "raster_task.spatial.bilinear", "parents": ["source:0"], "parameters": {}}], "output": "n0"},
                )])
            else:
                reply = dict(proposals=[dict(
                    id="P_GOOD", task=task["id"], time_matching="exact", recipe="generated_graph",
                    graph={"nodes": [{"id": "n0", "algorithm": "bias.prior_series_affine", "parents": ["source:0"], "parameters": {}}], "output": "n0"},
                )])
            reply['task_algorithm_reviews']={task['id']:[dict(ids=task['first_round_catalogue']['algorithm_ids'],
                decision='defer',reason='Compare corrections on the reserved intervals, independent of graph syntax.')] }
        else:
            scored = [t["id"] for t in task.get("development_trials", ()) if t.get("status") == "scored"]
            reply = dict(recommendations=[dict(task=task["id"], recipe=scored[0] if scored else "retain_grid", reason="按试跑结果选择")])
        return dict(id="repair", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, receipt = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    assert len(proposal_calls) == 2 and proposal_calls[1] is not None
    assert receipt["status"] == "COMPLETED"
    row, = rows
    assert any(t["status"] == "scored" for t in row["development_trials"])


def test_non_uncalibrated_failed_formal_review_admits_grouped_regime_mutation(tmp_path, monkeypatch):
    import json
    import numpy as np
    import pandas as pd
    import xarray as xr
    from ecodata.desktop import catalog_decision, deepseek_transport, discovery, recommendations, release_gate
    from ecodata.desktop.scan import Scanner

    dates = pd.date_range("2024-01-01", periods=160, freq="D")
    rng = np.random.default_rng(19)
    grid_vals = np.broadcast_to((10.0 + 3.0 * np.sin(np.arange(len(dates)) / 12.0))[:, None, None], (len(dates), 4, 4)).copy()
    attrs = {
        "units": "mm",
        "standard_name": "precipitation_amount",
        "physical_definition": "daily precip",
        "spatial_semantics": "point",
        "temporal_semantics": "accumulation",
    }
    grid_ds = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), grid_vals, attrs),
         "time_bounds": (("time","bounds"), np.column_stack([dates.values, (dates + pd.Timedelta(days=1)).values]))},
        coords={"time": dates, "lat": [30.0, 31.0, 32.0, 33.0], "lon": [110.0, 111.0, 112.0, 113.0]},
        attrs={"crs": "EPSG:4326"},
    )
    grid_ds.time.attrs["bounds"] = "time_bounds"
    grid_ds.time.encoding["units"] = "days since 2024-01-01"
    grid_ds.to_netcdf(tmp_path / "grid.nc", engine="h5netcdf")
    rows_csv = []
    st_names = [next(f"s{k}" for k in range(100) if station_reserved(f"s{k}")), "ST0", "ST1", "ST2"]
    # Development block agrees with a constant scaling factor, but formal block has flipped regime so global formal fails
    for s_idx, (sname, lat, lon) in enumerate(zip(st_names, [30.1, 31.1, 32.1, 32.9], [110.1, 111.1, 112.1, 112.9])):
        for i, d in enumerate(dates):
            g = float(grid_vals[i, min(s_idx, 3), min(s_idx, 3)])
            val = g * 0.7 + rng.normal(0, 0.05) if i < 110 else g * 1.8 + 5.0
            rows_csv.append({
                "station_id": sname, "time_utc": d.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "interval_start": d.isoformat()+"Z", "interval_end": (d+pd.Timedelta(days=1)).isoformat()+"Z",
                "latitude": lat, "longitude": lon,
                "precipitation": max(0.0, val),
            })
    pd.DataFrame(rows_csv).to_csv(tmp_path / "stations.csv", index=False)

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    grid, observation = [
        next(item for item in fields.values() if scan["rows"][item[0]]["format"] == fmt and item[2]["name"] == "precipitation")
        for fmt in ("NetCDF", "CSV")
    ]
    observation[2]["unit"] = "mm"
    pair, local = discovery.describe_pair(scan, "C1", grid, observation, "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="precipitation")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)

    from ecodata.algorithms import paired_station_search
    predict = paired_station_search.predict_partition
    model_intervals = []

    def checked_prediction(graph, training, application, *args, **kwargs):
        assert kwargs['temporal_semantics'] == 'accumulation'
        for frame in (training, application):
            assert frame.interval_start.eq(frame.grid_time).all()
            assert (frame.interval_end - frame.interval_start).eq(pd.Timedelta(days=1)).all()
        model_intervals.append(len(application))
        return predict(graph, training, application, *args, **kwargs)

    monkeypatch.setattr(paired_station_search, 'predict_partition', checked_prediction)

    def fetch(request, opener, stage, digest, progress):
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        if stage == "regime_partition":
            return dict(id="r", choices=[dict(message=dict(content=json.dumps({
                "groups": [{"name": "all", "when": {"feature": "hour", "op": ">=", "threshold": 0}}],
            })))])
        task, = payload["tasks"]
        if stage == "station_proposal":
            reply = dict(proposals=[dict(
                id="DS1", task=task["id"], time_matching="exact", recipe="generated_graph",
                graph={"nodes": [{"id": "n0", "algorithm": "bias.prior_series_ratio", "parents": ["source:0"], "parameters": {}}], "output": "n0"},
            )])
        else:
            scored = [t["id"] for t in task.get("development_trials", ()) if t.get("status") == "scored"]
            reply = dict(recommendations=[dict(task=task["id"], recipe=scored[0], reason="开发块胜出，进入独立初筛")])
        return dict(id="formal-reject-admit", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, _ = recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    row, = rows
    assert row["execution_release"]["status"] == "failed"
    assert row.get("allow_grouped_regime_mutation") is True
    assert row.get("starting_proposal") is True
    assert row.get("search_admission", {}).get("status") == "SEARCH_ONLY"
    assert release_gate.selectable(row) is True
    assert model_intervals


@pytest.mark.parametrize('support', ['valid', 'missing_station_end', 'missing_cf_bounds', 'shifted_end'])
def test_station_interval_preflight_preserves_verified_parquet_support(tmp_path, support):
    from ecodata.desktop.station_bulk import station_columns

    dates = pd.date_range('2024-01-01', periods=16, freq='D')
    ends = dates + pd.Timedelta(days=1)
    grid = xr.Dataset(
        {'rain': (('time','lat','lon'), np.full((len(dates),2,2),8.), {'units':'mm'}),
         'time_bounds': (('time','bounds'), np.column_stack([dates.values, ends.values]))},
        coords=dict(time=dates, lat=[10.,11.], lon=[20.,21.]))
    if support != 'missing_cf_bounds':
        grid.time.attrs['bounds'] = 'time_bounds'
    grid.time.encoding['units'] = 'days since 2024-01-01'
    grid.to_netcdf(tmp_path/'grid.nc', engine='h5netcdf')
    measured = pd.DataFrame(dict(station_id=next(f's{i}' for i in range(100) if station_reserved(f's{i}')),
                                 time_utc=dates.tz_localize('UTC'), latitude=10., longitude=20., rain=9.,
                                 interval_start=dates.tz_localize('UTC'), interval_end=ends.tz_localize('UTC')))
    if support == 'missing_station_end':
        measured = measured.drop(columns='interval_end')
    elif support == 'shifted_end':
        measured.interval_end += pd.Timedelta(hours=1)
    measured.to_parquet(tmp_path/'stations.parquet', index=False)
    scan,_ = Scanner().scan(tmp_path)
    scan['on_demand'] = True
    gi,ti = (next(i for i,r in enumerate(scan['rows']) if r['format']==fmt) for fmt in ('NetCDF','Parquet'))
    field = next(f for f in scan['rows'][ti]['fields'] if f['name']=='rain')
    field['unit'] = 'mm'
    task = dict(grid_index=gi, table_index=ti, table_name='rain', grid_name='rain', unit='mm', obs_unit='mm',
                table_header='rain', quantity='precipitation_amount', temporal_semantics='accumulation')
    from ecodata.desktop.holdout_plan import field_key
    scan['station_reserved_fields'] = {field_key(ti,field)}
    task['locked_holdout'] = station_grid.freeze_holdout(scan,task)
    if support == 'valid':
        assert {'interval_start','interval_end'} <= set(station_columns(measured.columns,task))
        for inputs in (station_grid.load(scan,task), station_recommendation.matched_rows(scan,task)):
            confirmed = inputs[station_grid.EXACT]
            np.testing.assert_equal(confirmed.interval_start.to_numpy(), dates.to_numpy())
            np.testing.assert_equal(confirmed.interval_end.to_numpy(), ends.to_numpy())
    else:
        message = {'missing_station_end':'interval_end', 'missing_cf_bounds':'CF bounds', 'shifted_end':'不一致'}[support]
        with pytest.raises(station_grid.NoStationMatches, match=message):
            station_recommendation.matched_rows(scan,task)
