"""Tests for observable dynamic regime partitioning, honest pruning, and 3-way confirmation."""
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr


def _make_precipitation_regime_dataset(*, seed=20261205, same_winner_everywhere=False):
    rng = np.random.default_rng(seed)
    n_blocks = 9
    per_block = 40
    n = n_blocks * per_block

    block_ids = np.repeat([f"basin_storm_{b:02d}" for b in range(n_blocks)], per_block)
    lat = np.tile(np.linspace(30.0, 35.0, per_block), n_blocks) + rng.normal(0.0, 0.05, n)
    lon = np.tile(np.linspace(110.0, 115.0, per_block), n_blocks) + rng.normal(0.0, 0.05, n)

    # Dynamic regime trigger occurs across different dates/basins (not static by geography).
    is_disagreement = np.zeros(n, dtype=bool)
    for b in range(n_blocks):
        start = b * per_block
        if b % 2 == 0:
            is_disagreement[start : start + per_block // 2] = True
        else:
            is_disagreement[start + per_block // 2 : start + per_block] = True

    truth = rng.uniform(5.0, 25.0, size=n)
    source_0 = truth.copy()
    source_1 = truth.copy()

    low = ~is_disagreement
    high = is_disagreement
    # Regime 1 (sources agree closely): source_0 is crisp; source_1 adds bias/noise.
    source_0[low] += rng.normal(0.0, 0.35, size=low.sum())
    source_1[low] += rng.normal(0.6, 0.75, size=low.sum())

    if same_winner_everywhere:
        # Even though high-disagreement has larger error overall, source_0 stays better in both groups.
        source_0[high] += rng.normal(0.0, 1.4, size=high.sum())
        source_1[high] += source_0[high] - truth[high] + rng.choice([-4.5, 4.5], size=high.sum())
    else:
        # Regime 2 (large source disagreement): source_0 and source_1 have opposite errors, so weighted blend wins strongly.
        bias_dir = rng.choice([-1.0, 1.0], size=high.sum())
        source_0[high] += bias_dir * 3.2 + rng.normal(0.0, 0.4, size=high.sum())
        source_1[high] += -bias_dir * 3.2 + rng.normal(0.0, 0.4, size=high.sum())

    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame

    X_obs = build_observable_pair_frame(source_0, source_1, extra={"lat": lat, "lon": lon})
    predictions = {
        "single_source_0": source_0,
        "fusion_weighted_mean": 0.5 * (source_0 + source_1),
        "single_source_1": source_1,
    }
    return X_obs, predictions, truth, block_ids


def test_rule1_rejects_unobservable_features_and_self_repairs_via_deepseek(monkeypatch):
    from ecodata.algorithms.dynamic_regime_selection import (
        UnobservableConditionError,
        validate_observable_feature,
    )
    from ecodata.desktop import recommendations, service

    for bad in ("error", "residual", "y_true", "observation", "holdout_rmse"):
        with pytest.raises(UnobservableConditionError):
            validate_observable_feature(bad, ["source_0", "source_1", "abs_diff"])

    X_obs, preds, y_true, block_ids = _make_precipitation_regime_dataset()

    seen = []
    replies = iter([
        {
            "groups": [
                {
                    "name": "leaky_error_group",
                    "when": {"feature": "residual", "op": ">", "threshold": 1.0},
                    "candidate_id": "fusion_weighted_mean",
                    "reason": "Invalid target-dependent rule",
                }
            ],
            "default_candidate": "single_source_0",
        },
        {
            "groups": [
                {
                    "name": "source_disagreement",
                    "when": {"feature": "abs_diff", "op": ">", "threshold": 2.0},
                    "candidate_id": "fusion_weighted_mean",
                    "reason": "Use weighted blend when independent precipitation estimates diverge sharply",
                }
            ],
            "default_candidate": "single_source_0",
            "reason": "Fixed observable condition",
        },
    ])
    monkeypatch.setattr(service, "preview", lambda payload: type("P", (), {"summary": json.dumps(payload, default=str), "digest": "d-regime"})())
    monkeypatch.setattr(service, "send", lambda draft, digest, mock, **kw: seen.append(json.loads(draft.summary)) or next(replies))

    report = recommendations.recommend_regime_plan(
        X_obs, preds, y_true, block_ids, api_key="test-key", respect_explicit_leaves=True
    )
    assert report["rule_repair_attempted"] is True
    assert report["rule_origin"] == "deepseek_regime_repaired"
    assert "repair_feedback" in seen[1]
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    comp = report["three_way_confirmation"]
    assert comp["dynamic_regime"]["RMSE"] < comp["global_best"]["RMSE"]
    assert comp["dynamic_regime"]["RMSE"] < comp["fixed_stratum"]["RMSE"]


def test_rule2_prunes_same_winner_and_underpowered_correlated_blocks():
    from ecodata.algorithms.dynamic_regime_selection import run_dynamic_regime_workflow

    # Case A: Same candidate is better in both groups even though high-abs_diff group has higher error -> PRUNE.
    X_obs, preds, y_true, block_ids = _make_precipitation_regime_dataset(same_winner_everywhere=True)
    res_same = run_dynamic_regime_workflow(
        X_obs,
        preds,
        y_true,
        block_ids,
        proposed_rules=[
            {
                "name": "high_error_but_same_best",
                "when": {"feature": "abs_diff", "op": ">", "threshold": 2.0},
                "candidate_id": "fusion_weighted_mean",
            }
        ],
        baseline_id="single_source_0",
    )
    assert res_same["verdict"] == "PRUNED_TO_GLOBAL"
    assert any(item["reason"] == "same_winner_no_split_need" for item in res_same["pruned_log"])

    # Case B: Many correlated points (> 500 -> medium tier requiring 3 independent blocks) concentrated in too few blocks -> PRUNE.
    rng = np.random.default_rng(99)
    n = 600
    # 5 blocks total, 4 blocks have only left condition, only 1 validation block gets right condition.
    corr_blocks = np.repeat(["B0", "B1", "B2", "B3", "B4"], n // 5)
    s0 = rng.normal(10.0, 1.0, n)
    s1 = s0.copy()
    s1[corr_blocks == "B4"] += 5.0  # Only B4 has high abs_diff!
    y = s0.copy()
    y[corr_blocks == "B4"] = 0.5 * (s0[corr_blocks == "B4"] + s1[corr_blocks == "B4"])
    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame

    X_corr = build_observable_pair_frame(s0, s1)
    # Force B4 to be part of honest validation by splitting explicitly via confirmation_mask on B0.
    conf_mask = corr_blocks == "B0"
    res_corr = run_dynamic_regime_workflow(
        X_corr,
        {"single_source_0": s0, "fusion_weighted_mean": 0.5 * (s0 + s1)},
        y,
        corr_blocks,
        confirmation_mask=conf_mask,
        proposed_rules=[
            {
                "name": "single_storm_block_only",
                "when": {"feature": "abs_diff", "op": ">", "threshold": 2.0},
                "candidate_id": "fusion_weighted_mean",
            }
        ],
        scale_tier="medium",
    )
    assert res_corr["budget"]["unique_independent_units"] == 5
    assert res_corr["verdict"] == "PRUNED_TO_GLOBAL"
    assert any(item["reason"] == "insufficient_independent_units" for item in res_corr["pruned_log"])


def test_rule3_boundary_jump_guard_and_confirmation_ledger():
    from ecodata.algorithms.dynamic_regime_selection import (
        ConfirmationLedger,
        apply_frozen_policy,
        build_observable_pair_frame,
        run_dynamic_regime_workflow,
    )

    X_obs, preds, y_true, block_ids = _make_precipitation_regime_dataset()
    ledger = ConfirmationLedger()
    # Both sklearn honest tree and explicit dynamic rules should validate cleanly and smoothly.
    report_sk = run_dynamic_regime_workflow(
        X_obs, preds, y_true, block_ids, baseline_id="single_source_0", ledger=ledger
    )
    assert report_sk["proposer_origin"] == "sklearn_honest_tree"
    assert report_sk["verdict"] == "DYNAMIC_VALIDATED"
    comp = report_sk["three_way_confirmation"]
    assert comp["dynamic_regime"]["RMSE"] < comp["global_best"]["RMSE"]
    assert comp["dynamic_regime"]["RMSE"] < comp["fixed_stratum"]["RMSE"]
    assert comp["boundary_audit"]["excessive"] is False

    # Frozen policy deploys purely on observable inputs without targets.
    deployed_preds, deployed_cands = apply_frozen_policy(report_sk["frozen_tree"], X_obs, preds)
    assert deployed_preds.shape == (len(X_obs),)
    assert set(deployed_cands.tolist()) == {"single_source_0", "fusion_weighted_mean"}

    # Marking confirmation exposed prevents reusing the same holdout batch.
    ledger.mark_exposed(report_sk["confirmation_fingerprint"])
    with pytest.raises(ValueError, match="already exposed for adjustment"):
        run_dynamic_regime_workflow(
            X_obs, preds, y_true, block_ids, baseline_id="single_source_0", ledger=ledger
        )

    # Excessive discontinuity at split boundary is flagged and pruned.
    rng = np.random.default_rng(7)
    n = 360
    blocks = np.repeat([f"blk_{i}" for i in range(9)], 40)
    x0 = np.linspace(0.0, 10.0, n) + rng.normal(0, 0.01, n)
    cand_a = x0.copy()
    cand_b = np.where(x0 > 5.0, x0 + 100.0, x0)  # Huge non-physical step jump at threshold 5.0!
    y = x0.copy()
    res_jump = run_dynamic_regime_workflow(
        build_observable_pair_frame(x0, np.zeros(n)),
        {"cand_a": cand_a, "cand_b": cand_b},
        y,
        blocks,
        proposed_rules=[{"name": "jump_split", "when": {"feature": "source_0", "op": ">", "threshold": 5.0}, "candidate_id": "cand_b"}],
        respect_explicit_leaves=True,
        baseline_id="cand_a",
        max_boundary_jump_ratio=1.5,
    )
    assert res_jump["verdict"] == "PRUNED_TO_GLOBAL"


def test_end_to_end_pipeline_graph_candidates_with_mock_deepseek():
    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop import recommendations

    rng = np.random.default_rng(123)
    n_blocks = 9
    lat = np.linspace(30.0, 31.0, 6)
    lon = np.linspace(110.0, 111.0, 6)
    # Each block represents one independent storm date across 6x6 grid cells.
    dates = pd.date_range("2025-07-01", periods=n_blocks, freq="D")

    reg = platform_registry()
    pipe = UnifiedAlgorithmPipeline(reg)
    graph = {
        "nodes": [
            {
                "id": "fuse",
                "algorithm": "fusion.primary_weighted_mean",
                "parents": ["source:0", "source:1"],
                "parameters": {"primary_index": 0, "primary_share": 0.55},
            }
        ],
        "output": "fuse",
    }

    s0_list, s1_list, fused_list, y_list, block_list, lat_list, lon_list = [], [], [], [], [], [], []
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    for idx, dt in enumerate(dates):
        truth_2d = rng.uniform(4.0, 20.0, size=(6, 6))
        high_disagree = np.zeros((6, 6), dtype=bool)
        high_disagree[:3, :] = True if idx % 2 == 0 else False
        high_disagree[3:, :] = not (idx % 2 == 0)

        a_2d = truth_2d.copy()
        b_2d = truth_2d.copy()
        a_2d[~high_disagree] += rng.normal(0.0, 0.25, size=(~high_disagree).sum())
        b_2d[~high_disagree] += rng.normal(0.5, 0.65, size=(~high_disagree).sum())

        sign = rng.choice([-1.0, 1.0], size=high_disagree.sum())
        a_2d[high_disagree] += sign * 3.0 + rng.normal(0.0, 0.3, size=high_disagree.sum())
        b_2d[high_disagree] += -sign * 3.0 + rng.normal(0.0, 0.3, size=high_disagree.sum())

        from ecodata.algorithms.contracts import AlgorithmContext
        from ecodata.core.schemas import EcoDataBundle

        ds0 = xr.Dataset(
            {"precipitation": (("lat", "lon"), a_2d, {"units": "mm/d", "data_kind": "continuous", "physical_variable": "precipitation"})},
            coords={"lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326"},
        )
        ds1 = xr.Dataset(
            {"precipitation": (("lat", "lon"), b_2d, {"units": "mm/d", "data_kind": "continuous", "physical_variable": "precipitation"})},
            coords={"lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326"},
        )
        ctx = AlgorithmContext(
            sources=(EcoDataBundle(ds0), EcoDataBundle(ds1)),
            variable="precipitation",
            semantic_type="continuous",
            target_lat=lat,
            target_lon=lon,
        )
        fused_res = pipe.run_graph(ctx, graph, auto_bridge=True)
        fused_ds = fused_res.data.dataset

        s0_list.append(a_2d.ravel())
        s1_list.append(b_2d.ravel())
        fused_list.append(fused_ds["precipitation"].values.ravel())
        y_list.append(truth_2d.ravel())
        block_list.append(np.repeat(dt.strftime("%Y-%m-%d"), 36))
        lat_list.append(lat_grid.ravel())
        lon_list.append(lon_grid.ravel())

    s0_all = np.concatenate(s0_list)
    s1_all = np.concatenate(s1_list)
    fused_all = np.concatenate(fused_list)
    y_all = np.concatenate(y_list)
    blocks_all = np.concatenate(block_list)
    X_obs = build_observable_pair_frame(
        s0_all,
        s1_all,
        extra={"lat": np.concatenate(lat_list), "lon": np.concatenate(lon_list)},
    )
    preds = {"single_source_0": s0_all, "fusion.primary_weighted_mean": fused_all}

    report = recommendations.recommend_regime_plan(X_obs, preds, y_all, blocks_all, mock=True)
    assert report["rule_origin"] == "simulated_regime"
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    assert report["three_way_confirmation"]["dynamic_regime"]["RMSE"] < report["three_way_confirmation"]["global_best"]["RMSE"]
    assert report["three_way_confirmation"]["dynamic_regime"]["RMSE"] < report["three_way_confirmation"]["fixed_stratum"]["RMSE"]


def test_nan_resilient_bootstrap_and_cf_daily_review_days(tmp_path):
    from ecodata.algorithms.dynamic_regime_selection import run_dynamic_regime_workflow
    from ecodata.desktop import catalog_decision, discovery, recommendations
    from ecodata.desktop.scan import Scanner

    # 1. NaN resilience in y_true and X_obs coordinates + finite bootstrap CI
    X_obs, preds, y_true, block_ids = _make_precipitation_regime_dataset()
    y_nan = y_true.copy()
    y_nan[::17] = np.nan
    X_nan = X_obs.copy()
    X_nan.loc[X_nan.index[::23], "lat"] = np.nan
    res = run_dynamic_regime_workflow(X_nan, preds, y_nan, block_ids, baseline_id="single_source_0")
    ci = res["three_way_confirmation"]["bootstrap_rmse_diff_vs_global"]["ci95"]
    assert ci is not None and np.all(np.isfinite(ci))
    assert res["three_way_confirmation"]["sklearn_honest_tree"]["RMSE"] <= res["three_way_confirmation"]["global_best"]["RMSE"] + 1e-6

    # 2. CF daily NetCDF precipitation pair with recipe_review_units['days'] hits independent_alignment.review cleanly
    dates = pd.date_range("2025-07-01", periods=10, freq="D")
    tb = np.stack([dates.values, (dates + pd.Timedelta(days=1)).values], axis=1)
    lats = np.array([30.0, 30.5, 31.0, 31.5])
    lons = np.array([114.0, 114.5, 115.0, 115.5])
    ds_a = xr.Dataset(
        {
            "precipitation": (("time", "lat", "lon"), np.full((10, 4, 4), 5.0), {
                "units": "mm", "physical_variable": "precipitation", "data_kind": "continuous",
                "spatial_semantics": "cell_mean", "temporal_semantics": "accumulation",
            }),
            "time_bnds": (("time", "nv"), tb),
        },
        coords={"time": ("time", dates, {"bounds": "time_bnds", "axis": "T"}),
                "lat": ("lat", lats, {"units": "degrees_north", "axis": "Y"}),
                "lon": ("lon", lons, {"units": "degrees_east", "axis": "X"})},
        attrs={"source_id": "SRC_A", "crs": "EPSG:4326", "time_basis": "UTC", "Conventions": "CF-1.8"},
    )
    ds_b = ds_a.rename({"precipitation": "PRECTOTCORR"}).copy(deep=True)
    ds_b["PRECTOTCORR"] = ds_b["PRECTOTCORR"] / 10.0
    ds_b["PRECTOTCORR"].attrs["units"] = "cm"
    ds_b.attrs["source_id"] = "SRC_B"
    for item in (ds_a, ds_b):
        item["time"].encoding.update(units="days since 2025-07-01 00:00:00", calendar="standard")
        item["time_bnds"].encoding.update(units="days since 2025-07-01 00:00:00", calendar="standard")
    ds_a.to_netcdf(tmp_path / "src_a.nc")
    ds_b.to_netcdf(tmp_path / "src_b.nc")

    scan, _ = Scanner().scan(tmp_path)
    summary, _ = discovery.discover(scan, "data_only")
    originals, details = catalog_decision.local_fields(scan, summary)
    obs = [v for v in originals.values() if not v[2].get("axis")]
    pair, local = discovery.describe_pair(scan, "C1", obs[0], obs[1], "data_only", details)
    approved = dict(summary, candidates=[pair])
    prop = discovery.workflow_proposals([{"candidate": "C1", "action": "fusion", "goal": "evaluate_gain"}], approved)
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": prop}, approved)
    assert gated[("C1", "fusion")]["route"] == "independent_grid_search"
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True, prepared_graph_service=True)
    rows, _ = recommendations.recommend_plan(plan, prop, mock=True, scan=scan, gated=gated)
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    assert rows[0]["local_holdout_review"]
    assert rows[0]["local_holdout_review"][0]["basis"] == "external_accuracy_reference_required"
    assert rows[0]["local_holdout_review"][0]["diagnostic_sampling"]["unit"] == "withheld_utc_day"
