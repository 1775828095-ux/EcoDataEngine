"""Uniform-first checks for ordinary/streaming grids and composable calibration."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import dynamic_regime_selection as selection
from ecodata.algorithms.composable_plugins import DynamicRegimeCalibrationPlugin
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import recommendations, sampled_grid, windowed_grid_recipe


@pytest.mark.parametrize("render", [False, True])
def test_explicit_blend_is_evaluated_before_grouping(monkeypatch, render):
    wr = windowed_grid_recipe
    times = pd.date_range("2025-01-01", periods=24)
    grid = SimpleNamespace(times=times, crs=wr.CRS.from_epsg(4326), temporal="instantaneous")
    task = dict(quantity="temperature", unit="K", mutation_reservation=dict(status="RESERVED"),
                mutation_confirmation_times=times[18:])
    a = np.arange(64.).reshape(8, 8) + 260.
    pairs = [(a+i, a+i+2.) for i in range(len(times))]
    # The two inputs straddle the reference equally on the proxy panel.
    monkeypatch.setattr(wr, "reconstruction_grid_input", lambda values, *_: values-1.)
    template = xr.Dataset(dict(temperature=(("time", "y", "x"), np.zeros((24, 8, 8)))),
                          coords=dict(time=times)) if render else None
    report, proxy = wr.grouped_window_product(
        task, [], grid, grid, wr.from_origin(0, 8, 1, 1),
        [(i, i) for i in range(len(times))], pairs, template, wr.Resampling.bilinear,
        api_key=None, progress=None, steps=[wr.recipe_trials.BLEND])
    if render:
        np.testing.assert_allclose(proxy.temperature.values, np.stack([left + 1. for left, _ in pairs]))
        assert report["assignment_counts"]["recipe_blend"] == 24 * 64
    else:
        assert proxy is None
    route = report["uniform_routing"]
    assert route["candidate"] == "recipe_blend" and route["reason"] == "uniform_first"
    assert not route["launch_groups"]
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert report["batch_review"]["status"] == "checked"
    assert report["freeze_review"]["verified_root"] == "recipe_blend"


def test_sampled_uniform_panel_does_not_fit_groups():
    first = np.arange(64.).reshape(8, 8) + 260.
    panels = [(day.isoformat(), (first, first+2.), first+1.)
              for day in pd.date_range("2025-01-01", periods=24)]
    predictions = {"primary_grid": [first]*24, "secondary_grid": [first+2.]*24,
                   "blend": [first+1.]*24}
    task = dict(quantity="temperature", unit="K")
    report = sampled_grid._groups(panels, predictions, task, None, None)
    assert report["uniform_routing"]["candidate"] == "blend"
    assert not report["uniform_routing"]["launch_groups"]
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert report["batch_review"]["status"] == "checked"
    assert report["freeze_review"]["verified_root"] == "blend"
    assert sampled_grid._groups(panels[:4], predictions, task, None, None)[
        "uniform_routing"]["reason"] == "insufficient_support"


def test_deterioration_on_sealed_dates_vetoes_verified_grid_leaf():
    days = np.repeat(np.arange(16), 20)
    left = np.tile(np.arange(20.), 16)
    right = left + 2.
    sealed = days >= 12
    report = recommendations.recommend_regime_plan(
        selection.build_observable_pair_frame(left, right),
        {"base": left, "development_winner": right}, np.where(sealed, left, right), days,
        confirmation_mask=sealed, fixed_strata=np.ones(len(days)), baseline_id="base",
        task_id="windowed_grid_fusion", refine_groups=True, review_unit="K")
    assert report["frozen_uniform_candidate"] == "development_winner"
    assert report["verdict"] in {"UNIFORM_NOT_IMPROVED", "GROUP_AUDIT_FAILED"}
    assert windowed_grid_recipe.grid_delivery_tree(report) is None


def test_grid_review_never_promotes_exploratory_or_foreign_policy():
    tree = windowed_grid_recipe.grid_delivery_tree
    frozen = dict(node_id="root", candidate_id="wrong")
    for verdict in ("FIXED_STRATUM_BETTER", "PRUNED_TO_GLOBAL", "FIXED_VALIDATED"):
        assert tree(dict(verdict=verdict, frozen_tree=frozen)) is None
    review = dict(verdict="UNIFORM_VALIDATED", frozen_tree=frozen)
    assert tree(dict(review, task="paired_fusion")) is None
    assert tree(dict(review, batch_review=dict(status="failed"))) is None
    assert windowed_grid_recipe.disabled_group_review({"action": "align"}, None)[
        "uniform_routing"]["reason"] == "not_grid_fusion"
    with pytest.raises(ValueError):
        tree(dict(review, frozen_uniform_candidate="other"))
    with pytest.raises(ValueError):
        tree(dict(review, delivery_policy=dict(kind="dynamic", tree=frozen)))


def test_fixed_window_replays_frozen_quarters_and_vetoes(monkeypatch):
    from ecodata.algorithms.rain_delivery import assign_policy

    wr = windowed_grid_recipe
    times = pd.date_range("2025-01-01", periods=12, freq="MS")
    grid = SimpleNamespace(times=times, crs=wr.CRS.from_epsg(4326))
    task = dict(quantity="temperature", unit="K", mutation_reservation=dict(status="RESERVED"),
                mutation_confirmation_times=times[-3:])
    policy = dict(kind="fixed", default="primary_grid", strata={"1": "secondary_grid", "2": "blend"},
                  region_guard=dict(node_id="g", condition=dict(feature="source_0", op="<=", threshold=280.),
                                    left=dict(node_id="l", candidate_id="primary_grid"),
                                    right=dict(node_id="r", candidate_id="secondary_grid")))
    recipe = dict(operation="spatial.blend", parents=["primary_grid", "secondary_grid"], weight=.5)
    monkeypatch.setattr(recommendations, "recommend_regime_plan", lambda *a, **k: dict(
        verdict="FIXED_VALIDATED", delivery_policy=policy, batch_review=dict(status="checked"),
        frozen_tree=dict(node_id="other", candidate_id="secondary_grid"),
        group_optimization=dict(recipes=dict(blend=recipe))))
    a = np.arange(64.).reshape(8, 8) + 260.
    pairs = [(a+i, a+i+2.) for i in range(len(times))]
    template = xr.Dataset(dict(temperature=(("time", "y", "x"), np.zeros((12, 8, 8)))),
                          coords=dict(time=times))
    report, proxy = wr.grouped_window_product(
        task, [], grid, grid, wr.from_origin(0, 8, 1, 1), [(i, i) for i in range(len(times))],
        pairs, template, wr.Resampling.bilinear, api_key=None, progress=None)
    assert sum(report["assignment_counts"].values()) == 12 * 64
    for stamp, (left, right) in zip(times, pairs):
        frame = selection.build_observable_pair_frame(left.ravel(), right.ravel())
        preds = dict(primary_grid=left.ravel(), secondary_grid=right.ravel(), blend=left.ravel()+1.)
        expected, _ = assign_policy(policy, frame, preds, np.full(left.size, stamp.quarter))
        np.testing.assert_array_equal(proxy.temperature.sel(time=stamp).values.ravel(), expected)


@pytest.mark.parametrize("kind", ["fixed", "uniform"])
def test_streamed_frozen_recipe_replays_across_quarter_boundaries(tmp_path, kind):
    from ecodata.algorithms.streaming_deployment import stream_frozen_graph

    paths = []
    coords = dict(time=pd.date_range("2025-01-01", periods=12, freq="MS"),
                  lat=[10., 11.], lon=[2., 3., 4.])
    attrs = dict(units="mm", physical_variable="precipitation_amount",
                 spatial_semantics="grid_estimate", temporal_semantics="instantaneous")
    for i in (0, 1):
        path = tmp_path / f"{i}.nc"
        values = np.full((12, 2, 3), 3+2*i, dtype="float32")
        xr.Dataset(dict(p=(("time", "lat", "lon"), values, attrs)), coords=coords).to_netcdf(
            path, engine="netcdf4")
        paths.append(path)
    task = dict(quantity="precipitation_amount", unit="mm")
    graphs = dict(primary_grid=sampled_grid._graph(0, False), secondary_grid=sampled_grid._graph(1, False))
    recipe = dict(operation="spatial.blend", parents=["primary_grid", "secondary_grid"], weight=.5)
    report = dict(verdict=kind.upper()+"_VALIDATED", batch_review=dict(status="checked"),
                  group_optimization=dict(recipes=dict(blend=recipe)))
    expected = np.full((12, 2, 3), 4.)
    if kind == "fixed":
        report["delivery_policy"] = dict(kind=kind, default="primary_grid",
                                         strata={"1": "secondary_grid", "2": "blend"})
        expected[:3] = 5.
        expected[6:] = 3.
    else:
        report["frozen_tree"] = dict(node_id="root", candidate_id="primary_grid")
        assert sampled_grid._reviewed_graph(report, graphs, task) is None
        report["frozen_tree"]["candidate_id"] = "blend"
    graph = sampled_grid._reviewed_graph(report, graphs, task)
    result = stream_frozen_graph(paths, "p", graph, tmp_path / "out.nc", block_frames=5)
    with xr.open_dataset(result["output"]) as ds:
        np.testing.assert_array_equal(ds.p.values, expected)


def _case():
    y, x = np.indices((20, 20))
    a = 270. + x + y*.1
    source = xr.Dataset(dict(temperature=(("lat", "lon"), a, dict(units="K"))),
                        coords=dict(lat=np.arange(20.), lon=np.arange(20.)))
    obs = pd.DataFrame(dict(longitude=x.ravel(), latitude=y.ravel(), value=a.ravel()+3.))
    blocks = np.unique(obs[["longitude", "latitude"]].values, axis=0, return_inverse=True)[1].ravel()
    fit = selection.split_honest_blocks(blocks)["discovery"]

    def run():
        return DynamicRegimeCalibrationPlugin().run(AlgorithmContext(
            (EcoDataBundle(source),), "temperature", "continuous", observations=obs))
    return a, obs, fit, run


def test_calibration_uniform_fit_and_screen_do_not_read_hidden_targets(monkeypatch):
    a, obs, fit, run = _case()
    monkeypatch.setattr(selection, "run_dynamic_regime_workflow",
                        lambda **kw: pytest.fail("a stable uniform correction must not fit a tree"))
    initial = run()
    obs.loc[~fit, "value"] += 300.
    changed = run()
    for result in (initial, changed):
        np.testing.assert_allclose(result.data.dataset.temperature, a+3.)
        assert result.report["fit_rows"] == fit.sum()
        assert result.report["uniform_routing"]["reason"] == "uniform_first"
        assert result.report["threshold"] is None
        assert result.report["decision"] == "Global_LR"


def test_unconfirmed_local_calibration_never_deploys_rejected_tree(monkeypatch):
    a, obs, fit, run = _case()
    obs.loc[obs.latitude < 7, "value"] -= 3.
    expected = np.polyval(np.polyfit(a.ravel()[fit], obs.value.to_numpy()[fit], 1), a)
    calls = []

    def rejected(**kwargs):
        calls.append(kwargs)
        return dict(verdict="KEEP_GLOBAL_DEFAULT",
                    frozen_tree=dict(node_id="bad", candidate_id="Regime_Low"))

    monkeypatch.setattr(selection, "run_dynamic_regime_workflow", rejected)
    result = run()
    assert len(calls) == 1
    assert result.report["uniform_routing"]["reason"] == "local_degradation"
    assert result.report["decision"] == "Global_LR"
    assert result.report["verdict"] == "KEEP_GLOBAL_DEFAULT"
    np.testing.assert_allclose(result.data.dataset.temperature, expected)


def test_spatial_risk_uses_discovery_latitude_then_frozen_policy():
    a, obs, fit, run = _case()
    obs["value"] = a.ravel()+np.where(obs.latitude < 7, 0., .5)
    result = run()
    assert result.report["uniform_routing"]["launch_groups"]
    assert result.report["initial_split_feature"] == "latitude"
    assert result.report["threshold"] == 6.5
    assert result.report["verdict"] == "DYNAMIC_VALIDATED"
    assert result.report["decision"] == "dynamic"
    np.testing.assert_allclose(result.data.dataset.temperature, obs.value.to_numpy().reshape(a.shape))


@pytest.mark.parametrize("task,key", [({"enable_dynamic_regime": False}, None), ({}, False)])
def test_explicit_opt_out_never_calls_grid_recommender(task, key, monkeypatch):
    from ecodata.desktop import recommendations
    monkeypatch.setattr(recommendations, "recommend_regime_plan",
                        lambda *args, **kw: pytest.fail("user disabled grouping"))
    streamed = sampled_grid._groups([], {}, task, key, None)
    ordinary, proxy = windowed_grid_recipe.grouped_window_product(
        task, [], None, None, None, [], [], None, None, api_key=key, progress=None)
    assert streamed == ordinary
    assert ordinary["verdict"] == "DISABLED"
    assert not ordinary["uniform_routing"]["launch_groups"]
    assert proxy is None


def test_unusual_grid_dimension_order_preserves_cell_identity():
    y, x = np.indices((15, 20))
    a = 270. + x + y*.1
    values = np.stack([a-1, a+1]).transpose(2, 0, 1)
    source = xr.Dataset(dict(temperature=(("lon", "time", "lat"), values, dict(units="K"))),
                        coords=dict(lat=np.arange(15.), lon=np.arange(20.), time=[0, 1]))
    obs = pd.DataFrame(dict(longitude=x.ravel(), latitude=y.ravel(), value=a.ravel()+3.))
    out = DynamicRegimeCalibrationPlugin().run(AlgorithmContext(
        (EcoDataBundle(source),), "temperature", "continuous", observations=obs))
    np.testing.assert_allclose(out.data.dataset.temperature, values * ((a.T+3.)/a.T)[:, None, :])
