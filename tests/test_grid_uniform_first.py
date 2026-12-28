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
from ecodata.desktop import sampled_grid, windowed_grid_recipe


def test_explicit_blend_is_evaluated_before_grouping(monkeypatch):
    wr = windowed_grid_recipe
    times = pd.date_range("2025-01-01", periods=24)
    grid = SimpleNamespace(times=times, crs=wr.CRS.from_epsg(4326), temporal="instantaneous")
    task = dict(quantity="temperature", unit="K", mutation_reservation=dict(status="RESERVED"),
                mutation_confirmation_times=times[18:])
    a = np.arange(64.).reshape(8, 8) + 260.
    pairs = [(a+i, a+i+2.) for i in range(len(times))]
    # The two inputs straddle the reference equally on the proxy panel.
    monkeypatch.setattr(wr, "reconstruction_grid_input", lambda values, *_: values-1.)
    report, proxy = wr.grouped_window_product(
        task, [], grid, grid, wr.from_origin(0, 8, 1, 1),
        [(i, i) for i in range(len(times))], pairs, None, wr.Resampling.bilinear,
        api_key=None, progress=None, steps=[wr.recipe_trials.BLEND])
    assert proxy is None
    route = report["uniform_routing"]
    assert route["candidate"] == "recipe_blend" and route["reason"] == "uniform_first"
    assert not route["launch_groups"]
    assert report["verdict"] == "PRUNED_TO_GLOBAL"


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
    assert report["verdict"] == "PRUNED_TO_GLOBAL"
    assert sampled_grid._groups(panels[:4], predictions, task, None, None)[
        "uniform_routing"]["reason"] == "insufficient_support"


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
