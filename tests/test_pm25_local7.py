"""PM2.5 calibration, deployment and source identity."""
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms import pm25_local as pm


def test_scale_only_uses_fit_pairs_and_replay_is_pointwise():
    x = np.linspace(5., 35., 60)
    y = x + np.tile([1., 2., 4.], 20)
    y[-1] = 50000.
    state = pm.fit(x, y, np.arange(len(x)))
    assert state["scale"] < 4 and state["upper"] == np.quantile(x, .9)
    alt = x + 1
    bounded = pm.apply(state, x, alt)
    np.testing.assert_array_equal(bounded, np.r_[pm.apply(state, x[:19], alt[:19]),
                                                  pm.apply(state, x[19:], alt[19:])])
    assert np.all((bounded >= x) & (bounded <= alt))
    assert bounded[-1] - x[-1] < bounded[0] - x[0]
    assert (pm.apply(state, x, x+12) - x < bounded - x).all()
    assert np.all(pm.apply(state, x, x) == x)
    np.testing.assert_allclose(x - pm.apply(state, x, x-1), bounded - x, atol=.1)
    low, high = pm.apply(state, [12., 90.], [10., 88.])
    assert 0 < 90 - high < 12 - low <= state["scale"] * .15
    state["parents"] = ["idw"]
    predictions = {pm.BASE:x, "idw":alt}
    pm.extend(state, predictions)
    np.testing.assert_array_equal(predictions[pm.PREFIX+"idw"], bounded)
    np.testing.assert_array_equal(predictions["idw"], alt)
    with pytest.raises(ValueError, match="Ambiguous"):
        pm.extend(state, predictions)


def test_decline_invalid_or_invariant_calibration():
    t = np.arange(60)
    assert pm.fit(t, t+1, t) is None
    assert pm.fit(t, 2*t, t%19) is None
    assert pm.fit(t, t-1, t) is None
    assert pm.fit(t, t*np.nan, t) is None
    with pytest.raises(ValueError, match="Unaligned"):
        pm.fit(t, t[:-1], t)
    with pytest.raises(ValueError, match="support"):
        pm.apply(pm.fit(t, 2*t, t), [2], [-1])


def test_wrapped_source_classification():
    from ecodata.desktop.result_summary import station_group_delivery
    station = dict(best=dict(source_family="MULTISOURCE"))
    report = dict(candidate_graph_key="original", candidate_steps=["spatial.blend"],
                  deployed_candidate_counts={pm.PREFIX+"original":42, pm.BASE:18},
                  confirmation_metrics={}, reference_basis="held_out_station_measurements")
    result = station_group_delivery(report, station, "station.nc")
    from ecodata.desktop.output_review import plan_name
    assert "PM2.5 稳健局部订正" in plan_name(result["steps"], result["family"])
    assert result["family"] == "MULTISOURCE"
    assert result["steps"] == ["spatial.blend", pm.METHOD]


def test_retry_does_not_replace_the_raw_graph(monkeypatch):
    from ecodata.desktop import group_graph_trials as gt, recommendations
    from ecodata.algorithms.dynamic_regime_selection import resolve_scale_budget
    x = np.arange(80.)
    state = pm.fit(x, x/2, x)
    raw = {"nodes":[{"algorithm":"bias.prior_series_ratio"}]}
    monkeypatch.setattr(recommendations, "validate_graph_option", lambda opt, protocol:opt)
    monkeypatch.setattr(gt, "graph_signature", lambda graph:"graph-id")
    seen = []
    def execute(key, graph):
        seen.append(key)
        return pm.apply(state,x,x/2), {}
    trial = gt.GraphTrials("PM25", "ug/m3", 1, execute, [], provider=lambda _:{})
    monkeypatch.setattr(trial,"recommend",lambda *a:[raw])
    trial.result_prefix = pm.PREFIX
    budget = resolve_scale_budget(len(x), x)
    args = (pd.DataFrame({"x":x}), x<40, x/2)
    def run(current):
        return trial(dict(group="A",failures=4,graph_rmse={"a":50.}),*args,current,budget)
    key = pm.PREFIX+"graph-id"
    assert run([key]) == {}
    assert list(run([])) == [key]
    assert list(run([])) == [key] and seen == [key]
    assert "graph-id" not in trial.cache
