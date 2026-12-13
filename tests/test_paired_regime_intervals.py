"""Exercise graph replay with real time bounds and a captured pre-selection pool."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import paired_regimes
from ecodata.algorithms.registered_graph import graph_signature


@pytest.mark.parametrize("semantics", ["mean", "accumulation", "instantaneous"])
def test_interval_regime_candidates_use_training_only(tmp_path, monkeypatch, semantics):
    times = pd.date_range("2020-01-01", periods=48)
    bg = np.arange(1., 49.)
    frame = pd.DataFrame(dict(station="a", grid_time=times, background=bg,
                              latitude=40., longitude=115., observed=bg*2,
                              temporal_semantics=semantics, interval_start=times,
                              interval_end=times+pd.Timedelta(days=1)))
    variable = "precipitation"
    source = tmp_path/"application_input.nc"
    xr.Dataset({variable: ("time", bg[24:], {"units": "mm"})}, coords={"time": times[24:]}).to_netcdf(source)
    protocol = dict(temporal_semantics=semantics, intervals_verified=semantics!="instantaneous",
                    train_times=times[:24], test_times=times[36:])
    station = dict(station="a", paired_protocol=protocol, candidate_frozen_before_confirmation=True,
                   best=dict(key="s0",quality=dict(status="PASS")),candidate_product=source)
    graph = dict(nodes=[dict(id="ratio", algorithm="bias.prior_series_ratio", parents=["source:0"],
                             parameters={})], output="ratio")
    request = dict(variable=variable, unit="mm", temporal_semantics=semantics,
                   recommended_graphs=[dict(graph=graph)], nonnegative=True)
    seen = []
    def capture(features, predictions, obs, days, **kwargs):
        seen.append(predictions[graph_signature(graph)])
        return dict(verdict="PRUNED_TO_GLOBAL")
    monkeypatch.setattr(paired_regimes, "recommend_regime_plan", capture)
    for shift in (0, 100):
        frame.loc[24:, "observed"] += shift
        report, product = paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
        assert product is None and graph_signature(graph) in report["candidate_graphs"]
        np.testing.assert_allclose(seen[-1], bg[24:]*2)
    if semantics != "instantaneous":
        protocol["intervals_verified"] = False
        with pytest.raises(ValueError, match="verified matching time support"):
            paired_regimes.evaluate(frame, station, request, tmp_path, api_key=None)
