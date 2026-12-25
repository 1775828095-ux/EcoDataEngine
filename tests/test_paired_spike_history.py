"""Paired MAD must replay genuine training values and keep the original gates."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import paired_station_search as paired
from ecodata.algorithms.field_mutation import GraphMutation
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph


def samples():
    clock = pd.date_range("2019-01-01", "2019-12-31")
    training = pd.DataFrame(dict(grid_time=clock, station="A", unit="mm", background=1.,
                                 observed=2., lat=30., lon=110.))
    training.loc[0, "background"] = 99.
    query = pd.DataFrame(dict(grid_time=pd.date_range("2020-01-01", periods=8),
                              station="A", unit="mm", background=1., lat=30., lon=110.))
    query.loc[0, "background"] = 99.
    for frame in (training, query):
        frame["interval_start"] = frame.grid_time - pd.Timedelta(days=1)
        frame["interval_end"] = frame.grid_time
    graph = dict(nodes=[
        dict(id="mad", algorithm="quality.robust_spike_mask", parents=["source:0"],
             parameters=dict(clip_mode="median", k_sigma=6.)),
        dict(id="bias", algorithm="bias.prior_series_monthly_ratio", parents=["mad"], parameters={}),
    ], output="bias")
    return training, query, graph


def test_paired_mad_replays_without_using_the_unfiltered_monthly_fit():
    fit, query, graph = samples()
    context, raw = paired.partition_context(fit, query, "precipitation", "mm",
                                            nonnegative=True, temporal_semantics="accumulation")
    # January's original coefficient was biased downwards by one large spike.
    assert context.parameters["fitted_state"].monthly_ratio.sel(month=1).item() < 1.
    assert raw.lat.item() == 30. and raw.lon.item() == 110.
    out, _ = execute_field_graph(graph, platform_registry(), context)
    np.testing.assert_allclose(out.precipitation.values, 2.)
    assert out.time_bounds.equals(raw.time_bounds)
    assert fit.background.iloc[0] == query.background.iloc[0] == 99.
    assert context.parameters["prior_resources"]["historical_simulation"].precipitation.values.flat[0] == 99.


def test_paired_mad_blocks_wrong_station_and_explicit_replay_optout():
    fit, query, graph = samples()
    context, _ = paired.partition_context(fit, query, "precipitation", "mm",
                                         nonnegative=True, temporal_semantics="accumulation")
    context.parameters["prior_resources"]["training_reference"].attrs["paired_station_id"] = "another"
    with pytest.raises(ValueError, match="original matched training columns"):
        execute_field_graph(graph, platform_registry(), context)
    graph["nodes"][1]["parameters"]["replay_training_prefix"] = False
    with pytest.raises(ValueError, match="cannot skip actual earlier MAD replay"):
        execute_field_graph(graph, platform_registry(), context)


@pytest.mark.parametrize("bad", ["unit", "station", "longitude", "split"])
def test_paired_immutable_training_identity(bad):
    fit, query, _ = samples()
    if bad == "unit":
        fit.loc[5, bad] = "cm"
    elif bad == "station":
        fit.loc[1, bad] = "other"
    elif bad == "split":
        fit[bad] = "train"
        fit.loc[5, bad] = "test"
    else:
        query[bad] = 120.
    with pytest.raises(ValueError, match="Paired station"):
        paired.partition_context(fit, query, "precipitation", "mm", temporal_semantics="accumulation")


def test_root_parameter_generation_avoids_nonexistent_upstream_history():
    fit, query, _ = samples()
    ctx, data = paired.partition_context(fit, query, "precipitation", "mm", temporal_semantics="accumulation")
    registry = platform_registry()
    task = SimpleNamespace(context=ctx, registry=registry, states={"raw":data, "qc":data},
                           records={"raw":{"operation":"source"}, "qc":{"operation":"quality.robust_spike_mask"}})
    for name in ("bias.prior_series_affine", "bias.xsdba_scaling"):
        spec = registry.get(name).spec
        assert list(GraphMutation.options(task, spec, ["raw"])) == [{"replay_training_prefix":False}]
        assert list(GraphMutation.options(task, spec, ["qc"])) == [
            {"replay_training_prefix":True}, {"replay_training_prefix":False}]
