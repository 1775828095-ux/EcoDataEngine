"""Deployment must be repeatable after a failed block, without clobbering prior evidence."""
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms import streaming_deployment as sd


@pytest.fixture
def inputs(tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"in{i}.nc"
        data = np.arange(60., dtype="f4").reshape(3, 4, 5) + i * 3
        data[:, 0, 1] += 35
        data[i, 2, 3] = np.nan
        ds = xr.Dataset({"p": (("time", "lat", "lon"), data, dict(
            units="ug/m3", physical_variable="PM10", spatial_semantics="grid_estimate",
            temporal_semantics="instantaneous"))}, coords=dict(time=range(3), lat=range(4), lon=range(5)))
        ds.time.attrs["units"] = "hours since 2019-01-01"
        ds.to_netcdf(path, engine="netcdf4")
        paths.append(path)
    from ecodata.desktop.sampled_grid import _graph
    return paths, _graph(0, False), tmp_path / "out.nc"


def test_retry_after_interruption(inputs):
    paths, graph, output = inputs
    def stop(_):
        raise InterruptedError("cancelled after first block")
    with pytest.raises(InterruptedError):
        sd.stream_frozen_graph(paths, "p", graph, output, block_frames=1, progress=stop)
    assert set(output.parent.iterdir()) == set(paths)
    assert sd.stream_frozen_graph(paths, "p", graph, output)["values_read_back"] == 60


def test_existing_evidence_is_protected(inputs):
    paths, graph, output = inputs
    receipt = output.with_suffix(".receipt.json")
    receipt.write_bytes(b"archived")
    with pytest.raises(ValueError, match="exists"):
        sd.stream_frozen_graph(paths, "p", graph, output)
    assert not output.exists() and receipt.read_bytes() == b"archived"


@pytest.mark.parametrize("attr,value", [("units", "days since 2019-01-01"), ("calendar", "360_day")])
def test_time_labels_alone_do_not_prove_alignment(inputs, attr, value):
    paths, graph, output = inputs
    with sd.netCDF4.Dataset(paths[1], "a") as ds:
        ds["time"].setncattr(attr, value)
    with pytest.raises(ValueError, match="coordinate"):
        sd.stream_frozen_graph(paths, "p", graph, output)
    assert not output.exists()


def test_error_publishing_evidence_does_not_leave_unverified_data(inputs, monkeypatch):
    paths, graph, output = inputs
    publish = sd._publish

    def fail_second(src, dest):
        if dest.suffix == ".json":
            raise OSError("evidence unavailable")
        publish(src, dest)

    monkeypatch.setattr(sd, "_publish", fail_second)
    with pytest.raises(OSError, match="evidence unavailable"):
        sd.stream_frozen_graph(paths, "p", graph, output)
    assert set(output.parent.iterdir()) == set(paths)


@pytest.mark.parametrize("shape", [(1, 1), (12, 9), (3, 16, 9), (3, 1, 5)])
@pytest.mark.parametrize("op", [">", "<=", "<", ">="])
def test_full_slab_matches_pointwise_gradient_without_crossing_time(shape, op):
    from ecodata.algorithms.environment_features import grid_signals
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, evaluate_condition
    import pandas as pd

    rng = np.random.default_rng(71)
    frames = [rng.integers(-8, 8, size=shape).astype(t) for t in ("f4", "f8")]
    frames[0].flat[1::9] = np.nan
    frames[1].flat[3::10] = np.inf
    valid = np.flatnonzero(np.isfinite(frames).all(axis=0))
    tree = RegimeNode(node_id="rule", condition=dict(feature="spatial_gradient", op=op, threshold=5),
                      left=dict(node_id="a", candidate_id="blend"), right=dict(node_id="b", candidate_id="a"))
    reference = pd.DataFrame(grid_signals(*frames, valid, "PM10", "ug/m3"))
    expected = evaluate_condition(reference, tree.condition)
    np.testing.assert_array_equal(sd._gradient_partition(tree, frames)[valid], expected)


def test_fresh_executor_never_uses_or_populates_a_cache_but_keeps_contracts():
    from ecodata.algorithms.dag import Artifact, DAGError, Node, NodeAdapter, NumericalDAGExecutor, Port

    values = iter([Artifact("ok", 3), Artifact("ok", 8), Artifact("wrong", 10)])
    adapter = NodeAdapter({}, {"x": Port("ok")}, lambda *args: {"x": next(values)})
    dag = NumericalDAGExecutor({("a", "run"): adapter}, single_use=True)
    for expected in (3, 8):
        result = dag.run([Node("s", "a")], "s")
        assert result["outputs"]["x"].value == expected
        assert not dag.cache and not result["trace"][0]["cache_hit"]
    with pytest.raises(DAGError):
        dag.run([Node("s", "a")], "s")


@pytest.mark.parametrize("size", [1, 2])
def test_station_time_axis_cannot_become_a_spatial_neighbor(tmp_path, size):
    from ecodata.desktop.sampled_grid import _graph

    paths = []
    for j in (0, 1):
        path = tmp_path / f"station{j}.nc"
        arr = np.array([[0., 0.], [100., 100.]]) + j * 8
        ds = xr.Dataset({"p": (("time", "station"), arr, dict(
            units="ug/m3", physical_variable="PM10", spatial_semantics="grid_estimate",
            temporal_semantics="instantaneous"))}, coords={"time": [0, 1], "station": [0, 1]})
        ds.to_netcdf(path, engine="netcdf4")
        paths.append(path)
    graph = dict(_graph(0, False), environment=dict(variable="PM10", unit="ug/m3"),
                 regime=dict(node_id="s", condition=dict(feature="spatial_gradient", op=">", threshold=25),
                             left=dict(node_id="x", candidate_id="blend"), right=dict(node_id="y", candidate_id="a")),
                 branches={"a": _graph(0, False), "blend": _graph(0, False, .75)})
    with pytest.raises(ValueError, match="two spatial"):
        sd.stream_frozen_graph(paths, "p", graph, tmp_path / "out.nc", block_frames=size)
    assert not (tmp_path / "out.nc").exists()
