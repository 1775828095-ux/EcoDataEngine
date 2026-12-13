"""IDW keeps its geometry-only behavior without accepting proved clock conflicts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


def test_legacy_idw_rejects_only_a_conflict_between_explicit_single_utc_clocks():
    t = pd.Timestamp("2025-06-15T12:20:00")
    ds = xr.Dataset(
        {"temperature": (("time", "lat", "lon"), np.array([[[279., 281.], [282., 285.]]]), {"units": "K"})},
        coords={"time": xr.DataArray([t], dims="time", attrs={"time_basis": "UTC"}),
                "lat": [30., 31.], "lon": [110., 111.]},
        attrs={"source_id": "separate-numerical-background", "crs": "EPSG:4326"},
    )
    obs = pd.DataFrame(dict(latitude=[30., 30., 31., 31.],longitude=[110.,111.,110.,111.],
                            value=[284., 287., 288., 289.],unit="K",split="train",time=t))
    obs.attrs.update(source_id="independent-measured-stations", time_basis="UTC",
                     temporal_semantics="instantaneous")
    ctx = AlgorithmContext(
        (EcoDataBundle(ds),), "temperature", "continuous", observations=obs,
        model_constraints={"unit": "K"}, parameters={"observation_crs": "EPSG:4326"},
    )
    graph = {"nodes": [dict(id="B",algorithm="fusion.idw",parents=["source:0"],parameters={})], "output":"B"}
    registry = platform_registry()
    pipeline = UnifiedAlgorithmPipeline(registry)

    def run(one):
        return pipeline.run_graph(one, graph, auto_bridge=False, allow_method_replanning=False).data.dataset

    same = run(ctx)
    np.testing.assert_allclose(same.temperature.values, [[284.,287.],[288.,289.]], atol=1e-12)
    np.testing.assert_array_equal(same.lat, ds.lat)
    np.testing.assert_array_equal(same.lon, ds.lon)
    assert "time" not in same.temperature.coords  # a copied dimension is not a verified output epoch
    changed_model = ds.assign(temperature=(ds.temperature+30).assign_attrs(ds.temperature.attrs))
    xr.testing.assert_identical(run(replace(ctx,sources=(EcoDataBundle(changed_model),))).temperature, same.temperature)

    wrong = obs.copy()
    wrong["time"] += pd.Timedelta(hours=1)
    different = replace(ctx, observations=wrong)
    with pytest.raises(DAGError, match="IDW observations and explicit grid epoch differ"):
        run(different)
    explicit_grid_opts = replace(different,target_lat=(30.,31.),target_lon=(110.,111.))
    with pytest.raises(DAGError, match="IDW observations and explicit grid epoch differ"):
        run(explicit_grid_opts)

    legacy_obs = wrong.copy()
    legacy_obs.attrs.pop("time_basis")
    xr.testing.assert_identical(run(replace(ctx,observations=legacy_obs)).temperature,same.temperature)
    no_geometry_epoch = ds.copy(deep=True)
    no_geometry_epoch.time.attrs.clear()
    xr.testing.assert_identical(run(replace(different,sources=(EcoDataBundle(no_geometry_epoch),))).temperature,same.temperature)
    xr.testing.assert_identical(run(replace(ctx,observations=obs.drop(columns=["time"]))).temperature,same.temperature)
