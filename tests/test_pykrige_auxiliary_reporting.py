"""Batch 4 #30: report whether an auxiliary actually changes the computation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

pytest.importorskip("pykrige")


def _fixture(method):
    lat, lon = 30 + .25 * np.arange(6), 110 + .25 * np.arange(6)
    y, x = np.meshgrid(lat, lon, indexing="ij")
    u, v = x - 110, y - 30
    attrs = dict(units="K", data_kind="continuous", physical_variable="air_temperature",
                 physical_definition="near-surface air temperature", temporal_semantics="instantaneous",
                 spatial_semantics="grid_estimate")
    data = xr.Dataset({"temperature": (("lat", "lon"), 281 + 4.9*u + 2.1*v + .9*u*v, attrs)},
                      coords={"lat": lat, "lon": lon}, attrs={"crs": "EPSG:4326", "source_id": "model"})
    aux = data.rename({"temperature": "covariate"}).assign_attrs(source_id="separate-covariate")
    changed = aux.copy(deep=True)
    # Affect the query cells near the outermost grid nodes, not any training station.
    for i, j in ((0, 0), (0, 5), (5, 0), (5, 5)):
        changed["covariate"].values[i,j] += 10
    sl = (slice(1,5),slice(1,5))
    z = 110 + 22*np.arange(16) + 65*np.sin(.72*np.arange(16))
    measured = (283 + 5.25*u + 2.22*v + 1.03*u*v + .11*np.cos(3*u+4*v))[sl].ravel()
    if method == "universal3d":
        measured += .014*z
    obs = pd.DataFrame(dict(station_id=[f"independent-station-{i}" for i in range(16)],
                            longitude=x[sl].ravel(), latitude=y[sl].ravel(), value=measured,
                            unit="K", split="train", z=z))
    original = AlgorithmContext(
        (EcoDataBundle(data),), "temperature", "continuous", target_lat=tuple(lat[::2]+.125),
        target_lon=tuple(lon[::2]+.125), observations=obs, auxiliaries=(aux,),
        model_constraints={"unit": "K"}, parameters=dict(observation_crs="EPSG:4326",
            target_z=[226.,335.], vertical_unit="m", variogram_model="linear"),
    )
    return original, changed


@pytest.mark.parametrize("method", ["universal3d", "universal", "regression"])
def test_pykrige_reports_supplied_auxiliary_separately_from_numeric_use(method):
    context, changed = _fixture(method)
    identifier = f"station.pykrige_{method}"
    graph = {"nodes": [
        dict(id="A", algorithm="spatial.xarray_mean", parents=["source:0"], parameters={}),
        dict(id="B", algorithm=identifier, parents=["A"], parameters={}),
    ], "output": "B"}
    pipeline = UnifiedAlgorithmPipeline(platform_registry())

    def run(ctx):
        result = pipeline.run_graph(ctx, graph, allow_method_replanning=False, auto_bridge=False)
        assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
        step = next(row for row in result.report["trace"] if row["operation"] == identifier)
        return result.data.dataset["temperature"], step["outputs"]["field"]["metadata"]["report"]

    first, first_report = run(context)
    second, second_report = run(replace(context, auxiliaries=(changed,)))
    for report in (first_report, second_report):
        assert report["auxiliary_supplied"] is True
        assert report["auxiliary_used"] is (method != "universal3d")
    if method == "universal3d":
        xr.testing.assert_allclose(first, second, rtol=0., atol=1e-11)
        no_aux, unprovided = run(replace(context, auxiliaries=()))
        assert unprovided["auxiliary_supplied"] is unprovided["auxiliary_used"] is False
        xr.testing.assert_allclose(no_aux, first, rtol=0., atol=1e-11)
    else:
        assert float(np.abs(first - second).max()) > .05
