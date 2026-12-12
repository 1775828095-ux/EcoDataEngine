"""Two actual twelve-hour precipitation amounts form one day at the same site."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


def test_native_halfday_model_amounts_anchor_daily_nearest_at_the_same_site():
    t = pd.date_range("2025-01-01", periods=8, freq="12h")
    source = xr.Dataset(
        {"rain": ("time", [1., 2., np.nan, np.nan, 4., 5., 6., 7.], dict(
            units="mm", physical_variable="precipitation_amount", temporal_semantics="accumulation",
            spatial_semantics="point", data_kind="continuous", source_role="model_estimate", time_basis="UTC")),
         "time_bounds": (("time", "bounds"), np.c_[t.values, (t + pd.Timedelta("12h")).values])},
        coords=dict(time=t, lat=34.41, lon=-119.88),
        attrs=dict(crs="EPSG:4326", source_role="model_estimate", time_basis="UTC", source_id="native-halfday-model",
                   station_id="approved-survey"))
    source.time.attrs.update(time_basis="UTC", bounds="time_bounds")
    source.time.encoding["units"] = source.time_bounds.encoding["units"] = "hours since 2025-01-01"
    context = AlgorithmContext((EcoDataBundle(source),), "rain", "continuous",
        parameters=dict(verified_station_target=dict(entity_id="approved-survey", crs="EPSG:4326",
                   lat=34.41, lon=-119.88, source_id="survey-geometry")))
    graph = dict(nodes=[
        dict(id="a", algorithm="temporal.semantic_resample", parents=["source:0"], parameters={"target_time_frequency":"1D"}),
        dict(id="loc", algorithm="bridge.station_series", parents=["a"], parameters={"series_kind":"daily_precipitation"}),
        dict(id="b", algorithm="reconstruction.daily_nearest", parents=["loc"], parameters={}),
    ], output="b")
    p = UnifiedAlgorithmPipeline(platform_registry())
    def run(c):
        return p.run_graph(c, graph, allow_method_replanning=False).data.dataset
    out = run(context)
    np.testing.assert_array_equal(out.rain.values.ravel(), [3., 3., 9., 13.])
    np.testing.assert_array_equal(out.rain__recovered.values.ravel(), [0, 1, 0, 0])
    np.testing.assert_array_equal(out.time_bounds.values[:, 1] - out.time_bounds.values[:, 0],
                                  np.repeat(np.timedelta64(1, "D"), 4))
    assert out.rain.attrs["source_role"] == "model_estimate"
    with xr.open_dataset(BytesIO(out.to_netcdf())) as back:
        np.testing.assert_array_equal(back.rain, out.rain)
        np.testing.assert_array_equal(back.time_bounds, out.time_bounds)
    wrong = source.copy(deep=True)
    wrong.time_bounds.values[2, 1] -= np.timedelta64(1, "h")
    with pytest.raises(ValueError, match="interval|bounds"):
        run(replace(context, sources=(EcoDataBundle(wrong),)))
