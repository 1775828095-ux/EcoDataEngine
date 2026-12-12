from dataclasses import replace
from io import BytesIO

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_scalar_time_spatial_support import STAMP, snapshot


def test_grid_sampling_preserves_actual_scalar_utc_and_qualified_interval():
    source = snapshot().assign_attrs(source_role="model_estimate")
    plugin = platform_registry().get("bridge.grid_to_points")
    c = AlgorithmContext((EcoDataBundle(source),), "temperature", "continuous", parameters={
        "points_lat": [31.40, 32.05], "points_lon": [-105.35, -104.40], "method": "linear"
    })
    def run(v):
        return plugin.run(replace(c, sources=(EcoDataBundle(v),))).data.dataset
    out = run(source)
    expect = source.temperature.interp(lat=xr.DataArray(c.parameters["points_lat"], dims="point"),
                                      lon=xr.DataArray(c.parameters["points_lon"], dims="point"))
    np.testing.assert_allclose(out.temperature, expect)
    assert out.temperature.dims == ("point",) and out.time.dims == () and out.time.values == STAMP
    assert out.time.attrs["timezone"] == "UTC" and out.time.attrs["bounds"] == "time_bounds"
    assert out.temperature.attrs["spatial_semantics"] == "point_estimate"
    assert out.attrs["source_role"] == "model_estimate"
    xr.testing.assert_identical(out.time_bounds, source.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reopened:
        xr.testing.assert_equal(reopened.temperature, out.temperature)
        xr.testing.assert_equal(reopened.time_bounds, source.time_bounds)
    bad = source.copy(deep=True)
    bad.time_bounds.values[:] += np.timedelta64(2, "h")
    for inp in (source.drop_vars("time_bounds"), bad):
        no_bounds = run(inp)
        assert no_bounds.time.values == STAMP
        assert "time_bounds" not in no_bounds and "bounds" not in no_bounds.time.attrs
    unknown = run(source.drop_vars(["time", "time_bounds"]))
    assert "time" not in unknown and "time_bounds" not in unknown
