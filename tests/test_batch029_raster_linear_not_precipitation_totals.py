"""A calendar label isn't equivalent to a new precipitation accumulation interval."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_temporal import RasterTimeInterpolation
from ecodata.core.schemas import EcoDataBundle


def real_support(physical, semantics, bounded):
    t = pd.date_range("2025-02-08T12:00", periods=3, freq="D")
    values = np.arange(12, dtype=float).reshape(3, 2, 2) + 1
    d = xr.Dataset({"v": (("time", "lat", "lon"), values, dict(
        units="mm" if physical == "precipitation_amount" else "K", spatial_semantics="grid_estimate",
        physical_variable=physical, temporal_semantics=semantics, time_basis="UTC", data_kind="continuous"))},
        coords=dict(time=t, lat=[34.375, 34.625], lon=[-120.125, -119.875]),
        attrs=dict(crs="EPSG:4326", time_basis="UTC"))
    d.time.attrs["time_basis"] = "UTC"
    if bounded:
        d["time_bounds"] = (("time", "bounds"), np.column_stack(((t - pd.Timedelta(days=1)).values, t.values)))
        d.time.attrs["bounds"] = "time_bounds"
    return d


def test_regional_precipitation_total_cannot_be_linearly_moved_to_a_new_instant():
    data = real_support("precipitation_amount", "accumulation", True)
    c = AlgorithmContext((EcoDataBundle(data),), "v", "continuous",
                         parameters={"raster_target_times": ["2025-02-09T18:00"]})
    r = RasterTimeInterpolation("linear")
    assert not r.compatibility(c).eligible
    with pytest.raises(ValueError, match="precipitation accumulation is a UTC interval total"):
        r.run(c)


def test_known_precipitation_interval_selection_and_native_instantaneous_temperatures_still_work():
    data = real_support("precipitation_amount", "accumulation", True)
    c = AlgorithmContext((EcoDataBundle(data),), "v", "continuous",
                         parameters={"raster_target_times": ["2025-02-09T12:00"]})
    out = RasterTimeInterpolation("nearest").run(c).data.dataset
    np.testing.assert_array_equal(out.v.values, data.v.isel(time=[1]).values)
    np.testing.assert_array_equal(out.time_bounds.values, data.time_bounds.isel(time=[1]).values)
    temp = real_support("air_temperature", "instantaneous", False)
    c = AlgorithmContext((EcoDataBundle(temp),), "v", "continuous",
                         parameters={"raster_target_times": ["2025-02-08T18:00"]})
    actual = RasterTimeInterpolation("linear").run(c).data.dataset
    np.testing.assert_allclose(actual.v.isel(time=0), .75 * temp.v.isel(time=0) + .25 * temp.v.isel(time=1))
