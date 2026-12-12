"""One true station cannot become a regional raster by adding singleton axes."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_temporal import RasterTimeInterpolation
from ecodata.core.schemas import EcoDataBundle


def test_single_station_is_not_a_raster_for_legacy_raster_linear():
    time = pd.date_range("2025-04-01", periods=4, freq="D")
    field = xr.Dataset({"rain": (("time", "lat", "lon"), np.ones((4, 1, 1)),
                            dict(units="mm/day", spatial_semantics="point", temporal_semantics="accumulation"))},
              coords=dict(time=time, lat=[31.], lon=[110.]), attrs=dict(crs="EPSG:4326", time_basis="UTC"))
    c = AlgorithmContext((EcoDataBundle(field),), "rain", "continuous",
                         parameters={"raster_target_times": ["2025-04-02T00:00"]})
    k = RasterTimeInterpolation("linear")
    result = k.compatibility(c)
    assert not result.eligible and any("single located station" in r for r in result.reasons)
    with pytest.raises(ValueError, match="single located station"):
        k.run(c)
