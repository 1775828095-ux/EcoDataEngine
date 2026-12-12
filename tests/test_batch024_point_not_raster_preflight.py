"""A located hourly estimate may not be reshaped into spatial support."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle


def field():
    v = xr.Dataset({"water": (("lat", "lon"), np.array([[.8, .9], [1.1, 1.2]]),
                             {"units": "m", "physical_variable": "water_surface_height_above_navd88",
                              "temporal_semantics": "instantaneous", "spatial_semantics": "point_estimate"})},
                   coords={"lat": [37.5, 37.7], "lon": [-122.4, -122.2],
                           "time": xr.DataArray(np.datetime64("2025-06-07T11:00"), attrs={"time_basis":"UTC"})},
                   attrs={"crs": "EPSG:4326", "time_basis": "UTC", "source_role": "model_estimate"})
    return v


def test_pchip_rejects_a_faked_1x1_before_any_scipy_but_preserves_actual_2d_grid():
    model = field()
    pchip = platform_registry().get("raster_task.pchip")
    good = AlgorithmContext((EcoDataBundle(model),), "water", "continuous",
                           target_lat=(37.55, 37.62), target_lon=(-122.35, -122.27))
    assert pchip.compatibility(good).eligible
    actual = pchip.run(good).data.dataset
    assert actual.water.dims == ("lat", "lon")
    assert actual.time.values == model.time.values and np.isfinite(actual.water).all()
    bundle = EcoDataBundle(model.isel(lat=[0], lon=[0]))
    checked = pchip.compatibility(replace(good, sources=(bundle,)))
    assert not checked.eligible
    assert "at least two finite increasing real coordinates on each lat/lon raster axis" in checked.reasons[0]


def test_station_affine_distinguishes_a_station_with_scalar_coords_from_real_background():
    p = platform_registry().get("bias.station_affine")
    loc = field().isel(lat=0, lon=0)
    c = AlgorithmContext((EcoDataBundle(loc),), "water", "continuous")
    observed = p.compatibility(c)
    assert not observed.eligible
    assert "separate lat/lon raster axes" in observed.reasons[0]
    hours = loc.drop_vars("time").expand_dims(time=np.datetime64("2025-06-07T11:00") + np.arange(3)*np.timedelta64(1,"h"))
    observed = p.compatibility(replace(c, sources=(EcoDataBundle(hours),)))
    assert not observed.eligible and "located station time series" in observed.reasons[0]
