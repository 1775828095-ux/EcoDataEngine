"""MetPy may preserve an independently proved station UTC epoch, not a geometry label."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle

VAR = "temperature"
STAMP = np.datetime64("2024-03-14T09:00:00", "ns")
METPY = "station.metpy_natural_neighbor"
RASTER = "raster_task.spatial.bilinear"


def context(*, target_stamp=STAMP, trusted_observation_clock=True):
    time = xr.DataArray(target_stamp, attrs={"timezone": "UTC"})
    attrs = dict(units="K", physical_variable="air_temperature", data_kind="continuous",
                 spatial_semantics="grid_estimate", temporal_semantics="instantaneous")
    geo = dict(crs="EPSG:4326", time_basis="UTC")
    source = xr.Dataset({VAR: (("lat","lon"),np.full((4,4),301.0),attrs)},
                coords=dict(lat=[31.,31.4,31.8,32.2],lon=[-105.,-104.6,-104.2,-103.8],time=time), attrs=geo)
    target = xr.Dataset(coords=dict(lat=[31.23,31.56,31.88],lon=[-104.78,-104.48,-104.19],time=time), attrs=geo)
    obs = pd.DataFrame(dict(latitude=[31.07,31.10,32.08,32.11,31.55,31.69],
                      longitude=[-104.98,-103.87,-104.93,-103.86,-104.32,-104.62],
                      value=[285.,286.2,288.8,289.,287.7,287.9],split="train",unit="K",
                      time=pd.to_datetime(["2024-03-14T09:00:00Z"]*6,utc=True)))
    if not trusted_observation_clock:
        obs["time"] = obs.time.dt.tz_localize(None)
    return AlgorithmContext((EcoDataBundle(source),),VAR,"continuous",
        target_lat=(31.27,31.52,31.70,31.83),target_lon=(-104.69,-104.58,-104.34,-104.25),
        observations=obs,model_constraints={"unit":"K"},
        parameters=dict(observation_crs="EPSG:4326",target_grid=target))


def test_matching_measured_epoch_survives_metpy_and_actual_bilinear_regridding():
    registry = platform_registry()
    case = context()
    graph = [METPY, RASTER]
    result = UnifiedAlgorithmPipeline(registry).compose(case, graph, auto_bridge=False)
    field = result.data.dataset[VAR]
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
    assert field.dims == ("lat", "lon") and field.shape == (4,4)
    assert np.isfinite(field).all()
    assert field.time.dims == () and field.time.values == STAMP and field.time.attrs["timezone"] == "UTC"
    assert set(field.attrs).issuperset({"physical_variable","units"})


def test_metpy_rejects_a_confirmed_but_different_target_epoch():
    plugin = platform_registry().get(METPY)
    case = context(target_stamp=STAMP+np.timedelta64(1,"h"))
    assert "explicit grid epoch differ" in "; ".join(plugin.compatibility(case).reasons)
    with pytest.raises(SchemaError,match="explicit grid epoch differ"):
        plugin.run(case)


def test_metpy_never_borrows_a_geometry_timestamp_to_stamp_unknown_observation_time():
    plugin = platform_registry().get(METPY)
    case = context(trusted_observation_clock=False)
    result = plugin.run(case)
    assert np.isfinite(result.data.dataset[VAR]).all()
    assert "time" not in result.data.dataset.coords
    assert result.report["verified_observation_epoch"] is None


def test_paired_metpy_still_uses_only_query_geometry_not_model_values():
    registry = platform_registry()
    source_case = context()
    a,b = registry.get("bridge.grid_to_points"),registry.get("station.metpy_linear")
    settings = dict(points_lat=[31.33,31.57,31.83],points_lon=[-104.67,-104.32,-104.47],paired_target=True)
    case = replace(source_case,parameters=dict(observation_crs="EPSG:4326",**settings))
    points = a.run(case).data
    direct = b.run(replace(case,sources=(points,)))
    different = points.dataset.copy(deep=True)
    different[VAR].values += 70
    other = b.run(replace(case,sources=(EcoDataBundle(different),)))
    xr.testing.assert_identical(direct.data.dataset,other.data.dataset)
    assert direct.report["parent_numeric_values_used"] is False
