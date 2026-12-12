"""A sampled single-station daily fusion keeps UTC support and unknown fill sigma."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.daily_reconstruction import DailyRecovery
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact


def daily(values, source, *, clock="UTC", singleton=False):
    time = np.datetime64("2024-03-10", "ns") + np.arange(len(values)) * np.timedelta64(1, "D")
    location = dict(lat=36.25, lon=108.75)
    sigma = .28 + np.arange(len(values)) * .013 + (.19 if source == "other channel" else 0.)
    ds = xr.Dataset({
        "rain": ("time", np.asarray(values, dtype=float), dict(units="mm/day",
                 physical_variable="precipitation_amount", temporal_semantics="accumulation",
                 spatial_semantics="point", time_basis=clock)),
        "uncertainty": ("time", sigma, dict(units="mm/day", uncertainty_kind="standard_deviation")),
        "time_bounds": (("time", "bounds"), np.column_stack([time, time + np.timedelta64(1, "D")])),
    }, coords=dict(time=time, **location),
        attrs=dict(station_id="a-located-station", crs="EPSG:4326", source_id=source, time_basis=clock))
    ds.time.attrs.update(bounds="time_bounds", time_basis=clock)
    if singleton:
        ds = ds.drop_vars(["lat", "lon"]).assign_coords(lat=[location["lat"]], lon=[location["lon"]])
        for key in ("rain", "uncertainty"):
            ds[key] = (("time", "lat", "lon"), ds[key].values[:, None, None], ds[key].attrs)
    return ds


def ctx(*sources):
    return AlgorithmContext(tuple(EcoDataBundle(ds) for ds in sources), "rain", "continuous")


def test_registered_weighted_precipitation_then_forward_fill_reaches_real_file():
    a = daily([3.2, 5.3, np.nan, np.nan, 8.6, 9.2], "first channel", singleton=True)
    b = daily([2.8, 4.2, np.nan, np.nan, 9.1, 8.8], "other channel")
    nodes = [
        dict(id="first", algorithm="fusion.uncertainty_weighted", parents=["source:0", "source:1"], parameters={}),
        dict(id="second", algorithm="reconstruction.daily_ffill", parents=["first"], parameters={"max_gap_days": 2}),
    ]
    def execute(left):
        return UnifiedAlgorithmPipeline(platform_registry()).run_graph(
            ctx(left, b), dict(nodes=nodes, output="second"), auto_bridge=False)
    result = execute(a)
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
    q = result.data.dataset
    sa, sb = a.uncertainty.values.ravel(), b.uncertainty.values
    f = sa**-2 / (sa**-2 + sb**-2)
    expected = a.rain.values.ravel() * f + b.rain.values * (1 - f)
    expected[2:4] = expected[1]
    expected_sigma = (sa**-2 + sb**-2)**-.5
    expected_sigma[2:4] = np.nan
    (_, payload), _ = artifact(q, "precipitation-station.nc", "rain")
    with xr.open_dataset(BytesIO(payload)) as read:
        np.testing.assert_allclose(read.rain, expected)
        np.testing.assert_allclose(read.uncertainty, expected_sigma, equal_nan=True)
        np.testing.assert_array_equal(read[read.rain.attrs["recovery_mask"]], [0, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(read.time_bounds, a.time_bounds)
        assert read.rain.dims == ("time",) and read.lat.ndim == read.lon.ndim == 0
    shifted = a.copy(deep=True)
    shifted.rain.values[1, 0, 0] += .64
    perturbed = execute(shifted).data.dataset
    np.testing.assert_allclose(perturbed.rain - q.rain, [0, .64*f[1], .64*f[1], .64*f[1], 0, 0])


@pytest.mark.parametrize("singleton", [True, False])
def test_keeps_original_uncertainty_not_outage_or_donor_uncertainty(singleton):
    raw = daily([np.nan, 5.2, np.nan, 1.9, np.nan, np.nan], "a station", singleton=singleton)
    case = replace(ctx(raw), parameters={"max_gap_days": 1})
    result = DailyRecovery("ffill").run(case)
    out = result.data.dataset
    assert result.report["estimated_recovery_uncertainty"] is False
    assert result.report["uncertainty_scope"] == "unchanged_original_values_only"
    assert np.isnan(out.uncertainty.values.ravel()[2])
    np.testing.assert_array_equal(out.uncertainty.values.ravel()[[1, 3]], raw.uncertainty.values.ravel()[[1, 3]])
    assert np.isnan(out.rain.values.ravel()[[0, 4, 5]]).all()


@pytest.mark.parametrize("condition", ["clock", "bounds", "datum", "identity", "coordinate", "mean"])
def test_unverified_time_only_station_support_is_not_promoted(condition):
    ds = daily([1.8, np.nan, 2.5], "a station", clock="local" if condition == "clock" else "UTC")
    if condition == "bounds":
        ds = ds.drop_vars("time_bounds")
    if condition == "datum":
        ds.attrs["crs"] = "EPSG:3857"
    if condition == "identity":
        del ds.attrs["station_id"]
    if condition == "coordinate":
        ds = ds.drop_vars("lon")
    if condition == "mean":
        ds.rain.attrs["spatial_semantics"] = "cell_mean"
    assert not DailyRecovery("ffill").compatibility(ctx(ds)).eligible
