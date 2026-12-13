"""A canonical native station interval_total may be summed, never translated into fictitious time."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle

V = "precipitation"
MEDIAN = "baseline.temporal_hour_median"
SEM = "temporal.semantic_resample"
STATION = "bridge.station_series"


def native(start, precipitation, measured=False):
    dates = pd.date_range(start, periods=len(precipitation), freq="h")
    role = "measured" if measured else "model_estimate"
    ds = xr.Dataset({V: ("time", precipitation, dict(units="mm", temporal_semantics="accumulation",
                     physical_variable="precipitation_amount", physical_definition="UTC hourly summed precipitation depth",
                     spatial_semantics="point", data_kind="continuous", source_role=role, time_basis="UTC")),
                     "time_bounds": (("time", "bounds"), np.column_stack([dates.values, (dates + pd.Timedelta(hours=1)).values]))},
                    coords=dict(time=dates, lat=31.3, lon=110.4),
                    attrs=dict(crs="EPSG:4326", source_role=role, time_basis="UTC", station_id="one-surveyed-location",
                               source_id="fixed-earlier-gauge" if measured else "model"))
    ds.time.attrs.update(bounds="time_bounds", time_basis="UTC")
    ds.time.encoding["units"] = ds.time_bounds.encoding["units"] = "hours since 2024-01-01"
    if measured:
        ds.attrs.update(split="train", ecodata_resource_role="training_reference", ecodata_resource_for="model",
                        ecodata_resource_variable=V, ecodata_resource_provenance="measured")
    return ds


def node(i, algorithm, parent, **p):
    return dict(id=i, algorithm=algorithm, parents=[parent], parameters=p)


def test_hourly_retained_model_recovery_and_exact_24_hour_sums_keep_modeled_provenance():
    numbers = np.full(3 * 24, 1.4)
    numbers[11] = np.nan
    app = native("2025-01-01", numbers)
    obs = native("2024-12-20", np.full(60, 0.6), True)
    c = AlgorithmContext((EcoDataBundle(app),), V, "continuous", model_constraints={"output_unit": "mm/day"},
            parameters=dict(allow_training=True, verified_station_target=station_target_from_dataset(obs, V),
                            prior_resources={"training_reference": obs}))
    nodes = [node("loc", STATION, "source:0", series_kind="hourly"),
             node("median", MEDIAN, "loc"),
             node("sum", SEM, "median", target_time_frequency="1D"),
             node("daily", STATION, "sum", series_kind="daily_precipitation")]
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    verified = pipe.run_graph(c, dict(nodes=nodes, output="daily"), allow_method_replanning=False).data.dataset
    assert verified[V].attrs["units"] == "mm/day" and verified[V].attrs["source_role"] == "model_estimate"
    np.testing.assert_allclose(verified[V].values.ravel(), [23*1.4 + .6, 24*1.4, 24*1.4])
    np.testing.assert_array_equal(verified[V+"__recovered"].values.ravel(), [1, 0, 0])
    np.testing.assert_array_equal(verified.time_bounds.values[:, 1] - verified.time_bounds.values[:, 0],
                                  [np.timedelta64(1, "D")] * 3)
    with xr.open_dataset(BytesIO(verified.to_netcdf())) as back:
        np.testing.assert_array_equal(back[V+"__recovered"], verified[V+"__recovered"])
    assert verified[V].notnull().all()
    with pytest.raises(ValueError, match="没有缺口"):
        pipe.run_graph(c, dict(nodes=nodes + [node("unused", "reconstruction.daily_nearest", "daily")], output="unused"),
                       allow_method_replanning=False)


def test_plain_interval_alias_or_persisted_stage_labels_are_not_live_verified_hour_median():
    app = native("2025-01-01", np.linspace(0.0, 4.0, 72))
    app[V].attrs["temporal_semantics"] = "interval_total"
    app.attrs["algorithm"] = MEDIAN
    target = station_target_from_dataset(native("2024-12-01", np.ones(24), True), V)
    c = AlgorithmContext((EcoDataBundle(app),), V, "continuous",
                         parameters=dict(verified_station_target=target, target_time_frequency="1D"))
    check = platform_registry().get(SEM).compatibility(c)
    assert not check.eligible and "Unsupported temporal semantics" in str(check.reasons)
