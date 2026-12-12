"""Ordinary desktop must fit exact earlier hourly rainfall, not borrow a daily ratio."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_resources import _direct_hourly_ratio_method, _fit_direct_station_ratio

V = "precipitation"
A = "bias.prior_series_ratio"
MONTHLY = "bias.prior_series_monthly_ratio"
LINEAR = "baseline.temporal_linear"
NEAREST = "baseline.temporal_nearest"


def make(ds_role, dates, values):
    role = "measured" if ds_role == "training_reference" else "model_estimate"
    intervals = np.column_stack((dates.values, (dates + pd.Timedelta(hours=1)).values))
    out = xr.Dataset({
        V: ("time", values, dict(units="mm", physical_variable="precipitation_amount",
            physical_definition="One-hour UTC precipitation sum", temporal_semantics="accumulation",
            spatial_semantics="point", source_role=role, time_basis="UTC", data_kind="continuous")),
        "time_bounds": (("time", "bounds"), intervals),
    }, coords=dict(time=dates, lat=40.2, lon=-120.4),
        attrs=dict(crs="EPSG:4326", station_id="surveyed-1", source_role=role, time_basis="UTC",
                   source_id="earlier-direct-gauge" if role == "measured" else "independent-model"))
    out.time.attrs.update(time_basis="UTC", bounds="time_bounds")
    out.time.encoding["units"] = out.time_bounds.encoding["units"] = "hours since 2024-01-01"
    if ds_role:
        out.attrs.update(split="train", ecodata_resource_for="independent-model",
                         ecodata_resource_variable=V, ecodata_resource_role=ds_role,
                         ecodata_resource_provenance=role)
    return out


def inputs(monthly=False):
    earlier = pd.date_range("2024-01-01", "2025-01-01", freq="h", inclusive="left") if monthly else pd.date_range(
        "2024-02-01", periods=48, freq="h")
    recent = pd.date_range("2025-03-01", periods=9*24, freq="h")
    values = np.resize(np.array([2., 3., np.nan, 7., 8., 9., 4.]), len(recent))
    # Only one actual NaN is needed to witness B.
    values[3:] = np.nan_to_num(values[3:], nan=2.)
    hx = 2 + np.arange(len(earlier), dtype=float) % 5
    multiplier = 1. + earlier.month.to_numpy() / 10 if monthly else 2.
    return (make(None, recent, values), make("historical_simulation", earlier, hx),
            make("training_reference", earlier, hx * multiplier))


def graph(a, b, root="source:0"):
    return dict(nodes=[dict(id="a", algorithm=a, parents=[root], parameters={}),
                       dict(id="b", algorithm=b, parents=["a"], parameters={})], output="b")


@pytest.mark.parametrize(("a", "b", "factor", "gap"), [(A, LINEAR, 2., 5.), (MONTHLY, NEAREST, 1.3, 3.)])
def test_frozen_desktop_refits_native_hourly_station_ratio_and_b_consumes_it(tmp_path, a, b, factor, gap):
    app, hist, ref = inputs(a == MONTHLY)
    for name, ds in zip(("application", "earlier_model", "earlier_gauge"), (app, hist, ref)):
        ds.to_netcdf(tmp_path / (name + ".nc"))
    scan, _ = Scanner().scan(tmp_path)
    approved = {}
    for i, item in enumerate(scan["rows"], 1):
        j, field = next((j, f) for j, f in enumerate(item["fields"], 1) if f["name"] == V)
        fid = f"D{i}.F{j}"
        approved[fid] = dict(variable_name=V, header=field.get("original_header", V))
        if item["name"] == "application.nc":
            source = fid
    protocol = make_field_workflow_protocol(scan, {"fields": [source]}, {}, approved)
    include_training_resources(scan, protocol, approved)
    row = field_workflow_option(dict(graph=graph(a, b, source)), dict(id="raw-hourly-ratio", field_workflow_protocol=protocol))
    assert not row["resource_bindings"]
    verify(scan, [row])
    assert row["field_trial_passed"], row["field_trials"]
    frozen = next(event["public_executed_graph"] for event in row["field_trials"] if event["status"] == "PASS")
    product, _, report = execute(scan, row, full=True, frozen_graph=frozen)
    assert report["public_executed_graph"] == frozen
    method = "monthly_ratio" if a == MONTHLY else "mean_ratio"
    receipt = report["resources"]["fitted_state"]
    assert receipt["fields"] == [method] and receipt["records"] == len(hist.time)
    assert receipt["source_id"] == ref.attrs["source_id"] and not receipt["used_application_values_for_fitting"]
    with xr.open_dataset(BytesIO(product[1])) as out:
        assert out[V].isel(time=2).item() == pytest.approx(factor * gap)
        assert out[V].isel(time=1).item() == pytest.approx(factor * 3.)
        assert out[V+"__recovered"].sum().item() == 1
        assert out.attrs["source_role"] == "model_estimate"
        np.testing.assert_array_equal(out.time_bounds, app.time_bounds)


@pytest.mark.parametrize(("alteration", "error"), [
    ("same-source", "independent source_id"), ("protected", "split=train"), ("wrong-utc", "UTC"),
    ("recovered-gauge", "Recovered values"), ("recovered-model", "filled model"),
    ("different-location", "coordinates differ|position"), ("overlap", "end before"),
    ("wrong-unit", "units|precipitation totals"), ("unpaired-clock", "paired earlier"),
    ("missing-month", "each UTC month"), ("negative-visible", "nonnegative"),
])
def test_automatic_hourly_ratio_fails_closed_on_invalid_inputs(alteration, error):
    monthly = alteration == "missing-month"
    app, hist, ref = inputs(monthly)
    if alteration == "same-source":
        ref.attrs["source_id"] = hist.attrs["source_id"]
    elif alteration == "protected":
        ref.attrs["split"] = "holdout"
    elif alteration == "wrong-utc":
        app.time.attrs["time_basis"] = "local"
    elif alteration == "recovered-gauge":
        ref[V + "__recovered"] = xr.ones_like(ref[V], dtype="uint8")
    elif alteration == "recovered-model":
        hist[V + "__recovered"] = xr.ones_like(hist[V], dtype="uint8")
    elif alteration == "different-location":
        ref = ref.assign_coords(lat=41.)
    elif alteration in {"overlap", "unpaired-clock"}:
        shift = (app.time[-1].values - ref.time[-1].values if alteration == "overlap" else np.timedelta64(1, "h"))
        ref = ref.assign_coords(time=ref.time.values + shift).assign(
            time_bounds=(ref.time_bounds.dims, ref.time_bounds.values + shift))
    elif alteration == "wrong-unit":
        app[V].attrs["units"] = "mm/day"
    elif monthly:
        ref[V].values[ref.time.dt.month.values == 7] = 0.
    elif alteration == "negative-visible":
        app[V].values[0] = -1.
    with pytest.raises(ValueError, match=error):
        _fit_direct_station_ratio(app, hist, ref, V, pd.Timestamp(app.time.values[0]),
                                  hourly_method="monthly_ratio" if monthly else "ratio")


def test_scope_does_not_extend_to_other_graphs_or_hourly_methods():
    assert _direct_hourly_ratio_method(graph(A, "baseline.temporal_calendar_knn")) == "ratio"
    assert _direct_hourly_ratio_method(graph(MONTHLY, NEAREST)) == "monthly_ratio"
    assert _direct_hourly_ratio_method(graph(MONTHLY, LINEAR)) is None
    assert _direct_hourly_ratio_method(graph(A, "reconstruction.daily_linear")) is None
    assert _direct_hourly_ratio_method(graph(A, LINEAR, root="source:1")) is None

    candidate = graph(A, "baseline.temporal_calendar_knn")
    candidate["nodes"].insert(1, dict(id="edge", algorithm="bridge.station_series",
                                     parents=["a"], parameters={"series_kind": "hourly"}))
    candidate["nodes"][-1]["parents"] = ["edge"]
    assert _direct_hourly_ratio_method(candidate) == "ratio"
    candidate["nodes"][1]["parameters"] = {"series_kind": "daily_precipitation"}
    assert _direct_hourly_ratio_method(candidate) is None
