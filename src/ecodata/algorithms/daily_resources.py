"""Restore complete daily windows from authoritative clocks and original values."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS
from pyproj.exceptions import CRSError

from ecodata.core.exceptions import SchemaError

CPC_PRODUCT = "NOAA CPC CONUS RT. Reported daily labels; accumulation ends at 12 UTC."
CPC_CLOCK = "CPC reporting-day calendar, numeric 00:00 denotes 12:00 UTC"
DAY = pd.Timedelta(days=1)
HELD_OUT = {"test", "final_test", "holdout", "validation", "independent_validation"}


def is_native_cpc(attrs):
    return attrs.get("source") == CPC_PRODUCT


def _bounds(ds):
    if "time_bounds" not in ds:
        return None
    times = ds.time.values
    bounds = ds.time_bounds.values
    if (ds.time_bounds.dims[:1] != ("time",) or bounds.shape != (len(times), 2)
            or bounds.dtype.kind != "M" or np.isnat(bounds).any()
            or not np.all(bounds[:, 1] - bounds[:, 0] == np.timedelta64(1, "D"))
            or not any(np.array_equal(times, bounds[:, index]) for index in (0, 1))):
        raise SchemaError("Daily time bounds conflict with the input dates")
    return pd.DatetimeIndex(bounds[:, 0])


def _labels(ds):
    times = pd.DatetimeIndex(ds.time.values)
    if not len(times) or times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise SchemaError("Daily input dates must be valid, unique and ordered")
    return times


def _bounded(ds, timestamps):
    starts = pd.DatetimeIndex(timestamps)
    bounded = ds.assign_coords(time=starts)
    bounded["time_bounds"] = (("time", "bounds"), np.stack([starts.values, (starts + DAY).values], axis=1))
    bounded.time.attrs["bounds"] = "time_bounds"
    return bounded


def _field_match(archive, parent, variable):
    observed, original = archive[variable], parent[variable]
    for attrs in (archive.attrs, observed.attrs):
        if str(attrs.get("split", "")).casefold() in HELD_OUT:
            raise SchemaError("Held-out values cannot be used to fill an application window")
    if (set(observed.dims) != set(original.dims) or observed.attrs.get("units") != original.attrs.get("units")
            or any(observed.attrs.get(attr, archive.attrs.get(attr)) != original.attrs.get(attr, parent.attrs.get(attr))
                   for attr in ("physical_variable", "spatial_semantics"))
            or not original.attrs.get("physical_variable") or not original.attrs.get("units")):
        raise SchemaError("Original daily field must have the same units, physical variable, support and dimensions")
    meaning = [field.attrs.get("temporal_semantics", dataset.attrs.get("temporal_semantics"))
               for field, dataset in ((observed, archive), (original, parent))]
    meaning = ["interval_total" if tag == "accumulation" and is_native_cpc(dataset.attrs) else tag
               for tag, dataset in zip(meaning, (archive, parent))]
    if meaning[0] != meaning[1] or meaning[0] not in {"interval_total", "interval_mean"}:
        raise SchemaError("Original daily field must have the same interval meaning")
    if not archive.attrs.get("crs") or not parent.attrs.get("crs") or (
            CRS.from_user_input(archive.attrs["crs"]) != CRS.from_user_input(parent.attrs["crs"])):
        raise SchemaError("Original daily field has a different or missing CRS")
    coords = {name: value for name, value in original.coords.items() if "time" not in value.dims and name != "time"}
    axes = {dim: original[dim] for dim in original.dims if dim != "time" and dim in coords}
    if set(axes) != set(original.dims) - {"time"}:
        raise SchemaError("Every spatial or vertical dimension needs explicit coordinates")
    observed = observed.sel(axes)
    if any(name not in observed.coords or not observed[name].variable.equals(coord.variable)
           for name, coord in coords.items()):
        raise SchemaError("Original daily field does not match the exact grid or station coordinates")
    return observed.transpose(*original.dims)


@contextmanager
def _open(candidate):
    path = getattr(candidate.upload, "path", None)
    with xr.open_dataset(path if path else BytesIO(candidate.read())) as ds:
        yield ds


def _archive_window(candidate, parent, variable, expected, clock, starts, raw_labels):
    with _open(candidate) as ds:
        if is_native_cpc(ds.attrs) and clock == CPC_CLOCK and ds.attrs.get("time_basis") in (None, "", clock):
            archive_starts = _bounds(ds)
            if archive_starts is None:
                archive_starts = _labels(ds) - DAY
        elif ds.attrs.get("time_basis") == clock:
            archive_starts = _bounds(ds)
            if archive_starts is None:
                raise SchemaError("Declared daily archive requires explicit daily time bounds")
        else:
            raise SchemaError("Daily archive does not establish the requested time basis")
        if not archive_starts.is_unique or not archive_starts.is_monotonic_increasing:
            raise SchemaError("Original daily archive has invalid or duplicate time bounds")
        existing_dates = (starts,) if starts is not None else (raw_labels, raw_labels - DAY)
        windows = expected.union(existing_dates[0])
        if len(existing_dates) == 2:
            windows = windows.union(existing_dates[1])
        # Only read the requested dates and grid portion, even for a large archive.
        covered = archive_starts.intersection(windows)
        block = ds.isel(time=archive_starts.get_indexer(covered)).assign_coords(time=covered)
        archived = _field_match(block, parent, variable)
        if not expected.isin(covered).all():
            raise SchemaError("Original daily archive does not contain all requested dates")
        matches = []
        for labels in existing_dates:
            overlap = labels.intersection(expected)
            if len(overlap) < (1 if starts is not None else 2):
                continue
            actual = parent[variable].isel(time=labels.get_indexer(overlap)).values
            original = archived.sel(time=overlap).values
            if np.isfinite(actual).all() and np.array_equal(original, actual):
                matches.append(labels)
        if len(matches) != 1:
            raise SchemaError("Retained values do not uniquely match the archive on the requested time and grid")
        matched, = matches
        missing = expected.difference(matched)
        supplemental = archived.sel(time=missing).load()
        if not np.isfinite(supplemental.values).all():
            raise SchemaError("Original daily archive contains missing or invalid values on required days")
        digest = sha256(supplemental.values.tobytes()).hexdigest()
        return matched, supplemental, missing, dict(candidate.receipt, status="ACQUIRED",
            restored_dates=[day.isoformat() for day in missing], matched_retained_dates=len(matched.intersection(expected)),
            restored_values_sha256=digest)


def resolve_daily_window(context, *, record_use=False):
    """Prepare only an APE-requested period. Reject conflicting or ambiguous evidence."""
    from .uploaded_resources import daily_archives, record_daily_archive

    if context.parameters.get("ape_complete_periods") is not True:
        raise SchemaError("Daily resource recovery requires full-period quality checks")
    window = context.parameters["ape_daily_window"]
    start, end = (pd.Timestamp(window[key]) for key in ("start", "end"))
    clock = window["clock"]
    if not clock or not 0 < (end - start) / DAY <= 3660 or (end - start) % DAY:
        raise SchemaError("Invalid or oversized declared daily recovery window")
    expected = pd.date_range(start, end - DAY, freq="D")
    bundle = context.sources[0]
    parent, variable = bundle.dataset, context.variable
    raw_labels = _labels(parent)
    starts = _bounds(parent)
    declared = parent.attrs.get("time_basis")
    if declared and declared != clock:
        raise SchemaError("Source time basis conflicts with the requested daily window")
    restored_clock = not declared
    basis_from_header = (is_native_cpc(parent.attrs) and clock == CPC_CLOCK and starts is not None
                         and starts.equals(starts.normalize()))
    resources = dict(context.parameters.get("resource_preparation", {}))
    supplemental = None
    missing = expected.difference(starts) if starts is not None else expected
    if len(missing) or not (declared or basis_from_header):
        receipts = []
        accepted = None
        try:
            for candidate in daily_archives(context.parameters, parent.attrs.get("source_id"), variable,
                                            native_product=parent.attrs.get("source") if is_native_cpc(parent.attrs) else None,
                                            rejected=receipts):
                try:
                    result = _archive_window(candidate, parent, variable, expected, clock, starts, raw_labels)
                except (SchemaError, OSError, ValueError, TypeError, KeyError, CRSError) as error:
                    receipts.append(f"{candidate.upload.name}: {error}")
                    continue
                if accepted is None:
                    accepted = result
                elif (not result[0].equals(accepted[0])
                      or not np.array_equal(result[1].values, accepted[1].values)):
                    raise SchemaError("Overlapping original daily archives disagree on restored data or clock")
        except (OSError, ValueError) as error:
            receipts.append(str(error))
        if accepted is not None:
            starts, supplemental, missing, receipt = accepted
            resources["daily_archive"] = receipt
        if supplemental is None:
            requires = []
            if not (declared or basis_from_header):
                requires.append("credible time basis with labelled daily accumulation intervals")
            if len(missing):
                requires.append("original daily archive for " + ", ".join(str(day.date()) for day in missing[:8]))
            raise SchemaError("Missing required daily resources: " + "; ".join(requires + receipts))
    if restored_clock:
        resources["daily_time_basis"] = dict(status="ACQUIRED", time_basis=clock,
            method="verified_original_archive" if supplemental is not None else "CPC_product_metadata_and_explicit_bounds")
    selected = _bounded(parent, starts).sel(time=starts.intersection(expected))
    if supplemental is not None and len(missing):
        # Never manufacture ancillary measurements where the archive only
        # supplies the requested field and no compatible ancillary variables.
        ancillary = set(selected.data_vars) - {variable, "time_bounds"}
        if any("time" in selected[name].dims for name in ancillary):
            raise SchemaError("Original archive does not establish time-dependent ancillary values")
        ordered = xr.concat([selected[variable], supplemental], dim="time").sel(time=expected)
        selected = _bounded(selected.reindex(time=expected).assign({variable: ordered}), expected)
    selected = selected.assign_attrs(time_basis=clock)
    if record_use and supplemental is not None:
        record_daily_archive(resources["daily_archive"])
    return replace(context, sources=(replace(bundle, dataset=selected),),
                   parameters=dict(context.parameters, resource_preparation=resources))
