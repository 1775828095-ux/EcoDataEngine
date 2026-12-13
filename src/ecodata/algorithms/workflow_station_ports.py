"""Strict desktop residual port: use the actual upstream grid and raw measured station rows."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.io.readers import REQUIRED_COLUMNS
from ecodata.io.structures import table_dataset

MEASURED = frozenset({"measured", "observation", "observations", "station_observations"})
_MARKER = "workflow_measured_station_parent"
_INSTANTANEOUS = frozenset({"instantaneous", "instant", "point_in_time"})


def residual_uses_scoped_ports(context):
    return len(context.sources) == 2 and bool(context.sources[1].dataset.attrs.get(_MARKER))


def _utc_basis(*attrs):
    bases = {str(item["time_basis"]).strip().casefold() for item in attrs if item.get("time_basis")}
    if bases:
        if not bases <= {"utc", "etc/utc", "z", "+00:00"}:
            raise ValueError("Clock metadata is not a consistent UTC time basis")
        return True
    return any(item.get("verified_utc_instant") is True or item.get("verified_utc_instant") == 1 for item in attrs)



def retain_station_training_rows(raw, value_name):
    """Clip at the row split before any numerical access to the station column."""
    shape = raw[value_name].dims
    if len(shape) != 1 or "split" not in raw or raw["split"].dims not in ((), shape):
        raise ValueError("Measured station input needs a train split on its exact record axis")
    split = raw["split"].astype(str)
    mask = np.char.lower(np.char.strip(np.atleast_1d(split.values))) == "train"
    if split.dims:
        raw = raw.isel({shape[0]: np.flatnonzero(mask)})
    elif not mask[0]:
        raise ValueError("Station observation file is not declared split=train")
    if not raw.sizes[shape[0]]:
        raise ValueError("No retained split=train measurements; held or score labels cannot feed fusion")
    return raw

def checked_observation_parent(raw, *, field_metadata, interval_mean=False):
    """Normalize an independent selected file, without promoting estimates or held rows."""
    from ecodata.io.structures import table_frame

    needed = set(REQUIRED_COLUMNS) | {"split"}
    interval = {"interval_start","interval_end"} if interval_mean else set()
    needed.update(interval)
    if not needed <= set(raw.variables):
        raise ValueError("Measured observation input needs station_id/time/latitude/longitude/variable/value/unit/qc_flag/split")
    shape = raw["value"].dims
    if len(shape) != 1 or any(raw[name].dims not in ((), shape) for name in needed):
        raise ValueError("Measured station columns must share one record axis")
    attr_groups = (raw.attrs, raw["value"].attrs, field_metadata)
    origins = [str(attrs[key]).strip().casefold() for attrs in attr_groups
               for key in ("source_role", "ecodata_resource_provenance") if attrs.get(key)]
    if (not origins and "source_role" not in raw) or any(item not in MEASURED for item in origins):
        raise ValueError("Station observation parent requires explicit independent measured provenance")
    temporal = {str(attrs["temporal_semantics"]).strip().casefold() for attrs in attr_groups
                if attrs.get("temporal_semantics")}
    if "temporal_semantics" in raw:
        temporal_column = raw.temporal_semantics
        if temporal_column.dims not in ((), shape):
            raise ValueError("Station temporal semantics must have the observation record axis")
    else:
        temporal_column = None
    basis = str(raw["time"].attrs.get("label_basis", "")).strip().casefold()
    if basis in {"reporting_date", "reported_daily_date", "calendar_date", "interval_label", "nominal_date", "unknown"}:
        raise ValueError("Station reporting date is not a verified UTC instant")
    raw = retain_station_training_rows(raw, "value")
    if temporal_column is not None:
        temporal.update(str(token).strip().casefold() for token in np.atleast_1d(raw.temporal_semantics.values))
    if not temporal or not temporal <= ({"interval_mean"} if interval_mean else _INSTANTANEOUS):
        raise ValueError("Residual fusion needs instantaneous station observations; a reporting day or interval is not an epoch")
    # Keep explicitly aligned optional height evidence through normalization;
    # ordinary two-dimensional station workflows do not use this metadata.
    height_columns = ({name for name in ("z", "elevation_unit") if name in raw.variables
                       and raw[name].dims in ((), shape)} if "z" in raw.variables else set())
    pressure_columns = ({name for name in ("pressure", "pressure_unit") if name in raw.variables
                         and raw[name].dims in ((),shape)} if "pressure" in raw.variables else set())
    columns = sorted(needed | ({"source_role", "crs"} & set(raw.variables)) | height_columns | pressure_columns)
    if any(raw[name].dims not in ((), shape) for name in columns):
        raise ValueError("Station provenance and CRS columns must align with the measured values")
    frame = table_frame(raw[columns])
    if "source_role" in frame and not frame.source_role.astype(str).str.strip().str.casefold().isin(MEASURED).all():
        raise ValueError("The station parent contains non-measured rows")
    time = frame["time"]
    utc = _utc_basis(*attr_groups, raw["time"].attrs)
    if not pd.api.types.is_datetime64_any_dtype(time):
        strings = time.astype(str)
        if not strings.str.contains(r"[T ]\d{2}:\d{2}", case=False, regex=True).all():
            raise ValueError("Station reporting dates or numeric offsets cannot stand in for measured instants")
        if not utc and not strings.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True).all():
            raise ValueError("Station times need timezone-aware instants or explicitly verified UTC")
    elif not utc and not isinstance(time.dtype, pd.DatetimeTZDtype):
        raise ValueError("Decoded station timestamps need explicitly verified UTC")
    frame["time"] = pd.to_datetime(time, utc=True, errors="raise").dt.tz_localize(None)
    if frame["time"].isna().any():
        raise ValueError("Station input has no valid UTC instants")
    for name in interval:
        if not (utc and (pd.api.types.is_datetime64_any_dtype(frame[name]) or
                 frame[name].astype(str).str.contains(r"[T ]\d{2}:\d{2}",regex=True).all())):
            raise ValueError("Measured interval bounds need verifiable UTC dates with clock times")
        frame[name] = pd.to_datetime(frame[name],format="mixed",utc=True,errors="raise").dt.tz_localize(None)
        if frame[name].isna().any():
            raise ValueError("Measured interval bounds must be complete")
    frame["qc_flag"] = frame.qc_flag.astype(str).str.strip().str.upper()
    frame = frame.loc[frame.qc_flag.eq("VALID")].copy()
    if frame.empty:
        raise ValueError("No VALID retained station measurements")
    frame["station_id"] = frame.station_id.astype(str).str.strip()
    if frame.station_id.isin({"", "None", "nan", "<NA>"}).any() or frame.duplicated(["station_id", "variable", "time"]).any():
        raise ValueError("Measured station records need unique station/variable/time identities")
    for name in ("latitude", "longitude", "value"):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    if (not np.isfinite(frame[["latitude", "longitude", "value"]]).all().all()
            or not frame.latitude.between(-90, 90).all() or not frame.longitude.between(-180, 180).all()):
        raise ValueError("INVALID station geometry or a nonfinite VALID measurement")
    crs_values = [item["crs"] for item in attr_groups if item.get("crs")]
    if "crs" in frame:
        crs_values.extend(frame["crs"].dropna().astype(str).unique())
    if not crs_values:
        raise ValueError("Station input needs an explicit geographic CRS")
    crs = CRS.from_user_input(crs_values[0])
    if not crs.is_geographic or any(not crs.equals(CRS.from_user_input(value), ignore_axis_order=True) for value in crs_values):
        raise ValueError("Station CRS is not a single confirmed geographic coordinate system")
    ds = table_dataset(frame.loc[:, [*REQUIRED_COLUMNS, "split", *sorted(height_columns | pressure_columns | interval)]], crs=crs.to_wkt())
    if "pressure" in ds and raw["pressure"].attrs.get("units"):
        ds["pressure"].attrs["units"] = raw["pressure"].attrs["units"]
    if "z" in ds and raw["z"].attrs.get("units"):
        ds["z"].attrs["units"] = raw["z"].attrs["units"]
    for key in ("source_id", "vertical_unit", "pressure_unit"):
        if raw.attrs.get(key):
            ds.attrs[key] = raw.attrs[key]
    ds.attrs.update({_MARKER: 1, "source_role": "measured", "time_basis": "UTC",
                     "temporal_semantics": "interval_mean" if interval_mean else "instantaneous", "split": "train"})
    if raw.attrs.get("ecodata_resource_for"):
        ds.attrs["ecodata_resource_for"] = raw.attrs["ecodata_resource_for"]
    return ds


def residual_has_kriging_height(context):
    return bool(context.sources) and context.sources[0].dataset.attrs.get("station_interpolation_origin") in {
        "station.pykrige_ordinary3d", "station.pykrige_universal3d"}


def residual_has_pressure_plane(context):
    from ecodata.algorithms.pressure_plane import _pressure_axes

    if not context.sources:
        return False
    field=context.sources[0].dataset.get(context.variable)
    return field is not None and any(coord.dims == () for coord in _pressure_axes(field))


def _selected_residual_pressure(context):
    from ecodata.algorithms.pressure_plane import _pressure_axes, _verified_values, verify_calibration_pressure

    background, observations = context.sources
    ds = background.dataset
    field = ds[context.variable]
    axes = _pressure_axes(field)
    if len(axes)!=1 or axes[0].dims or "z" in field.coords:
        raise SchemaError("Selected-pressure residual requires exactly one actual pressure coordinate without metre height")
    level=axes[0]
    _verified_values(level)
    measured=checked_observation_parent(observations.dataset,field_metadata={})
    primary_id,secondary_id=ds.attrs.get("source_id"),measured.attrs.get("source_id")
    if (any(not isinstance(identity,str) or not identity.strip() for identity in (primary_id,secondary_id))
            or primary_id.strip()==secondary_id.strip()):
        raise SchemaError("Selected-pressure residual requires a distinct, identified independent measured station source")
    verify_calibration_pressure(measured,level)
    return replace(context,sources=(background,replace(observations,dataset=measured))),None


def _selected_residual_context(context):
    """Verify the measured role before adapting a real executed Kriging level."""
    has_pressure = residual_has_pressure_plane(context)
    if not residual_has_kriging_height(context):
        return _selected_residual_pressure(context) if has_pressure else (context,None)
    if has_pressure:
        raise SchemaError("A selected residual background cannot mix a Kriging height and an unrelated pressure label")
    from ecodata.algorithms.open_source_stations import training_station_keys
    from ecodata.algorithms.station_level_plane import selected_kriging_plane, verify_calibration_height
    from ecodata.io.structures import table_frame

    context, height = selected_kriging_plane(context)
    background, observations = context.sources
    measured = checked_observation_parent(observations.dataset, field_metadata={})
    a_source = str(background.dataset.attrs.get("source_id") or "").strip()
    b_source = str(measured.attrs.get("source_id") or "").strip()
    if not a_source or not b_source or a_source == b_source:
        raise SchemaError("Selected-height residual requires a distinct, identified independent measured station source")
    verify_calibration_height(measured, height, purpose="Residual station")
    origin = background.dataset.attrs["station_interpolation_origin"]
    record = next(r for r in reversed(background.history) if r.method == origin)
    previous = record.parameters.get("training_station_keys")
    station_context = replace(context, parameters=dict(context.parameters, observation_crs=measured.attrs["crs"]))
    if not previous or set(previous).intersection(training_station_keys(table_frame(measured), station_context)):
        raise SchemaError("Residual station IDs/locations overlap the Kriging training cohort or that cohort is unverified")
    return replace(context, sources=(background, replace(observations, dataset=measured))), height


def _checked_pairs(context):
    bg = context.sources[0].dataset
    observations = context.sources[1].dataset
    variable = context.variable
    field = bg.get(variable)
    if field is None or set(field.dims) not in ({"lat", "lon"}, {"time", "lat", "lon"}):
        raise SchemaError("Residual background must be the upstream 2D lat/lon grid or a dated sequence of such grids")
    for axis in ("lat", "lon"):
        coord = bg.coords.get(axis)
        if coord is None or coord.dims != (axis,) or coord.size < 2:
            raise SchemaError("Residual background needs two explicit rectilinear coordinate axes")
        positions = np.asarray(coord.values, dtype=float)
        gaps = np.diff(positions)
        if not np.isfinite(positions).all() or not (np.all(gaps > 0) or np.all(gaps < 0)):
            raise SchemaError("Residual grid coordinates must be finite and strictly ordered")
    if field.attrs.get("spatial_semantics") not in {"grid_estimate", "point_estimate", "point", "point_sample", "cell_mean"}:
        raise SchemaError("Residual background needs declared intensive grid support; cell totals and categorical data cannot feed it")
    if not bg.attrs.get("crs") or not CRS.from_user_input(bg.attrs["crs"]).equals(
            CRS.from_user_input(observations.attrs["crs"]), ignore_axis_order=True):
        raise SchemaError("Residual background CRS differs from the station CRS")
    from .semantic_interval_residual import KEY as INTERVAL, VERIFIED

    interval = context.parameters.get(INTERVAL) is VERIFIED
    if str(field.attrs.get("temporal_semantics", bg.attrs.get("temporal_semantics", ""))).casefold() not in ({"interval_mean"} if interval else _INSTANTANEOUS):
        raise SchemaError("Residual background must declare an instantaneous quantity")
    if "time" not in bg.coords or bg.time.dtype.kind != "M" or bg.time.dims != (("time",) if "time" in field.dims else ()):
        raise SchemaError("Actual upstream result has no verified grid epoch")
    if not _utc_basis(bg.attrs, field.attrs, bg.time.attrs):
        raise SchemaError("Actual upstream grid time basis is not verified UTC")
    times = np.atleast_1d(bg.time.values).astype("datetime64[ns]")
    if not len(times) or np.isnat(times).any() or not np.all(times[1:] > times[:-1]):
        raise SchemaError("Residual background requires unique, increasing UTC instants")
    source_id = observations.attrs.get("ecodata_resource_for")
    if source_id and source_id != bg.attrs.get("source_id"):
        raise SchemaError("Station parent is declared for a different background source")
    physical = field.attrs.get("physical_variable")
    unit = field.attrs.get("units")
    if not physical or set(observations.variable.values) != {physical}:
        raise SchemaError("Actual upstream grid and station parent lack the same declared physical variable")
    if not unit or set(observations.unit.values) != {unit}:
        raise SchemaError("Actual upstream grid and station parent lack identical units")
    if set(observations.split.values) != {"train"} or set(observations.qc_flag.values) != {"VALID"}:
        raise SchemaError("Out-of-partition or QC-rejected rows cannot enter the fusion")
    obs_time = observations.time.values.astype("datetime64[ns]")
    from .station_rf_residual_epoch import checked as verified_station_rf

    verified_station_rf(context, times, obs_time, observations)
    lats, lons = observations.latitude.values, observations.longitude.values
    inside = np.flatnonzero((lats >= float(bg.lat.min())) & (lats <= float(bg.lat.max()))
                            & (lons >= float(bg.lon.min())) & (lons <= float(bg.lon.max())))
    ordered = inside[np.argsort(obs_time[inside], kind="stable")]
    clock = obs_time[ordered]
    for index, time in enumerate(times):
        lo, hi = clock.searchsorted(time, side="left"), clock.searchsorted(time, side="right")
        positions = ordered[lo:hi]
        if len(positions) < 3:
            raise SchemaError("Residual fusion needs at least three in-domain measured stations at every actual upstream grid instant")
        coords = np.column_stack([lats[positions], lons[positions]])
        if np.linalg.matrix_rank(coords - coords[0]) < 2:
            raise SchemaError("Residual interpolation needs non-collinear station positions")
        stations = observations.isel({observations.row_dimension: positions})
        from .residual_scoped_gp_parent import check_distinct_gp_to_residual

        check_distinct_gp_to_residual(context, stations, observations)
        yield index, stations


def workflow_residual_compatible(context):
    # Validate on actual B parents, not on A's input or an unrelated context observation table.
    context, _ = _selected_residual_context(context)
    for _ in _checked_pairs(context):
        pass


def run_workflow_residual(context, spec):
    from ecodata.algorithms.contracts import AlgorithmResult
    from ecodata.fusion.residual import ResidualFieldFusion, ResidualFusionConfig

    started = perf_counter()
    context, height = _selected_residual_context(context)
    background, observations = context.sources
    ds = background.dataset
    plugin = ResidualFieldFusion(ResidualFusionConfig(context.variable,
        context.parameters.get("interpolation", "linear"), context.parameters.get("outside_hull", "nearest")))
    outputs, counts = [], []
    for index, station in _checked_pairs(context):
        plane = ds.isel(time=index, drop=True) if "time" in ds[context.variable].dims else ds
        sampled = plane[context.variable].interp(
            lat=xr.DataArray(station.latitude.values, dims="station"),
            lon=xr.DataArray(station.longitude.values, dims="station"), method="linear")
        if not np.isfinite(sampled).all():
            raise SchemaError("Actual upstream grid is nonfinite at one or more retained measured station locations")
        result = plugin.apply(replace(background, dataset=plane), replace(observations, dataset=station))
        outputs.append(result.data.dataset)
        counts.append(result.data.dataset.attrs["observation_count"])
    if "time" in ds[context.variable].dims:
        product = xr.concat(outputs, dim=ds.time, combine_attrs="override")
        if "time_bounds" in ds:
            product["time_bounds"] = ds["time_bounds"]
    else:
        product = outputs[0]
    product.attrs.update(observation_count=sum(counts), observation_epochs=len(counts),
                         observation_source="independent_measured_parent",
                         observation_split="train")
    report = {"status": "PASS", "backend": spec.backend,
              "background_parent_used": True, "measured_observation_parent_used": True,
              "observation_count": sum(counts), "observation_epochs": len(counts),
              "actual_residual_interpolation": plugin.config.interpolation,
              "actual_residual_outside_hull": plugin.config.outside_hull}
    from .semantic_interval_residual import KEY as INTERVAL, VERIFIED

    if context.parameters.get(INTERVAL) is VERIFIED:
        product.attrs.update(source_role="model_estimate",temporal_semantics="interval_mean")
        product[context.variable].attrs.update(source_role="model_estimate",temporal_semantics="interval_mean")
        product.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        product.time.encoding["units"]=product.time_bounds.encoding["units"]="seconds since 1970-01-01"
        from .semantic_interval_residual import NATIVE

        raw_interval=context.parameters.get(NATIVE) is True
        if raw_interval:
            report["original_measured_and_modeled_native_intervals"]=True
        report.update(verified_independent_same_UTC_measured_intervals=True,actual_resampled_model_background=not raw_interval,
                      constructed_point_measurements=False)
    from .live_hourly_residual_grid import AUDIT

    if proof:=context.parameters.get(AUDIT):
        report.update(proof)
    from .residual_scoped_gp_parent import GP, KEY as GP_RECEIPT

    prior = background.history[-1] if background.history else None
    if prior and prior.method == GP and prior.parameters.get(GP_RECEIPT) and "residual_gp_std" in product:
        product = product.drop_vars("residual_gp_std")
        report.update(excluded_uncertainty=["residual_gp_std"],
                      uncertainty_exclusion_reason="Upstream conditional GP sigma is not uncertainty of the corrected residual output")
    if residual_has_pressure_plane(context):
        from ecodata.algorithms.pressure_plane import _pressure_axes

        level,=_pressure_axes(ds[context.variable])
        report.update(selected_pressure=dict(coordinate=level.name,value=float(level.item()),unit=level.attrs["units"]),
                      independent_measured_cohort=True)
    if (height is None and not residual_has_pressure_plane(context)
            and ds[context.variable].dims == ("lat","lon") and "time" in ds.coords and ds.time.ndim == 0
            and len(counts) == 1 and observations.dataset.attrs.get("source_id")):
        from .gp_scoped_residual_parent import KEY, surface_residual_cohort

        provenance = surface_residual_cohort(context, station, observations.dataset)
        report[KEY] = dict(provenance, epoch=str(ds.time.values))
    if height is not None:
        report.update(selected_height_m=height, independent_measured_cohort=True)
        if "kriging_variance" in product:
            product = product.drop_vars("kriging_variance")
            report.update(excluded_uncertainty=["kriging_variance"],
                          uncertainty_exclusion_reason="upstream Kriging variance is not residual-fusion uncertainty")
    record = TransformRecord(spec.id, report, ds[context.variable].size + sum(counts),
                             product[context.variable].size, perf_counter() - started)
    history = background.history + observations.history + (record,)
    return AlgorithmResult(EcoDataBundle(product, history), spec.id, report)
