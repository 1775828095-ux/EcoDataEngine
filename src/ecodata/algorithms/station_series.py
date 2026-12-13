"""Verified extraction of a located station series from an actual upstream result."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError

from ecodata.algorithms.contracts import AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.engines.units import UnitEngine, normalize_unit
from ecodata.spatial.regridding import requires_total_conservation

BRIDGE = "bridge.station_series"
HOURLY_BASELINES = {"baseline.temporal_hour_median", "baseline.temporal_calendar_knn"}
SAMPLED_HOURLY_BASELINES = HOURLY_BASELINES | {
    "baseline.temporal_linear", "baseline.temporal_nearest", "baseline.temporal_ffill",
}
HOURLY_STATION_GRID_EDGES = {
    "spatial.nearest": ("spatial.regrid.nearest", "nearest",
                        frozenset({"baseline.temporal_linear", "baseline.temporal_nearest"})),
    "spatial.regrid.nearest": ("spatial.regrid.nearest", "nearest",
                              frozenset({"baseline.temporal_ffill", "baseline.temporal_nearest", "baseline.temporal_linear"})),
    "spatial.bilinear": ("spatial.regrid.bilinear", "bilinear",
                         frozenset({"baseline.temporal_linear", "baseline.temporal_ffill", "baseline.temporal_nearest"})),
    "spatial.regrid.bilinear": ("spatial.regrid.bilinear", "bilinear",
                               frozenset({"baseline.temporal_linear", "baseline.temporal_nearest"})),
    "bridge.reproject_crs": ("bridge.reproject_crs", "nearest",
                             frozenset({"baseline.temporal_linear", "baseline.temporal_ffill", "baseline.temporal_hour_median"})),
    "bridge.points_to_grid": ("bridge.points_to_grid", "linear",
                              frozenset({"baseline.temporal_nearest", "baseline.temporal_ffill", "baseline.temporal_linear", "baseline.temporal_hour_median"})),
    "fusion.residual": ("fusion.residual", None, frozenset({"baseline.temporal_nearest", "baseline.temporal_linear"})),
}


def public_horizontal_hourly_median(graph):
    """Exact requested spatial bridge followed by the verified fixed station and median."""
    by={n["id"]:n for n in graph["nodes"]}
    b=by.get(graph["output"])
    if not b or b["algorithm"]!="baseline.temporal_hour_median" or b["parameters"] or len(b["parents"])!=1:
        return None
    a=by.get(b["parents"][0])
    if a and a["algorithm"]==BRIDGE and a["parameters"]=={"series_kind":"hourly"} and len(a["parents"])==1:
        a=by.get(a["parents"][0])
    if (not a or len(a["parents"])!=1 or not a["parents"][0].startswith("source:") or len(by) not in {2,3}
            or not ((a["algorithm"]=="bridge.points_to_grid" and a["parameters"]=={"method":"linear"})
                    or (a["algorithm"]=="bridge.reproject_crs"
                        and a["parameters"]=={"resampling":"nearest","target_crs":"EPSG:4326"}))):
        return None
    return a["parents"][0],a["algorithm"]


def scoped_hourly_station_grid_edge(producer, consumer):
    rule = HOURLY_STATION_GRID_EDGES.get(producer)
    return bool(rule is not None and consumer in rule[2])


def verified_hourly_station_grid_edge(context, consumer):
    source = context.sources[0]
    receipt = source.history[-1]
    supported = any(receipt.method == actual_id and receipt.parameters.get("method") == method
                    and consumer in allowed for actual_id, method, allowed in HOURLY_STATION_GRID_EDGES.values())
    if not supported:
        return False
    if consumer=="baseline.temporal_hour_median":
        from .native_nearest_edk import _identity

        ds=source.dataset
        f=ds.get(context.variable)
        desired=context.parameters.get("verified_station_target")
        if (f is None or f.dims!=("time","lat","lon") or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
                or ds.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
                or not _identity(ds) or not isinstance(desired,dict)
                or not isinstance(desired.get("source_id"),str) or not desired["source_id"].strip()
                or desired["source_id"].strip().casefold()==_identity(ds)):
            return False
        try:
            _not_protected(ds,f)
            t=_regular_times(ds,f,np.timedelta64(1,"h"))
            _hourly_definition(ds,f,t)
        except _ERRORS:
            return False
    if receipt.method == "bridge.reproject_crs":
        try:
            origin = _as_crs(receipt.parameters.get("from_crs"))
            destination = _as_crs(receipt.parameters.get("to_crs"))
            return (origin.is_projected and destination.equals(CRS.from_epsg(4326))
                    and _as_crs(source.dataset.attrs.get("crs")).equals(destination))
        except _ERRORS:
            return False
    if receipt.method == "fusion.residual":
        return _verified_residual_station_gap(context, receipt, consumer)
    if receipt.method != "bridge.points_to_grid":
        return True
    # Linear gridding has no extrapolated values. On hours where all four
    # rectangle corners are finite, every geographic location inside is also
    # inside the sampled convex hull. Check only the corner and selected-site
    # series, not the full raster. Actual missing site hours can still be filled.
    ds = source.dataset
    field = ds.get(context.variable)
    target = context.parameters.get("verified_station_target")
    if field is None or field.dims != ("time", "lat", "lon") or target is None:
        return False
    try:
        sampled, _, _ = _nearest(field, ds, target, ("lat", "lon"))
        active = np.isfinite(sampled.values)
        covered = np.logical_and.reduce([np.isfinite(field.isel(lat=y, lon=x).values)
                                         for y in (0, -1) for x in (0, -1)])
        if consumer == "baseline.temporal_linear" and (not len(active) or not active[0] or not active[-1]):
            return False  # The selected point must have support on both sides; no temporal extrapolation.
        return bool(active.any() and np.all(covered[active]))
    except _ERRORS:
        return False


DAILY_RECOVERY = {"reconstruction.daily_linear", "reconstruction.daily_nearest", "reconstruction.daily_ffill"}
_MEASURED = {"measured", "observation", "observations", "station_observations"}
_PROTECTED = {"validation", "independent_validation", "validation_reference", "test", "final_test",
              "holdout", "heldout", "formal", "reference", "truth"}
_AXES = (("lat", "lon"), ("latitude", "longitude"), ("y", "x"))
_AMOUNTS = {"accumulation", "interval_total", "total"}
_MEANS = {"mean", "interval_mean"}
_ERRORS = (SchemaError, ValueError, TypeError, KeyError, CRSError, OverflowError)


def _metadata(dataset, field, key):
    # A field's more specific declaration may differ from a multi-field default.
    return field.attrs.get(key, dataset.attrs.get(key))


def _as_crs(value):
    if not value:
        raise SchemaError("Station and grid must carry their actual coordinate reference systems")
    return CRS.from_user_input(value)


def _site_number(values):
    values = np.asarray(values, dtype=float).ravel()
    if not len(values) or not np.isfinite(values).all() or not np.all(values == values[0]):
        raise SchemaError("Station target must denote one fixed coordinate, not several locations")
    return float(values[0])


def _site_id(dataset, field=None):
    keys = ("entity_id", "station_id", "station")
    attrs = (dataset.attrs,) if field is None else (dataset.attrs, field.attrs)
    pieces = [item[key] for item in attrs for key in keys if key in item]
    for key in keys:
        if key in dataset.variables:
            pieces.extend(np.unique(dataset[key].values))
    ids = {str(value).strip() for value in pieces}
    if len(ids) != 1 or ids & {"", "None", "nan", "UNKNOWN", "NaT"}:
        raise SchemaError("Station target requires one explicit and unambiguous station/entity ID")
    return ids.pop()


def _not_protected(dataset, field=None):
    attrs = (dataset.attrs,) if field is None else (dataset.attrs, field.attrs)
    if any(str(a.get(key, "")).strip().casefold() in _PROTECTED for a in attrs
           for key in ("split", "source_role", "role", "ecodata_resource_role", "workflow_resource_role")) or any(
           str(a.get("protected", "")).casefold() in {"true", "1"} for a in attrs):
        raise SchemaError("Protected evaluation values cannot be used as station support or history")


def _station_location(dataset, variable=None, *, measured=False):
    field = dataset.get(variable) if variable else None
    _not_protected(dataset, field)
    if measured:
        attrs = (dataset.attrs,) if field is None else (dataset.attrs, field.attrs)
        origins = {str(a[k]).strip().casefold() for a in attrs
                   for k in ("ecodata_resource_provenance", "source_role") if a.get(k)}
        if "source_role" in dataset:
            origins.update(str(value).strip().casefold() for value in np.unique(dataset.source_role.values))
        if not origins or not origins <= _MEASURED:
            raise SchemaError("Station locator must be an independently declared measured station source")
    names = next(((y, x) for y, x in _AXES if y in dataset and x in dataset), None)
    if names is None:
        raise SchemaError("Station locator lacks declared coordinates")
    y, x = names
    # A real station source cannot simultaneously be a multi-cell array. A table
    # may repeat the same physical location in multiple records.
    for name in (y, x):
        coord = dataset[name]
        if coord.ndim > 1 or (coord.dims == (name,) and coord.size > 1):
            raise SchemaError("Multi-cell arrays cannot define a station target")
    lat, lon = _site_number(dataset[y].values), _site_number(dataset[x].values)
    crs = _as_crs(dataset.attrs.get("crs"))
    if crs.is_geographic and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise SchemaError("Station latitude/longitude is outside its geographic CRS domain")
    identity = _site_id(dataset, field)
    return dict(entity_id=identity, lat=lat, lon=lon, crs=crs.to_string(),
                source_id=str(dataset.attrs.get("source_id") or ""))


def station_target_from_dataset(dataset: xr.Dataset, variable: str | None = None) -> dict:
    """Read only authorized measured geometry metadata, never measurement values."""
    if variable is None and len(dataset.data_vars) == 1:
        variable = next(iter(dataset.data_vars))
    return _station_location(dataset, variable, measured=True)


def _target_in_crs(target, crs):
    if not isinstance(target, dict) or not target.get("entity_id"):
        raise SchemaError("No verified single-station target; bind an actual station location through platform metadata")
    try:
        origin = _as_crs(target["crs"])
        lon, lat = (float(target["lon"]), float(target["lat"]))
        if not origin.equals(crs):
            lon, lat = Transformer.from_crs(origin, crs, always_xy=True).transform(lon, lat, errcheck=True)
    except (CRSError, ValueError, TypeError, KeyError) as exc:
        raise SchemaError("Cannot transform the verified station into the source CRS") from exc
    if not np.isfinite([lat, lon]).all():
        raise SchemaError("Station target coordinates are not finite")
    return lat, lon


def _same_station(actual, target):
    y, x = _target_in_crs(target, _as_crs(actual["crs"]))
    if actual["entity_id"] != target["entity_id"] or not np.allclose(
            [actual["lat"], actual["lon"]], [y, x], rtol=0, atol=1e-8):
        raise SchemaError("Prior/application requires the same station ID and physical location")


def _utc(dataset, field):
    values = {str(a["time_basis"]).strip().upper() for a in (dataset.attrs, field.attrs, dataset.time.attrs)
              if a.get("time_basis")}
    if values != {"UTC"}:
        raise SchemaError("An explicit UTC clock, with no conflicting clock basis, is required")


def _regular_times(dataset, field, step):
    if ("time" not in dataset.coords or dataset.time.dims != ("time",)
            or dataset.time.dtype.kind != "M" or field.sizes.get("time", 0) < 2):
        raise SchemaError("A dated, regular time axis with at least two records is required")
    _utc(dataset, field)
    times = np.asarray(dataset.time.values)
    if np.isnat(times).any() or not np.all(np.diff(times) == step):
        raise SchemaError(f"Actual consecutive {step} UTC labels are required; labels cannot manufacture missing intervals")
    if step == np.timedelta64(1, "h") and not np.array_equal(times, times.astype("datetime64[h]")):
        raise SchemaError("Historical hourly kernels require labels on the UTC hour")
    return times


def _intervals(dataset, times, step, *, required):
    name = dataset.time.attrs.get("bounds", "time_bounds")
    if name not in dataset:
        if required or "bounds" in dataset.time.attrs:
            raise SchemaError("Explicit time bounds must show each complete interval; timestamp spacing is not interval evidence")
        return None, None, None
    bounds = dataset[name]
    values = bounds.values
    if (bounds.dims[0:1] != ("time",) or values.shape != (len(times), 2) or values.dtype.kind != "M"
            or np.isnat(values).any() or not np.all(values[:, 1] - values[:, 0] == step)
            or not np.array_equal(values[:-1, 1], values[1:, 0])):
        raise SchemaError("Time bounds must be contiguous, ordered, and cover the declared period exactly")
    positions = [i for i in (0, 1) if np.array_equal(times, values[:, i])]
    if not positions:
        if not np.array_equal(times, values[:, 0] + step.astype("timedelta64[ns]") / 2):
            raise SchemaError("Labels need a consistent interval start, middle, or end convention")
        positions = [2]
    return name, bounds, positions[0]


def _hourly_definition(dataset, field, times):
    temporal = _metadata(dataset, field, "temporal_semantics")
    if temporal not in _MEANS | _AMOUNTS | {"instantaneous"}:
        raise SchemaError("Hourly data requires a declared instantaneous, interval-mean, or interval-total meaning")
    convention = None
    bounds = None
    if temporal != "instantaneous":
        _, bounds, convention = _intervals(dataset, times, np.timedelta64(1, "h"), required=True)
        temporal = "interval_mean" if temporal in _MEANS else "interval_total"
    return temporal, bounds, convention


def _daily_units(dataset, field, source_unit, times):
    if _metadata(dataset, field, "physical_variable") != "precipitation_amount":
        raise SchemaError("Daily recovery requires a declared precipitation amount, not an arbitrary field measured in mm")
    name, bounds, _ = _intervals(dataset, times, np.timedelta64(1, "D"), required=True)
    meaning = _metadata(dataset, field, "temporal_semantics")
    engine = UnitEngine()
    if meaning in _AMOUNTS:
        if normalize_unit(source_unit) == "mm/day":
            # One complete day is shown above: native daily amount expressed per day.
            scale, offset = (1., 0.)
        else:
            scale, offset = engine.affine(source_unit, "mm")
    elif meaning in _MEANS:
        # A true time-mean rate multiplied by the independently proven one-day
        # interval yields a daily total, expressed in the adapter's mm/day scale.
        scale, offset = engine.affine(source_unit, "mm/day")
    else:
        raise SchemaError("Daily precipitation requires interval totals or a verified mean rate over each complete day")
    return name, bounds, scale, offset


def _point_field(field):
    if "time" not in field.dims or any(field.sizes[d] != 1 for d in field.dims if d != "time"):
        raise SchemaError("Only one actual station series is allowed")
    return field.isel({d: 0 for d in field.dims if d != "time"}, drop=True)


def _nearest(field, dataset, target, axes):
    if any(size < 2 for size in (field.sizes[d] for d in axes)):
        raise SchemaError("A one-cell or line grid cannot be treated as an identified station")
    crs = _as_crs(dataset.attrs.get("crs"))
    point = _target_in_crs(target, crs)
    indices, pixel = {}, []
    for axis, location in zip(axes, point):
        if axis not in field.coords or field[axis].dims != (axis,):
            raise SchemaError("Grid sampling needs explicit rectilinear coordinate axes")
        coord = np.asarray(field[axis].values, dtype=float)
        if (not np.isfinite(coord).all() or not (np.all(np.diff(coord) > 0) or np.all(np.diff(coord) < 0))
                or not coord.min() <= location <= coord.max()):
            raise SchemaError("Station location is outside grid centres or the grid has invalid coordinates; no extrapolation")
        index = int(np.argmin(np.abs(coord - location)))
        indices[axis] = index
        pixel.append(float(coord[index]))
    return field.isel(indices, drop=True), indices, pixel


def _verified_residual_station_gap(context, receipt, consumer):
    """Only recover a genuine hole in a located, actual dual-parent hourly model result."""
    source = context.sources[0]
    ds = source.dataset
    field = ds.get(context.variable)
    background = ds.get("background_value")
    roles = {"model_estimate", "simulation", "forecast"}
    if (field is None or field.dims != ("time", "lat", "lon")
            or background is None or background.dims != field.dims
            or _metadata(ds, field, "source_role") not in roles
            or ds.attrs.get("source_role") not in roles
            or receipt.parameters.get("background_parent_used") is not True
            or receipt.parameters.get("measured_observation_parent_used") is not True
            or receipt.parameters.get("observation_epochs") != field.sizes["time"]
            or ds.attrs.get("observation_source") != "independent_measured_parent"):
        return False
    try:
        sampled, indices, _ = _nearest(field, ds, context.parameters.get("verified_station_target"), ("lat", "lon"))
        values = sampled.values
        missing = np.isnan(values)
        # Do not repair a correction-hull mask by pretending the independent
        # background had a missing value. Only a real modeled outage qualifies.
        known = np.flatnonzero(np.isfinite(values))
        if known.size < 2 or not missing.any() or np.isinf(values).any():
            return False
        if consumer == "baseline.temporal_linear" and (missing[:known[0]].any() or missing[known[-1]+1:].any()):
            return False  # Linear recovery needs genuine bracketing hours; no endpoint extrapolation.
        return np.array_equal(missing, np.isnan(background.isel(indices).values))
    except _ERRORS:
        return False


def _verified_already_sampled_point(source, field, target, *, daily=False):
    """Repack one actual upstream grid sample only at its independently verified site."""
    ds = source.dataset
    recent = source.history[-1] if source.history else None
    if (field.dims != ("time", "point") or field.sizes["point"] != 1 or recent is None
            or recent.method != "bridge.grid_to_points" or recent.parameters.get("point_count") != 1
            or recent.parameters.get("method") not in {"linear", "nearest"}):
        return None
    roles = {str(attrs[key]).strip().casefold() for attrs in (ds.attrs, field.attrs)
             for key in ("source_role", "ecodata_resource_provenance") if attrs.get(key)}
    if not roles or not roles <= {"model_estimate", "forecast", "simulation"}:
        raise SchemaError("An already sampled grid point needs explicitly modeled provenance")
    if any(axis not in ds.coords or ds[axis].dims != ("point",) for axis in ("lat", "lon")):
        raise SchemaError("An already sampled point needs its actual sampled coordinates")
    if daily and (not isinstance(target,dict) or not target.get("source_id")
                  or not ds.attrs.get("source_id") or target["source_id"] == ds.attrs["source_id"]):
        raise SchemaError("Already sampled daily points need an independently identified verified station locator")
    sample = [_site_number(ds[axis].values) for axis in ("lat", "lon")]
    position = _target_in_crs(target, _as_crs(ds.attrs.get("crs")))
    if not np.allclose(sample, position, rtol=0, atol=1e-8):
        raise SchemaError("Actual upstream sampled point differs from the independently verified station location")
    return field.isel(point=0, drop=True), {"point": 0}, sample


class StationSeriesBridge:
    spec = AlgorithmSpec(
        BRIDGE, "Verified located station series", "1", "morphology_bridge", "available",
        ("rectilinear_grid", "timed_grid", "regular_daily_station", "time_series", "point_table"),
        ("continuous", "accumulation"), capabilities=("grid_to_located_single_entity_series",),
        input_contract=dict(source_arity=1, parameter_domains={"series_kind": ["hourly", "daily_precipitation"]}),
        output_contract=dict(kind="time_series", semantic_type="continuous", measured_observations_created=False),
        notes="Uses an independently verified station location; sampled grid values remain modeled estimates.",
    )

    def _plan(self, context):
        source, = context.sources
        ds = source.dataset
        var = context.variable
        field = ds[var]
        _not_protected(ds, field)
        if field.dtype.kind not in "fiu" or context.semantic_type not in self.spec.semantic_types:
            raise SchemaError("Station time-series bridge needs a numeric continuous physical field")
        spatial = _metadata(ds, field, "spatial_semantics")
        target = context.parameters.get("verified_station_target")
        axes = next(((y, x) for y, x in _AXES if set(field.dims) == {"time", y, x}), ())
        mode = context.parameters.get("series_kind")
        if mode=="hourly":
            from .hourly_raster_station_successors import check_station_bridge

            check_station_bridge(source,var,target)
        if mode=="daily_precipitation":
            from .daily_grid_station_statistics import verify_bridge

            verify_bridge(source,target,var)
        if mode not in {"hourly", "daily_precipitation"}:
            raise SchemaError("Station-series mode must be hourly or daily_precipitation")
        if (mode == "hourly" or field.dims == ("time","point")) and (
                any(attrs.get("point_sampling_original_areal_support") in {"cell_mean", "flux"}
                    for attrs in (ds.attrs, field.attrs))
                or any(record.method == "bridge.grid_to_points"
                       and record.parameters.get("sampled_source_areal_support") in {"cell_mean", "flux"}
                       for record in source.history)):
            raise SchemaError("Sampled area values are not eligible as a direct station series")
        if ds.attrs.get("spatial_regridding_method") == "conservative":
            raise SchemaError("A conservative areal product is a separate background, not the station series for recovery")
        sampled = (_verified_already_sampled_point(source, field, target, daily=mode=="daily_precipitation")
                   if spatial in {"point", "point_estimate"} else None)
        if mode=="daily_precipitation" and field.dims==("time","point") and sampled is None:
            origins={str(attrs[key]).strip().casefold() for attrs in (ds.attrs,field.attrs)
                     for key in ("source_role","ecodata_resource_provenance") if attrs.get(key)}
            if not origins or not origins <= _MEASURED:
                raise SchemaError("Modeled daily points require the actual executed grid sampling receipt")
        if sampled is not None:
            series, selectors, pixel = sampled
        elif spatial == "point":
            actual = _station_location(ds, var)
            if target is not None:
                _same_station(actual, target)
            target = actual
            series = _point_field(field)
            selectors = {d: 0 for d in field.dims if d != "time"}
            pixel = None
        elif axes and spatial in {"grid_estimate", "cell_mean", "point_estimate"} and not requires_total_conservation(
                ds, var, context.semantic_type):
            # A background cell mean may serve as a local estimate, never as a
            # real measurement. Extensive totals, fluxes, classifications and
            # spatial aggregates of unknown meaning aren't supported.
            series, selectors, pixel = _nearest(field, ds, target, axes)
        else:
            raise SchemaError("Cannot turn extensive, categorical, flux, or unidentified spatial support into a station series")
        if mode == "daily_precipitation" and not _as_crs(target["crs"]).is_geographic:
            raise SchemaError("Daily station adapter requires geographic latitude/longitude")
        times = _regular_times(ds, field, np.timedelta64(1, "D" if mode == "daily_precipitation" else "h"))
        unit = _metadata(ds, field, "units")
        UnitEngine.parse(unit)
        if not _metadata(ds, field, "physical_variable"):
            raise SchemaError("Station output needs a confirmed physical variable")
        if mode == "daily_precipitation":
            name, bounds, scale, offset = _daily_units(ds, field, unit, times)
            unit, temporal = "mm/day", "accumulation"
        else:
            temporal, bounds, _ = _hourly_definition(ds, field, times)
            name, scale, offset = bounds.name if bounds is not None else None, 1., 0.
        return (series, selectors, pixel, target, (name, bounds), (unit, temporal, scale, offset))

    def compatibility(self, context):
        if len(context.sources) != 1:
            return Compatibility(False, ("One actual upstream result is required for station-series conversion",))
        try:
            self._plan(context)
        except _ERRORS as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True, ())

    def run(self, context):
        started = perf_counter()
        series, selectors, pixel, target, (name, bounds), (unit, temporal, scale, offset) = self._plan(context)
        source = context.sources[0]
        dataset = source.dataset
        variable = context.variable
        field = dataset[variable]
        daily = context.parameters["series_kind"] == "daily_precipitation"
        values = np.asarray(series.values, dtype=float) * scale + offset
        if np.isinf(values).any() or (daily and (values[np.isfinite(values)] < 0).any()):
            raise SchemaError("Station series contains illegal physical values")
        coords = dict(time=dataset.time, lat=[target["lat"]] if daily else target["lat"],
                      lon=[target["lon"]] if daily else target["lon"])
        dims = ("time", "lat", "lon") if daily else ("time",)
        shape = (len(values), 1, 1) if daily else values.shape
        attrs = dict(field.attrs, units=unit, time_basis="UTC", temporal_semantics=temporal,
                     physical_variable=_metadata(dataset, field, "physical_variable"),
                     spatial_semantics="point_estimate" if pixel is not None else "point")
        if (definition := _metadata(dataset, field, "physical_definition")):
            attrs["physical_definition"] = definition
        output_attrs = dict(dataset.attrs, crs=target["crs"], entity_id=target["entity_id"], time_basis="UTC")
        for key in ("station_id", "station"):
            if key in output_attrs:
                output_attrs[key] = target["entity_id"]
            attrs.pop(key, None)
        if pixel is not None:
            attrs.update(source_role="model_estimate", station_source_spatial_semantics=_metadata(dataset, field, "spatial_semantics"))
            output_attrs.update(source_role="model_estimate", ecodata_resource_provenance="model_estimate")
        if isinstance(target.get("source_id"), str) and target["source_id"]:
            output_attrs["station_location_source_id"] = target["source_id"]
        output = xr.Dataset({variable: (dims, values.reshape(shape), attrs)}, coords=coords, attrs=output_attrs)
        if bounds is not None:
            output[name] = bounds
            output.time.attrs = dict(dataset.time.attrs, bounds=name)
        elif "bounds" in output.time.attrs:
            output.time.attrs = {key: val for key, val in output.time.attrs.items() if key != "bounds"}
        mask_name = attrs.get("recovery_mask", f"{variable}__recovered")
        if mask_name in dataset:
            mask = dataset[mask_name]
            if set(mask.dims) != set(field.dims) or mask.dtype.kind not in "biu":
                raise SchemaError("Existing recovery mask does not match source support")
            mask = np.asarray(mask.isel(selectors, drop=True).values)
            if not np.isin(mask, [0, 1]).all():
                raise SchemaError("Existing recovery mask does not distinguish original and recovered values")
            output[mask_name] = (dims, mask.reshape(shape))
        elif "recovery_mask" in attrs:
            raise SchemaError("Existing recovery mask is missing from the upstream result")
        receipt = dict(entity_id=target["entity_id"], source_id=dataset.attrs.get("source_id"),
                       station_location_source_id=target.get("source_id"), lat=target["lat"], lon=target["lon"],
                       crs=target["crs"], mode=context.parameters["series_kind"],
                       spatial_semantics=attrs["spatial_semantics"], sampling=(
                           "verified upstream grid sample; no resampling" if "point" in selectors and pixel is not None
                           else "nearest in-domain coordinate on each grid axis" if pixel is not None else "unchanged station"),
                       selected_parent_grid_coordinate=pixel, physical_variable=attrs["physical_variable"], units=unit,
                       time_basis="UTC", time_bounds_verified=bounds is not None, created_measurements=False)
        record = TransformRecord(BRIDGE, receipt, field.size, values.size, perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(output, source.history + (record,)), BRIDGE, receipt)


def verified_station_estimate(bundle, variable, mode):
    """Proof carries the execution receipt, not merely a copied dataset attribute."""
    ds = bundle.dataset
    if ds[variable].attrs.get("spatial_semantics") != "point_estimate":
        return False
    site = _station_location(ds, variable)
    return any(entry.method == BRIDGE and entry.parameters.get("mode") == mode
               and entry.parameters.get("spatial_semantics") == "point_estimate"
               and entry.parameters.get("entity_id") == site["entity_id"]
               and entry.parameters.get("crs") == site["crs"]
               and entry.parameters.get("lat") == site["lat"] and entry.parameters.get("lon") == site["lon"]
               for entry in bundle.history)


def _history_binding(history, primary, variable, target, cutoff):
    prior = history[variable]
    site = station_target_from_dataset(history, variable)
    if _metadata(history, prior, "spatial_semantics") != "point":
        raise SchemaError("Hourly history must be actual point measurements")
    _same_station(site, target)
    splits = {str(attrs["split"]).strip().casefold() for attrs in (history.attrs, prior.attrs)
              if attrs.get("split")}
    if splits != {"train"}:
        raise SchemaError("Hourly historical measurements require a verified train-only split")
    if "split" in history and not np.all(np.char.lower(np.asarray(history.split.values).astype(str)) == "train"):
        raise SchemaError("Hourly historical measurements contain rows outside the training split")
    expected_source = history.attrs.get("ecodata_resource_for")
    if expected_source and expected_source != primary.attrs.get("source_id"):
        raise SchemaError("Historical measurements are bound to a different upstream source")
    if history.attrs.get("ecodata_resource_variable") not in (None, variable):
        raise SchemaError("Historical measurements are bound to a different physical variable")
    times = _regular_times(history, prior, np.timedelta64(1, "h"))
    _, bounds, _ = _hourly_definition(history, prior, times)
    if cutoff is None or not pd.Timestamp(times[-1]) < pd.Timestamp(cutoff):
        raise SchemaError("Historical observations are not strictly earlier than the original application")
    if bounds is not None and pd.Timestamp(bounds.values[-1, 1]) > pd.Timestamp(cutoff):
        raise SchemaError("Historical observation intervals overlap application")
    if (declared_end := history.attrs.get("training_end")) is not None and not (
            pd.Timestamp(times[-1]) <= pd.Timestamp(declared_end) < pd.Timestamp(cutoff)):
        raise SchemaError("Declared historical end conflicts with actual supported training times")
    _point_field(prior)
    return times


def validate_station_history_binding(dataset, primary, variable, target, *, cutoff):
    """Verify identity/partition at binding; transformed-parent physics checked at execution."""
    _history_binding(dataset, primary, variable, target, cutoff)


def prebound_horizontal_hourly_median(context):
    """Recognize a factual live extraction with its already approved earlier input.

    This does not search for data or certify a fit. The existing history
    preparation still checks the date, physical quantity, exact measured site
    and training partition before fitting anything.
    """
    from .native_nearest_edk import _identity

    if len(context.sources)!=1 or context.parameters.get("allow_training") is not True:
        return False
    source,=context.sources
    if len(source.history)!=2 or not verified_station_estimate(source,context.variable,"hourly"):
        return False
    a,_=source.history
    if a.method=="bridge.points_to_grid":
        if a.parameters.get("method")!="linear":
            return False
    elif a.method=="bridge.reproject_crs":
        try:
            if (a.parameters.get("method")!="nearest" or not _as_crs(a.parameters.get("from_crs")).is_projected
                    or not _as_crs(a.parameters.get("to_crs")).equals(CRS.from_epsg(4326))):
                return False
        except _ERRORS:
            return False
    else:
        return False
    before=(context.parameters.get("prior_resources") or {}).get("training_reference")
    if before is None:
        before=context.parameters.get("training_reference")
    d=source.dataset
    return (isinstance(before,xr.Dataset) and bool(_identity(d)) and bool(_identity(before))
            and _identity(before)!=_identity(d) and before.attrs.get("ecodata_resource_for")==d.attrs.get("source_id")
            and before.attrs.get("ecodata_resource_variable")==context.variable
            and before.attrs.get("ecodata_resource_provenance") in _MEASURED
            and before.attrs.get("source_id")==d.attrs.get("station_location_source_id"))


def prepare_station_history(context):
    """Fit/check hourly history against the actual located application parent."""
    if len(context.sources) != 1:
        return context
    params = context.parameters
    reference = (params.get("prior_resources") or {}).get("training_reference")
    if reference is None:
        reference = params.get("training_reference")
    if not params.get("allow_training") or not isinstance(reference, xr.Dataset):
        return context
    source = context.sources[0].dataset
    var = context.variable
    receipts = dict(params.get("resource_preparation") or {})
    try:
        site = _station_location(source, var)
        target = source[var]
        from .hourly_raster_station_successors import LABELS
        from .native_nearest_edk import _identity

        if any(source.attrs.get(k) for k in LABELS.values()):
            original=source.attrs.get("source_id")
            if (not original or _identity(reference)==_identity(source)
                    or reference.attrs.get("ecodata_resource_for")!=original
                    or reference.attrs.get("ecodata_resource_variable")!=var
                    or source.attrs.get("station_location_source_id")!=reference.attrs.get("source_id")):
                raise SchemaError("Hourly modeled raster needs the actual independent earlier measured source at its verified station")
        if _metadata(source, target, "spatial_semantics") != "point" and not verified_station_estimate(context.sources[0], var, "hourly"):
            raise SchemaError("Hourly history must attach to an actual station or verified modeled station extraction")
        if target.dims != ("time",):
            raise SchemaError("Hourly historical fit needs a normalized single station time series")
        active = _regular_times(source, target, np.timedelta64(1, "h"))
        actual_meaning, actual_bounds, actual_convention = _hourly_definition(source, target, active)
        original_cutoff = params.get("station_history_application_start")
        actual_cutoff = pd.Timestamp(active[0] if actual_bounds is None else actual_bounds.values[0, 0])
        if original_cutoff is not None:
            actual_cutoff = min(actual_cutoff, pd.Timestamp(original_cutoff))
        history_times = _history_binding(reference, source, var, site, actual_cutoff)
        prior = reference[var]
        prior_meaning, _, prior_convention = _hourly_definition(reference, prior, history_times)
        if (actual_meaning, actual_convention) != (prior_meaning, prior_convention):
            raise SchemaError("History and actual station output have different interval meaning or label orientation")
        if any(not _metadata(source, target, key) or _metadata(reference, prior, key) != _metadata(source, target, key)
               for key in ("units", "physical_variable")) or (
               _metadata(reference, prior, "physical_definition") != _metadata(source, target, "physical_definition")):
            raise SchemaError("History and actual station output require the same declared physical variable, definition, and unit")
        from .platform_search import _original_observations
        from .resource_preparation import _fit_history

        original, _ = _original_observations(reference, var)
        series = pd.Series(_point_field(original).values, index=pd.DatetimeIndex(history_times))
        if np.isinf(series).any():
            raise SchemaError("Infinite historic station values are not valid training records")
        state = _fit_history(series, var, _metadata(source, target, "units"), site["entity_id"])
        entry = state[site["entity_id"]]
        entry.update(station_series_history=True, station_crs=site["crs"], station_lat=site["lat"],
                     station_lon=site["lon"], physical_variable=_metadata(source, target, "physical_variable"),
                     temporal_semantics=actual_meaning, time_basis="UTC")
        receipts["entity_history"] = dict(status="DERIVED", records=entry["training_count"], station=site["entity_id"],
            source_id=reference.attrs.get("source_id"), training_end=entry["training_end"], measured_history=True,
            actual_parent_verified=True)
        return replace(context, parameters=dict(params, entity_history=state, resource_preparation=receipts))
    except _ERRORS as exc:
        receipts["entity_history"] = dict(status="BLOCKED", reason=str(exc))
        # Do not fall back to a prebound map when a supplied prior failed the
        # transformed-parent comparison.
        return replace(context, parameters=dict(params, entity_history=None, resource_preparation=receipts))


def validate_daily_eqm_binding(role, prior, primary, variable, *, cutoff):
    """Guard the original EQM grid and its earlier exact-support calibration."""
    field = prior[variable]
    target = primary[variable]
    _not_protected(prior, field)
    splits = {str(a["split"]).strip().casefold() for a in (prior.attrs, field.attrs) if a.get("split")}
    if splits != {"train"} or ("split" in prior and not np.all(
            np.char.lower(np.asarray(prior.split.values).astype(str)) == "train")):
        raise SchemaError("EQM requires strictly prior train-only calibration values")
    source_id, prior_id = primary.attrs.get("source_id"), prior.attrs.get("source_id")
    if not source_id or not prior_id or (source_id == prior_id) != (role == "historical_simulation"):
        raise SchemaError("EQM needs a same-source historical simulation and a separate authoritative training reference")
    dims = tuple(d for d in target.dims if d != "time")
    if (len(dims) != 2 or tuple(d for d in field.dims if d != "time") != dims
            or any(d not in prior.coords or not field[d].equals(target[d]) for d in dims)
            or not _as_crs(prior.attrs.get("crs")).equals(_as_crs(primary.attrs.get("crs")))):
        raise SchemaError("EQM training and application require the same actual grid and CRS")
    if any(not _metadata(primary, target, key)
           or _metadata(prior, field, key) != _metadata(primary, target, key)
           for key in ("spatial_semantics", "physical_variable", "temporal_semantics")) or (
            _metadata(prior, field, "physical_definition") != _metadata(primary, target, "physical_definition")):
        raise SchemaError("EQM training and application need the same physical variable and spatial/temporal support")
    step = np.timedelta64(1, "D")
    times = _regular_times(prior, field, step)
    epochs = _regular_times(primary, target, step)
    _, history_bounds, convention = _intervals(prior, times, step, required=True)
    _, active_bounds, active_convention = _intervals(primary, epochs, step, required=True)
    cutoff = min(pd.Timestamp(cutoff), pd.Timestamp(active_bounds.values[0, 0])) if cutoff is not None else None
    if cutoff is None or not pd.Timestamp(times[-1]) < cutoff or pd.Timestamp(history_bounds.values[-1, 1]) > cutoff:
        raise SchemaError("EQM calibration labels or intervals overlap the original application")
    if convention != active_convention:
        raise SchemaError("EQM history and application use different daily interval label conventions")
    UnitEngine().affine(_metadata(prior, field, "units"), _metadata(primary, target, "units"))


def select_daily_eqm_trial_support(prior, primary, original, variable):
    """Crop a prior only after confirming it shares the original uncut grid."""
    dims = tuple(d for d in original[variable].dims if d != "time")
    if len(dims) != 2 or any(d not in original.indexes or d not in prior.indexes
                            or not original.indexes[d].equals(prior.indexes[d]) for d in dims):
        raise SchemaError("EQM historical grids must exactly match the original, not just a sampled subset")
    for dim in dims:
        bounds = original[dim].attrs.get("bounds")
        if bounds and (bounds not in original or bounds not in prior or not original[bounds].equals(prior[bounds])):
            raise SchemaError("EQM historical cell bounds differ from the original grid")
    return prior.sel({d: primary[d] for d in dims})
