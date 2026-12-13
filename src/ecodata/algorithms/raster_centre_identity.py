"""Conservative proof of protected identity for centre-value resampling only."""

import numpy as np
import xarray as xr


_CENTRE_PROXY_SUPPORT = frozenset({"grid_estimate", "cell_mean", "cell_median", "cell_min", "cell_max"})
_EXACT_CENTRE_INTERPOLATORS = frozenset({
    "raster_task.fusion.idw", "raster_task.station.metpy_linear", "raster_task.station.pykrige_ordinary",
})
_DEGREE_UNITS = {"lat": {"degrees_north", "degree_north", "degrees_n", "degree_n", "degrees", "degree"},
                 "lon": {"degrees_east", "degree_east", "degrees_e", "degree_e", "degrees", "degree"}}
_MAX_CELLS = 2_000_000


def _valid_axis(coord, axis):
    if coord is None or coord.dims != (axis,) or coord.size < 2 or coord.dtype.kind not in "fiu":
        return False
    unit = coord.attrs.get("units")
    if unit is not None and str(unit).strip().lower() not in _DEGREE_UNITS[axis]:
        return False
    values = coord.values
    if not np.isfinite(values).all() or not (
        np.all(values[1:] > values[:-1]) or np.all(values[1:] < values[:-1])
    ):
        return False
    if axis == "lat":
        return bool(np.all((values >= -90) & (values <= 90)))
    return bool(np.all((values >= -180) & (values < 180)) or np.all((values >= 0) & (values < 360)))


def _metadata_matches(declarations, key, expected):
    return key not in declarations or (
        isinstance(declarations[key], str) and declarations[key] == expected
    )


def _valid_bounds(dataset, axis, name):
    if not isinstance(name, str) or name not in dataset:
        return False
    bounds = dataset[name]
    if bounds.ndim != 2 or axis not in bounds.dims or bounds.dtype.kind not in "fiu":
        return False
    edges = bounds.transpose(axis, ...).values
    if edges.shape != (dataset.sizes[axis], 2) or not np.isfinite(edges).all():
        return False
    limits = (-90, 90) if axis == "lat" else (-180, 360)
    centers = dataset[axis].values
    return bool(np.all((edges >= limits[0]) & (edges <= limits[1])) and
                np.all(edges.min(axis=1) < centers) and np.all(centers < edges.max(axis=1)))


def _same_explicit_target(source, target, variable):
    """Verify target-file geometry and semantics; equal array dimensions alone never suffice."""
    if not isinstance(target, xr.Dataset) or target.attrs.get("crs") != source.attrs.get("crs"):
        return False
    if "time" in target.coords and ("time" not in source.coords or not source.time.equals(target.time)):
        return False
    if variable in target and any(not _metadata_matches(target[variable].attrs, key, source[variable].attrs.get(key))
            for key in ("units", "physical_variable", "physical_definition", "spatial_semantics", "temporal_semantics")):
        return False
    for axis in ("lat", "lon"):
        tc = target.coords[axis] if axis in target.coords else None
        if not _valid_axis(tc, axis) or not np.array_equal(source[axis].values, tc.values):
            return False
        sb, tb = source[axis].attrs.get("bounds"), tc.attrs.get("bounds")
        if tb is not None and (
                not _valid_bounds(source, axis, sb) or not _valid_bounds(target, axis, tb)
                or not np.array_equal(source[sb].transpose(axis, ...).values, target[tb].transpose(axis, ...).values)):
            return False
    return True


def exact_centre_identity(context, identifier):
    """Receipt, or None if there is any unresolved contract or useful work to do."""
    if (identifier not in _EXACT_CENTRE_INTERPOLATORS
            or context.semantic_type != "continuous" or len(context.sources) != 1
            or (context.observations is not None and not context.observations.empty)
            or context.auxiliaries or context.parameters.get("paired_target")
            or context.parameters.get("require_uncertainty")
            or context.model_constraints.get("require_uncertainty")):
        return None
    source = context.sources[0].dataset
    field = source.get(context.variable)
    if (field is None or source.attrs.get("crs") != "EPSG:4326" or field.dims != ("lat", "lon")
            or field.dtype.kind not in "fiu" or field.size > _MAX_CELLS
            or not _metadata_matches(field.attrs, "data_kind", "continuous")):
        return None
    unit, physical, support = (field.attrs.get(k) for k in ("units", "physical_variable", "spatial_semantics"))
    for value in (unit, physical):
        if not isinstance(value, str) or value.strip().lower() in {"", "unknown", "unconfirmed"}:
            return None
    if unit != context.model_constraints.get("unit", "1") or not isinstance(support, str) or support not in _CENTRE_PROXY_SUPPORT:
        return None
    for declarations in (context.parameters, context.model_constraints):
        if any(not _metadata_matches(declarations, key, expected) for key, expected in (
                ("unit", unit), ("output_unit", unit), ("target_unit", unit), ("target_crs", "EPSG:4326"),
                ("physical_variable", physical), ("target_physical_variable", physical),
                ("target_spatial_semantics", support), ("target_temporal_semantics", field.attrs.get("temporal_semantics")))):
            return None
        # This adapter does not produce a new time interval or time slice.
        for key in ("target_times", "raster_target_times"):
            if key in declarations:
                try:
                    actual = field.coords["time"]
                    requested = np.atleast_1d(np.asarray(declarations[key], dtype="datetime64[ns]"))
                    if actual.ndim != 0 or actual.dtype.kind != "M" or requested.shape != (1,) or (
                            np.isnat(requested).any() or actual.values != requested[0]):
                        return None
                except (TypeError, ValueError, KeyError):
                    return None
    for axis, target in (("lat", context.target_lat), ("lon", context.target_lon)):
        try:
            target = np.asarray(target)
        except (TypeError, ValueError):
            return None
        # xarray can synthesize a RangeIndex-like variable through .get;
        # a dimension with no coordinate has no established geographic labels.
        coord = field.coords[axis] if axis in field.coords else None
        if (target.ndim != 1 or target.dtype.kind not in "fiu" or not _valid_axis(coord, axis)
                or not np.array_equal(coord.values, target)):
            return None
        bounds = coord.attrs.get("bounds")
        if bounds is not None and not _valid_bounds(source, axis, bounds):
            return None
    target_grid = context.parameters.get("target_grid")
    if target_grid is not None and not _same_explicit_target(source, target_grid, context.variable):
        return None
    values = field.values
    if not np.isfinite(values).all() or (context.model_constraints.get("nonnegative") and (values < 0).any()):
        return None
    for key in ("_FillValue", "missing_value"):
        if key in field.attrs and np.isin(values, np.asarray(field.attrs[key])).any():
            return None
    if "qc_flag" in source:
        flags = source["qc_flag"]
        if not set(flags.dims) <= {"lat", "lon"} or not np.isin(flags.values, ("VALID", "FUSED_VALID")).all():
            return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION", reason_code="FINITE_RASTER_ON_EXACT_TARGET_GRID",
                reason="上游二维栅格已完整覆盖同一目标网格；本次重采样不增加信息，保留上游结果。",
                executed=False, algorithm=identifier, preserved_source_index=0, crs="EPSG:4326",
                physical_variable=physical, unit=unit, spatial_semantics=support,
                dimensions={axis: field.sizes[axis] for axis in ("lat", "lon")})
