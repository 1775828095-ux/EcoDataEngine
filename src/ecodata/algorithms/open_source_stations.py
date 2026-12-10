"""Station adapters for official PyKrige and MetPy; no local interpolation kernels."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from scipy.spatial import Delaunay

from ecodata.algorithms.contracts import AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.algorithms.open_source_spatial import finish, grid_target
from ecodata.core.exceptions import SchemaError


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def station_inputs(context, minimum=3):
    paired=context.parameters.get('paired_target',False)
    if paired:
        source=context.sources[0].dataset
        if (not source.attrs.get('crs') or not {'point','lat','lon'}<=set(source.coords)
                or source.lat.dims!=('point',) or source.lon.dims!=('point',)
                or context.variable not in source or source[context.variable].dims!=('point',)):
            raise SchemaError('Explicit paired point target and CRS required')
        target=source;axes=('point',)
    else:
        source, target, axes = grid_target(context)
    table = context.observations
    if table is None or not {"longitude", "latitude", "value", "split", "unit"}.issubset(table):
        raise SchemaError("INPUT_REQUIREMENT_MISSING: longitude/latitude/value/split/unit observations")
    train = table.loc[table.split.eq("train")].copy()
    if "time" in train and train.time.nunique() > 1:
        raise SchemaError("Select a single observation time; do not merge different time windows")
    original_count = len(train)
    train = train.dropna(subset=["longitude", "latitude", "value"])
    if len(train) < minimum or train.duplicated(["longitude", "latitude"]).any():
        raise SchemaError("Insufficient unique training stations or duplicate station positions")
    if not np.isfinite(train[["longitude", "latitude", "value"]].to_numpy(float)).all():
        raise SchemaError("Non-finite station values or coordinates")
    src_unit = source[context.variable].attrs.get("units")
    if train.unit.nunique() != 1:
        raise SchemaError("Unit mismatch; multiple units in observation batch")
    obs_unit = str(train.unit.iloc[0])
    if src_unit and obs_unit != src_unit:
        from ecodata.engines.units import UnitEngine

        try:
            scale, offset = UnitEngine().affine(obs_unit, src_unit)
        except Exception as exc:
            raise SchemaError("Unit mismatch; use UnitEngine before station interpolation") from exc
        train["value"] = train["value"].to_numpy(float) * scale + offset
        train["unit"] = str(src_unit)
    elif not src_unit:
        raise SchemaError("Unit mismatch; use UnitEngine before station interpolation")
    observation_crs = context.parameters.get("observation_crs")
    if not observation_crs:
        raise SchemaError("INPUT_REQUIREMENT_MISSING: observation_crs")
    crs = CRS.from_user_input(source.attrs["crs"])
    target_x, target_y = ((target.lon.values,target.lat.values) if paired else
                        np.meshgrid(target[axes[1]].values, target[axes[0]].values))
    metric = CRS.from_proj4(f"+proj=aeqd +lat_0={float(np.mean(target_y))} +lon_0={float(np.mean(target_x))} +datum=WGS84 +units=m") if crs.is_geographic else crs
    tx = Transformer.from_crs(crs, metric, always_xy=True)
    sx = Transformer.from_crs(observation_crs, metric, always_xy=True)
    x, y = sx.transform(train.longitude.to_numpy(float), train.latitude.to_numpy(float))
    xx, yy = tx.transform(target_x, target_y)
    points = np.column_stack([x, y])
    query = np.column_stack([xx.ravel(), yy.ravel()])
    if np.linalg.matrix_rank(points - points.mean(0)) < 2:
        raise SchemaError("Collinear station positions cannot identify a 2D field")
    outside = Delaunay(points).find_simplex(query) < 0
    return source, target, axes, train, points, query, outside, original_count - len(train)


class PyKrigePlugin:
    def __init__(self, method):
        self.method = method
        dimensional = method.endswith("3d")
        auxiliary = method == "regression"
        caps = ("observation_interpolation", "three_dimensional_interpolation") if dimensional else ("observation_interpolation",)
        if auxiliary:
            caps += ("auxiliary_variable_estimation",)
        if method == "universal":
            caps += ("external_drift_estimation",)
        self.spec = AlgorithmSpec(
            f"station.pykrige_{method}", f"PyKrige {method}", installed("pykrige") or "not installed",
            "observation_interpolation", "available" if installed("pykrige") else "dependency_missing",
            ("station_table", "target_grid"), ("continuous",), requires_observations=True,
            requires_auxiliary=auxiliary, compute="medium", license="BSD-3-Clause", backend="PyKrige",
            source_url="https://github.com/GeoStat-Framework/PyKrige", capabilities=caps,
            preconditions=("training_station_split", "explicit_crs", "same_unit", "z_coordinate" if dimensional else "noncollinear_stations"),
            input_contract={"source_arity": 1, "source_roles": ["target_geometry"], "semantic_types": ["continuous"], "requires_observations": True,
                            "spatial_kind": "stations", "requires_auxiliary": auxiliary},
            output_contract={"kind": "3d_grid" if dimensional else "grid", "uncertainty": method != "regression"},
            verification_evidence=("tests/test_algorithm_library_expansion.py",))

    def compatibility(self, context):
        reasons = []
        if self.spec.status != "available":
            reasons.append("PyKrige dependency missing")
        if context.semantic_type != "continuous":
            reasons.append("Kriging only accepts continuous physical variables")
        try:
            inputs = station_inputs(context, 4)
            if self.method.endswith("3d") and ("z" not in inputs[3] or context.parameters.get("target_z") is None or context.parameters.get("vertical_unit") != "m"):
                reasons.append("INPUT_REQUIREMENT_MISSING: z, target_z and vertical_unit=m")
            elif self.method.endswith("3d"):
                self.target_levels(context)
                if not np.isfinite(inputs[3].z.to_numpy(float)).all():
                    reasons.append("3D Kriging requires finite training-station elevations")
            if self.method == "regression" and not context.auxiliaries:
                reasons.append("INPUT_REQUIREMENT_MISSING: continuous covariate grid")
            if context.auxiliaries and self.method in {"universal", "universal3d", "regression"}:
                covariate_arrays(context, inputs[3], inputs[1], inputs[2], allow_masked_queries=(
                    self.method == "universal" and context.parameters.get("mask_missing_query_covariates", False)))
        except (SchemaError, IndexError, ValueError, TypeError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons), ("Kriging extrapolation is an estimate; variance is model-dependent",))

    @staticmethod
    def target_levels(context):
        levels = np.atleast_1d(np.asarray(context.parameters["target_z"], dtype=float))
        if levels.ndim != 1 or not levels.size or not np.isfinite(levels).all() or len(np.unique(levels)) != levels.size:
            raise ValueError("3D Kriging requires finite, unique target elevations in one dimension")
        return levels

    def run(self, context):
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        source, target, axes, train, points, query, outside, dropped = station_inputs(context, 4)
        values = train.value.to_numpy(float)
        kwargs = {"variogram_model": context.parameters.get("variogram_model", "linear"), "pseudo_inv": True}
        variance = None
        if self.method == "ordinary":
            from pykrige.ok import OrdinaryKriging
            estimator = OrdinaryKriging(points[:, 0], points[:, 1], values, **kwargs)
            prediction, variance = estimator.execute("points", query[:, 0], query[:, 1])
        elif self.method == "universal":
            from pykrige.uk import UniversalKriging
            if context.auxiliaries:
                drift, target_drift = covariate_arrays(context, train, target, axes,
                    allow_masked_queries=context.parameters.get("mask_missing_query_covariates", False))
                kwargs.update(drift_terms=["specified"], specified_drift=[drift[:, i] for i in range(drift.shape[1])])
                execute_kwargs = {"specified_drift_arrays": [target_drift[:, i] for i in range(target_drift.shape[1])]}
            else:
                kwargs.update(drift_terms=["regional_linear"])
                execute_kwargs = {}
            estimator = UniversalKriging(points[:, 0], points[:, 1], values, **kwargs)
            if context.auxiliaries and context.parameters.get("mask_missing_query_covariates", False):
                valid_query = np.isfinite(target_drift).all(axis=1)
                selected = {"specified_drift_arrays": [v[valid_query] for v in execute_kwargs["specified_drift_arrays"]]}
                prediction, variance = np.full(len(query), np.nan), np.full(len(query), np.nan)
                prediction[valid_query], variance[valid_query] = estimator.execute(
                    "points", query[valid_query, 0], query[valid_query, 1], **selected)
            else:
                prediction, variance = estimator.execute("points", query[:, 0], query[:, 1], **execute_kwargs)
        elif self.method == "regression":
            from pykrige.rk import RegressionKriging
            from sklearn.linear_model import Ridge
            drift, target_drift = covariate_arrays(context, train, target, axes)
            estimator = RegressionKriging(regression_model=Ridge(), n_closest_points=min(10, len(train)),
                                         variogram_model=kwargs["variogram_model"], verbose=False)
            estimator.fit(drift, points, values)
            prediction = estimator.predict(target_drift, query)
        else:
            from pykrige.ok3d import OrdinaryKriging3D
            from pykrige.uk3d import UniversalKriging3D
            cls = OrdinaryKriging3D if self.method == "ordinary3d" else UniversalKriging3D
            if self.method == "universal3d":
                kwargs["drift_terms"] = ["regional_linear"]
            estimator = cls(points[:, 0], points[:, 1], train.z.to_numpy(float), values, **kwargs)
            z = self.target_levels(context)
            prediction, variance = estimator.execute("points", np.tile(query[:, 0], len(z)),
                                                     np.tile(query[:, 1], len(z)), np.repeat(z, len(query)))
        coords = ({name: target[name] for name in target.coords} if axes==('point',) else
                  {axis: target[axis] for axis in axes})
        dims = axes
        if self.method.endswith("3d"):
            coords["z"] = z
            dims = ("z",) + axes
        shape = tuple(len(coords[d]) for d in dims)
        output = xr.Dataset({context.variable: (dims, np.asarray(prediction).reshape(shape))}, coords=coords)
        if self.method.endswith("3d"):
            output.z.attrs["units"] = "m"
        if variance is not None:
            output["kriging_variance"] = (dims, np.asarray(variance).reshape(shape))
        report = {"backend": "PyKrige", "version": self.spec.version, "method": self.method,
                  "training_count": len(train), "dropped_records": dropped,
                  "outside_station_hull_fraction": float(outside.mean()),
                  "test_used_for_fitting": False, "auxiliary_used": bool(context.auxiliaries)}
        return finish(context, self.spec, output, report, started)


def covariate_arrays(context, train, target, axes, *, allow_masked_queries=False):
    station, query = [], []
    converter = Transformer.from_crs(context.parameters["observation_crs"], context.sources[0].dataset.attrs["crs"], always_xy=True)
    station_x, station_y = converter.transform(train.longitude.values, train.latitude.values)
    for ds in context.auxiliaries:
        if ds.attrs.get("crs") != context.sources[0].dataset.attrs.get("crs"):
            raise SchemaError("Covariate CRS differs from target grid")
        for field in ds.data_vars.values():
            if axes == ('point',) and {'lat', 'lon'} <= set(field.dims):
                if field.attrs.get('data_kind') != 'continuous' or not field.attrs.get('units'):
                    raise SchemaError('Covariate needs confirmed continuous semantics and units')
                station.append(field.interp(lon=xr.DataArray(station_x,dims='station'),
                                             lat=xr.DataArray(station_y,dims='station')).values)
                query.append(field.interp(lon=xr.DataArray(target.lon.values,dims='point'),
                                           lat=xr.DataArray(target.lat.values,dims='point')).values)
                continue
            if not set(axes).issubset(field.dims):
                continue
            if field.attrs.get("data_kind") != "continuous" or not field.attrs.get("units"):
                raise SchemaError("Covariate needs confirmed continuous semantics and units")
            station.append(field.interp({axes[1]: xr.DataArray(station_x, dims="station"),
                                         axes[0]: xr.DataArray(station_y, dims="station")}).values)
            # Interpolating an already identical masked grid can propagate a
            # neighbour's NaN into an otherwise valid pixel. No resampling is
            # needed when coordinates are exactly the requested coordinates.
            same_grid = all(np.array_equal(field[a].values, target[a].values) for a in axes)
            query.append((field.transpose(*axes).values if same_grid else
                          field.interp({a: target[a] for a in axes}).values).ravel())
    if not station:
        raise SchemaError("No suitable covariate variables")
    a, b = np.column_stack(station), np.column_stack(query)
    masked = allow_masked_queries
    if (not np.isfinite(a).all() or (not masked and not np.isfinite(b).all())
            or not np.isfinite(b).all(axis=1).any()
            or np.linalg.matrix_rank(np.column_stack([np.ones(len(a)), a])) < a.shape[1] + 1):
        raise SchemaError("Covariate coverage is incomplete or training covariates are rank-deficient")
    return a, b


def station_plugins():
    return tuple(PyKrigePlugin(method) for method in ("ordinary", "universal", "regression", "ordinary3d", "universal3d")) + tuple(
        MetPyStationPlugin(method) for method in ("linear", "natural_neighbor", "barnes", "cressman")) + (MetPyVerticalPlugin(),)


class MetPyStationPlugin:
    def __init__(self, method):
        self.method = method
        self.spec = AlgorithmSpec(
            f"station.metpy_{method}", f"MetPy {method}", installed("metpy") or "not installed",
            "observation_interpolation", "available" if installed("metpy") else "dependency_missing",
            ("station_table", "target_grid"), ("continuous",), requires_observations=True,
            license="BSD-3-Clause", backend="MetPy", source_url="https://github.com/Unidata/MetPy",
            capabilities=("observation_interpolation", "irregular_spatial_interpolation"),
            preconditions=("training_station_split", "explicit_crs", "same_unit", "noncollinear_stations"),
            input_contract={"source_arity": 1, "source_roles": ["target_geometry"], "semantic_types": ["continuous"], "spatial_kind": "stations", "requires_observations": True},
            output_contract={"kind": "grid", "outside_hull": "missing" if method in {"linear", "natural_neighbor"} else "radius_dependent"},
            verification_evidence=("tests/test_algorithm_library_expansion.py",))

    def compatibility(self, context):
        reasons = []
        if self.spec.status != "available":
            reasons.append("MetPy dependency missing")
        if context.semantic_type != "continuous":
            reasons.append("Station interpolation requires continuous data")
        try:
            station_inputs(context)
        except (SchemaError, IndexError, ValueError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons), ("Uncovered regions remain NaN; no hidden extrapolation",))

    def run(self, context):
        from metpy.interpolate import interpolate_to_points
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        source, target, axes, train, points, query, outside, dropped = station_inputs(context)
        options = {key: context.parameters[key] for key in ("minimum_neighbors", "gamma", "kappa_star", "search_radius") if key in context.parameters}
        values = interpolate_to_points(points, train.value.to_numpy(float), query, interp_type=self.method, **options)
        output = xr.Dataset({context.variable: (axes, np.asarray(values).reshape(tuple(target.sizes[a] for a in axes)))},
                            coords=({name:target[name] for name in target.coords} if axes==('point',) else
                                    {axis: target[axis] for axis in axes}))
        report = {"backend": "MetPy", "version": self.spec.version, "method": self.method,
                  "training_count": len(train), "dropped_records": dropped,
                  "outside_station_hull_fraction": float(outside.mean()),
                  "nan_fraction": float(np.isnan(values).mean()), "test_used_for_fitting": False}
        return finish(context, self.spec, output, report, started)


class MetPyVerticalPlugin:
    def __init__(self):
        self.spec = AlgorithmSpec(
            "vertical.metpy", "MetPy vertical interpolation", installed("metpy") or "not installed",
            "vertical_interpolation", "available" if installed("metpy") else "dependency_missing",
            ("vertical_profile",), ("continuous",), license="BSD-3-Clause", backend="MetPy",
            source_url="https://github.com/Unidata/MetPy", capabilities=("vertical_interpolation",),
            preconditions=("vertical_coordinate", "explicit_vertical_unit", "target_levels"),
            input_contract={"source_arity": 1, "semantic_types": ["continuous"], "vertical": True},
            output_contract={"kind": "vertical_profile"}, verification_evidence=("tests/test_algorithm_library_expansion.py",))

    @staticmethod
    def _levels(context):
        source = context.sources[0].dataset
        field = source[context.variable]
        axis = context.parameters.get("vertical_coordinate")
        if not axis:
            candidates = [name for name in field.dims if name in field.coords
                          and field[name].attrs.get("standard_name") == "air_pressure"]
            axis = candidates[0] if len(candidates) == 1 else None
        if not axis or axis not in field.dims or axis not in field.coords or field[axis].dims != (axis,):
            raise SchemaError("INPUT_REQUIREMENT_MISSING: one explicit vertical coordinate on the field")
        coordinate = field[axis]
        unit = coordinate.attrs.get("units")
        target = context.parameters.get("target_levels")
        if not unit or target is None:
            raise SchemaError("INPUT_REQUIREMENT_MISSING: vertical unit and explicit target_levels")
        target_unit = context.parameters.get("target_vertical_unit") or unit
        original, desired = np.asarray(coordinate.values, float), np.asarray(target, float)
        pressure_scales = {"Pa": 1., "hPa": 100., "mbar": 100.}
        is_pressure = (coordinate.attrs.get("standard_name") == "air_pressure"
                       or unit in pressure_scales)
        if target_unit != unit:
            if not is_pressure or unit not in pressure_scales or target_unit not in pressure_scales:
                raise SchemaError("Only declared pressure units can be automatically converted on a vertical axis")
            original = original * (pressure_scales[unit] / pressure_scales[target_unit])
        if (original.size < 2 or desired.ndim != 1 or desired.size == 0
                or not np.isfinite(original).all() or not np.isfinite(desired).all()
                or np.unique(original).size != original.size or np.unique(desired).size != desired.size):
            raise SchemaError("Vertical coordinates and target levels need unique finite levels")
        if desired.min() < original.min() or desired.max() > original.max():
            raise SchemaError("Vertical extrapolation is not allowed")
        if context.parameters.get("log_vertical") and (
                not is_pressure or (original <= 0).any() or (desired <= 0).any()):
            raise SchemaError("Log-pressure interpolation requires positive pressure levels")
        return axis, original, desired, target_unit

    def compatibility(self, context):
        reasons = []
        if self.spec.status != "available" or context.semantic_type != "continuous":
            reasons.append("MetPy unavailable or incompatible semantics")
        if not context.sources:
            return Compatibility(False, ("Missing source",))
        try:
            self._levels(context)
        except (ValueError, TypeError, KeyError, SchemaError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from metpy.interpolate import interpolate_1d, log_interpolate_1d
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        source = context.sources[0].dataset
        axis, original, levels, units = self._levels(context)
        field = source[context.variable].transpose(axis, ...)
        indices = {value: i for i, value in enumerate(original)}
        exact = all(level in indices for level in levels)
        vertical_metadata = dict(source[axis].attrs, units=units)
        bounds = vertical_metadata.pop("bounds", None)
        if exact:
            output = source.isel({axis: [indices[level] for level in levels]}).assign_coords(
                {axis: (axis, levels, vertical_metadata)})
            if bounds and bounds in source:
                old_unit = source[axis].attrs["units"]
                if old_unit == units:
                    output[axis].attrs["bounds"] = bounds
                else:
                    output = output.drop_vars(bounds)
        else:
            fn = log_interpolate_1d if context.parameters.get("log_vertical", False) else interpolate_1d
            coordinate = original.reshape((original.size,) + (1,) * (field.ndim - 1))
            values = fn(levels, coordinate, field.values, axis=0)
            output = source.drop_dims(axis).assign_coords({axis: (axis, levels, vertical_metadata)})
            output[context.variable] = xr.DataArray(values, dims=field.dims).transpose(*source[context.variable].dims)
            for i, level in enumerate(levels):
                if level in indices:
                    output[context.variable][{axis: i}] = source[context.variable].isel({axis: indices[level]})
        if not np.isfinite(output[context.variable]).any():
            raise SchemaError("Vertical conversion produced no finite values")
        return finish(context, self.spec, output, dict(backend="MetPy", method="exact selection" if exact else "interpolation",
            source_unit=source[axis].attrs["units"], output_unit=units, source_levels=original.size,
            target_levels=levels.tolist(), log_vertical=context.parameters.get("log_vertical", False),
            omitted_vertical_fields=sorted(set(source.data_vars)-set(output.data_vars))), started)
