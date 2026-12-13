"""Station adapters for official PyKrige and MetPy; no local interpolation kernels."""
from __future__ import annotations

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import pandas as pd
import re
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


def _is_utc_basis(*values):
    labels = {str(value).strip().casefold() for value in values if value not in (None, "")}
    return bool(labels) and labels <= {"utc", "etc/utc", "z", "+00:00"}


def verified_station_epoch(train, context):
    """Return the actual observation instant, not a guessed timezone or nominal date."""
    if "time" not in train or train.time.isna().any():
        return None
    declared = (context.observations.attrs.get("time_basis"), context.parameters.get("observation_time_basis"))
    for attrs in (context.observations.attrs,):
        semantics = attrs.get("temporal_semantics")
        if semantics and str(semantics).strip().casefold() not in {"instant","instantaneous","point_in_time"}:
            return None
    declared_utc = _is_utc_basis(*declared)
    if any(value not in (None, "") for value in declared) and not declared_utc:
        return None
    stamps = []
    for value in train.time:
        if not isinstance(value, (str, np.datetime64, pd.Timestamp)):
            return None
        if isinstance(value, str) and not re.search(r"[T ]\d{2}:\d{2}", value):
            return None
        try:
            stamp = pd.Timestamp(value)
        except (ValueError, TypeError):
            return None
        if pd.isna(stamp) or (stamp.tz is None and not declared_utc):
            return None
        stamps.append(stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC"))
    if not stamps or len(set(stamps)) != 1:
        return None
    return stamps[0].tz_localize(None).to_datetime64()


def training_station_keys(train, context):
    """Ephemeral matching of canonical station bounds; store fingerprints, not raw station values."""
    transform = Transformer.from_crs(context.parameters["observation_crs"], "EPSG:4326", always_xy=True)
    lon, lat = transform.transform(train.longitude.to_numpy(float), train.latitude.to_numpy(float))
    names = (str(item).strip().casefold() for item in train.station_id.dropna()) if "station_id" in train else ()
    tokens = [f"loc|{y:.7f}|{x:.7f}" for x, y in zip(lon, lat)]
    tokens.extend(f"id|{name}" for name in names if name)
    return sorted({sha256(item.encode()).hexdigest() for item in tokens})


def _epoch_for_targets(epoch, *grids, label="Kriging"):
    if epoch is None:
        return None
    for grid in grids:
        if "time" not in grid.coords:
            continue
        clock = grid.time
        if (clock.size != 1 or clock.dtype.kind != "M" or np.isnat(clock.values).any()
                or not _is_utc_basis(clock.attrs.get("timezone"), clock.attrs.get("time_basis"),
                                     grid.attrs.get("time_basis"), grid.attrs.get("timezone"))):
            # A declared but unverifiable geometry clock cannot validate the relation.
            return None
        if np.asarray(clock).ravel()[0] != epoch:
            raise SchemaError(f"{label} observations and explicit grid epoch differ")
    return epoch


def _declared_kriging_height_reference(source, target, train, context):
    """Check submitted height metadata; a horizontal CRS is not a vertical datum."""
    from ecodata.engines.units import UnitEngine

    declared_units = [context.parameters.get("vertical_unit")]
    declared_units.extend(context.observations.attrs[key] for key in ("vertical_unit", "z_units")
                          if key in context.observations.attrs)
    if "elevation_unit" in train:
        declared_units.extend(train.elevation_unit.unique())
    if any(not isinstance(unit, str) or not UnitEngine().equivalent(unit, "m")
           for unit in declared_units):
        raise SchemaError("Kriging training and target elevations must have explicitly compatible metre units")
    frames = [context.observations.attrs[key] for key in ("vertical_datum", "z_vertical_datum")
              if key in context.observations.attrs]
    if "vertical_datum" in train:
        frames.extend(train.vertical_datum.unique())
    declared_frame = {str(frame).strip() for frame in frames}
    if (any(frame.casefold() in {"", "nan", "none", "unknown", "<na>"} for frame in declared_frame)
            or len(declared_frame) > 1):
        raise SchemaError("Kriging training elevations must describe a single explicit vertical datum")
    training_frame = next(iter(declared_frame), None)
    geometry_frames = {str(grid.attrs["vertical_datum"]).strip() for grid in (source, target)
                       if grid.attrs.get("vertical_datum")}
    if geometry_frames and geometry_frames != {training_frame}:
        raise SchemaError("Kriging training elevations and target geometry have different or unverified vertical datums")
    return training_frame


class PyKrigePlugin:
    def __init__(self, method):
        from .metpy_measured_residual import ORDINARY_RESOURCE, ORDINARY_TARGET, RESOURCE, RESULT_TARGET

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
                            "spatial_kind": "stations", "requires_auxiliary": auxiliary,
                            **({"optional_resources":[ORDINARY_RESOURCE,ORDINARY_TARGET]} if method=="ordinary" else ({"optional_resources":[RESOURCE,RESULT_TARGET]} if method in {"universal","regression"} else {}))},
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
            _epoch_for_targets(verified_station_epoch(inputs[3], context), inputs[0], inputs[1])
            if self.method.endswith("3d") and ("z" not in inputs[3] or context.parameters.get("target_z") is None or context.parameters.get("vertical_unit") != "m"):
                reasons.append("INPUT_REQUIREMENT_MISSING: z, target_z and vertical_unit=m")
            elif self.method.endswith("3d"):
                self.target_levels(context)
                _declared_kriging_height_reference(inputs[0], inputs[1], inputs[3], context)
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
        auxiliary_used = False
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
                auxiliary_used = True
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
            auxiliary_used = True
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
        epoch = _epoch_for_targets(verified_station_epoch(train, context), source, target)
        if epoch is not None:
            coords["time"] = xr.DataArray(epoch, attrs={"timezone": "UTC", "standard_name": "time"})
        elif "time" in coords:
            # A geometry coordinate alone does not identify the epoch of training observations.
            coords.pop("time")
        dims = axes
        if self.method.endswith("3d"):
            coords["z"] = z
            dims = ("z",) + axes
        shape = tuple(len(coords[d]) for d in dims)
        output = xr.Dataset({context.variable: (dims, np.asarray(prediction).reshape(shape))}, coords=coords)
        if self.method.endswith("3d"):
            output.z.attrs["units"] = "m"
            if datum := _declared_kriging_height_reference(source, target, train, context):
                output.z.attrs["vertical_datum"] = datum
        if variance is not None:
            output["kriging_variance"] = (dims, np.asarray(variance).reshape(shape))
        output.attrs["station_interpolation_origin"] = self.spec.id
        if epoch is not None:
            output.attrs["time_basis"] = "UTC"
        # The source field supplies geometry, not measured/cell-area
        # provenance for the station model's point prediction.
        provenance = dict(spatial_semantics="point_estimate", source_role="model_estimate",
                          ecodata_resource_provenance="model_estimate")
        output.attrs.update(provenance)
        output[context.variable].attrs.update(provenance)
        report = {"training_station_keys": training_station_keys(train, context),
                  "verified_observation_epoch": None if epoch is None else str(epoch),
                  "backend": "PyKrige", "version": self.spec.version, "method": self.method,
                  "training_count": len(train), "dropped_records": dropped,
                  "outside_station_hull_fraction": float(outside.mean()),
                  "test_used_for_fitting": False, "auxiliary_supplied": bool(context.auxiliaries),
                  "auxiliary_used": auxiliary_used}
        if self.method.endswith("3d"):
            report["target_elevations_m"] = [float(level) for level in z]
            if datum := output.z.attrs.get("vertical_datum"):
                report["verified_metre_vertical_datum"] = datum
        if self.method=="ordinary":
            from .metpy_measured_residual import BOUND as RESIDUAL_BOUND, TOKEN as RESIDUAL_TOKEN

            scope=context.parameters.get(RESIDUAL_BOUND)
            if isinstance(scope,tuple) and len(scope)==2 and scope[0] is RESIDUAL_TOKEN:
                if axes!=("lat","lon") or outside.any() or epoch is None or not np.isfinite(prediction).all():
                    raise SchemaError("Ordinary measured residual target must be inside the actual measured hull at the verified UTC")
                background=source[context.variable].interp(lat=target.lat,lon=target.lon)
                if not np.isfinite(background).all():
                    raise SchemaError("Ordinary measured residual has incomplete live background coverage")
                unit=source[context.variable].attrs["units"]
                output["ordinary_live_background"]=(dims,background.values,dict(units=unit))
                output["ordinary_measured_residual"]=(dims,output[context.variable].values.copy(),dict(units=unit))
                output[context.variable].values+=background.values
                output=output.rename({"kriging_variance":"ordinary_residual_variance"})
                output.ordinary_residual_variance.attrs.update(
                    variance_scope="conditional uncertainty of measured residual fit only, not total model uncertainty")
                from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                                 spatial_support_basis="live native centre model and independently measured Ordinary residual")
                report.update(parent_input_role="live_model_background",parent_numeric_values_used=True,
                              verified_independent_measured_residual_parent=scope[1],total_uncertainty_estimated=False)
        if self.method in {"ordinary3d","universal3d"}:
            from .ordinary3d_native_background import BOUND as OK3_BOUND, TOKEN as OK3_TOKEN

            scope=context.parameters.get(OK3_BOUND)
            if isinstance(scope,tuple) and len(scope)==4 and scope[0] is OK3_TOKEN:
                _,bg,datum,op=scope
                if any(not np.array_equal(output[k],bg[k]) for k in dims) or not np.isfinite(output[context.variable]).all():
                    raise SchemaError("3D residual output must retain the actual original model geometry and metre levels")
                unit=source[context.variable].attrs["units"]
                tag=self.method
                output[tag+"_live_background"]=(dims,bg.values,dict(units=unit))
                output[tag+"_measured_residual"]=(dims,output[context.variable].values.copy(),dict(units=unit))
                output[context.variable].values+=bg.values
                output=output.rename({"kriging_variance":tag+"_residual_variance"})
                output[tag+"_residual_variance"].attrs.update(
                    variance_scope="conditional uncertainty of measured residual fit only, not total model uncertainty")
                output.z.attrs["vertical_datum"]=datum
                report.update(independent_measured_3d_residual=True,total_uncertainty_estimated=False)
                if self.method=="ordinary3d":
                    if op=="station.pykrige_regression":
                        from .regression_single_height_ordinary3d import BOUND as SINGLE_HEIGHT

                        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                        height=context.parameters[SINGLE_HEIGHT]
                        for attrs in (output.attrs,output[context.variable].attrs):
                            attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
                        output.attrs.update(actual_live_regression_plane_m=height,remaining_heights_use_independent_native_profile=True)
                        report.update(verified_live_regression_metre_plane=height,
                            remaining_heights_use_independent_native_profile=True,not_pressure=True)
                    else:
                        report["live_native_nearest_background_used"]=True
                else:
                    report["live_native_universal3d_numeric_parent"]=op
        from .station_rf_separate_model_fit import FOREST_FIT_SCOPE

        if self.method == "regression" or (self.method == "ordinary" and context.parameters.get(FOREST_FIT_SCOPE) is True):
            from .gp_observation_interpolation_parent import attest, RECEIPT

            if site_fit := attest(context,source,self.spec.id,train,epoch,dropped=dropped,axes=axes):
                report[RECEIPT]=site_fit
        if self.method == "universal" and epoch is not None and axes == ("lat","lon"):
            measured = context.observations.attrs
            identity = measured.get("source_id")
            crs = measured.get("crs")
            from pyproj.exceptions import CRSError
            try:
                verified_crs = bool(crs) and CRS.from_user_input(crs).equals(
                    CRS.from_user_input(context.parameters["observation_crs"]),ignore_axis_order=True)
            except (CRSError,ValueError,TypeError):
                verified_crs = False
            physical = source[context.variable].attrs.get("physical_variable")
            if (isinstance(identity,str) and identity.strip() and verified_crs
                    and measured.get("source_role") in {"measured","observation","observations","station_observations"}
                    and measured.get("temporal_semantics") in {"instantaneous","instant","point_in_time"}
                    and {"station_id","qc_flag","variable"} <= set(train) and not dropped
                    and physical and set(train.variable)=={physical}
                    and train.station_id.notna().all() and train.station_id.is_unique
                    and not train.station_id.astype(str).str.strip().eq("").any()
                    and train.qc_flag.eq("VALID").all()):
                from .gp_pressure_parent import cohort_receipt

                report["_universal_measured_cohort"] = cohort_receipt(context,train)
        from .station_live_drift import complete as complete_model_drift

        report=complete_model_drift(context,output,source,epoch,outside,report)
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


METPY_TARGET_ROLE = "station_interpolation_target_grid"
METPY_CENTRE_SUPPORT = "station-interpolated estimate at target centres"


def metpy_geometry_context(context):
    """A geometry-only context resource belongs to standalone MetPy, not B."""
    from dataclasses import replace

    approved = context.parameters.get(METPY_TARGET_ROLE)
    if approved is None:
        return context
    if (context.parameters.get("paired_target")
            or not isinstance(approved, xr.Dataset) or approved.data_vars
            or set(approved.coords) not in ({"lat", "lon"}, {"y", "x"})
            or not approved.attrs.get("crs")):
        raise SchemaError("Explicit station interpolation target must be a geometry-only rectilinear grid with CRS")
    for axis in approved.coords:
        values = approved[axis]
        if (values.dims != (axis,) or values.size < 2 or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all() or len(np.unique(values)) != values.size):
            raise SchemaError("Station interpolation target requires finite unique coordinates on its own axes")
    return replace(context, parameters=dict(context.parameters, target_grid=approved))


class MetPyStationPlugin:
    def __init__(self, method):
        from .metpy_measured_residual import RESOURCE as METPY_MEASURED, RESULT_TARGET as METPY_RESIDUAL_TARGET
        from .metpy_point_measured_residual import RESOURCE as POINT_METPY_OBS

        self.method = method
        self.spec = AlgorithmSpec(
            f"station.metpy_{method}", f"MetPy {method}", installed("metpy") or "not installed",
            "observation_interpolation", "available" if installed("metpy") else "dependency_missing",
            ("station_table", "target_grid"), ("continuous",), requires_observations=True,
            license="BSD-3-Clause", backend="MetPy", source_url="https://github.com/Unidata/MetPy",
            capabilities=("observation_interpolation", "irregular_spatial_interpolation"),
            preconditions=("training_station_split", "explicit_crs", "same_unit", "noncollinear_stations"),
            input_contract={"source_arity": 1, "source_roles": ["target_geometry"], "semantic_types": ["continuous"], "spatial_kind": "stations", "requires_observations": True,
                            "optional_resources": [METPY_TARGET_ROLE, *([METPY_MEASURED,METPY_RESIDUAL_TARGET] if method in {"natural_neighbor","cressman","barnes"} else
                                [POINT_METPY_OBS,METPY_MEASURED,METPY_RESIDUAL_TARGET] if method=="linear" else [])]},
            output_contract={"kind": "grid", "outside_hull": "missing" if method in {"linear", "natural_neighbor"} else "radius_dependent"},
            verification_evidence=("tests/test_algorithm_library_expansion.py",))

    def compatibility(self, context):
        reasons = []
        if self.spec.status != "available":
            reasons.append("MetPy dependency missing")
        if context.semantic_type != "continuous":
            reasons.append("Station interpolation requires continuous data")
        try:
            source, target, _, train, *_ = station_inputs(metpy_geometry_context(context))
            _epoch_for_targets(verified_station_epoch(train, context),source,target,label="MetPy")
        except (SchemaError, IndexError, ValueError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons), ("Uncovered regions remain NaN; no hidden extrapolation",))

    def run(self, context):
        from metpy.interpolate import interpolate_to_points
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        source, target, axes, train, points, query, outside, dropped = station_inputs(metpy_geometry_context(context))
        options = {key: context.parameters[key] for key in ("minimum_neighbors", "gamma", "kappa_star", "search_radius") if key in context.parameters}
        values = interpolate_to_points(points, train.value.to_numpy(float), query, interp_type=self.method, **options)
        target_coords = (target.coords if axes == ("point",) else {axis: target[axis] for axis in axes})
        coords = {}
        for name, coordinate in target_coords.items():
            if name == "time":
                continue
            # A scalar time can be attached to every horizontal coordinate;
            # strip it unless independently verified from the observations.
            if "time" in coordinate.coords and coordinate.time.ndim == 0:
                coordinate = coordinate.reset_coords("time", drop=True)
            coords[name] = coordinate
        epoch = _epoch_for_targets(verified_station_epoch(train, context), source, target, label="MetPy")
        if epoch is not None:
            coords["time"] = xr.DataArray(epoch,attrs={"timezone":"UTC","standard_name":"time"})
        output = xr.Dataset({context.variable: (axes, np.asarray(values).reshape(tuple(target.sizes[a] for a in axes)))},
                            coords=coords)
        # MetPy estimates station values at query centres, not integrals or
        # means over the target cells. Do not inherit support from the geometry field.
        output[context.variable].attrs.update(spatial_semantics="point_estimate",
                                              spatial_support_basis=METPY_CENTRE_SUPPORT)
        output.attrs["spatial_semantics"] = "point_estimate"
        if self.method=="natural_neighbor":
            # Retained when exported, even if a receiving geometry declares an area.
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            for attrs in (output.attrs,output[context.variable].attrs):
                attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
        if epoch is not None:
            output.attrs["time_basis"] = "UTC"
        report = {"backend": "MetPy", "version": self.spec.version, "method": self.method,
                  "training_count": len(train), "dropped_records": dropped,
                  "outside_station_hull_fraction": float(outside.mean()),
                  "nan_fraction": float(np.isnan(values).mean()), "test_used_for_fitting": False,
                  "parent_input_role": "target_geometry", "parent_numeric_values_used": False,
                  "verified_observation_epoch": None if epoch is None else str(epoch)}
        from .metpy_measured_residual import BOUND as METPY_RESIDUAL_BOUND, TOKEN as METPY_RESIDUAL_TOKEN

        if self.method=="linear":
            from .metpy_point_measured_residual import finish as finish_point_residual

            scoped=finish_point_residual(context,output,source,epoch,outside,report)
            if scoped is not None:
                return finish(context,self.spec,output,scoped,started)
        prior=context.parameters.get(METPY_RESIDUAL_BOUND)
        if self.method in {"natural_neighbor","linear","cressman","barnes"} and isinstance(prior,tuple) and len(prior)==2 and prior[0] is METPY_RESIDUAL_TOKEN:
            if (axes!=("lat","lon") or outside.any() or not np.isfinite(values).all() or epoch is None):
                raise SchemaError("Measured residual needs every final centre inside the actual measured station hull")
            baseline=source[context.variable].interp(lat=target.lat,lon=target.lon)
            if not np.isfinite(baseline).all():
                raise SchemaError("Measured residual background is not finite at every approved target")
            unit=source[context.variable].attrs["units"]
            output["metpy_live_background"]=((axes),baseline.values,dict(units=unit))
            output["metpy_measured_residual"]=((axes),output[context.variable].values.copy(),dict(units=unit))
            output[context.variable].values=baseline.values+output[context.variable].values
            if prior[1]=="constraint.series_nonnegative" and (output[context.variable]<0).any():
                raise SchemaError(f"Measured {self.method.title()} residual would leave the PM2.5 physical range; did not silently clip")
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_support_basis=f"live model plus {self.method} measured residual")
            output.attrs.update(support)
            output[context.variable].attrs.update(support)
            report.update(parent_input_role="live_model_background",parent_numeric_values_used=True,
                          verified_independent_measured_residual_parent=prior[1])
            return finish(context,self.spec,output,report,started)
        from .station_rf_separate_model_fit import FOREST_FIT_SCOPE

        from .station_snapshot_fallback import METPY_DONOR

        fallback_donor=context.parameters.get(METPY_DONOR) is True and self.method in {"barnes","cressman"}
        if self.method in {"natural_neighbor","cressman"} or (
                self.method in {"linear","barnes"} and (context.parameters.get(FOREST_FIT_SCOPE) is True or fallback_donor)):
            from .gp_observation_interpolation_parent import attest, RECEIPT

            if site_fit := attest(context,source,self.spec.id,train,epoch,dropped=dropped,axes=axes):
                report[RECEIPT]=site_fit
                output.attrs["station_interpolation_origin"]=self.spec.id
                for attrs in (output.attrs,output[context.variable].attrs):
                    attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
        if self.method == "barnes":
            # The later affine stage may check independence without receiving
            # raw training coordinates or values as extra output fields.
            output.attrs["station_interpolation_origin"] = self.spec.id
            report["training_station_keys"] = training_station_keys(train, context)
        if context.parameters.get(METPY_TARGET_ROLE) is not None:
            report["target_geometry_source"] = "explicit_scoped_station_interpolation_target_grid"
        if self.method=="natural_neighbor":
            from .metpy_centre_total_error import attest as attest_total_error_recipe

            report.update(attest_total_error_recipe(context,source,target,output,report))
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
            if not candidates:
                from .ordinary3d_live_height_axis import verified_height_axis

                axis = verified_height_axis(context.sources[0],field)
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
        declared_pressure = coordinate.attrs.get("standard_name") == "air_pressure"
        is_pressure = declared_pressure or unit in pressure_scales
        if declared_pressure and unit not in pressure_scales:
            # Linear interpolation in an unchanged unit can preserve valid
            # pressure aliases (for example hectopascal). It must still
            # reject a height or a unitless synthetic index labelled pressure.
            try:
                from metpy.units import units as registry

                pressure_units = registry.get_dimensionality(unit) == registry.get_dimensionality("Pa")
            except (ImportError, TypeError, ValueError, LookupError, AttributeError):
                pressure_units = False
            if not pressure_units:
                raise SchemaError("Declared air_pressure requires a physical pressure unit, not height or an index")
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
        sample_statistic_receipt = {}
        original_field = source[context.variable]
        statistic = original_field.attrs.get("spatial_statistic")
        if (not exact and source[axis].attrs.get("standard_name") == "air_pressure"
                and statistic in {"sample_min","sample_max","sample_mean","sample_median"}
                and original_field.attrs.get("spatial_semantics") == "grid_estimate"):
            statistic_kind = statistic.removeprefix("sample_")
            output[context.variable].attrs.update(spatial_statistic="interpolated_"+statistic,
                source_spatial_statistic=statistic,
                spatial_support_basis=f"vertical interpolation of retained per-level sample {statistic_kind}, not a new verified statistic")
            sample_statistic_receipt[f"destination_sample_{statistic_kind}_verified"]=False
        return finish(context, self.spec, output, dict(backend="MetPy", method="exact selection" if exact else "interpolation",
            vertical_coordinate=axis, source_unit=source[axis].attrs["units"], output_unit=units, source_levels=original.size,
            target_levels=levels.tolist(), log_vertical=context.parameters.get("log_vertical", False),
            omitted_vertical_fields=sorted(set(source.data_vars)-set(output.data_vars)),**sample_statistic_receipt), started)
