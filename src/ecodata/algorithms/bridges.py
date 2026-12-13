"""First-class executable bridge plugins adapting units, CRS, grids, points, and temporal scales."""
from __future__ import annotations

from hashlib import sha256
from time import perf_counter
import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.engines.units import UnitEngine, normalize_unit


def _resolve_target_unit(context: AlgorithmContext) -> str | None:
    if context.parameters.get("target_unit"):
        return str(context.parameters["target_unit"])
    if len(context.sources) >= 2 and context.variable in context.sources[1].dataset:
        return context.sources[1].dataset[context.variable].attrs.get("units")
    return None


def _point_coords(dataset: xr.Dataset) -> tuple[np.ndarray, np.ndarray, str] | None:
    for lat_key, lon_key in (("lat", "lon"), ("latitude", "longitude"), ("y", "x")):
        if lat_key in dataset and lon_key in dataset:
            lat, lon = dataset[lat_key], dataset[lon_key]
            if lat.ndim != 1 or lon.ndim != 1 or (lat.dims != lon.dims and lat.size != 1):
                continue
            lat_vals = np.asarray(lat.values, dtype=float)
            lon_vals = np.asarray(lon.values, dtype=float)
            if lat_vals.size == lon_vals.size and lat_vals.size and np.isfinite(lat_vals).all() and np.isfinite(lon_vals).all():
                return lat_vals, lon_vals, str(dataset.attrs.get("crs") or "EPSG:4326")
    return None


class UnitHarmonizeBridge:
    """Convert a physical field and optional uncertainty to a declared or sibling unit via UnitEngine."""

    spec = AlgorithmSpec(
        id="units.harmonize",
        name="Physical unit harmonization bridge",
        version="1",
        category="unit_conversion",
        status="available",
        input_kinds=("grid", "time_series", "point_table"),
        semantic_types=("continuous", "accumulation", "integer_count"),
        physical_constraints=("dimensional_equivalence", "explicit_source_unit"),
        capabilities=("unit_conversion", "metadata_harmonization"),
        input_contract={
            "min_sources": 1,
            "source_roles": ["field", "target_unit_reference"],
            "parameter_domains": {},
        },
        output_contract={"kind": "grid", "preserves_structure": True, "unit_harmonized": True},
        backend="cf-xarray + Pint UnitEngine affine dimensional transform",
        license="project",
    )

    @staticmethod
    def _uncertainty_scale(context, target, engine):
        """Check the associated 1-sigma unit separately from the value unit."""
        name = context.parameters.get("uncertainty_variable", "uncertainty")
        parent = context.sources[0]
        dataset = parent.dataset
        # Genuine QA has its own scale-dependent *source spread*. Converting
        # the main variable without also converting that spread mislabels it.
        # Preserve its distinction from independently calibrated total error.
        if (name=="uncertainty" and name not in dataset and parent.history
                and parent.history[-1].method=="fusion.quality_aware"
                and dataset.attrs.get("fusion_method")=="fusion.quality_aware"
                and "fusion_uncertainty" in dataset
                and dataset.fusion_uncertainty.attrs.get("long_name")=="weighted source spread"):
            name="fusion_uncertainty"
        if name == context.variable or name not in dataset:
            return None
        sigma = dataset[name]
        if (set(sigma.dims) != set(dataset[context.variable].dims) or sigma.dtype.kind not in "fiu"
                or sigma.attrs.get("uncertainty_for_variable", context.variable) != context.variable):
            raise SchemaError("Uncertainty must match the declared value field and its support axes")
        if sigma.attrs.get("uncertainty_kind", "standard_deviation") != "standard_deviation":
            raise SchemaError("Unit harmonization requires standard deviation uncertainty, not variance")
        sigma_unit = sigma.attrs.get("units")
        try:
            parsed = engine.parse(sigma_unit)
            # Pint cannot cast delta temperatures to offset units directly.
            # Their corresponding absolute labels have the same affine slope.
            affine_unit = {"delta_degree_Celsius": "degC", "delta_degree_Fahrenheit": "degF"}.get(str(parsed), sigma_unit)
            scale, _ = engine.affine(affine_unit, target)
        except (SchemaError, ValueError, TypeError) as exc:
            raise SchemaError("Uncertainty requires its own declared compatible unit: " + str(exc)) from exc
        if not np.isfinite(scale) or scale == 0:
            raise SchemaError("Uncertainty unit conversion needs a finite nonzero scale")
        return name, str(sigma_unit), abs(scale)

    @staticmethod
    def _learned_feature(context):
        if not context.sources or context.variable!="galileo_embedding":
            return None
        source=context.sources[0]
        field=source.dataset.get(context.variable)
        if field is None:
            return None
        ds=source.dataset
        if (ds.attrs.get("algorithm")=="features.galileo_nano"
                or field.attrs.get("source_role")=="learned_feature"
                or (source.history and source.history[-1].method=="features.galileo_nano")):
            return field

    def no_operation(self, context):
        field=self._learned_feature(context)
        if field is None or len(context.sources)!=1 or context.parameters.get("target_unit")!="1":
            return None
        from .native_nearest_edk import _protected

        parent=context.sources[0]
        if (_protected(parent.dataset.attrs,field.attrs) or not parent.history or parent.history[-1].method!="features.galileo_nano"
                or parent.dataset.attrs.get("processing_stage")!="feature_extraction"
                or field.dims!=("feature_y","feature_x","embedding")
                or field.attrs.get("units")!="1" or field.attrs.get("physical_variable")
                or not np.array_equal(field.embedding,np.arange(128))
                or not np.isfinite(field).all()):
            return None
        return dict(code="GALILEO_NATIVE_FEATURES_KEEP_DIMENSIONLESS",executed=False,
                    reason="原生 Galileo 特征已经是无物理单位的向量；原样保留，不运行单位转换",
                    preserved_source_index=0)

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, (f"Missing variable {context.variable} in source:0",))
        if self._learned_feature(context) is not None:
            return Compatibility(False, ("Galileo learned feature coordinates have no physical unit; do not convert them into percentages or physical measurements",))
        field = context.sources[0].dataset[context.variable]
        src_unit = field.attrs.get("units")
        if not src_unit or str(src_unit).casefold() in {"unknown", "未知"}:
            return Compatibility(False, ("Source unit is unknown; cannot harmonize safely",))
        target_unit = _resolve_target_unit(context)
        if not target_unit:
            return Compatibility(False, ("Explicit target_unit parameter or 2nd reference parent required",))
        try:
            engine = UnitEngine()
            engine.affine(src_unit, target_unit)
            self._uncertainty_scale(context, target_unit, engine)
        except Exception as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        target_unit = _resolve_target_unit(context)
        ds = context.sources[0].dataset.copy(deep=True)
        src_field = ds[context.variable]
        src_unit = str(src_field.attrs.get("units", ""))
        engine = UnitEngine()
        scale, offset = engine.affine(src_unit, target_unit)
        if not engine.equivalent(src_unit, target_unit):
            ds[context.variable] = engine.convert(src_field, target_unit)
        else:
            ds[context.variable].attrs = dict(src_field.attrs, units=normalize_unit(target_unit) or str(target_unit))
        receipt = {"from_unit": src_unit, "to_unit": str(target_unit), "scale": scale, "offset": offset}
        if own_conversion := self._uncertainty_scale(context, target_unit, engine):
            name, from_unit, sigma_scale = own_conversion
            sigma = ds[name]
            unc = sigma if sigma_scale == 1.0 else sigma * sigma_scale
            ds[name] = unc.assign_attrs(dict(sigma.attrs, units=ds[context.variable].attrs["units"]))
            if (name=="fusion_uncertainty" and sigma.attrs.get("long_name")=="weighted source spread"):
                ds[name].attrs["uncertainty_scope"]="weighted source spread; not total predictive uncertainty"
            receipt.update(uncertainty_variable=name, uncertainty_from_unit=from_unit,
                           uncertainty_scale=sigma_scale, uncertainty_offset_applied=False)
        record = TransformRecord(
            method=self.spec.id,
            parameters=receipt,
            input_rows=int(src_field.size),
            output_rows=int(ds[context.variable].size),
            elapsed_seconds=perf_counter() - started,
        )
        bundle = EcoDataBundle(ds, context.sources[0].history + (record,))
        return AlgorithmResult(bundle, self.spec.id, record.parameters)


class CRSReprojectBridge:
    """Reproject a rectilinear spatial grid onto target_crs or a sibling reference grid."""

    spec = AlgorithmSpec(
        id="bridge.reproject_crs",
        name="CRS and grid alignment bridge",
        version="1",
        category="geometric_alignment",
        status="available",
        input_kinds=("rectilinear_grid", "timed_grid"),
        semantic_types=("continuous", "categorical"),
        physical_constraints=("explicit_source_crs",),
        capabilities=("crs_reprojection", "geometric_alignment"),
        input_contract={
            "min_sources": 1,
            "source_roles": ["field", "target_grid"],
            "parameter_domains": {"resampling": ["nearest", "bilinear"]},
        },
        output_contract={"kind": "rectilinear_grid", "crs_aligned": True},
        backend="rasterio.warp.reproject / ecodata.fusion.alignment.reproject_fields",
        license="project",
    )

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        from .galileo_feature_crs import plan as nano_CRS

        try:
            if nano_CRS(context) is not None:
                return Compatibility(True,())
        except (ValueError,TypeError,SchemaError) as exc:
            return Compatibility(False,(str(exc),))
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, (f"Missing variable {context.variable} in source:0",))
        ds = context.sources[0].dataset
        from ecodata.spatial.regridding import TOTAL_REPROJECTION_REASON, requires_total_conservation

        if requires_total_conservation(ds, context.variable, context.semantic_type):
            return Compatibility(False, (TOTAL_REPROJECTION_REASON,))
        if not ds.attrs.get("crs"):
            return Compatibility(False, ("Source dataset missing explicit CRS",))
        dims = set(ds[context.variable].dims)
        if not ({"lat", "lon"}.issubset(dims) or {"y", "x"}.issubset(dims)):
            return Compatibility(False, ("CRS reprojection requires 2D rectilinear grid dimensions",))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        from .galileo_feature_crs import plan as nano_CRS, warp as warp_nano_features

        if typed := nano_CRS(context):
            return warp_nano_features(context,self.spec,typed,started)
        from pyproj import CRS
        from rasterio.transform import Affine
        from rasterio.warp import Resampling, calculate_default_transform, reproject
        from ecodata.spatial.regridding import mark_nonconservative_warp_support, normalize_grid_axes

        src_ds, _ = normalize_grid_axes(context.sources[0].dataset.copy(deep=True))
        method = str(context.parameters.get("resampling") or ("nearest" if context.semantic_type == "categorical" else "bilinear"))
        if method not in {"nearest", "bilinear"}:
            raise SchemaError("CRS bridge supports nearest or bilinear; use a declared conservative regridding operator for extensive data")
        if len(context.sources) >= 2:
            ref_ds, _ = normalize_grid_axes(context.sources[1].dataset)
            if {"lat", "lon"}.issubset(ref_ds.coords):
                from ecodata.fusion.alignment import reproject_fields

                variables = (context.variable, "uncertainty") if "uncertainty" in src_ds and "uncertainty" in ref_ds else (context.variable,)
                aligned, report = reproject_fields(src_ds, ref_ds, variables, "nearest" if method == "nearest" else "bilinear")
                record = TransformRecord(self.spec.id, report or {"method": method}, int(src_ds[context.variable].size), int(aligned[context.variable].size), perf_counter() - started)
                return AlgorithmResult(EcoDataBundle(aligned, context.sources[0].history + (record,)), self.spec.id, record.parameters)

        target_crs = CRS.from_user_input(context.parameters.get("target_crs") or "EPSG:4326")
        src_crs = CRS.from_user_input(src_ds.attrs["crs"])
        if src_crs == target_crs:
            record = TransformRecord(self.spec.id, {"skipped": True, "crs": target_crs.to_string()}, int(src_ds[context.variable].size), int(src_ds[context.variable].size), perf_counter() - started)
            return AlgorithmResult(EcoDataBundle(src_ds, context.sources[0].history + (record,)), self.spec.id, record.parameters)

        y_dim, x_dim = ("lat", "lon") if {"lat", "lon"}.issubset(src_ds[context.variable].dims) else ("y", "x")
        y_vals = np.asarray(src_ds[y_dim].values, dtype=float)
        x_vals = np.asarray(src_ds[x_dim].values, dtype=float)
        if len(y_vals) < 2 or len(x_vals) < 2:
            raise SchemaError("At least 2 coordinates per spatial axis required for CRS reprojection")
        dy = float(np.median(np.diff(y_vals)))
        dx = float(np.median(np.diff(x_vals)))
        if (not np.isfinite([dx, dy]).all() or min(dx, dy) <= 0
                or not np.allclose(np.diff(x_vals), dx) or not np.allclose(np.diff(y_vals), dy)):
            raise SchemaError("CRS reprojection requires regularly spaced, unique spatial axes")
        src_north_down = src_ds.isel({y_dim: slice(None, None, -1)})
        src_transform = Affine.translation(float(x_vals.min()) - dx / 2.0, float(y_vals.max()) + dy / 2.0) @ Affine.scale(dx, -dy)
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, target_crs, len(x_vals), len(y_vals),
            float(x_vals.min()) - dx / 2.0, float(y_vals.min()) - dy / 2.0,
            float(x_vals.max()) + dx / 2.0, float(y_vals.max()) + dy / 2.0,
        )
        resampling = Resampling.nearest if method == "nearest" else Resampling.bilinear
        field = src_north_down[context.variable]
        leading = tuple(d for d in field.dims if d not in (y_dim, x_dim))

        def warp_planes(arr, resampling):
            ordered = arr.transpose(*leading, y_dim, x_dim)
            shape = ordered.shape[:-2]
            frames = np.asarray(ordered.values, dtype=float).reshape(-1, len(y_vals), len(x_vals))
            warped = np.full((len(frames), dst_h, dst_w), np.nan, dtype=float)
            for idx in range(len(frames)):
                reproject(frames[idx], warped[idx], src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
                          dst_transform=dst_transform, dst_crs=target_crs, dst_nodata=np.nan, resampling=resampling)
            return warped[:, ::-1, :].reshape(*shape, dst_h, dst_w)

        dst_lon = dst_transform.c + (np.arange(dst_w) + 0.5) * dst_transform.a
        dst_lat_desc = dst_transform.f + (np.arange(dst_h) + 0.5) * dst_transform.e
        dst_lat = dst_lat_desc[::-1]
        geographic_wgs84 = target_crs.equals(CRS.from_epsg(4326))
        if geographic_wgs84:
            out_y, out_x = "lat", "lon"
            coords = {"lat": ("lat", dst_lat, {"units": "degrees_north", "standard_name": "latitude"}),
                      "lon": ("lon", dst_lon, {"units": "degrees_east", "standard_name": "longitude"})}
        elif target_crs.is_projected:
            # The warp returns linear CRS coordinates. Publish x/y at the
            # graph edge itself, not only when a final exporter fixes names.
            from rasterio.crs import CRS as RasterCRS

            out_y, out_x = "y", "x"
            unit, metres_per_unit = RasterCRS.from_wkt(target_crs.to_wkt()).linear_units_factor
            if metres_per_unit == 1.0:
                unit = "m"
            coords = {"y": ("y", dst_lat, {"units": unit, "standard_name": "projection_y_coordinate"}),
                      "x": ("x", dst_lon, {"units": unit, "standard_name": "projection_x_coordinate"})}
        else:
            out_y, out_x = y_dim, x_dim
            coords = {out_y: dst_lat, out_x: dst_lon}
        coords.update({name: coord for name, coord in field.coords.items()
                       if set(coord.dims) <= set(leading) and name not in coords})
        dims = (*leading, out_y, out_x)
        out_attrs = {**src_ds.attrs, "crs": target_crs.to_string()}
        if geographic_wgs84 or target_crs.is_projected:
            out_attrs.update(spatial_x=out_x, spatial_y=out_y)
        data_vars = {context.variable: (dims, warp_planes(field, resampling), dict(field.attrs))}
        for name in ("time_bounds", "time_qc"):
            if name in src_ds and "time" in leading:
                data_vars[name] = src_ds[name]
        if "uncertainty" in src_ds and set(src_ds["uncertainty"].dims) == set(field.dims):
            u_field = src_north_down["uncertainty"]
            data_vars["uncertainty"] = (dims, warp_planes(u_field, Resampling.bilinear), dict(u_field.attrs))
        out = xr.Dataset(data_vars, coords=coords, attrs=out_attrs)
        if "time" in field.coords and field.time.ndim == 0:
            from .unchanged_time_support import preserve_unchanged_time_support

            # Reprojection has not resampled time. A scalar physical interval
            # needs its original explicitly linked endpoints just like a time axis.
            if field.time.attrs.get("bounds") or field.time.encoding.get("bounds"):
                out = preserve_unchanged_time_support(src_ds,out)
        report = {"from_crs": src_crs.to_string(), "to_crs": target_crs.to_string(), "method": method}
        if src_crs.is_projected and geographic_wgs84:
            from .station_rf_pchip_background import attest_reprojected_model

            report.update(attest_reprojected_model(src_ds,out,context.variable,method))
        if mark_nonconservative_warp_support(src_ds, out, (context.variable,), method):
            report["destination_area_statistic_verified"] = False
            parent_history = context.sources[0].history
            if parent_history and parent_history[-1].method == "fusion.spatiotemporal_detail":
                # The new point estimates are not original measurements, even
                # when the original cell constraint was an observed quantity.
                out.attrs["source_role"] = "model_estimate"
                out[context.variable].attrs["source_role"] = "model_estimate"
        record = TransformRecord(self.spec.id, report, int(field.size), int(out[context.variable].size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out, context.sources[0].history + (record,)), self.spec.id, record.parameters)


def _grid_to_points_uncertainty_recipe(dataset, method):
    """Identity of the actual kernel/physical native grid, not of its values or dates."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    if not dataset.attrs.get("crs") or not {"lat", "lon"} <= set(dataset.coords):
        return None
    try:
        crs = CRS.from_user_input(dataset.attrs["crs"])
    except (CRSError, ValueError, TypeError):
        return None
    token = crs.to_authority()
    crs_label = ":".join(token) if token else crs.to_wkt()
    digest = sha256(f"ecodata:grid_to_points:sample-error:v1:{method}:{crs_label}".encode())
    for name in ("lat", "lon"):
        label = dataset[name]
        if label.dims != (name,) or label.dtype.kind not in "fiu" or not np.isfinite(label).all():
            return None
        digest.update(f"|{name}:{label.size}:".encode())
        digest.update(np.asarray(label, dtype="<f8").tobytes())
    return digest.hexdigest()


class GridToPointsBridge:
    """Sample a gridded field at target point/station coordinates."""

    spec = AlgorithmSpec(
        id="bridge.grid_to_points",
        name="Grid-to-points spatial sampling bridge",
        version="1",
        category="morphology_bridge",
        status="available",
        input_kinds=("rectilinear_grid", "timed_grid"),
        semantic_types=("continuous", "categorical"),
        capabilities=("grid_to_point_sampling", "morphology_bridge"),
        input_contract={
            "min_sources": 1,
            "source_roles": ["field", "target_points"],
            "parameter_domains": {"method": ["linear", "nearest"]},
        },
        output_contract={"kind": "point_table"},
        backend="xarray DataArray.interp with pyproj coordinate transform",
        license="project",
    )

    @staticmethod
    def _typed_feature_axis(context, dataset, field):
        """Keep each normalized feature identifiable and separate at sampled points."""
        if context.variable != "feature_stack" or "feature" not in field.dims:
            return None
        import json

        history = context.sources[0].history
        axis = field.coords.get("feature")
        msg = "Feature sampling requires an actual verified live semantic feature stack with per-feature normalization"
        if (not history or history[-1].method != "scale.semantic_stack"
                or dataset.attrs.get("processing_stage") != "semantic_cross_scale_feature_preparation"
                or field.dims != ("feature", "lat", "lon") or axis is None or axis.dims != ("feature",)
                or axis.dtype.kind not in "OUS" or field.attrs.get("units") != "1"
                or not np.isfinite(field.values).all()):
            raise SchemaError(msg)
        names = [str(name) for name in axis.values]
        try:
            recipe = json.loads(dataset.attrs["normalization"])
            valid = (names and len(set(names)) == len(names) and set(names) == recipe.keys()
                     and all(name.strip() and name in dataset
                             and dataset[name].dims == ("lat", "lon")
                             and recipe[name]["source_units"] == dataset[name].attrs.get("units")
                             and bool(recipe[name]["source_units"])
                             and np.isfinite([recipe[name]["mean"], recipe[name]["std"]]).all()
                             and recipe[name]["std"] > 0 for name in names))
        except (ValueError, KeyError, AttributeError, TypeError) as exc:
            raise SchemaError(msg) from exc
        if not valid:
            raise SchemaError(msg)
        return axis

    @staticmethod
    def _original_model_centres(context, ds, field):
        """Recognize declared native model estimates without certifying unknown point roles."""
        from .native_modeled_fallback import _declared_model
        from .native_nearest_edk import _identity
        from .native_preprocessed_ratio import _held

        if (len(context.sources) != 2 or context.sources[0].history or context.semantic_type != "continuous"
                or any(context.parameters.get(k) is not None for k in ("points_lat", "points_lon"))
                or field.dims != ("time", "lat", "lon") or not ds.attrs.get("crs")
                or not _identity(ds) or not all(field.attrs.get(key) for key in
                    ("units", "physical_variable", "physical_definition", "temporal_semantics"))
                or not _declared_model(ds, field)):
            return False
        geometry = context.sources[1].dataset
        if (_point_coords(geometry) is None or not geometry.attrs.get("crs")
                or _held(geometry, geometry)):
            return False
        target_time = geometry.coords.get("time")
        if target_time is not None and not target_time.equals(field.time):
            return False
        # Spatial QC cannot be transferred by interpolating its categorical codes.
        # Unresolved CF ancillary requirements also preclude certifying the new input.
        ancillary = str(field.attrs.get("ancillary_variables", "")).split()
        if set(ancillary) - {"qc_flag"} or ("qc_flag" in ancillary and "qc_flag" not in ds):
            return False
        if "qc_flag" in ds:
            qc = ds["qc_flag"]
            return qc.dims in ((), ("time",)) and bool(np.isin(qc, ["VALID", "FUSED_VALID"]).all())
        return True

    @staticmethod
    def _live_station_forest(context, dataset, field):
        """A live RF predicts a modeled value, not a measured point or area total."""
        from .station_rf_native_roles import A as WEATHER, BACKGROUND, JOINT, CLOCK, _is_surface, _protected

        history = context.sources[0].history
        if not history or history[-1].method not in {WEATHER,BACKGROUND,JOINT}:
            return None
        method=history[-1].method
        proof=history[-1].parameters
        if (not _is_surface(dataset,field) or proof.get(CLOCK)!=str(field.time.values)
                or proof.get("verified_distinct_same_utc_model_covariates") is not True
                or proof.get("estimated_at_grid_centres_not_measured") is not True
                or field.attrs.get("spatial_semantics")!="grid_estimate"
                or field.attrs.get("source_role")!="model_estimate" or not field.attrs.get("units")
                or not field.attrs.get("physical_variable") or _protected(dataset.attrs,field.attrs)
                or not np.isfinite(field.values).all()):
            raise SchemaError("Sampling station RF requires an actual verified same-UTC modeled surface with independent fit inputs")
        if len(context.sources)>=2:
            target=context.sources[1].dataset
            if _protected(target.attrs) or any(_protected(v.attrs) for v in target.data_vars.values()):
                raise SchemaError("Protected measurements cannot provide station RF point sampling support")
            time=target.coords.get("time")
            if time is not None and (time.ndim or time.dtype.kind!="M" or time.values!=field.time.values):
                raise SchemaError("Station RF point target must match the actual modeled UTC instant")
        return method

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        from .galileo_projected_feature_lattice import point_scope

        try:
            if point_scope(context) is not None:
                return Compatibility(True, ())
        except (SchemaError, ValueError, TypeError) as error:
            return Compatibility(False, (str(error),))
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("Source gridded variable missing",))
        dataset = context.sources[0].dataset
        field = dataset[context.variable]
        if not {"lat", "lon"}.issubset(field.dims):
            return Compatibility(False, ("Source field must carry lat and lon dimensions",))
        support = field.attrs.get("spatial_semantics", dataset.attrs.get("spatial_semantics"))
        if field.sizes["lat"] == field.sizes["lon"] == 1 and support in {"point", "point_estimate"}:
            return Compatibility(False, (
                "A single located station is not a raster; retain the original station series and recovery history",
            ))
        has_pts = (
            len(context.sources) >= 2 and _point_coords(context.sources[1].dataset) is not None
            or context.observations is not None
            or (context.parameters.get("points_lat") is not None and context.parameters.get("points_lon") is not None)
        )
        if not has_pts:
            return Compatibility(False, ("Target point coordinates required via 2nd parent, observations, or points_lat/points_lon",))
        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        try:
            selected_kriging_plane(context)
            self._typed_feature_axis(context, dataset, field)
            self._live_station_forest(context,dataset,field)
        except SchemaError as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        from .galileo_projected_feature_lattice import point_scope, point_result

        if proof := point_scope(context):
            return point_result(context,self.spec,proof,started)
        from pyproj import CRS, Transformer

        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        context, height = selected_kriging_plane(context)
        ds = context.sources[0].dataset
        field = ds[context.variable]
        method = str(context.parameters.get("method") or ("nearest" if context.semantic_type == "categorical" else "linear"))
        pts_crs = context.parameters.get("observation_crs") or ds.attrs.get("crs") or "EPSG:4326"
        if context.parameters.get("points_lat") is not None and context.parameters.get("points_lon") is not None:
            plat = np.asarray(context.parameters["points_lat"], dtype=float)
            plon = np.asarray(context.parameters["points_lon"], dtype=float)
        elif len(context.sources) >= 2 and (found := _point_coords(context.sources[1].dataset)) is not None:
            plat, plon, pts_crs = found
        else:
            obs = context.observations
            plat = np.asarray(obs["latitude"].to_numpy() if "latitude" in obs else obs["lat"].to_numpy(), dtype=float)
            plon = np.asarray(obs["longitude"].to_numpy() if "longitude" in obs else obs["lon"].to_numpy(), dtype=float)
        grid_crs = ds.attrs.get("crs") or pts_crs
        qx, qy = (Transformer.from_crs(CRS.from_user_input(pts_crs), CRS.from_user_input(grid_crs), always_xy=True).transform(plon, plat)
                  if CRS.from_user_input(pts_crs) != CRS.from_user_input(grid_crs) else (plon, plat))
        feature = self._typed_feature_axis(context, ds, field)
        if feature is not None and (not len(qx) or not (np.isfinite(qx).all() and np.isfinite(qy).all())
                or np.min(qx) < float(ds.lon.min()) or np.max(qx) > float(ds.lon.max())
                or np.min(qy) < float(ds.lat.min()) or np.max(qy) > float(ds.lat.max())):
            raise SchemaError("Normalized feature sampling requires survey points inside the actual regional grid")
        sampled_forest = self._live_station_forest(context,ds,field)
        if sampled_forest and (not len(qx) or not (np.isfinite(qx).all() and np.isfinite(qy).all())
                or np.min(qx)<float(ds.lon.min()) or np.max(qx)>float(ds.lon.max())
                or np.min(qy)<float(ds.lat.min()) or np.max(qy)>float(ds.lat.max())):
            raise SchemaError("Station RF sampling needs actual target points in the verified model footprint; no extrapolation")
        history=context.sources[0].history
        exact_survey=(bool(history) and history[-1].method=="fusion.spatiotemporal_detail" and len(context.sources)==2
                      and context.sources[1].dataset.attrs.get("source_role")=="target_geometry")
        if exact_survey:
            from .native_nearest_edk import _identity, _protected
            from .raster_reconstruction_task import _utc_declared

            approved=context.sources[1].dataset
            clock=approved.coords.get("time")
            if (_protected(approved.attrs) or set(approved.data_vars) or not _identity(approved)
                    or _identity(approved)==_identity(ds)
                    or any(context.parameters.get(k) is not None for k in ("points_lat","points_lon"))
                    or (clock is not None and (clock.dims!=field.time.dims or not _utc_declared(approved,clock)
                                                or not np.array_equal(clock,field.time)))
                    or not len(qx) or not (np.isfinite(qx).all() and np.isfinite(qy).all())
                    or np.min(qx)<float(ds.lon.min()) or np.max(qx)>float(ds.lon.max())
                    or np.min(qy)<float(ds.lat.min()) or np.max(qy)>float(ds.lat.max())):
                raise SchemaError("Detail point estimates need independent geometry-only approved coordinates in the model footprint and the actual UTC")
        sampled = field.interp(lat=xr.DataArray(qy, dims="point"), lon=xr.DataArray(qx, dims="point"), method=method)
        coords = {"point": np.arange(len(plat)), "lat": ("point", np.asarray(qy, float)), "lon": ("point", np.asarray(qx, float))}
        if "time" in sampled.coords and sampled.time.dims in ((), ("time",)):
            coords["time"] = sampled["time"]
        if height is not None:
            coords["z"] = ds["z"]
        attrs = dict(field.attrs)
        global_attrs = {**ds.attrs, "crs": str(grid_crs)}
        source_support = attrs.get("spatial_semantics", ds.attrs.get("spatial_semantics"))
        if feature is not None:
            coords["feature"] = feature
            provenance = dict(source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                              spatial_semantics="feature_sample_estimate")
            global_attrs.update(provenance, processing_stage="semantic_cross_scale_feature_sample")
            attrs = dict(provenance, units="1", data_kind="continuous",
                         long_name="sampled normalized model features; not physical station observations",
                         feature_normalization_attribute="normalization")
        elif sampled_forest:
            support=dict(spatial_semantics="point_estimate",source_spatial_semantics="grid_estimate",
                         source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                         spatial_support_basis="live station RF model centres sampled at point coordinates; not independent observations")
            attrs.update(support)
            global_attrs.update(support)
        elif source_support in {"cell_mean", "flux"}:
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            support = dict(spatial_semantics="point_estimate", source_spatial_semantics=source_support,
                           source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                           point_sampling_original_areal_support=source_support,
                           areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                           spatial_support_basis="source area values sampled at point coordinates; no target-cell statistic")
            attrs.update(support)
            global_attrs.update(support)
        elif (source_support == "grid_estimate" and len(context.sources)>=2 and context.sources[0].history
                and (event:=context.sources[0].history[-1]).method in {
                    "reconstruction.grid_gap_linear","reconstruction.grid_gap_cubic"}
                and event.parameters.get("visible_values_preserved") is True
                and event.parameters.get("reference_used") is False
                and type(event.parameters.get("grid_gap_recovered_cells")) is int
                and event.parameters["grid_gap_recovered_cells"]>0
                and ds.attrs.get("source_role") in {"model_estimate","model","simulation","forecast"}):
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            support = dict(spatial_semantics="point_estimate", source_spatial_semantics=source_support,
                           source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                           areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                           spatial_support_basis="recovered model values sampled at approved points, not observations")
            attrs.update(support)
            global_attrs.update(support)
        elif source_support == "grid_estimate" and self._original_model_centres(context, ds, field):
            support = dict(spatial_semantics="point_estimate", source_spatial_semantics="grid_estimate",
                           source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                           spatial_support_basis="sampled original model grid-centre estimates at target points")
            attrs.update(support)
            global_attrs.update(support)
        elif attrs.get("spatial_semantics") == "grid_estimate":
            attrs["spatial_semantics"] = "point"
        out = xr.Dataset({context.variable: (sampled.dims, np.asarray(sampled.values, float), attrs)},
                         coords=coords, attrs=global_attrs)
        from ecodata.algorithms.unchanged_time_support import preserve_unchanged_time_support

        out = preserve_unchanged_time_support(ds, out)
        if "qc_flag" in ds and ds.qc_flag.dims in ((), ("time",)) and set(ds.qc_flag.dims) <= set(out.dims):
            out["qc_flag"] = ds.qc_flag.variable
        receipt = {"method": method, "point_count": len(plat)}
        if out[context.variable].dims == ("time", "point"):
            from .native_preprocessed_ratio import _FIELDS as role_fields

            unresolved = []
            for name in sorted(role_fields.intersection(ds.variables) - {context.variable}):
                roles = ds[name]
                if roles.dims == () or (
                    roles.dims == ("time",) and roles.get_index("time").equals(out.get_index("time"))
                ):
                    # Spatial sampling preserves this clock. Role codes are categorical.
                    out[name] = roles.variable
                else:
                    unresolved.append(name)
            if unresolved:
                out.attrs["unresolved_sampled_role_fields"] = ",".join(unresolved)
        if height is not None:
            receipt["selected_height_m"] = height
        if feature is not None:
            receipt.update(verified_feature_labels=feature.values.tolist(),
                           typed_normalized_feature_samples=True, physical_measurements=False)
        elif sampled_forest:
            receipt.update(sampled_live_station_rf=sampled_forest,verified_model_epoch=str(field.time.values),
                           physical_measurements=False)
            if sampled_forest=="fusion.station_rf_weather":
                receipt["sampled_live_weather_rf"]=True
            elif sampled_forest=="fusion.station_rf_background":
                receipt["sampled_live_background_rf"]=True
            else:
                receipt["sampled_live_joint_rf"]=True
        elif source_support in {"cell_mean", "flux"}:
            receipt["sampled_source_areal_support"] = source_support
            if exact_survey:
                receipt.update(verified_original_detail_approved_geometry_only=True,physical_measurements=False)
        from .verified_native_sample_forest import SAMPLES, native_samples

        if proof:=native_samples(context,field,out,method):
            role=dict(source_role="model_estimate",spatial_semantics="point_estimate",
                      ecodata_resource_provenance="model_estimate",
                      spatial_support_basis="native model-centre samples; not observations")
            out.attrs.update(role)
            out[context.variable].attrs.update(role)
            receipt[SAMPLES]=proof
        if feature is None and (recipe := _grid_to_points_uncertainty_recipe(ds, method)):
            receipt["uncertainty_recipe_fingerprint"] = recipe
        record = TransformRecord(self.spec.id, receipt, int(field.size), int(out[context.variable].size),
                                 perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out, context.sources[0].history + (record,)), self.spec.id, record.parameters)


class PointsToGridBridge:
    """Grid point observations/table onto a rectilinear grid via IDW or linear triangulation."""

    spec = AlgorithmSpec(
        id="bridge.points_to_grid",
        name="Points-to-grid spatial interpolation bridge",
        version="1",
        category="morphology_bridge",
        status="available",
        input_kinds=("point_table", "station_table"),
        semantic_types=("continuous",),
        capabilities=("point_to_grid_interpolation", "morphology_bridge"),
        input_contract={
            "min_sources": 1,
            "source_roles": ["points", "target_geometry"],
            "parameter_domains": {"method": ["idw", "linear", "nearest"], "power": [1.0, 2.0, 3.0]},
        },
        output_contract={"kind": "rectilinear_grid"},
        backend="scipy cKDTree IDW / griddata",
        license="project",
    )

    @staticmethod
    def _target_axes(context: AlgorithmContext) -> tuple[np.ndarray, np.ndarray]:
        if len(context.sources) >= 2:
            ref = context.sources[1].dataset
            if any(axis not in ref.coords or ref[axis].dims != (axis,) for axis in ("lat", "lon")):
                raise ValueError("Target grid parent requires separate labelled lat and lon axes")
            axes = (ref.lat.values, ref.lon.values)
        elif context.target_lat is not None and context.target_lon is not None:
            axes = (context.target_lat, context.target_lon)
        else:
            raise ValueError("Point interpolation requires an explicit target grid")
        lat, lon = (np.asarray(axis, dtype=float) for axis in axes)
        if any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all()
               or np.unique(axis).size != axis.size for axis in (lat, lon)):
            raise ValueError("Target grid requires nonempty, finite and unique coordinate axes")
        return lat, lon

    @staticmethod
    def _selected_pressure(field):
        levels = [coord for coord in field.coords.values()
                  if coord.attrs.get("standard_name") == "air_pressure"]
        if not levels:
            return field, None
        if len(levels) != 1:
            raise ValueError("Point gridding needs one unambiguous declared pressure coordinate")
        coord = levels[0]
        pressure = np.asarray(coord.values)
        if (coord.name in {"time", "lat", "lon", "x", "y", "point"} or
                coord.dims not in ((), (coord.name,)) or pressure.size != 1
                or pressure.dtype.kind not in "iuf" or not np.isfinite(pressure).all()
                or not (pressure > 0).all() or coord.attrs.get("units") not in {"Pa", "hPa", "mbar"}
                or coord.attrs.get("bounds") or coord.encoding.get("bounds")):
            raise ValueError("Before point gridding, select exactly one declared physical level with a pressure unit; no layer pooling")
        if coord.ndim:
            field = field.isel({coord.name: 0})
        return field, field[coord.name]

    def _native_point_profiles(self,context,source,field):
        from ecodata.algorithms.pressure_plane import _pressure_axes, _utc_snapshot, _verified_values

        declared = _pressure_axes(field)
        if not any(coord.size > 1 and coord.name in field.dims for coord in declared):
            return None
        if len(declared) != 1:
            raise SchemaError("Point profiles require exactly one actual labelled pressure axis")
        pressure=declared[0]
        _verified_values(pressure)
        earlier=[record for record in context.sources[0].history if record.method=="vertical.metpy"]
        if (any(record.parameters.get("method") != "exact selection" for record in earlier)
                or source.attrs.get("algorithm_id")=="vertical.metpy" and not earlier):
            raise SchemaError("Before point gridding a converted profile, select exactly one declared physical level; "
                              "the multi-level route requires native pressure profiles, not vertically interpolated layers")
        if (field.dims != (pressure.name,"point") or "z" in field.coords
                or any(key not in source.coords or source[key].dims != ("point",) for key in ("lat","lon"))):
            raise SchemaError("Point profiles must share the same actual paired coordinates at every pressure")
        if not np.isfinite(field.values).all():
            raise SchemaError("Point gridding requires finite actual values at every pressure; do not fabricate missing pressure samples")
        _utc_snapshot(source,field)
        self._require_level_footprint(context,source,"Point pressure-profile")
        return pressure

    def _level_points(self, context):
        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        context, height = selected_kriging_plane(context, point=True)
        source = context.sources[0].dataset
        field = source[context.variable]
        profile=self._native_point_profiles(context,source,field) if height is None else None
        if profile is not None:
            return source,field,profile
        field, pressure = self._selected_pressure(field)
        if height is None:
            return source, field, pressure
        if pressure is not None:
            raise SchemaError("A verified metre-height point plane cannot also declare a pressure level")
        self._require_level_footprint(context,source,"Metre-height")
        return source,field,source.z

    def _require_level_footprint(self,context,source,label):
        from pyproj import CRS
        from scipy.spatial import Delaunay, QhullError, cKDTree

        target = context.sources[1].dataset if len(context.sources) >= 2 else None
        target_crs = (target.attrs.get("crs") if target is not None else None) or context.parameters.get("target_crs") or source.attrs.get("crs")
        if not source.attrs.get("crs") or not CRS.from_user_input(source.attrs["crs"]).equals(CRS.from_user_input(target_crs)):
            raise SchemaError(f"{label} point gridding requires the same actual target CRS")
        lat, lon, _ = _point_coords(source)
        tlat, tlon = self._target_axes(context)
        x, y = np.meshgrid(tlon, tlat)
        queries = np.column_stack([x.ravel(), y.ravel()])
        placed = np.column_stack([lon, lat])
        if (not np.isfinite(source[context.variable].values).all() or len(placed) < 3
                or len(np.unique(placed, axis=0)) != len(placed)
                or np.linalg.matrix_rank(placed - placed[0]) < 2):
            raise SchemaError(f"{label} point gridding requires finite values and non-collinear unique support")
        if np.all(cKDTree(placed).query(queries, k=1)[0] == 0):
            raise SchemaError(f"{label} point gridding has no new target coordinates; do not repeat existing samples")
        try:
            outside = (Delaunay(placed).find_simplex(queries) < 0).any()
        except QhullError as exc:
            raise SchemaError(f"Cannot verify the sampled footprint of the {label} point data") from exc
        if outside:
            raise SchemaError(f"{label} point gridding requires all target coordinates inside its actual sampled footprint")

    def _checked_rf_point_gridding(self,context,source,field):
        """Resample verified model points only inside their own footprint at the same instant."""
        from .station_rf_native_roles import A as WEATHER, JOINT, _protected
        from .raster_reconstruction_task import _utc_declared

        history=context.sources[0].history
        proof=history[-1].parameters if history and history[-1].method=="bridge.grid_to_points" else {}
        if proof.get("sampled_live_station_rf") not in {WEATHER,JOINT}:
            return None
        t=field.coords.get("time")
        target=context.sources[1].dataset if len(context.sources)>1 else None
        if (source.attrs.get("crs")!="EPSG:4326" or field.dims!=("point",)
                or field.attrs.get("spatial_semantics")!="point_estimate"
                or field.attrs.get("source_role")!="model_estimate" or _protected(source.attrs,field.attrs)
                or t is None or t.ndim or t.dtype.kind!="M" or np.isnat(t.values)
                or "time_bounds" in source or t.attrs.get("bounds") or t.encoding.get("bounds")
                or field.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(source,field)
                or proof.get("physical_measurements") is not False
                or proof.get("verified_model_epoch")!=str(t.values)):
            raise SchemaError("Station RF point-to-grid needs the actual modeled UTC point-sample receipt, never observed or areal values")
        if target is not None:
            epoch=target.coords.get("time")
            if (_protected(target.attrs) or any(_protected(v.attrs) for v in target.data_vars.values())
                    or (epoch is not None and (epoch.ndim or epoch.dtype.kind!="M" or epoch.values!=t.values))):
                raise SchemaError("Station RF point-to-grid needs separate non-protected target geometry at the original UTC instant")
        self._require_level_footprint(context,source,"Station RF")
        return str(t.values)

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("Point source variable missing",))
        ds = context.sources[0].dataset
        nominal = (context.semantic_type == "categorical"
                   or ds[context.variable].attrs.get("data_kind") == "categorical")
        if nominal and context.parameters.get("method") != "nearest":
            return Compatibility(False, ("Categorical point classes require nearest sample selection, not numeric interpolation",))
        points = _point_coords(ds)
        if points is None:
            return Compatibility(False, ("Point source must include lat/lon or latitude/longitude coordinates",))
        try:
            _, field, level = self._level_points(context)
            if level is not None and level.ndim:
                if field.sizes["point"] != len(points[0]):
                    raise ValueError("Every pressure layer must share the same actual point coordinates")
            elif len(set(field.dims) - {"time"}) != 1 or field.size // max(1, field.sizes.get("time", 1)) != len(points[0]):
                raise ValueError("Point coordinates must match one point axis at each time; select exactly one declared physical level first")
            self._target_axes(context)
            self._checked_rf_point_gridding(context,ds,field)
        except (TypeError, ValueError, SchemaError) as exc:
            return Compatibility(False, (str(exc),))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        from pyproj import CRS, Transformer
        from scipy.interpolate import griddata
        from scipy.spatial import cKDTree

        ds, field, physical_level = self._level_points(context)
        plat, plon, src_crs = _point_coords(ds)
        tlat, tlon = self._target_axes(context)
        target_crs = context.parameters.get("target_crs") or src_crs
        if len(context.sources) >= 2 and {"lat", "lon"}.issubset(context.sources[1].dataset.coords):
            target_crs = context.sources[1].dataset.attrs.get("crs") or src_crs
        if not CRS.from_user_input(src_crs).equals(CRS.from_user_input(target_crs)):
            plon, plat = Transformer.from_crs(src_crs, target_crs, always_xy=True).transform(plon, plat)
        method = str(context.parameters.get("method") or "idw")
        from .station_rf_points_lineage import KEY as FOREST_POINT_GRID, PROOF, original_point_fit

        from .verified_native_sample_forest import SAMPLES, PREDICTOR, native_target

        history=context.sources[0].history
        sampled_model=bool(history and history[-1].method=="bridge.grid_to_points"
                           and history[-1].parameters.get(SAMPLES))
        measured_forest_scope=context.parameters.get(FOREST_POINT_GRID) is True
        from .point_grid_total_error import KEY as SIGMA_SCOPE, proof as sigma_proof

        measured_sigma_scope=context.parameters.get(SIGMA_SCOPE) is True
        scoped_points = (original_point_fit(context, ds, field, method)
                         if (measured_forest_scope or measured_sigma_scope) and not sampled_model else None)
        power = float(context.parameters.get("power") or 2.0)
        glon, glat = np.meshgrid(tlon, tlat)
        query = np.column_stack([glon.ravel(), glat.ravel()])
        pts = np.column_stack([plon, plat])

        def _grid_one(values_1d: np.ndarray) -> np.ndarray:
            mask = np.isfinite(values_1d)
            if not mask.any():
                return np.full(glat.shape, np.nan, dtype=float)
            if method in {"linear", "nearest"}:
                out_arr = griddata(pts[mask], values_1d[mask], query, method=method)
                return out_arr.reshape(glat.shape)
            tree = cKDTree(pts[mask])
            dists, idxs = tree.query(query, k=min(8, int(mask.sum())))
            if dists.ndim == 1:
                dists, idxs = dists[:, None], idxs[:, None]
            vals = values_1d[mask][idxs]
            exact = dists[:, 0] == 0
            weights = 1.0 / np.maximum(dists, 1e-12) ** power
            est = np.sum(weights * vals, axis=1) / np.sum(weights, axis=1)
            est[exact] = vals[exact, 0]
            return est.reshape(glat.shape)

        is_profile=physical_level is not None and physical_level.ndim == 1
        if is_profile:
            axis=physical_level.name
            grid_data=np.stack([_grid_one(np.asarray(field.isel({axis:i}).values,dtype=float))
                                for i in range(field.sizes[axis])],axis=0)
            if not np.isfinite(grid_data).all():
                raise SchemaError("Point-profile gridding did not produce complete values at the actual supported pressures")
            dims=(axis,"lat","lon")
            coords={"lat":tlat,"lon":tlon,"time":field.time}
        elif "time" in field.dims:
            slices = [_grid_one(np.asarray(field.isel(time=t).values, dtype=float).ravel()) for t in range(field.sizes["time"])]
            grid_data = np.stack(slices, axis=0)
            dims = ("time", "lat", "lon")
            coords = {"time": ds["time"], "lat": tlat, "lon": tlon}
        else:
            grid_data = _grid_one(np.asarray(field.values, dtype=float).ravel())
            dims = ("lat", "lon")
            coords = {"lat": tlat, "lon": tlon}
            if "time" in field.coords and field.time.dims == ():
                # Only spatial coordinates changed. Carry the actual point
                # field's epoch, never a time from the target geometry.
                coords["time"] = field.time
        if physical_level is not None:
            coords[physical_level.name] = xr.DataArray(physical_level.values,dims=physical_level.dims,
                                                       attrs=dict(physical_level.attrs))
        # Interpolation places a point estimate at each target centre. A
        # point-measured flux density still is not an area-integrated flux.
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        attrs = dict(field.attrs, spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
        dataset_attrs = {**ds.attrs, "crs": target_crs, "spatial_semantics": "grid_estimate",
                         "areal_support_status":UNVERIFIED_CENTRE_SUPPORT}
        if context.semantic_type == "categorical" or field.attrs.get("data_kind") == "categorical":

            support = dict(spatial_semantics="category_point_estimate", source_role="model_estimate",
                           ecodata_resource_provenance="model_estimate", areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                           spatial_support_basis="nearest sampled point classes; no verified destination area shares")
            attrs.update(support)
            dataset_attrs.update(support)
        if is_profile:
            provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                spatial_support_basis="horizontal point interpolation at each actual pressure; not a measured area or vertical interpolation")
            attrs.update(provenance)
            dataset_attrs.update(provenance)
        out = xr.Dataset({context.variable: (dims, grid_data, attrs)},coords=coords,attrs=dataset_attrs)
        if "time_bounds" in ds and "time" in field.dims:
            out["time_bounds"] = ds.time_bounds
        elif "time" in coords and "time" not in field.dims:
            from ecodata.algorithms.unchanged_time_support import preserve_unchanged_time_support

            out = preserve_unchanged_time_support(ds, out)
        detail = {"method": method, "shape": list(grid_data.shape)}
        if scoped_points:
            if not np.isfinite(grid_data).all():
                raise SchemaError("Original measured point interpolation did not form a complete in-hull modeled grid")
            provenance=dict(source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                areal_support_status="unverified_centre_estimate",
                spatial_support_basis="physical point interpolation from original measurements; not measured cells")
            out.attrs.update(provenance)
            out[context.variable].attrs.update(provenance)
            detail[PROOF]=scoped_points
        if measured_sigma_scope:
            detail.update(sigma_proof(context,ds,field,out,scoped_points,method,power))
        from .calendar_modeled_points import RKEY, attest_point_grid

        if rain_points:=attest_point_grid(context,ds,field,out,method):
            detail[RKEY]=rain_points
        if rf_epoch:=self._checked_rf_point_gridding(context,ds,field):
            if not np.isfinite(out[context.variable].values).all():
                raise SchemaError("Station RF point-to-grid had incomplete in-footprint model estimates")
            detail.update(actual_rf_point_sampling_epoch=rf_epoch,used_modeled_points_not_observations=True)
            basis="interpolated actual weather RF model point samples; not measured area values"
            out.attrs["spatial_support_basis"]=basis
            out[context.variable].attrs["spatial_support_basis"]=basis
        if proof:=native_target(context,ds,field,out,method):
            detail[PREDICTOR]=proof
        elif sampled_model and measured_forest_scope:
            raise SchemaError("Forest requires an actual separate approved destination inside the same-UTC modeled sample footprint")
        if physical_level is not None:
            from ecodata.algorithms.unchanged_time_support import preserve_unchanged_time_support

            if is_profile:
                detail.update(actual_pressure_axis=physical_level.name,
                              actual_pressure_levels=physical_level.values.tolist(),
                              pressure_unit=physical_level.attrs["units"],vertical_interpolation=False)
            else:
                selected = ds.isel({physical_level.name: 0}) if physical_level.name in ds.dims else ds
                out = preserve_unchanged_time_support(selected, out)
                detail["physical_level"] = {"coordinate": physical_level.name, "value": float(physical_level.item()),
                                            "unit": physical_level.attrs["units"]}
        record = TransformRecord(self.spec.id, detail,
                                 int(field.size), int(out[context.variable].size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out, context.sources[0].history + (record,)), self.spec.id, record.parameters)


class ExactTimeWindowBridge:
    spec = AlgorithmSpec(
        id="bridge.select_time", name="Select exact observed time labels", version="1",
        category="temporal_alignment", status="available",
        input_kinds=("timed_grid", "time_series", "point_table"),
        semantic_types=("continuous", "categorical", "accumulation", "integer_count"),
        input_contract=dict(source_arity=1, requires_parameters=["timestamps"],
            parameter_domains={"timestamps":{"type":"array","items":{"type":"string"},"minItems":1}}),
        output_contract=dict(preserves_values=True, preserves_interval_bounds=True),
        capabilities=("exact_time_alignment",),
    )

    def already_selected_snapshot(self, context, *, parent):
        """Only the executor may scope this to the actual direct numerical parent."""
        from pandas import DatetimeIndex, to_datetime

        from ecodata.algorithms.raster_reconstruction_task import _utc_declared
        from ecodata.algorithms.unchanged_time_support import _matches_time_coordinate

        kinds = {
            "raster_task.spatial.xarray_cubic": ("Cubic raster", "CUBIC"),
            "station.pykrige_universal3d": ("Universal3D Kriging", "KRIGING"),
            "station.pykrige_ordinary3d": ("Ordinary3D Kriging", "ORDINARY3D_KRIGING"),
            "fusion.kriging_edk": ("Selected-pressure EDK", "EDK_PRESSURE"),
            "fusion.idw": ("Verified instantaneous IDW", "IDW"),
            "station.metpy_natural_neighbor": ("Verified instantaneous Natural Neighbor", "METPY_NATURAL_NEIGHBOR"),
            "fusion.gp_residual": ("Verified instantaneous GP residual", "GP_RESIDUAL"),
            "fusion.station_rf_background": ("Verified synchronous background station forest", "BACKGROUND_STATION_RF"),
            "fusion.station_rf_joint": ("Verified synchronous joint station forest", "JOINT_STATION_RF"),
            "fusion.station_rf_weather": ("Verified synchronous weather station forest", "WEATHER_STATION_RF"),
            "fusion.quality_aware": ("Verified instantaneous quality fusion", "QUALITY_FUSION"),
            "raster_task.coarse_consistency": ("Coarse consistency raster", "COARSE_CONSISTENCY"),
        }
        timed_centre_interpolators = {
            "raster_task.fusion.idw": ("Raster IDW", "RASTER_IDW"),
            "raster_task.spatial.bilinear": ("Raster bilinear", "RASTER_BILINEAR"),
            "raster_task.station.pykrige_ordinary": ("Raster ordinary Kriging", "RASTER_ORDINARY_KRIGE"),
            "raster_task.station.metpy_linear": ("Raster MetPy linear", "RASTER_METPY"),
        }
        kinds.update(timed_centre_interpolators)
        if parent not in kinds:
            return None
        kriging = parent in {"station.pykrige_universal3d", "station.pykrige_ordinary3d"}
        if len(context.sources) != 1:
            return None
        source = context.sources[0]
        ds = source.dataset
        field = ds.get(context.variable)
        axes = ("z", "lat", "lon") if kriging else ("lat", "lon")
        if (field is None or field.dims != axes or "time" not in field.coords
                or not np.isfinite(field.values).all()):
            return None
        time = field.time
        if time.ndim != 0 or time.dtype.kind != "M" or np.isnat(time.values) or not _utc_declared(ds, field):
            return None
        if kriging:
            origin = parent
            record = next((item for item in reversed(source.history) if item.method == origin), None)
            elevations = field.coords.get("z")
            if (ds.attrs.get("station_interpolation_origin") != origin or record is None
                    or record.parameters.get("verified_observation_epoch") != str(time.values)
                    or elevations is None or elevations.dims != ("z",) or elevations.attrs.get("units") != "m"
                    or elevations.dtype.kind not in "iuf" or not np.isfinite(elevations).all()
                    or not np.array_equal(elevations, record.parameters.get("target_elevations_m", ()))):
                return None
        if parent == "fusion.kriging_edk":
            from ecodata.algorithms.pressure_plane import _pressure_axes, _verified_values

            record = next((item for item in reversed(source.history) if item.method == parent), None)
            levels = _pressure_axes(field)
            if (record is None or record.parameters.get("measured_epoch") != str(time.values)
                    or len(levels) != 1 or levels[0].dims):
                return None
            level = levels[0]
            try:
                _verified_values(level)
            except (ValueError, TypeError, SchemaError):
                return None
            if record.parameters.get("selected_pressure") != dict(coordinate=level.name,
                    value=float(level.item()), unit=level.attrs["units"]):
                return None
        if parent == "station.metpy_natural_neighbor":
            from .gp_observation_interpolation_parent import RECEIPT
            from .native_nearest_edk import _protected

            record=source.history[-1] if source.history else None
            audit=record.parameters if record and record.method==parent else {}
            fit=audit.get(RECEIPT) or {}
            if (not fit.get("source_fingerprint") or not fit.get("station_keys")
                    or ds.attrs.get("station_interpolation_origin")!=parent
                    or audit.get("verified_observation_epoch")!=str(time.values)
                    or field.attrs.get("source_role")!="model_estimate"
                    or field.attrs.get("spatial_semantics")!="point_estimate"
                    or field.attrs.get("temporal_semantics")!="instantaneous"
                    or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")
                    or _protected(ds.attrs,field.attrs) or audit.get("outside_station_hull_fraction")!=0.):
                return None
        if parent == "fusion.idw":
            record=next((item for item in reversed(source.history) if item.method==parent),None)
            if (record is None or record.parameters.get("verified_observation_epoch")!=str(time.values)
                    or field.attrs.get("source_role")!="model_estimate"
                    or field.attrs.get("temporal_semantics")!="instantaneous"
                    or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")):
                return None
        if parent == "fusion.gp_residual":
            record=source.history[-1] if source.history else None
            if (record is None or record.method!=parent or record.parameters.get("verified_native_utc_gp_epoch")!=str(time.values)
                    or field.attrs.get("source_role",ds.attrs.get("source_role")) not in {"model_estimate","simulation","forecast"}
                    or field.attrs.get("temporal_semantics")!="instantaneous"
                    or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")):
                return None
        if parent in {"fusion.station_rf_background","fusion.station_rf_joint","fusion.station_rf_weather"}:
            from .native_nearest_edk import _protected
            from .raster_nearest_snapshot import same_rf_snapshot_geometry
            from .station_rf_native_roles import CLOCK, _is_surface

            record=source.history[-1] if source.history else None
            if (record is None or record.method!=parent or not _is_surface(ds,field)
                    or record.parameters.get(CLOCK)!=str(time.values)
                    or (parent=="fusion.station_rf_weather"
                        and record.parameters.get("verified_distinct_same_utc_model_covariates") is not True)
                    or record.parameters.get("estimated_at_grid_centres_not_measured") is not True
                    or field.attrs.get("source_role")!="model_estimate" or field.attrs.get("spatial_semantics")!="grid_estimate"
                    or _protected(ds.attrs,field.attrs) or not same_rf_snapshot_geometry(context,ds,time)):
                return None
        if parent == "fusion.quality_aware":
            record=source.history[-1] if source.history else None
            evidence=record.parameters if record and record.method==parent else {}
            if (ds.attrs.get("fusion_method")!=parent or not evidence.get("verified_affine_quality_station_source")
                    or not evidence.get("verified_affine_quality_station_keys")
                    or evidence.get("verified_affine_quality_epoch")!=str(time.values)
                    or evidence.get("fit_split")!="train" or evidence.get("weight_split")!="validation"
                    or field.attrs.get("temporal_semantics")!="instantaneous"
                    or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")):
                return None
        declared_bounds = time.attrs.get("bounds") or time.encoding.get("bounds")
        if parent == "raster_task.coarse_consistency":
            from ecodata.spatial.regridding import uses_unverified_centre_support

            if (not declared_bounds or field.attrs.get("spatial_semantics") not in {"cell_mean", "flux"}
                    or uses_unverified_centre_support(ds, context.variable)):
                return None
        bounds = declared_bounds or ("time_bounds" if "time_bounds" in ds else None)
        if parent in timed_centre_interpolators and not bounds:
            return None
        if bounds and (bounds not in ds or not _matches_time_coordinate(time, ds[bounds])):
            return None
        desired = context.parameters.get("timestamps")
        if not isinstance(desired, (tuple, list)) or len(desired) != 1:
            return None
        if parent in {"station.metpy_natural_neighbor","fusion.gp_residual","fusion.quality_aware","fusion.station_rf_background","fusion.station_rf_joint","fusion.station_rf_weather"}:
            import re

            if not isinstance(desired[0],str) or not re.search(r"[T ]\d{2}:\d{2}",desired[0]):
                return None
        try:
            labels = DatetimeIndex(to_datetime(desired, errors="raise"))
            epoch = DatetimeIndex(np.atleast_1d(time.values))
            if labels.tz is not None or not labels.equals(epoch):
                return None
            if window := context.parameters.get("_workflow_calendar_window"):
                start, stop, members = window
                days = labels.normalize()
                if not (days >= to_datetime(start)).all() or not (days < to_datetime(stop)).all():
                    return None
                if members and not days.isin(to_datetime(members)).all():
                    return None
        except (ValueError, TypeError, OverflowError):
            return None
        kind, code = kinds[parent]
        reason_code = f"EXACT_SINGLE_UTC_{code}_SNAPSHOT"
        proof = dict(status="SKIPPED_NO_NEW_INFORMATION",
                     reason=f"{kind} already has the only explicitly selected verified UTC timestamp",
                     reason_code=reason_code, executed=False, preserved_source_index=0, retained_values=field.size,
                     supplied_label=str(labels[0]), preserved_time_bounds=bool(bounds))
        if kriging:
            proof["retained_heights_m"] = elevations.values.tolist()
        return proof

    def _select(self, context):
        from pandas import DatetimeIndex, to_datetime

        if len(context.sources)!=1:
            raise SchemaError("Exact time selection requires one source")
        dataset = context.sources[0].dataset
        field = dataset.get(context.variable)
        if field is None or "time" not in field.dims or "time" not in field.coords:
            raise SchemaError("Exact time selection requires a field with labelled time")
        if field.time.dtype.kind != "M":
            raise SchemaError("Exact time selection requires a verified standard datetime axis")
        timestamps = context.parameters.get("timestamps")
        if not isinstance(timestamps,(tuple,list)) or not timestamps:
            raise SchemaError("Explicit target time labels are required")
        desired = DatetimeIndex(to_datetime(timestamps,errors="raise"))
        source = DatetimeIndex(field.time.values)
        if (desired.tz is not None or not desired.is_unique or desired.hasnans or
                source.hasnans or not source.is_unique or not desired.is_monotonic_increasing):
            raise SchemaError("Unique valid target labels in the same time basis are required")
        if window := context.parameters.get("_workflow_calendar_window"):
            start, stop, members = window
            days = desired.normalize()
            keep = (days >= to_datetime(start)) & (days < to_datetime(stop))
            if members:
                keep &= days.isin(to_datetime(members))
            desired = desired[keep]
            if not len(desired):
                raise SchemaError("No explicitly selected timestamp belongs to this workflow phase window")
        positions = source.get_indexer(desired)
        if (positions < 0).any():
            raise SchemaError("Exact time selection cannot fill missing target labels in the assigned phase")
        return dataset.isel(time=positions)

    def compatibility(self, context):
        try:
            self._select(context)
        except (ValueError, TypeError, SchemaError) as exc:
            return Compatibility(False,(str(exc),))
        return Compatibility(True,())

    def run(self, context):
        started = perf_counter()
        source = context.sources[0]
        output = self._select(context)
        receipt = dict(method="exact labelled subset", original_steps=source.dataset.sizes["time"],
                       selected_steps=output.sizes["time"], interpolated=False)
        record = TransformRecord(self.spec.id, receipt, int(source.dataset[context.variable].size),
                                 int(output[context.variable].size), perf_counter()-started)
        return AlgorithmResult(EcoDataBundle(output,source.history+(record,)),self.spec.id,receipt)


def alias_plugins():
    """Wrap existing regrid/temporal engines under desktop recipe IDs for direct graph lookup."""
    from dataclasses import replace
    from ecodata.algorithms.plugins import RegridPlugin, TemporalSemanticPlugin

    wrapped = []
    for method, sem_types in (
        ("nearest", ("continuous", "categorical")),
        ("bilinear", ("continuous",)),
        ("conservative", ("continuous",)),
    ):
        plugin = RegridPlugin(method, sem_types)
        plugin.spec = replace(plugin.spec, id=f"spatial.regrid.{method}", name=f"Regrid alias ({method})")
        wrapped.append(plugin)
    t_plugin = TemporalSemanticPlugin()
    t_plugin.spec = replace(t_plugin.spec, id="temporal.semantic", name="Semantic time alias")
    wrapped.append(t_plugin)
    return tuple(wrapped)


def bridge_plugins():
    """All first-class morphology bridge and canonical alias plugins."""
    from .station_series import StationSeriesBridge

    return (
        StationSeriesBridge(),
        UnitHarmonizeBridge(),
        CRSReprojectBridge(),
        GridToPointsBridge(),
        PointsToGridBridge(),
        ExactTimeWindowBridge(),
        *alias_plugins(),
    )
