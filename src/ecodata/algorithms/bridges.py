"""First-class executable bridge plugins adapting units, CRS, grids, points, and temporal scales."""
from __future__ import annotations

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

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, (f"Missing variable {context.variable} in source:0",))
        field = context.sources[0].dataset[context.variable]
        src_unit = field.attrs.get("units")
        if not src_unit or str(src_unit).casefold() in {"unknown", "未知"}:
            return Compatibility(False, ("Source unit is unknown; cannot harmonize safely",))
        target_unit = _resolve_target_unit(context)
        if not target_unit:
            return Compatibility(False, ("Explicit target_unit parameter or 2nd reference parent required",))
        try:
            UnitEngine().affine(src_unit, target_unit)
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
            if "uncertainty" in ds and set(ds["uncertainty"].dims) == set(src_field.dims):
                unc = ds["uncertainty"] * abs(scale)
                unc.attrs = dict(ds["uncertainty"].attrs, units=str(target_unit))
                ds["uncertainty"] = unc
        else:
            ds[context.variable].attrs = dict(src_field.attrs, units=normalize_unit(target_unit) or str(target_unit))
        record = TransformRecord(
            method=self.spec.id,
            parameters={"from_unit": src_unit, "to_unit": str(target_unit), "scale": scale, "offset": offset},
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
        from pyproj import CRS
        from rasterio.transform import Affine
        from rasterio.warp import Resampling, calculate_default_transform, reproject
        from ecodata.spatial.regridding import normalize_grid_axes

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
        out_y, out_x = ("lat", "lon") if target_crs.equals(CRS.from_epsg(4326)) else (y_dim, x_dim)
        coords = {out_y: dst_lat, out_x: dst_lon}
        if target_crs.equals(CRS.from_epsg(4326)):
            coords["lat"] = ("lat", dst_lat, {"units": "degrees_north", "standard_name": "latitude"})
            coords["lon"] = ("lon", dst_lon, {"units": "degrees_east", "standard_name": "longitude"})
        coords.update({name: coord for name, coord in field.coords.items()
                       if set(coord.dims) <= set(leading) and name not in coords})
        dims = (*leading, out_y, out_x)
        out_attrs = {**src_ds.attrs, "crs": target_crs.to_string()}
        if target_crs.equals(CRS.from_epsg(4326)):
            out_attrs.update(spatial_x="lon", spatial_y="lat")
        data_vars = {context.variable: (dims, warp_planes(field, resampling), dict(field.attrs))}
        for name in ("time_bounds", "time_qc"):
            if name in src_ds and "time" in leading:
                data_vars[name] = src_ds[name]
        if "uncertainty" in src_ds and set(src_ds["uncertainty"].dims) == set(field.dims):
            u_field = src_north_down["uncertainty"]
            data_vars["uncertainty"] = (dims, warp_planes(u_field, Resampling.bilinear), dict(u_field.attrs))
        out = xr.Dataset(data_vars, coords=coords, attrs=out_attrs)
        record = TransformRecord(self.spec.id, {"from_crs": src_crs.to_string(), "to_crs": target_crs.to_string(), "method": method},
                                 int(field.size), int(out[context.variable].size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out, context.sources[0].history + (record,)), self.spec.id, record.parameters)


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

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("Source gridded variable missing",))
        dims = set(context.sources[0].dataset[context.variable].dims)
        if not {"lat", "lon"}.issubset(dims):
            return Compatibility(False, ("Source field must carry lat and lon dimensions",))
        has_pts = (
            len(context.sources) >= 2 and _point_coords(context.sources[1].dataset) is not None
            or context.observations is not None
            or (context.parameters.get("points_lat") is not None and context.parameters.get("points_lon") is not None)
        )
        if not has_pts:
            return Compatibility(False, ("Target point coordinates required via 2nd parent, observations, or points_lat/points_lon",))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        from pyproj import CRS, Transformer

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
        sampled = field.interp(lat=xr.DataArray(qy, dims="point"), lon=xr.DataArray(qx, dims="point"), method=method)
        coords = {"point": np.arange(len(plat)), "lat": ("point", np.asarray(qy, float)), "lon": ("point", np.asarray(qx, float))}
        if "time" in sampled.dims:
            coords["time"] = sampled["time"]
        attrs = dict(field.attrs)
        if attrs.get("spatial_semantics") == "grid_estimate":
            attrs["spatial_semantics"] = "point"
        out = xr.Dataset({context.variable: (sampled.dims, np.asarray(sampled.values, float), attrs)},
                         coords=coords, attrs={**ds.attrs, "crs": str(grid_crs)})
        if "time_bounds" in ds and "time" in sampled.dims:
            out["time_bounds"] = ds.time_bounds
        record = TransformRecord(self.spec.id, {"method": method, "point_count": len(plat)},
                                 int(field.size), int(out[context.variable].size), perf_counter() - started)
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

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("Point source variable missing",))
        ds = context.sources[0].dataset
        points = _point_coords(ds)
        if points is None:
            return Compatibility(False, ("Point source must include lat/lon or latitude/longitude coordinates",))
        field = ds[context.variable]
        size = field.size // max(1, field.sizes.get("time", 1))
        if size != len(points[0]):
            return Compatibility(False, ("Point coordinates must match the field values at each time",))
        try:
            self._target_axes(context)
        except (TypeError, ValueError) as exc:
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

        ds = context.sources[0].dataset
        field = ds[context.variable]
        plat, plon, src_crs = _point_coords(ds)
        tlat, tlon = self._target_axes(context)
        target_crs = context.parameters.get("target_crs") or src_crs
        if len(context.sources) >= 2 and {"lat", "lon"}.issubset(context.sources[1].dataset.coords):
            target_crs = context.sources[1].dataset.attrs.get("crs") or src_crs
        if not CRS.from_user_input(src_crs).equals(CRS.from_user_input(target_crs)):
            plon, plat = Transformer.from_crs(src_crs, target_crs, always_xy=True).transform(plon, plat)
        method = str(context.parameters.get("method") or "idw")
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

        if "time" in field.dims:
            slices = [_grid_one(np.asarray(field.isel(time=t).values, dtype=float).ravel()) for t in range(field.sizes["time"])]
            grid_data = np.stack(slices, axis=0)
            dims = ("time", "lat", "lon")
            coords = {"time": ds["time"], "lat": tlat, "lon": tlon}
        else:
            grid_data = _grid_one(np.asarray(field.values, dtype=float).ravel())
            dims = ("lat", "lon")
            coords = {"lat": tlat, "lon": tlon}
        attrs = dict(field.attrs)
        if attrs.get("spatial_semantics") in {"point", "cell_mean"}:
            attrs["spatial_semantics"] = "grid_estimate"
        out = xr.Dataset({context.variable: (dims, grid_data, attrs)},
                         coords=coords, attrs={**ds.attrs, "crs": target_crs})
        if "time_bounds" in ds and "time" in field.dims:
            out["time_bounds"] = ds.time_bounds
        record = TransformRecord(self.spec.id, {"method": method, "shape": list(grid_data.shape)},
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
        positions = source.get_indexer(desired)
        if (positions < 0).any():
            raise SchemaError("Exact time selection cannot fill missing target labels")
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
    return (
        UnitHarmonizeBridge(),
        CRSReprojectBridge(),
        GridToPointsBridge(),
        PointsToGridBridge(),
        ExactTimeWindowBridge(),
        *alias_plugins(),
    )
