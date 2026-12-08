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
            lat_vals = np.asarray(dataset[lat_key].values, dtype=float).ravel()
            lon_vals = np.asarray(dataset[lon_key].values, dtype=float).ravel()
            if lat_vals.size == lon_vals.size and lat_vals.size > 0:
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
            "parameter_domains": {"resampling": ["nearest", "bilinear", "conservative"]},
        },
        output_contract={"kind": "rectilinear_grid", "crs_aligned": True},
        backend="rasterio.warp.reproject / ecodata.fusion.alignment.reproject_fields",
        license="project",
    )

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, (f"Missing variable {context.variable} in source:0",))
        ds = context.sources[0].dataset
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
        src_north_down = src_ds.isel({y_dim: slice(None, None, -1)})
        src_transform = Affine.translation(float(x_vals.min()) - dx / 2.0, float(y_vals.max()) + dy / 2.0) @ Affine.scale(dx, -dy)
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, target_crs, len(x_vals), len(y_vals),
            float(x_vals.min()) - dx / 2.0, float(y_vals.min()) - dy / 2.0,
            float(x_vals.max()) + dx / 2.0, float(y_vals.max()) + dy / 2.0,
        )
        resampling = Resampling.nearest if method == "nearest" else Resampling.bilinear
        field = src_north_down[context.variable]
        has_time = "time" in field.dims
        arr = np.asarray(field.transpose("time", y_dim, x_dim).values if has_time else field.transpose(y_dim, x_dim).values, dtype=float)
        frames = arr if has_time else arr[None, ...]
        warped = np.full((frames.shape[0], dst_h, dst_w), np.nan, dtype=float)
        for idx in range(frames.shape[0]):
            reproject(frames[idx], warped[idx], src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
                      dst_transform=dst_transform, dst_crs=target_crs, dst_nodata=np.nan, resampling=resampling)
        # Flip back to ascending lat/y orientation expected by EcoData rectilinear contracts.
        warped = warped[:, ::-1, :]
        dst_lon = dst_transform.c + (np.arange(dst_w) + 0.5) * dst_transform.a
        dst_lat_desc = dst_transform.f + (np.arange(dst_h) + 0.5) * dst_transform.e
        dst_lat = dst_lat_desc[::-1]
        out_y, out_x = ("lat", "lon") if target_crs.equals(CRS.from_epsg(4326)) else (y_dim, x_dim)
        coords = {out_y: dst_lat, out_x: dst_lon}
        if target_crs.equals(CRS.from_epsg(4326)):
            coords["lat"] = ("lat", dst_lat, {"units": "degrees_north", "standard_name": "latitude"})
            coords["lon"] = ("lon", dst_lon, {"units": "degrees_east", "standard_name": "longitude"})
        if has_time:
            coords["time"] = src_ds["time"]
        dims = ("time", out_y, out_x) if has_time else (out_y, out_x)
        data = warped if has_time else warped[0]
        out_attrs = {**src_ds.attrs, "crs": target_crs.to_string()}
        if target_crs.equals(CRS.from_epsg(4326)):
            out_attrs.update(spatial_x="lon", spatial_y="lat")
        data_vars = {context.variable: (dims, data, dict(field.attrs))}
        if "time_bounds" in src_ds:
            data_vars["time_bounds"] = src_ds["time_bounds"]
        if "uncertainty" in src_ds and set(src_ds["uncertainty"].dims) == set(field.dims):
            u_field = src_north_down["uncertainty"]
            u_arr = np.asarray(u_field.transpose("time", y_dim, x_dim).values if has_time else u_field.transpose(y_dim, x_dim).values, dtype=float)
            u_frames = u_arr if has_time else u_arr[None, ...]
            u_warped = np.full((u_frames.shape[0], dst_h, dst_w), np.nan, dtype=float)
            for idx in range(u_frames.shape[0]):
                reproject(u_frames[idx], u_warped[idx], src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
                          dst_transform=dst_transform, dst_crs=target_crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
            u_warped = u_warped[:, ::-1, :]
            data_vars["uncertainty"] = (dims, u_warped if has_time else u_warped[0], dict(u_field.attrs))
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
        out = xr.Dataset({context.variable: (sampled.dims, np.asarray(sampled.values, float), dict(field.attrs))},
                         coords=coords, attrs={**ds.attrs, "crs": str(grid_crs)})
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
    def _target_axes(context: AlgorithmContext, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(context.sources) >= 2 and {"lat", "lon"}.issubset(context.sources[1].dataset.coords):
            ref = context.sources[1].dataset
            return np.asarray(ref["lat"].values, dtype=float), np.asarray(ref["lon"].values, dtype=float)
        if context.target_lat is not None and context.target_lon is not None:
            return np.asarray(context.target_lat, dtype=float), np.asarray(context.target_lon, dtype=float)
        return np.linspace(float(np.min(py)), float(np.max(py)), 8), np.linspace(float(np.min(px)), float(np.max(px)), 8)

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        if not context.sources or context.variable not in context.sources[0].dataset:
            return Compatibility(False, ("Point source variable missing",))
        if _point_coords(context.sources[0].dataset) is None:
            return Compatibility(False, ("Point source must include lat/lon or latitude/longitude coordinates",))
        return Compatibility(True, ())

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        from scipy.interpolate import griddata
        from scipy.spatial import cKDTree

        ds = context.sources[0].dataset
        field = ds[context.variable]
        plat, plon, src_crs = _point_coords(ds)
        tlat, tlon = self._target_axes(context, plon, plat)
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
        out = xr.Dataset({context.variable: (dims, grid_data, dict(field.attrs))},
                         coords=coords, attrs={**ds.attrs, "crs": src_crs})
        record = TransformRecord(self.spec.id, {"method": method, "shape": list(grid_data.shape)},
                                 int(field.size), int(out[context.variable].size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out, context.sources[0].history + (record,)), self.spec.id, record.parameters)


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
        *alias_plugins(),
    )
