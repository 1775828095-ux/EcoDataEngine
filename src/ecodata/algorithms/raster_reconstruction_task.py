"""Small task adapters over existing Registry kernels and official LIIF.

No AOD mass conservation is asserted. Optional projection enforces only the
declared coarse observation operator, using the existing CVXPY dependency.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import sys
import numpy as np
import xarray as xr
from scipy import sparse
from ecodata.algorithms.contracts import AlgorithmSpec, AlgorithmResult, Compatibility
from ecodata.algorithms.router import AlgorithmPlan, AlgorithmSelector
from ecodata.core.schemas import EcoDataBundle


def edges(centers):
    a = np.asarray(centers, dtype=float)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
        raise ValueError("Finite increasing grid centers required")
    return np.r_[a[0]-(a[1]-a[0])/2, (a[1:]+a[:-1])/2, a[-1]+(a[-1]-a[-2])/2]


def grid_edges(grid, axis):
    """Honor actual cell bounds when provided; do not silently replace them."""
    centers = np.asarray(grid[axis], dtype=float)
    bounds_name = grid[axis].attrs.get("bounds") or grid[axis].encoding.get("bounds")
    if not bounds_name:
        return edges(centers)
    if bounds_name not in grid or axis not in grid[bounds_name].dims or grid[bounds_name].ndim != 2:
        raise ValueError(f"Missing declared {axis} cell bounds: {bounds_name}")
    bounds = np.sort(np.asarray(grid[bounds_name].transpose(axis, ...), dtype=float), axis=-1)
    if (bounds.shape != (len(centers), 2) or not np.isfinite(bounds).all()
            or not np.all((bounds[:, 0] < centers) & (centers < bounds[:, 1]))
            or not np.all(np.diff(centers) > 0)
            or not np.allclose(bounds[1:, 0], bounds[:-1, 1], atol=1e-10, rtol=0)):
        raise ValueError(f"Declared {axis} cell bounds must be ordered, contiguous and enclose each center")
    return np.r_[bounds[0, 0], bounds[:, 1]]


def overlap_weights(fine_edges, coarse_edges, latitude=False):
    fine, coarse = (np.asarray(x, dtype=float) for x in (fine_edges, coarse_edges))
    axis = "latitude" if latitude else "longitude"
    angular_limit = (90 if latitude else 180)
    for boundaries in (fine, coarse):
        if (boundaries.ndim != 1 or boundaries.size < 2 or not np.isfinite(boundaries).all()
                or np.any(np.diff(boundaries) <= 0)):
            raise ValueError(f"Finite increasing {axis} cell bounds required")
        if latitude and np.any(np.abs(boundaries) > angular_limit):
            raise ValueError("Latitude cell bounds must lie in [-90, 90]")
        if not latitude and boundaries[-1] - boundaries[0] > 360:
            raise ValueError("Longitude cell bounds span more than a full turn")
    if latitude:
        fine, coarse = np.sin(np.deg2rad(fine)), np.sin(np.deg2rad(coarse))
    # Use a sparse interval sweep rather than allocating coarse x fine cells.
    rows, columns, weights = [], [], []
    for row, (lo, hi) in enumerate(zip(coarse[:-1], coarse[1:])):
        first = max(0, np.searchsorted(fine, lo, side="right")-1)
        end = min(fine.size-1, np.searchsorted(fine, hi, side="left"))
        cols = np.arange(first, end)
        with_overlap = (np.minimum(hi, fine[cols+1]) - np.maximum(lo, fine[cols])) / (hi-lo)
        coverage = with_overlap.sum()
        if not np.isclose(coverage, 1.0, atol=1e-10, rtol=0):
            raise ValueError(f"Incomplete {axis} coverage of coarse cell {row}: {coverage:.6f}; need full actual cell support")
        rows.extend([row]*len(cols)); columns.extend(cols); weights.extend(with_overlap)
    return sparse.csr_matrix((weights, (rows, columns)), shape=(coarse.size-1, fine.size-1))


def _selection_context(context):
    """Adapt an actual exact singleton time, never implicitly choose one from many."""
    source = context.sources[0]
    ds = source.dataset
    field = ds.get(context.variable)
    if field is None or "time" not in field.dims:
        return context
    if (set(field.dims) != {"time","lat","lon"} or field.sizes["time"] != 1
            or "time" not in ds.coords or ds.time.dims != ("time",)
            or ds.time.dtype.kind != "M" or np.isnat(ds.time.values).any()):
        raise ValueError("Explicit single labelled raster time required; no implicit window or layer selection")
    if not _utc_declared(ds, field):
        raise ValueError("Single raster time must be a verified UTC instant")
    selected = ds.isel(time=0, drop=False)
    selected[context.variable] = selected[context.variable].transpose("lat", "lon")
    return replace(context, sources=(EcoDataBundle(selected, source.history), *context.sources[1:]))


def _utc_declared(ds, field):
    attrs = ds.attrs, field.attrs, ds.time.attrs
    bases = {str(group[key]).strip().casefold() for group in attrs
             for key in ("time_basis", "timezone") if group.get(key)}
    return (bool(bases) and bases <= {"utc","etc/utc","z","+00:00"}) or (
        not bases and any(group.get("verified_utc_instant") in (True, 1) for group in attrs))


def degradation(reference,coarse_size,variable="aod"):
    ye,xe=edges(reference.lat),edges(reference.lon)
    cy=np.linspace(ye[0],ye[-1],coarse_size+1);cx=np.linspace(xe[0],xe[-1],coarse_size+1)
    ay=overlap_weights(ye,cy,True);ax=overlap_weights(xe,cx)
    operator=sparse.kron(ay,ax,format="csr")
    a=reference[variable].transpose("lat","lon").values
    if not np.isfinite(a).all():raise ValueError("This small experiment requires a complete reference tile; no target filling")
    coarse=xr.Dataset({variable:(("lat","lon"),(operator@a.ravel()).reshape(coarse_size,coarse_size))},
        coords={"lat":(cy[:-1]+cy[1:])/2,"lon":(cx[:-1]+cx[1:])/2},attrs=dict(reference.attrs))
    coarse[variable].attrs=dict(reference[variable].attrs)
    return coarse,operator


def compatible(context,*,on_target=False,allow_missing_prior=False):
    reasons=[]
    if context.semantic_type!="continuous":reasons.append("This task requires a continuous variable")
    if not context.sources or context.variable not in context.sources[0].dataset:reasons.append("Missing declared raster variable")
    else:
        ds=context.sources[0].dataset
        field=ds[context.variable]
        from ecodata.core.exceptions import SchemaError
        from ecodata.engines.units import UnitEngine
        unit=field.attrs.get("units")
        expected=context.model_constraints.get("unit")
        units=UnitEngine()
        try:
            units.parse(unit)
            matches=expected is None or units.equivalent(unit,expected)
        except SchemaError:
            matches=False
        if ds.attrs.get("crs")!="EPSG:4326" or not matches:reasons.append("Explicit WGS84 and matching declared units required")
        valid_axes=set(field.dims)=={"lat","lon"} if on_target else field.dims==("lat","lon")
        valid_values=np.isfinite(field.values).all() if not allow_missing_prior else not np.isinf(field.values).any()
        if not valid_axes or not valid_values:reasons.append("Finite 2D lat/lon field required")
        if on_target and valid_axes:
            for axis,target in (("lat",context.target_lat),("lon",context.target_lon)):
                if target is None:continue
                actual=field[axis].values
                if axis not in field.coords or len(np.unique(actual))!=len(actual) or not np.array_equal(np.sort(actual),np.sort(target)):
                    reasons.append("Projection input does not match target coordinate labels: "+axis)
    if context.target_lat is None or context.target_lon is None:reasons.append("Target coordinates required")
    return reasons


def result(context,identifier,values,report):
    source = context.sources[0].dataset
    ds = xr.Dataset({context.variable:(("lat","lon"),values)},
        coords={"lat":list(context.target_lat),"lon":list(context.target_lon)},attrs=dict(source.attrs))
    ds[context.variable].attrs = dict(source[context.variable].attrs)
    if "time" in source.coords and source.time.dims == ():
        ds = ds.assign_coords(time=source.time)
        time_bounds = source.time.attrs.get("bounds")
        if time_bounds in source:
            ds[time_bounds] = source[time_bounds]
    target = context.parameters.get("target_grid")
    for axis in ("lat","lon"):
        for geometry in (target, source):
            if (geometry is None or axis not in geometry.coords or geometry[axis].dims != (axis,)
                    or len(geometry[axis]) != len(ds[axis])
                    or not np.array_equal(np.sort(geometry[axis]), np.sort(ds[axis]))):
                continue
            ds[axis].attrs = dict(geometry[axis].attrs)
            bounds_name = geometry[axis].attrs.get("bounds") or geometry[axis].encoding.get("bounds")
            if bounds_name in geometry:
                ds[bounds_name] = geometry[bounds_name].sel({axis: ds[axis]})
                ds[axis].attrs["bounds"] = bounds_name
            break
    return AlgorithmResult(EcoDataBundle(ds, context.sources[0].history),identifier,report)


def _interpolated_centre_support(output, context, *, point_kernel=False, compare_cell_bounds=False):
    """Resampling a centre proxy does not measure the new cell's areal value."""
    source = context.sources[0].dataset
    field = source[context.variable]
    dataset = output.data.dataset
    final = dataset[context.variable]
    previous = field.attrs.get("spatial_semantics", dataset.attrs.get("spatial_semantics"))
    area_stats = {"cell_mean", "cell_min", "cell_max", "cell_median"}
    if not point_kernel:
        if previous not in (area_stats | {"flux"} if compare_cell_bounds else area_stats):
            return output
        same_centres = all(np.array_equal(np.sort(source[axis]), np.sort(final[axis])) for axis in ("lat", "lon"))
        if same_centres and (not compare_cell_bounds or _same_cell_bounds(source, dataset)):
            return output
    dataset.attrs["spatial_semantics"] = "grid_estimate"
    final.attrs.update(spatial_semantics="grid_estimate",
                       spatial_support_basis="interpolated source cell-centre proxies; not a destination areal value")
    if previous:
        final.attrs["source_spatial_semantics"] = previous
    statistic = field.attrs.get("spatial_statistic") or (previous.removeprefix("cell_") if previous in area_stats else None)
    if statistic:
        final.attrs.update(source_spatial_statistic=statistic, spatial_statistic="interpolated_"+statistic)
    return replace(output, report=dict(output.report, source_spatial_support=previous,
                   target_spatial_support="grid_estimate", destination_area_statistic_verified=False))


def _same_cell_bounds(source, target):
    try:
        return all(np.array_equal(grid_edges(source.sortby(axis), axis), grid_edges(target.sortby(axis), axis))
                   for axis in ("lat", "lon"))
    except (ValueError, KeyError, TypeError):
        return False


class RasterBaselineAdapter:
    def __init__(self,upstream):
        self.upstream=upstream
        from ecodata.algorithms.capabilities import describe_algorithm
        self.spec=replace(upstream.spec,id="raster_task."+upstream.spec.id,category="raster_reconstruction",
            capabilities=describe_algorithm(upstream.spec).capabilities,
            notes="Existing backend, explicit nearest boundary extension; no new numerical interpolation kernel")
        if upstream.spec.id == "spatial.xarray_cubic":
            contract = dict(self.spec.input_contract)
            contract["optional_resources"] = [*contract.get("optional_resources", ()), "raster_cubic_target_grid"]
            self.spec = replace(self.spec, input_contract=contract)
        if upstream.spec.id in {"spatial.bilinear","spatial.nearest"}:
            from .raster_nearest_staged import ROLES

            ROLE=ROLES[self.spec.id]

            contract=dict(self.spec.input_contract)
            contract["optional_resources"]=[*contract.get("optional_resources",()),ROLE]
            self.spec=replace(self.spec,input_contract=contract)
    def _execution_context(self,context):
        if self.upstream.spec.id == "spatial.xarray_cubic":
            from ecodata.algorithms.open_source_spatial import cubic_geometry_context
            from ecodata.algorithms.pressure_plane import selected_metpy_pressure
            from ecodata.algorithms.station_level_plane import selected_kriging_plane

            local,pressure=selected_metpy_pressure(cubic_geometry_context(context,raster=True))
            height=None
            if pressure is None and local.sources:
                local,height=selected_kriging_plane(local)
                local = _selection_context(local)
            return local,height,pressure
        if self.upstream.spec.id == "spatial.nearest" and context.sources:
            field = context.sources[0].dataset.get(context.variable)
            if field is not None and set(field.dims) == {"time", "lat", "lon"}:
                return _selection_context(context),None,None
            from ecodata.algorithms.pressure_plane import selected_metpy_pressure
            from ecodata.algorithms.station_level_plane import selected_kriging_plane

            local,height=selected_kriging_plane(context)
            if height is not None:
                return _selection_context(local),height,None
            local,pressure=selected_metpy_pressure(local,keep_profile=True)
            return local,None,pressure
        if self.upstream.spec.id == "spatial.bilinear":
            from ecodata.algorithms.pressure_plane import selected_metpy_pressure
            from ecodata.algorithms.station_level_plane import selected_kriging_plane

            local,height=selected_kriging_plane(context)
            pressure=None
            if height is None:
                local,pressure=selected_metpy_pressure(local,keep_profile=True)
            return (_selection_context(local) if local.sources else local),height,pressure
        return context,None,None
    def _pressure_profile(self,context):
        methods={"spatial.nearest":"Nearest","spatial.xarray_cubic":"Cubic","spatial.bilinear":"Bilinear"}
        method=methods.get(self.upstream.spec.id)
        if method is None or not context.sources:
            return None
        from ecodata.algorithms.pressure_plane import horizontal_pressure_profile

        return horizontal_pressure_profile(context.sources[0].dataset,context.variable,method=method)
    def _daily_station_plan(self, context):
        method = self.upstream.spec.id
        if method not in {"spatial.nearest", "spatial.xarray_cubic", "spatial.bilinear"}:
            return None
        from ecodata.algorithms.raster_nearest_daily_station import daily_station_nearest_plan
        if method == "spatial.bilinear":
            if len(context.sources) != 1 or context.sources[0].history:
                return None
            from ecodata.algorithms.daily_model_native_missing import checked_whole_missing_day
            from ecodata.core.exceptions import SchemaError

            source = context.sources[0].dataset
            whole = checked_whole_missing_day(source, context.variable,
                    context.parameters.get("verified_station_target"), allow_spatial_holes=False)
            if whole is None:
                return None
            field = source[context.variable]
            if field.attrs.get("data_kind", source.attrs.get("data_kind")) != "continuous":
                raise SchemaError("Bounded daily bilinear requires continuous spatial center estimates")
            plan = daily_station_nearest_plan(context)
            if plan is None:
                return None
            _, (lat, lon), _ = plan
            if len(lat) * len(lon) * len(whole) > 65_536:
                raise SchemaError("Bounded daily bilinear exceeds the native source/target work limit")
            return plan
        if method == "spatial.xarray_cubic":
            if not context.sources or context.sources[0].history:
                return None
            from ecodata.algorithms.daily_model_native_missing import checked_whole_missing_day
            from ecodata.algorithms.open_source_spatial import cubic_geometry_context
            from ecodata.core.exceptions import SchemaError

            context = cubic_geometry_context(context, raster=True)
            source = context.sources[0].dataset
            var = context.variable
            whole = checked_whole_missing_day(source, var, context.parameters.get("verified_station_target"),
                                              allow_spatial_holes=False)
            if whole is None:
                return None
            field = source[var]
            cells = (len(context.target_lat)*len(context.target_lon)
                     if context.target_lat is not None and context.target_lon is not None else 0)
            if (min(field.sizes["lat"], field.sizes["lon"]) < 4 or field.size > 8192
                    or not cells or cells*len(whole) > 65536):
                raise SchemaError("Bounded daily cubic needs enough original centers and checked source/target work limits")
        return daily_station_nearest_plan(context)

    def _fraction_composition(self, context):
        """The raster bilinear wrapper may retain one complete category vector."""
        if self.upstream.spec.id != "spatial.bilinear" or len(context.sources) != 1:
            return None
        field = context.sources[0].dataset.get(context.variable)
        if (field is None or "category" not in field.dims
                or field.attrs.get("spatial_semantics") not in {"category_fraction", "category_fraction_estimate"}):
            return None
        return field

    def _fraction_compatibility(self, context, field):
        if field.dims != ("category", "lat", "lon"):
            return Compatibility(False, ("Raster bilinear composition requires all categories on one native lat/lon frame",))
        if context.target_lat is None or context.target_lon is None:
            return Compatibility(False, ("Raster bilinear composition needs explicit target grid centres",))
        if np.array_equal(field.lat, context.target_lat) and np.array_equal(field.lon, context.target_lon):
            return Compatibility(False, ("Raster bilinear composition already on target centres; no new information",))
        # This backend checks the original complete vector, coverage and physical support.
        return self.upstream.compatibility(context)

    def _native_daily_bilinear(self,context):
        if self.upstream.spec.id!="spatial.bilinear":
            return None
        from .native_daily_spatial_xclim import source,verify_target
        daily=source(context)
        if daily is not None:
            verify_target(context,daily[0])
        return daily

    def compatibility(self,context):
        from ecodata.core.exceptions import SchemaError
        from .galileo_projected_feature_lattice import scope as galileo_features
        try:
            if galileo_features(context,self.spec.id) is not None:
                return Compatibility(True, ())
            if self._native_daily_bilinear(context) is not None:
                return self.upstream.compatibility(context)
            if (fraction := self._fraction_composition(context)) is not None:
                return self._fraction_compatibility(context, fraction)
            if self._daily_station_plan(context) is not None:
                return Compatibility(True, ())
            context,height,pressure=self._execution_context(context)
            profile=self._pressure_profile(context)
            review=context
            if profile is not None:
                bundle=context.sources[0]
                # Shape-only review of the common horizontal geometry. The
                # numerical path below keeps the full actual pressure axis.
                review=replace(context,sources=(replace(bundle,dataset=bundle.dataset.isel({profile.name:0})),))
        except (SchemaError, ValueError, TypeError) as exc:
            return Compatibility(False, (str(exc),))
        reasons=compatible(review)
        if not reasons and any(v is not None for v in (height,pressure,profile)):
            source=context.sources[0].dataset
            targets=((source.lat,np.asarray(context.target_lat)),(source.lon,np.asarray(context.target_lon)))
            if any(query.ndim != 1 or not query.size or not np.isfinite(query).all()
                   or len(np.unique(query)) != len(query) or query.min() < axis.min() or query.max() > axis.max()
                   for axis,query in targets):
                reasons.append("Scoped vertical-plane remapping needs finite unique coordinates inside the actual source footprint")
            elif all(np.isin(query,axis).all() for axis,query in targets):
                reasons.append("Scoped vertical-plane remapping has no new target coordinates; do not repeat existing samples")
        if not reasons:
            check=self.upstream.compatibility(context);reasons.extend(check.reasons if not check.eligible else ())
        return Compatibility(not reasons,tuple(reasons))
    def run(self,context):
        from time import perf_counter
        from .galileo_projected_feature_lattice import scope as galileo_features, result as derive_galileo

        if proof := galileo_features(context,self.spec.id):
            return derive_galileo(context,self.spec,proof,perf_counter())
        if (daily := self._native_daily_bilinear(context)) is not None:
            from ecodata.core.exceptions import SchemaError
            from .open_source_spatial import finish
            from time import perf_counter

            started=perf_counter()
            original, bounds=daily
            inner=self.upstream.run(context)
            out=inner.data.dataset
            field=out[context.variable]
            if (field.dims!=("time","lat","lon") or not out.time.equals(original.time)
                    or not np.array_equal(out.lat,context.target_lat) or not np.array_equal(out.lon,context.target_lon)
                    or not np.isfinite(field).all()):
                raise SchemaError("Daily raster bilinear must preserve actual dates and only interpolate inside original spatial support")
            out=out.assign({bounds.name:bounds})
            field=out[context.variable]
            out.time.attrs=dict(original.time.attrs)
            out.time.encoding.update(original.time.encoding)
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
            for attrs in (out.attrs,field.attrs):
                attrs.update(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                             spatial_support_basis="interpolated centres of each native day; not destination areal observations")
            return finish(context,self.spec,out,dict(inner.report,actual_native_daily_spatial_planes=out.sizes["time"],
                          boundary_extended_pixels=0,destination_area_statistic_verified=False),started)
        if (fraction := self._fraction_composition(context)) is not None:
            from ecodata.core.exceptions import SchemaError

            check = self._fraction_compatibility(context, fraction)
            if not check.eligible:
                raise SchemaError("; ".join(check.reasons))
            composed = self.upstream.run(context)
            return AlgorithmResult(composed.data, self.spec.id, dict(composed.report, upstream=self.upstream.spec.id,
                boundary_extended_pixels=0, center_composition_estimates=True, destination_area_statistic_verified=False))
        if (daily := self._daily_station_plan(context)) is not None:
            from ecodata.algorithms.raster_nearest_daily_station import run_daily_station_nearest
            method = self.upstream.spec.id
            return run_daily_station_nearest(context, daily, self.run, self.spec.id,
                centre_method=method if method in {"spatial.xarray_cubic","spatial.bilinear"} else None)
        source_context=context
        context,height,pressure=self._execution_context(context)
        profile=self._pressure_profile(context)
        if any(v is not None for v in (height,pressure,profile)):
            check=self.compatibility(source_context)
            if not check.eligible:
                raise ValueError("; ".join(check.reasons))
        upstream=self.upstream.run(context)
        if profile is not None:
            from ecodata.core.exceptions import SchemaError

            ds=upstream.data.dataset
            field=ds[context.variable]
            if (profile.name not in field.dims or not np.array_equal(ds[profile.name],profile)
                    or ds[profile.name].attrs.get("units") != profile.attrs.get("units")
                    or not np.array_equal(ds.lat,context.target_lat) or not np.array_equal(ds.lon,context.target_lon)
                    or not np.isfinite(field.values).all()
                    or "time" not in ds.coords or not np.array_equal(ds.time,context.sources[0].dataset.time)):
                raise SchemaError("Horizontal raster remapping did not retain all real pressure levels and UTC")
            output=AlgorithmResult(upstream.data,self.spec.id,dict(upstream=self.upstream.spec.id,
                preserved_pressure_axis=profile.name,pressure_units=profile.attrs["units"],
                preserved_pressure_levels=profile.values.tolist(),vertical_interpolation=False))
            if self.upstream.spec.id in {"spatial.xarray_cubic","spatial.bilinear"}:
                ds.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
                field.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
                return _interpolated_centre_support(output,context,point_kernel=True)
            return output
        a=upstream.data.dataset[context.variable]
        # Consume actual backend labels, never relabel an array silently.
        a=a.transpose("lat","lon").sel(lat=list(context.target_lat),lon=list(context.target_lon))
        values=a.values.copy();missing=~np.isfinite(values)
        source=context.sources[0].dataset[context.variable]
        if missing.any():
            fallback=source.interp(lat=list(context.target_lat),lon=list(context.target_lon),method="nearest",kwargs={"fill_value":"extrapolate"})
            values[missing]=fallback.values[missing]
        output=result(context,self.spec.id,values,dict(upstream=self.upstream.spec.id,
            boundary_rule="nearest edge extension; primary reference metrics use common interior support",boundary_extended_pixels=int(missing.sum())))
        if self.upstream.spec.id == "spatial.xarray_cubic" and context.parameters.get("raster_cubic_target_grid") is not None:
            output = replace(output, report=dict(output.report,
                target_geometry_source="explicit_raster_cubic_target_grid"))
        if pressure is not None:
            ds=output.data.dataset.assign_coords({pressure.name:pressure})
            if self.upstream.spec.id in {"spatial.bilinear","spatial.nearest"}:
                ds.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
                ds[context.variable].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            output=replace(output,data=replace(output.data,dataset=ds),report=dict(output.report,
                selected_pressure=dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"])))
            return _interpolated_centre_support(output,context,point_kernel=True)
        if height is not None:
            ds=output.data.dataset.assign_coords(z=context.sources[0].dataset.z)
            output=replace(output,data=replace(output.data,dataset=ds),
                           report=dict(output.report,selected_height_m=height))
            return _interpolated_centre_support(output,context,point_kernel=True)
        if self.upstream.spec.id == "spatial.xarray_cubic":
            # The target may carry a copied CF bounds *name* without the
            # original cells. Keep real target bounds, never a broken link.
            ds=output.data.dataset
            for axis in ("lat","lon"):
                coord=ds[axis]
                name=coord.attrs.get("bounds") or coord.encoding.get("bounds")
                if name and name not in ds:
                    coord.attrs.pop("bounds",None)
                    coord.encoding.pop("bounds",None)
            return _interpolated_centre_support(output,context)
        if self.upstream.spec.id in {"spatial.nearest", "spatial.bilinear"}:
            return _interpolated_centre_support(output,context,compare_cell_bounds=True)
        return output


class NonnegativeRaster:
    spec=AlgorithmSpec("raster_task.nonnegative","Nonnegative numeric projection","1","raster_constraint","available",
        ("rectilinear_grid",),("continuous",),physical_constraints=("nonnegative",),capabilities=("nonnegative_validation",),
        input_contract=dict(source_arity=1,prediction_stage="after_reconstruction",requires_parameters=[]),backend="NumPy",license="BSD-3-Clause")
    @staticmethod
    def _daily_model_context(context):
        from .station_grid_workflow import check_daily_raster_projection, is_scoped_station_grid_projection

        if is_scoped_station_grid_projection(context, raster=True):
            return check_daily_raster_projection(context.sources[0].dataset, context.variable)
        target = context.parameters.get("verified_station_target")
        if (len(context.sources) != 1 or not isinstance(target,dict)
                or context.model_constraints.get("nonnegative") is not True):
            return None
        ds = context.sources[0].dataset
        field = ds.get(context.variable)
        if (field is None or field.dims != ("time","lat","lon") or field.sizes["time"] < 2
                or field.attrs.get("physical_variable") != "precipitation_amount"):
            return None
        from .station_series import _daily_units, _nearest, _not_protected, _regular_times
        from ecodata.core.exceptions import SchemaError

        _not_protected(ds,field)
        daily = check_daily_raster_projection(ds,context.variable)
        if not ds.attrs.get("source_id") or not target.get("source_id") or target["source_id"] == ds.attrs["source_id"]:
            raise SchemaError("Daily nonnegative projection needs separate surveyed site geometry and an identified original model")
        if context.target_lat is not None or context.target_lon is not None:
            if (context.target_lat is None or context.target_lon is None
                    or not np.array_equal(field.lat,context.target_lat) or not np.array_equal(field.lon,context.target_lon)):
                raise SchemaError("Daily nonnegative projection cannot silently resample or relabel an actual model raster")
        clocks = _regular_times(daily,daily[context.variable],np.timedelta64(1,"D"))
        _daily_units(daily,daily[context.variable],field.attrs["units"],clocks)
        _nearest(field,ds,target,("lat","lon"))
        return daily

    def _plane_context(self, context):
        if not context.sources or context.variable not in context.sources[0].dataset:
            return context
        dataset = context.sources[0].dataset
        field = dataset[context.variable]
        if "time" not in field.dims and "time" not in field.coords:
            return context
        # A previously selected hour still has temporal/physical support.
        # Reducing the time axis to a scalar cannot waive projection consent.
        if context.model_constraints.get("nonnegative") is not True:
            raise ValueError("Timed raster clipping needs an explicitly nonnegative physical quantity")
        if "time" in field.dims:
            return _selection_context(context)
        clock = field.time
        if clock.ndim != 0 or clock.dtype.kind != "M" or np.isnat(clock.values).any() or not _utc_declared(dataset, field):
            raise ValueError("Single raster time must be a verified UTC instant")
        return context

    def _selected_height(self, context):
        from ecodata.algorithms.station_level_plane import selected_kriging_plane

        context,height = selected_kriging_plane(context)
        if height is not None:
            ds=context.sources[0].dataset
            field=ds[context.variable]
            if not field.attrs.get("physical_variable") or context.model_constraints.get("nonnegative") is not True:
                raise ValueError("Selected-height clipping requires an explicitly nonnegative physical quantity")
            if "time" not in field.coords:
                raise ValueError("Selected-height clipping needs one verified UTC instant")
        return self._plane_context(context),height

    def compatibility(self,context):
        from ecodata.core.exceptions import SchemaError
        from .nonnegative_native_gap import checked
        from .detail_nonnegative_native_snapshot import ready_to_project

        try:
            from .hourly_raster_station_successors import original,NONNEG
            if (original(context,NONNEG) is not None or ready_to_project(context) is not None or checked(context) is not None
                    or self._daily_model_context(context) is not None):
                return Compatibility(True,())
            context,_ = self._selected_height(context)
        except (SchemaError, ValueError, TypeError) as exc:
            return Compatibility(False, (str(exc),))
        reasons=compatible(context,on_target=True)
        return Compatibility(not reasons,tuple(reasons))

    def already_nonnegative_fractions(self, context, parent_report):
        """Called only for the executor's actual direct category-fractions node."""
        from .series_fusion import SeriesNonnegative

        report = parent_report or {}
        if (report.get("method") != "fractions"
                or report.get("capability") != "fractional_categorical_aggregation"
                or not isinstance(report.get("fraction_sum_max_error"), (int, float))
                or not 0 <= report["fraction_sum_max_error"] <= 1e-9
                or context.model_constraints.get("unit") != "1"):
            return None
        receipt = SeriesNonnegative().no_operation(context)
        if receipt is None:
            return None
        categories = context.sources[0].dataset[context.variable].category
        if (categories.dims != ("category",) or categories.dtype.kind not in "fiu"
                or not np.isfinite(categories.values).all()
                or not np.equal(categories.values, np.floor(categories.values)).all()
                or len(np.unique(categories.values)) != len(categories)):
            return None
        return receipt

    def no_operation(self,context):
        if not self.compatibility(context).eligible:
            return None
        from .hourly_raster_station_successors import original,NONNEG
        if original(context,NONNEG) is not None:
            return None
        from .station_rf_native_roles import already_nonnegative

        if proof := already_nonnegative(context):
            return proof
        if self._daily_model_context(context) is not None:
            return None
        local,height=self._selected_height(context)
        if height is not None:
            field=local.sources[0].dataset[local.variable]
            if bool((field>=0).all()):
                return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason="Actual selected Kriging height already meets the explicitly declared nonnegative bound",
                    reason_code="EXACT_NONNEGATIVE_KRIGING_SNAPSHOT",selected_height_m=height,
                    retained_values=int(field.size))
        return None

    def run(self,context):
        from .nonnegative_native_gap import checked
        from .open_source_spatial import finish
        from time import perf_counter

        started=perf_counter()

        check=self.compatibility(context)
        if not check.eligible:raise ValueError(str(check.reasons))
        from .hourly_raster_station_successors import original,projection_result,NONNEG
        if (hourly:=original(context,NONNEG)) is not None:
            return projection_result(context,hourly,self.spec,started)
        from .detail_nonnegative_native_snapshot import MARKER, ready_to_project
        if (raw:=ready_to_project(context)) is not None:
            field=raw[context.variable]
            out=raw.assign({context.variable:field.clip(min=0,keep_attrs=True)})
            physical_model=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            out.attrs.update(physical_model)
            out[context.variable].attrs.update(physical_model)
            return finish(context,self.spec,out,dict(negative_projection_count=int((field<0).sum()),
                measured_values_modified=False,reference_used=False,verified_original_UTC=str(field.time.values[0]),
                **{MARKER:True}),started)
        if (native := checked(context)) is not None:
            field = native[context.variable]
            out = native.assign({context.variable: field.clip(min=0, keep_attrs=True)})
            out.attrs.update(source_role="model_estimate", ecodata_resource_provenance="model_estimate")
            out[context.variable].attrs.update(source_role="model_estimate", ecodata_resource_provenance="model_estimate")
            return finish(context,self.spec,out,
                dict(negative_projection_count=int((field < 0).sum()), original_unfilled_cells=int(field.isnull().sum()),
                     verified_native_single_hour_particulate_projection=True,
                     verified_single_hour_particulate_projection_for_linear_repair=True, reference_used=False),started)
        if (daily := self._daily_model_context(context)) is not None:
            raw = daily[context.variable]
            out = daily.copy(deep=False)
            projected = raw.clip(min=0., keep_attrs=True)
            out[context.variable] = projected
            return AlgorithmResult(EcoDataBundle(out, context.sources[0].history), self.spec.id,
                dict(negative_projection_count=int((raw < 0.).sum()), verified_native_daily_model_projection=True,
                     measured_values_modified=False, reference_used=False))
        context,height = self._selected_height(context)
        source=context.sources[0].dataset
        a=source[context.variable].transpose('lat','lon').sel(lat=list(context.target_lat),lon=list(context.target_lon)).values
        out=result(context,self.spec.id,np.maximum(a,0),dict(negative_projection_count=int((a<0).sum())))
        history=context.sources[0].history
        if (history and history[-1].method == "reconstruction.grid_gap_linear"
                and history[-1].parameters.get("bounded_interior_cells_estimated", 0) > 0
                and source.attrs.get("source_role") in {"simulation","forecast","model_estimate"}):
            actual=source.get("grid_gap_recovered")
            expected=history[-1].parameters["bounded_interior_cells_estimated"]
            if (actual is None or actual.dims != ("lat","lon") or
                    actual.dtype.kind not in "biu" or not np.isin(actual.values,[0,1]).all()
                    or int(actual.sum()) != expected):
                raise ValueError("Nonnegative projection needs the original bounded linear recovery provenance on the selected UTC grid")
            target=out.data.dataset
            target["grid_gap_recovered"]=actual.sel(lat=target.lat,lon=target.lon).astype("uint8")
            target.grid_gap_recovered.attrs.update(description="Estimate locations from the live linear recovery, before nonnegative constraint")
            out=replace(out,report=dict(out.report,retained_original_grid_gap_mask=True,
                original_estimate_cells=expected))
        if height is not None:
            out=replace(out,data=replace(out.data,dataset=out.data.dataset.assign_coords(z=source.z)),
                        report=dict(out.report,selected_height_m=height))
        return out


class GridCentreStationAdapter:
    """Explicit centre-value approximation over existing station kernels."""
    def __init__(self,upstream):
        self.upstream=upstream
        self.spec=replace(upstream.spec,id="raster_task."+upstream.spec.id,category="raster_reconstruction",
            input_kinds=("rectilinear_grid",),requires_observations=False,
            input_contract=dict(source_arity=1,source_roles=["field_values"]),
            capabilities=("continuous_spatial_resampling",),
            notes="Cell averages treated as centre-value proxies, not measured point observations; nearest boundary extension")
        from .raster_idw_target import OP, ROLE
        if self.spec.id == OP:
            self.spec = replace(self.spec, input_contract={**self.spec.input_contract, "optional_resources": [ROLE]})

    def _idw_scope(self, context):
        from .raster_idw_target import OP, scoped_idw_context
        return scoped_idw_context(context) if self.spec.id == OP else context

    def station_context(self,context):
        import pandas as pd
        source=context.sources[0].dataset
        lon,lat=np.meshgrid(source.lon.values,source.lat.values)
        observations=pd.DataFrame(dict(longitude=lon.ravel(),latitude=lat.ravel(),
            value=source[context.variable].values.ravel(),split="train",unit=source[context.variable].attrs["units"]))
        parameters=dict(context.parameters,observation_crs="EPSG:4326")
        target=parameters.get("target_grid")
        if isinstance(target,xr.Dataset) and all(
                axis in target.coords and target[axis].dims==(axis,) for axis in ("lat","lon")):
            # This wrapper publishes onto the actual declared raster axes. A
            # different global target_grid may belong to the downstream
            # aggregation; do not give that geometry to the MetPy kernel.
            same=all(np.array_equal(np.sort(target[axis]),np.sort(coords)) for axis,coords in
                     (("lat",context.target_lat),("lon",context.target_lon)))
            if not same:
                parameters.pop("target_grid")
        return replace(context,observations=observations,parameters=parameters)

    def no_operation(self, context):
        from ecodata.core.exceptions import SchemaError
        from .raster_centre_identity import exact_centre_identity

        try:
            context = self._idw_scope(context)
            if self.spec.id=="raster_task.fusion.idw":
                from .hourly_raster_station_successors import idw_plan

                if idw_plan(context) is not None:
                    return None
        except (ValueError, SchemaError):
            return None  # Invalid explicit declarations are rejected by compatibility.
        return exact_centre_identity(context, self.spec.id)

    def _source_plane(self, context):
        if self.upstream.spec.id in {"fusion.idw","station.pykrige_ordinary"}:
            from ecodata.algorithms.pressure_plane import selected_metpy_pressure
            from ecodata.algorithms.station_level_plane import selected_kriging_plane

            context, pressure = selected_metpy_pressure(context)
            height = None
            if pressure is None:
                context,height = selected_kriging_plane(context)
            return _selection_context(context), height, pressure
        if self.upstream.spec.id == "station.metpy_linear":
            from ecodata.algorithms.pressure_plane import selected_metpy_pressure
            from ecodata.algorithms.station_level_plane import selected_kriging_plane

            context, pressure=selected_metpy_pressure(context)
            if pressure is not None:
                # Real pressure never takes the surveyed metre-height contract.
                from ecodata.core.exceptions import SchemaError
                from ecodata.algorithms.native_nearest_edk import _identity,_protected,_PROTECTED
                from ecodata.algorithms.metpy_centre_handoff import _checked_clock

                d=context.sources[0].dataset;f=d[context.variable];target=context.parameters.get("target_grid")
                if (not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)-{"lat","lon","time"}
                        or not {"lat","lon"}<=set(target.coords) or not _identity(target) or not _identity(d)
                        or _identity(target)==_identity(d) or target.attrs.get("source_role")!="target_geometry"
                        or target.attrs.get("crs")!="EPSG:4326" or d.attrs.get("crs")!="EPSG:4326"
                        or not _utc_declared(d,f) or f.attrs.get("temporal_semantics")!="instantaneous"
                        or f.attrs.get("source_role",d.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
                        or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
                        or _protected(d.attrs,f.attrs,target.attrs,*(a.attrs for a in target.coords.values()))
                        or str(d.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                        or str(target.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                        or any(str(z.get("protected","")).strip().casefold() in {"true","1","yes"} for z in (d.attrs,target.attrs))
                        or any(k in d for k in ("time_bounds","time_bnds")) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
                        or context.observations is not None or context.auxiliaries or context.validation_reference is not None
                        or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")
                        or f.size*target.lat.size*target.lon.size>131072
                        or any(target[k].dims!=(k,) or target[k].dtype.kind not in "fiu" or not 2<=target[k].size<=64
                                or not np.isfinite(target[k]).all() or not (np.diff(target[k])>0).all()
                                or not np.array_equal(target[k],want)
                                for k,want in (("lat",context.target_lat),("lon",context.target_lon)))):
                    raise SchemaError("Raster Linear needs a genuine modeled pressure plane and independently approved geometry, not metres, measurements or held data")
                _checked_clock(target,f)
                return _selection_context(context),None,pressure
            context, height = selected_kriging_plane(context)
            return _selection_context(context), height, None
        return _selection_context(context), None, None

    def _daily_centre_station_plan(self, context):
        if self.upstream.spec.id not in {"station.metpy_linear","station.pykrige_ordinary","fusion.idw"}:
            return None
        from ecodata.algorithms.raster_nearest_daily_station import daily_station_nearest_plan
        plan = daily_station_nearest_plan(context)
        if plan is not None and self.upstream.spec.id in {"station.pykrige_ordinary","fusion.idw"}:
            from ecodata.core.exceptions import SchemaError

            field = context.sources[0].dataset[context.variable]
            y,x = plan[1]
            target_cells = len(y)*len(x)
            if (field.sizes["lat"]*field.sizes["lon"] > 64 or field.size > 4096
                    or target_cells > 4096 or target_cells*field.sizes["time"] > 131072):
                name = "ordinary Kriging" if self.upstream.spec.id == "station.pykrige_ordinary" else "IDW"
                raise SchemaError(f"Bounded daily {name} exceeds the checked source/target tile or total native work budget")
        return plan

    def compatibility(self,context):
        from ecodata.core.exceptions import SchemaError

        try:
            context = self._idw_scope(context)
            if self.spec.id=="raster_task.fusion.idw":
                from .hourly_raster_station_successors import idw_plan

                if idw_plan(context) is not None:
                    return Compatibility(True,())
            if self._daily_centre_station_plan(context) is not None:
                return Compatibility(True, ())
            context, height, pressure = self._source_plane(context)
        except (ValueError, SchemaError) as exc:
            return Compatibility(False, (str(exc),))
        reasons=compatible(context)
        if not reasons:
            source=context.sources[0].dataset
            f=source[context.variable]
            if (self.upstream.spec.id == "fusion.idw" and f.shape == (1, 1)
                    and f.attrs.get("spatial_semantics", source.attrs.get("spatial_semantics")) in {"point", "point_estimate"}):
                reasons.append("Raster IDW cannot manufacture a regional grid from a single located station")
            if pressure is not None or (height is not None and self.upstream.spec.id == "fusion.idw"):
                targets=((source.lat,np.asarray(context.target_lat)),(source.lon,np.asarray(context.target_lon)))
                if any(query.ndim != 1 or not query.size or not np.isfinite(query).all()
                       or len(np.unique(query)) != len(query) or query.min() < axis.min() or query.max() > axis.max()
                       for axis,query in targets):
                    reasons.append("Scoped vertical-plane resampling needs finite unique coordinates inside the actual source footprint")
                elif all(np.isin(query,axis).all() for axis,query in targets):
                    reasons.append("Scoped vertical-plane resampling has no new target coordinates")
            elif np.array_equal(source.lat,context.target_lat) and np.array_equal(source.lon,context.target_lon):
                reasons.append('Finite raster already on target grid; exact centre-value resampling has no new information')
        if not reasons:
            check=self.upstream.compatibility(self.station_context(context))
            if not check.eligible:reasons.extend(check.reasons)
        return Compatibility(not reasons,tuple(reasons))
    def run(self,context):
        original_context = context
        context = self._idw_scope(context)
        if self.spec.id=="raster_task.fusion.idw":
            from .hourly_raster_station_successors import idw_plan,idw_result
            from time import perf_counter

            started=perf_counter()
            if (native:=idw_plan(context)) is not None:
                return idw_result(context,native,self.spec,started)
        if (daily := self._daily_centre_station_plan(context)) is not None:
            from ecodata.algorithms.raster_nearest_daily_station import run_daily_station_nearest
            return run_daily_station_nearest(context,daily,self.run,self.spec.id,centre_method=self.upstream.spec.id)
        check = self.compatibility(original_context)
        if not check.eligible:
            raise ValueError("; ".join(check.reasons))
        original = context.sources[0].dataset[context.variable]
        context, height, pressure = self._source_plane(context)
        prediction=self.upstream.run(self.station_context(context))
        values=prediction.data.dataset[context.variable].values.copy()
        missing=~np.isfinite(values)
        if missing.any():
            source=context.sources[0].dataset[context.variable]
            nearest=source.interp(lat=list(context.target_lat),lon=list(context.target_lon),
                method="nearest",kwargs={"fill_value":"extrapolate"})
            values[missing]=nearest.values[missing]
        output=result(context,self.spec.id,values,dict(upstream=self.upstream.spec.id,
            support_approximation="upstream raster values as centre-value proxies; not true point observations",
            boundary_rule="nearest extension for uncovered queries",boundary_extended_pixels=int(missing.sum()),
            exact_singleton_snapshot="time" in original.dims))
        from .rf_ordinary_model_parent import A as ORDINARY_RF, KEY as ORDINARY_RF_KEY
        if self.spec.id==ORDINARY_RF and isinstance(epoch:=context.parameters.get(ORDINARY_RF_KEY),str):
            report={**output.report,"verified_Rf_original_ordinary_utc":epoch}
            from ecodata.core.schemas import TransformRecord
            record=TransformRecord(self.spec.id,report,int(original.size),int(values.size))
            ds=output.data.dataset
            ds.attrs["source_role"]="model_estimate"
            ds[context.variable].attrs["source_role"]="model_estimate"
            output=replace(output,data=replace(output.data,history=(*output.data.history,record)),report=report)
        if height is not None:
            ds = output.data.dataset.assign_coords(z=context.sources[0].dataset.z)
            output = replace(output, data=replace(output.data, dataset=ds),
                             report=dict(output.report, selected_height_m=height))
        if pressure is not None:
            ds=output.data.dataset.assign_coords({pressure.name:pressure})
            ds.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            ds[context.variable].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            output=replace(output,data=replace(output.data,dataset=ds),report=dict(output.report,
                selected_pressure=dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"])))
            output=_interpolated_centre_support(output,context,point_kernel=True)
            if self.upstream.spec.id=="station.metpy_linear":
                from ecodata.core.exceptions import SchemaError
                from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                if output.report.get("boundary_extended_pixels")!=0 or not np.isfinite(ds[context.variable]).all():
                    raise SchemaError("Raster Linear must use actual in-domain pressure-model centres without nearest boundary fill")
                ds.attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
                ds[context.variable].attrs["areal_support_status"]=UNVERIFIED_CENTRE_SUPPORT
                output=replace(output,report={**output.report,"parent_numeric_values_used":True,"actual_live_pressure_centres_used":True,
                                               "point_measurements_created":False})
            return output
        if self.upstream.spec.id == "fusion.idw":
            from .calibrated_area_support import actual_prior_affine
            from .raster_idw_target import ROLE, mark_scoped_result

            if context.parameters.get(ROLE) is not None:
                return mark_scoped_result(context, output)
            if height is not None or actual_prior_affine(context.sources[0]):
                return _interpolated_centre_support(output,context,point_kernel=True)
            return _interpolated_centre_support(output,context)
        if self.upstream.spec.id == "station.metpy_linear":
            return _interpolated_centre_support(output,context,point_kernel=height is not None)
        if self.upstream.spec.id == "station.pykrige_ordinary":
            from .raster_ordinary_total_error import mark as mark_ordinary
            return mark_ordinary(context,_interpolated_centre_support(output,context,point_kernel=True))
        return output


def _selected_detail_coarse(context, coarse):
    """Prove one new measured constraint after selecting from a live Detail product."""
    source = context.sources[0]
    history = source.history
    if (len(history)<2 or tuple(n.method for n in history[-2:]) !=
            ("fusion.spatiotemporal_detail","bridge.select_time")):
        return False
    from hashlib import sha256
    from .native_nearest_edk import _identity, _protected

    original_hashes=history[-2].parameters.get("native_detail_sources_for_selected_quality")
    parent=source.dataset
    x,y=(ds[context.variable] for ds in (parent,coarse))
    ident=_identity(coarse)
    need=("units","physical_variable","physical_definition","spatial_semantics","temporal_semantics")
    if (history[-1].parameters.get("selected_steps")!=1
            or parent.attrs.get("data_role")!="spatiotemporal_reconstruction"
            or not original_hashes or len(original_hashes)!=4
            or not ident or ident==_identity(parent) or sha256(ident.encode()).hexdigest() in original_hashes
            or coarse.attrs.get("source_role") not in {"measured","observation","original_measurement"}
            or _protected(parent.attrs,x.attrs,coarse.attrs,y.attrs)
            or any(not x.attrs.get(k) or x.attrs[k]!=y.attrs.get(k) for k in need)):
        raise ValueError("Selected Detail requires an original independent measured coarse source with the same physical support")
    target=context.parameters.get("target_grid")
    for axis in ("lat","lon"):
        for ds in (parent,coarse):
            name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
            if not name or name not in ds:
                raise ValueError("Selected Detail coarse constraint requires actual declared native cell bounds")
        if target is not None and (not isinstance(target,xr.Dataset) or axis not in target.coords
                or not np.array_equal(target[axis],parent[axis])
                or not np.array_equal(grid_edges(target,axis),grid_edges(parent,axis))):
            raise ValueError("Selected Detail coarse constraint cannot change the actual fine cell boundaries")
    return True


class CoarseObservationProjection:
    spec=AlgorithmSpec("raster_task.coarse_consistency","Coarse observation consistency QP","1","raster_constraint","available",
        ("rectilinear_grid",),("continuous",),compute="medium",physical_constraints=("nonnegative","declared_observation_consistency"),
        capabilities=("nonnegative_validation","coarse_scale_consistency"),input_contract=dict(source_arity=1,prediction_stage="after_reconstruction",requires_resources=["coarse_reference"],
        parameter_domains={"preserve_original_qp_anchor":[True]}),backend="CVXPY/OSQP",license="Apache-2.0",notes="Not a physical AOD total-mass conservation law")
    def _inputs(self, context):
        var = context.variable
        parent = context.sources[0].dataset
        coarse = context.parameters.get("coarse_reference")
        supplied = context.parameters.get("degradation_operator")
        if not isinstance(coarse, xr.Dataset):
            raise ValueError("Missing actual coarse observation resource")
        if (var not in coarse or set(coarse[var].dims) != {"lat","lon"} or not {"lat","lon"} <= set(coarse.coords)
                or coarse.attrs.get("crs") != parent.attrs.get("crs")
                or not np.isfinite(coarse[var]).all()):
            raise ValueError("Incompatible coarse observation coordinates, CRS or values")
        from .cubic_coarse_soft_prior import verified as cubic_prior
        from .coarse_station_affine_restore import verified as affine_restore

        from .coarse_live_range import certified_bounds
        certified_bounds(context)
        from .measured_area_centre_prior import bound_coarse
        from .live_raster_measured_coarse import runtime as live_raster_prior
        soft=bound_coarse(context) or cubic_prior(context) or live_raster_prior(context) is not None
        attrs, reference_attrs = parent[var].attrs, coarse[var].attrs
        protected = {"test","final_test","holdout","validation","independent_validation","acceptance","evaluation"}
        if any(str(meta.get(key, "")).strip().casefold() in protected
               for meta in (coarse.attrs, reference_attrs) for key in ("split","data_role","source_role")):
            raise ValueError("Locked scoring observations cannot be used as a coarse constraint")
        if coarse[var].size >= parent[var].size or any(coarse.sizes[axis] > parent.sizes[axis] for axis in ("lat","lon")):
            raise ValueError("Coarse constraints need a genuinely coarser resource; equal-grid replacement cannot use upstream values")
        keys=("physical_variable","units") if soft else ("physical_variable","units","spatial_semantics")
        if any(not attrs.get(key) or attrs[key] != reference_attrs.get(key) for key in keys):
            raise ValueError("Target field and coarse observations must have the same declared physical variable, unit and pixel support")
        if not soft and attrs["spatial_semantics"] not in {"cell_mean","flux"}:
            raise ValueError("Coarse area constraints require actual cell-average or areal flux support, not point estimates")
        from ecodata.spatial.regridding import uses_unverified_centre_support
        from .live_affine_independent_area import check as exact_affine_area

        affine_area=exact_affine_area(context,coarse) if not affine_restore(context) else False
        if ((not soft and not affine_area and not affine_restore(context) and uses_unverified_centre_support(parent,var))
                or uses_unverified_centre_support(coarse,var)):
            raise ValueError("Coarse area constraints require verified areal support; centre-estimated values do not qualify")
        if ("time" in parent.coords) != ("time" in coarse.coords):
            raise ValueError("Target field and coarse observations require the same actual epoch")
        if "time" in parent.coords:
            if (parent.time.dims or coarse.time.dims or parent.time.dtype.kind != "M"
                    or coarse.time.dtype.kind != "M" or not np.array_equal(parent.time.values, coarse.time.values)
                    or np.isnat(parent.time.values) or not _utc_declared(parent, parent[var])
                    or not _utc_declared(coarse, coarse[var])):
                raise ValueError("Target field and coarse observations require the same verified UTC epoch")
            parent_bounds = parent.time.attrs.get("bounds")
            coarse_bounds = coarse.time.attrs.get("bounds")
            def interval(ds, name):
                if name not in ds or ds[name].dims == ("time",) or ds[name].shape != (2,):
                    raise ValueError("Target field and coarse observations require identical actual temporal bounds")
                stamps = np.asarray(ds[name].values)
                if (stamps.dtype.kind != 'M' or np.isnat(stamps).any()
                        or not stamps[0] < stamps[1] or not stamps[0] <= ds.time.values <= stamps[1]):
                    raise ValueError("Target field and coarse observations require identical actual temporal bounds")
                return stamps

            if bool(parent_bounds) != bool(coarse_bounds) or (parent_bounds and not np.array_equal(
                    interval(parent, parent_bounds), interval(coarse, coarse_bounds))):
                raise ValueError("Target field and coarse observations require identical actual temporal bounds")
        from .raster_linear_to_coarse import checked_coarse_donors
        checked_coarse_donors(context, coarse)
        _selected_detail_coarse(context, coarse)
        fine, coarse = parent.sortby(["lat","lon"]), coarse.sortby(["lat","lon"])
        geometry=context.parameters["target_grid"] if soft else fine
        ay = overlap_weights(grid_edges(geometry,"lat"), grid_edges(coarse,"lat"), latitude=True)
        ax = overlap_weights(grid_edges(geometry,"lon"), grid_edges(coarse,"lon"))
        operator = sparse.kron(ay, ax, format="csr")
        if supplied is not None:
            declared = sparse.csr_matrix(supplied)
            if declared.shape != operator.shape:
                raise ValueError("Observation operator shape does not match actual coarse and target grids")
            if not np.all(np.abs((declared-operator).data) < 1e-8):
                raise ValueError("Observation operator does not match actual coarse and target cell bounds")
        from .qp_independent_coarse import extra_areas

        extra_areas(context,operator)
        return fine[var].transpose("lat","lon"), coarse[var].transpose("lat","lon"), operator
    def compatibility(self,context):
        from .coarse_daily_projection import daily_projection_inputs
        from .qp_affine_coarse_anchor import anchored_plan

        try:
            if plan := (anchored_plan(context) or daily_projection_inputs(context)):
                source,_,local=plan
                for i in range(source.sizes['time']):
                    check=self.compatibility(local(i))
                    if not check.eligible:
                        return check
                return Compatibility(True,())
            context = _selection_context(context) if context.sources else context
        except (ValueError, TypeError) as exc:
            return Compatibility(False, (str(exc),))
        from .live_raster_measured_coarse import runtime as live_raster_prior, SPIKE
        try:
            proof=live_raster_prior(context)
        except (ValueError,TypeError) as exc:
            return Compatibility(False,(str(exc),))
        reasons=compatible(context,on_target=True,allow_missing_prior=bool(proof and proof["method"]==SPIKE))
        if not reasons:
            try:
                self._inputs(context)
            except (ValueError, TypeError, KeyError) as exc:
                reasons.append(str(exc))
        return Compatibility(not reasons,tuple(reasons))
    def run(self,context):
        import cvxpy as cp
        from time import perf_counter
        from .coarse_daily_projection import daily_projection_inputs,daily_projection_output
        from .qp_affine_coarse_anchor import anchored_plan

        started=perf_counter()
        if plan := anchored_plan(context):
            return daily_projection_output(context,self,plan,started,anchored=True)
        if plan := daily_projection_inputs(context):
            return daily_projection_output(context,self,plan,started)
        context = _selection_context(context) if context.sources else context
        from .live_raster_measured_coarse import runtime as live_raster_prior, SPIKE, MASK
        raster_proof=live_raster_prior(context)
        masked=bool(raster_proof and raster_proof["method"]==SPIKE)
        reasons = compatible(context,on_target=True,allow_missing_prior=masked)
        if reasons:raise ValueError("; ".join(reasons))
        field, reference, operator = self._inputs(context)
        a=field.values;coarse=reference.values.ravel();z=cp.Variable(a.size)
        usable=np.isfinite(a.ravel())
        from .coarse_live_range import certified_bounds

        upstream_range=certified_bounds(context)
        constraints=[z>=0,operator@z==coarse]
        from .qp_independent_coarse import extra_areas

        extra=extra_areas(context,operator)
        if extra is not None:
            first,initial,increase=extra
            constraints.append(first@z==initial)
        if upstream_range is not None:
            constraints.extend((z>=upstream_range[0],z<=upstream_range[1]))
        objective=(cp.sum_squares(z[usable]-a.ravel()[usable]) if masked else cp.sum_squares(z-a.ravel()))
        problem=cp.Problem(cp.Minimize(objective),constraints)
        problem.solve(solver="OSQP",eps_abs=1e-7,eps_rel=1e-7,max_iter=10000,polishing=True)
        if problem.status not in {"optimal","optimal_inaccurate"} or z.value is None:raise ValueError("Observation-consistency QP failed: "+problem.status)
        values=np.maximum(z.value,0);error=float(np.max(np.abs(operator@values-coarse)))
        if error>1e-5:raise ValueError("Coarse observation consistency tolerance exceeded")
        output=field.copy(data=values.reshape(a.shape)).sel(lat=list(context.target_lat),lon=list(context.target_lon))
        operator_receipt = dict(
            status="VERIFIED" if context.parameters.get("degradation_operator") is not None else "DERIVED",
            coarse_cells=operator.shape[0], target_cells=operator.shape[1])
        out=result(context,self.spec.id,output.values,dict(solver="OSQP",solver_status=problem.status,
            coarse_max_abs_error=error,physical_total_conservation_asserted=False,
            resource_preparation=dict(degradation_operator=operator_receipt)))
        if extra is not None:
            original_error=float(np.max(np.abs(first@values-initial)))
            if original_error>1e-6:
                raise ValueError("Final QP failed to retain original measured coarse area")
            out.report.update(original_measured_QP_anchor_preserved=True,
                              additional_independent_coarse_rows=increase,original_QP_area_error=original_error)
            for attrs in (out.data.dataset.attrs,out.data.dataset[context.variable].attrs):
                attrs.update(source_role="model_estimate",coarse_consistency_operator="verified_spherical_cell_area",
                             coarse_consistency_max_abs_error=max(error,original_error))
        if upstream_range is not None:
            if values.min()<upstream_range[0]-1e-7 or values.max()>upstream_range[1]+1e-7:
                raise ValueError("Coarse solution violates actual upstream physical range")
            out.report.update(actual_upstream_declared_range_preserved=True,
                              constrained_live_range=list(upstream_range))
        from .cubic_coarse_soft_prior import A as CUBIC, BILINEAR, KEY as CUBIC_PRIOR, CORE_BILINEAR, MEDIAN, METPY, NEAREST, RESIDUAL
        from .coarse_station_affine_restore import verified as affine_restore

        from .measured_area_centre_prior import BOUND as MEASURED_PRIOR, OUT as MEASURED_SOLVE, ESTIMATED as ESTIMATED_SUPPORT

        if raster_proof is not None:
            meta=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                      spatial_semantics="cell_mean",areal_support_status=ESTIMATED_SUPPORT,
                      spatial_support_basis="estimated fine cell means constrained by independent measured coarse areas; original numerical prior is not a new area measurement",
                      spatial_statistic="mean",cell_methods="area: mean",
                      coarse_consistency_operator="verified_spherical_cell_area")
            out.data.dataset.attrs.update(meta)
            out.data.dataset[context.variable].attrs.update(meta)
            out.report.update(actual_raster_used_only_as_soft_area_prior=raster_proof["method"],
                              original_coarse_measured_area_used=True,coarse_constraint_spherical_area=True)
            from .ordinary3d_measured_coarse_area import A as ORDINARY3D_AREA

            if raster_proof["method"]==ORDINARY3D_AREA:
                ds=out.data.dataset.assign_coords(z=field.z)
                ds.attrs["vertical_datum"]=raster_proof["vertical_datum"]
                out.report.update(actual_ordinary3d_height_m=raster_proof["actual_height_m"],
                                  native_point_kriging_variance_not_area_uncertainty=True)
                out=replace(out,data=replace(out.data,dataset=ds))
            if masked:
                out.data.dataset[MASK]=field.copy(data=usable.reshape(a.shape).astype("int8")).assign_attrs(
                    units="1",long_name="1 if actually retained A modeled cell used in the least-squares objective; 0 if missing or QC quarantined")
                out.data.dataset[context.variable].attrs["numerical_prior_mask"]=MASK
                out.report.update(coarse_quarantined_not_used=raster_proof["quarantined"],
                                  coarse_originally_missing_not_used=raster_proof["already_missing"])
        elif (prior:=context.parameters.get(MEASURED_PRIOR)) is not None:
            meta=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                      spatial_semantics="cell_mean",areal_support_status=ESTIMATED_SUPPORT,
                      spatial_support_basis="estimated fine cell means constrained by independently measured coarse areas; not fine measurements")
            out.data.dataset.attrs.update(meta)
            out.data.dataset[context.variable].attrs.update(meta,spatial_statistic="mean",cell_methods="area: mean")
            out.report.update({MEASURED_SOLVE: True,"original_coarse_measured_area_used":True,
                               "actual_soft_centre_algorithm":prior["method"],"coarse_constraint_spherical_area":True})
        elif (prior:=context.parameters.get(CUBIC_PRIOR)) is not None:
            algorithm=prior.get("actual_center_method",CUBIC)
            attrs=dict(source_role="model_estimate",spatial_semantics="cell_mean",
                areal_support_status="estimated_cell_mean_constrained_to_verified_coarse_area",
                spatial_support_basis="constrained estimated area mean; live statistic/centre initial field, independent measured coarse cells")
            out.data.dataset.attrs.update(attrs)
            out.data.dataset[context.variable].attrs.update(attrs,spatial_statistic="mean")
            detail={CUBIC:"actual_cubic_only_as_soft_prior",METPY:"actual_metpy_only_as_soft_prior",
                    BILINEAR:"actual_bilinear_only_as_soft_prior",RESIDUAL:"actual_residual_only_as_soft_prior",MEDIAN:"actual_median_only_as_soft_prior",
                    CORE_BILINEAR:"actual_core_bilinear_only_as_soft_prior",NEAREST:"actual_raster_nearest_only_as_soft_prior"}[algorithm]
            out.report.update({detail:True,"original_coarse_measured_area_used":True})
        if affine_restore(context):
            attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                       spatial_semantics="cell_mean",areal_support_status="estimated_cell_mean_constrained_to_verified_coarse_area",
                       spatial_support_basis="actual station affine as soft objective; restored original measured coarse cells")
            out.data.dataset.attrs.update(attrs)
            out.data.dataset[context.variable].attrs.update(attrs,spatial_statistic="mean")
            out.report.update(actual_station_affine_only_as_soft_prior=True,original_coarse_measured_area_used=True)
        if _selected_detail_coarse(context,context.parameters["coarse_reference"]):
            out.report["selected_live_detail_and_independent_original_coarse"]=True
            out.data.dataset.attrs["source_role"]="model_estimate"
            out.data.dataset[context.variable].attrs["source_role"]="model_estimate"
        from .raster_linear_to_coarse import checked_coarse_donors

        if donors := checked_coarse_donors(context,context.parameters["coarse_reference"]):
            from .raster_linear_baseline_successor import maintain_footprint

            native = context.sources[0].dataset
            out.data.dataset.update(donors)
            maintain_footprint(native,out.data.dataset)
            out.report.update(independent_current_coarse_measurement=True,actual_fine_UTC_donors_preserved=True)
        return out


class LocalLIIFRaster:
    def __init__(self,checkpoint):
        self.checkpoint=Path(checkpoint);self._runtime=None
        self.spec=AlgorithmSpec("raster_task.liif_aod","Official LIIF, local AOD training","1","raster_reconstruction",
            "available" if self.checkpoint.exists() else "checkpoint_missing",("rectilinear_grid",),("continuous",),
            scale_range=(1.5,3.),requires_weights=True,compute="medium",license="BSD-3-Clause",
            input_contract={"source_arity":1},
            source_url="https://github.com/yinboc/liif",backend="Official LIIF CPU, existing liif_runtime device adapter",
            capabilities=("continuous_spatial_resampling","learning_based_spatial_reconstruction"),
            notes="Locally trained on LGHAP AOD only, not official pretrained environmental weights")
    def compatibility(self,context):
        reasons=compatible(context)
        if context.variable!="aod" or (context.sources and context.sources[0].dataset[context.variable].attrs.get("units")!="1"):
            reasons.append("This local LIIF checkpoint supports dimensionless AOD only")
        if not self.checkpoint.exists():reasons.append("Missing AOD-trained checkpoint; temperature/RGB weights forbidden")
        if context.target_lat and context.sources:
            factor=len(context.target_lat)/context.sources[0].dataset.sizes["lat"]
            if not 1.5<=factor<=3:reasons.append("Outside declared trained scale range")
        return Compatibility(not reasons,tuple(reasons))
    def runtime(self):
        if self._runtime is None:
            import torch
            sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"tools"))
            from liif_runtime import load
            models,utils=load();state=torch.load(self.checkpoint,map_location="cpu",weights_only=True)
            if state["variable"]!="aod" or state["unit"]!="1":raise ValueError("Incompatible model variable/units")
            model=models.make(state["spec"]).cpu();model.load_state_dict(state["state_dict"]);model.eval()
            self._runtime=(model,utils,state)
        return self._runtime
    def run(self,context):
        import torch
        model,utils,state=self.runtime();h,w=len(context.target_lat),len(context.target_lon)
        coord=utils.make_coord((h,w)).unsqueeze(0);cell=torch.ones_like(coord);cell[:,:,0]*=2/h;cell[:,:,1]*=2/w
        a=context.sources[0].dataset.aod.values
        tensor=torch.tensor((a-state["mean"])/state["std"],dtype=torch.float32)[None,None].repeat(1,3,1,1)
        with torch.no_grad():values=model(tensor,coord,cell).reshape(h,w).numpy()*state["std"]+state["mean"]
        return result(context,self.spec.id,values,dict(official_model=True,weight_origin="LOCAL_AOD_TRAINING",checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()))


def reconstruction_plans(registry,context):
    """Use existing selector to screen; compose only compatible regrid -> constraints."""
    selector=AlgorithmSelector(registry);screen=selector.screen(context);plans=[]
    for spec in registry.specs():
        if spec.category!="raster_reconstruction" or not screen[spec.id].eligible:continue
        for tail in ["raster_task.nonnegative","raster_task.coarse_consistency"]:
            # Constraint applicability is evaluated on the actual predicted grid, not on the coarse input.
            template=xr.Dataset({context.variable:(("lat","lon"),np.zeros((len(context.target_lat),len(context.target_lon))))},
                coords={"lat":list(context.target_lat),"lon":list(context.target_lon)},attrs=dict(context.sources[0].dataset.attrs))
            template[context.variable].attrs=dict(context.sources[0].dataset[context.variable].attrs)
            output_context=replace(context,sources=(EcoDataBundle(template),))
            if registry.get(tail).compatibility(output_context).eligible:
                plans.append(AlgorithmPlan(spec.id+"+"+tail,(spec.id,tail),0.,
                    ("Task: continuous dimensionless raster; declared scale and source contract compatible",
                     "Optional operator consistency, not asserted AOD mass conservation")))
    return tuple(plans),screen


def select_raster_validation(records,expected_tiles):
    """Task-level multi-example selector; no labels from test or unequal cohorts."""
    import pandas as pd
    table=pd.DataFrame(records)
    if table.empty or not table.stage.eq("validation").all():raise ValueError("Selection accepts validation records only")
    if not table.coverage.eq(1).all() or table.failure.any():raise ValueError("Incomplete validation predictions cannot rank")
    choices={}
    for n,part in table.groupby("coarse_size"):
        if not part.groupby("plan").tile.nunique().eq(expected_tiles).all():raise ValueError("Unequal validation tile coverage")
        if not part.groupby("tile").evaluated_pixels.nunique().eq(1).all():raise ValueError("Unequal reference mask")
        losses=part.assign(MSE=part.RMSE**2).groupby("plan").agg(MSE=("MSE","mean"),seconds=("seconds","mean"))
        losses=losses.reset_index().sort_values(["MSE","seconds","plan"]).set_index("plan")
        singles=losses.loc[~losses.index.str.endswith("consistency")];combos=losses.loc[losses.index.str.endswith("consistency")]
        choices[str(n)]=dict(automatic=losses.index[0],single=singles.index[0],composite=combos.index[0])
    return choices
