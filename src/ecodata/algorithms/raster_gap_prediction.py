"""Raster recovery adapters over existing SciPy and shared feature-forest kernels."""
from time import perf_counter
import hashlib
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import griddata
from sklearn.impute import SimpleImputer
from ecodata.algorithms.contracts import AlgorithmSpec,Compatibility
from ecodata.algorithms.feature_forest import fit_station_forest
from ecodata.algorithms.open_source_spatial import finish


def check_station_forest_gap_target(context, source, field):
    """Spatial gap recovery preserves an actual RF snapshot's UTC and native grid."""
    from .raster_nearest_snapshot import same_rf_snapshot_geometry

    history = context.sources[0].history
    if not history or history[-1].method not in {
            "fusion.station_rf_background", "fusion.station_rf_weather", "fusion.station_rf_joint"}:
        return
    time = field.coords.get("time")
    if time is None or time.ndim or field.dims != ("lat", "lon"):
        return
    if not same_rf_snapshot_geometry(context, source, time):
        raise ValueError("Spatial gap recovery cannot replace the actual station RF snapshot grid or UTC")
    requested = context.parameters.get("raster_target_times")
    if requested is not None:
        from pandas import DatetimeIndex

        try:
            clock = DatetimeIndex(requested)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Spatial gap recovery needs the actual station RF snapshot UTC") from exc
        if len(clock) != 1 or clock.hasnans or clock.tz is not None or clock.values[0] != time.values:
            raise ValueError("Spatial gap recovery cannot replace the actual station RF snapshot UTC")


def eligible(context,*,allow_complete=False,allow_static=False):
    if not context.parameters.get('grid_gap_recovery'):raise ValueError('Explicit grid-gap task required')
    if len(context.sources)!=1 or context.semantic_type!='continuous':raise ValueError('One continuous parent required')
    source=context.sources[0].dataset;field=source[context.variable]
    if allow_static:
        check_station_forest_gap_target(context, source, field)
    supported = {('time','lat','lon'), ('lat','lon')} if allow_static else {('time','lat','lon')}
    if field.dims not in supported or min(field.sizes.get('lat', 0),field.sizes.get('lon', 0))<2:
        raise ValueError('Timed two-dimensional rectilinear fields required')
    if not allow_complete and not np.isnan(field.values).any():raise ValueError('No missing parent values; recovery would be an identity')
    return source


def isolated_interior_grid_gaps(source, variable):
    """Only admit bounded, isolated NaNs surrounded by real same-time cells."""
    if variable not in source:
        return False
    field = source[variable]
    if (field.dims != ("time", "lat", "lon") or field.size > 2_000_000
            or min(field.sizes["lat"], field.sizes["lon"]) < 4
            or field.dtype.kind != "f" or not source.attrs.get("crs")
            or field.attrs.get("spatial_semantics") not in {"grid_estimate", "cell_mean", "point_estimate", "point"}):
        return False
    for axis in ("lat", "lon"):
        if axis not in field.coords or field[axis].dims != (axis,):
            return False
        coords = np.asarray(field[axis], dtype=float)
        if not np.isfinite(coords).all() or not (np.all(np.diff(coords) > 0) or np.all(np.diff(coords) < 0)):
            return False
    data = np.asarray(field)
    gaps = np.isnan(data)
    if not gaps.any() or np.isinf(data).any() or np.any(gaps.mean(axis=(1, 2)) > .05):
        return False
    if any(edge.any() for edge in (gaps[:, 0], gaps[:, -1], gaps[:, :, 0], gaps[:, :, -1])):
        return False
    # No extrapolation or implicit propagation through adjacent missing cells.
    adjacent = gaps[:, :-2, 1:-1] | gaps[:, 2:, 1:-1] | gaps[:, 1:-1, :-2] | gaps[:, 1:-1, 2:]
    return not np.any(gaps[:, 1:-1, 1:-1] & adjacent)


def _checked_bounded_pressure(source, variable, *, method="Cubic"):
    """Only actual bounded same-pressure model K cells, never pressure/time fill."""
    from .raster_reconstruction_task import _utc_declared

    field=source[variable]
    real=field.values[np.isfinite(field.values)]
    lat,lon=source.lat.values,source.lon.values
    zones=np.floor((lon+180.)/6.)
    if (source.attrs.get("crs")!="EPSG:4326" or field.attrs.get("units")!="K"
            or field.attrs.get("physical_variable")!="air_temperature"
            or field.attrs.get("spatial_semantics")!="grid_estimate"
            or source.attrs.get("source_role") not in {"model_estimate","model","forecast","simulation"}
            or not real.size or (real<=0).any()
            or field.sizes["lat"]*field.sizes["lon"]>4096
            or lat.min()<-80 or lat.max()>84 or (lat.min()<0<=lat.max())
            or lon.min()<-180 or lon.max()>=180 or len(set(zones))!=1
            or not _utc_declared(source,field) or not isolated_interior_grid_gaps(source,variable)):
        raise ValueError(f"{method} pressure repair needs an actual UTC regional modeled K plane with isolated real interior gaps")
    g=np.isnan(field.values)
    diag=g[:,:-2,:-2]|g[:,:-2,2:]|g[:,2:,:-2]|g[:,2:,2:]
    if (g[:,1:-1,1:-1]&diag).any() or g.any(axis=(1,2)).sum()>64:
        raise ValueError(f"{method} pressure repair requires isolated interior cells within a bounded frame budget")
    clock=field.time
    name=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    meaning=field.attrs.get("temporal_semantics")
    if not name:
        if meaning!="instantaneous" or {"time_bounds","time_bnds"}&set(source.variables):
            raise ValueError(f"{method} pressure repair requires true UTC interval bounds or actual instantaneous times")
        return
    if name not in source or source[name].dtype.kind!="M" or source[name].shape!=(clock.size,2) or source[name].dims[0]!="time":
        raise ValueError("Invalid native UTC bounds for cubic pressure repair")
    edges=source[name].values
    start,stop=edges.T
    if (meaning not in {"interval_mean","mean"} or np.isnat(edges).any() or
            not (np.all(start<stop) and np.all(start<=clock.values) and np.all(clock.values<=stop)
                 and np.all(stop[:-1]<=start[1:]))):
        raise ValueError("Invalid native UTC interval semantics for cubic pressure repair")


def _live_hourly_residual_cubic(context, ds):
    """Allow only original true interior holes in an executed independent current residual raster."""
    from .raster_reconstruction_task import _utc_declared

    src=context.sources[0]
    event=src.history[-1] if src.history else None
    field=ds[context.variable]
    if (event is None or event.method!="fusion.residual"
            or field.attrs.get("temporal_semantics")!="instantaneous"):
        return False
    report=event.parameters
    bg=ds.get("background_value")
    time=field.coords.get("time")
    if (field.dims!=("time","lat","lon") or set(field.coords)!=set(field.dims) or field.size>180_000
            or field.dtype.kind!="f" or field.attrs.get("units")!="K"
            or field.attrs.get("physical_variable")!="air_temperature"
            or ds.attrs.get("crs")!="EPSG:4326" or ds.attrs.get("observation_source")!="independent_measured_parent"
            or ds.attrs.get("observation_split")!="train"
            or report.get("status")!="PASS" or report.get("background_parent_used") is not True
            or report.get("measured_observation_parent_used") is not True
            or report.get("observation_epochs")!=field.sizes["time"]
            or not isinstance(report.get("observation_count"),int) or report["observation_count"]<3*field.sizes["time"]
            or time is None or time.dtype.kind!="M" or len(time)<2 or np.isnat(time.values).any()
            or time.attrs.get("bounds") or time.encoding.get("bounds") or "time_bounds" in ds
            or not np.all(np.diff(time.values)==np.timedelta64(1,"h")) or not _utc_declared(ds,field)
            or bg is None or bg.dims!=field.dims):
        raise ValueError("Interior cubic residual recovery needs live native hourly temperature with independent same-UTC measured inputs")
    y,x=field.lat.values,field.lon.values
    valid=field.values
    if (y.min()<-80. or y.max()>84. or (y.min()<0.<=y.max()) or x.min()<-180. or x.max()>=180.
            or len(set(np.floor((x+180.)/6.)))!=1
            or not isolated_interior_grid_gaps(ds,context.variable) or np.isinf(valid).any()
            or np.any(valid[np.isfinite(valid)]<=0.)
            or not np.array_equal(np.isnan(valid),np.isnan(bg.values))):
        raise ValueError("Interior cubic residual recovery requires isolated gaps in the actual original model, surrounded by same-UTC supported cells")
    return True


class GridGapRecovery:
    def __init__(self,method):
        self.method=method
        self.spec=AlgorithmSpec('reconstruction.grid_gap_'+method,'Grid gap recovery: '+method,'1','raster_reconstruction','available',
            ('timed_rectilinear_grid',),('continuous',),input_contract=dict(source_arity=1,
                parameter_domains={"grid_gap_recovery": [True],
                                   **({"grid_gap_interior_only": [True]} if method in {"linear", "cubic", "nearest"} else {})}),
            capabilities=('spatial_missing_recovery',),backend='Existing SciPy griddata; nearest fallback outside hull',license='BSD-3-Clause')
    def already_complete_pchip(self, context):
        """The graph executor supplies an actual direct PCHIP parent for this skip."""
        from .raster_reconstruction_task import _utc_declared
        from .unchanged_time_support import _matches_time_coordinate

        if (self.method not in {"nearest","linear"} or len(context.sources) != 1
                or context.semantic_type != "continuous" or not context.parameters.get("grid_gap_recovery")):
            return None
        ds = context.sources[0].dataset
        field = ds.get(context.variable)
        if (field is None or field.dims != ("lat","lon") or min(field.shape) < 2
                or field.dtype.kind not in "fiu" or not np.isfinite(field.values).all()
                or "time" not in field.coords or field.time.dims or not _utc_declared(ds, field)):
            return None
        label = field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
        if not label or label not in ds or not _matches_time_coordinate(field.time, ds[label]):
            return None
        return dict(status="SKIPPED_NO_NEW_INFORMATION",
                    reason="已核验真实UTC区间的PCHIP栅格完整，没有需要空间补的像元",
                    reason_code="FINITE_PCHIP_RASTER_ON_VERIFIED_INTERVAL",
                    preserved_source_index=0, cells_to_reconstruct=0, executed=False)

    def _linear_pressure_context(self, context):
        """Use only a live single-level MetPy computation, retaining its pressure coordinate."""
        nearest_scope = self.method == "nearest" and context.parameters.get("grid_gap_recovery") is True
        interior = self.method in {"linear", "cubic"} and context.parameters.get("grid_gap_interior_only") is True
        if not (nearest_scope or interior) or len(context.sources) != 1:
            return context
        from dataclasses import replace
        from ecodata.core.exceptions import SchemaError
        from .pressure_plane import _pressure_axes, _verified_values
        from .raster_reconstruction_task import _utc_declared

        source, = context.sources
        ds = source.dataset
        if ds.attrs.get("algorithm_id") != "vertical.metpy" or context.variable not in ds:
            return context
        field = ds[context.variable]
        axes = _pressure_axes(field)
        if len(axes) != 1:
            raise ValueError("Pressure repair needs one explicitly selected physical pressure")
        pressure, = axes
        try:
            values = _verified_values(pressure)
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc
        if (values.size != 1 or (field.dims, pressure.dims) not in (
                (("time", pressure.name, "lat", "lon"), (pressure.name,)), (("time", "lat", "lon"), ()))
                or "z" in field.coords):
            raise ValueError("Pressure repair needs one explicitly selected physical pressure and real dates")
        receipt = source.history[-1] if source.history else None
        if (receipt is None or receipt.method != "vertical.metpy"
                or receipt.parameters.get("vertical_coordinate") != pressure.name
                or receipt.parameters.get("output_unit") != pressure.attrs["units"]
                or receipt.parameters.get("target_levels") != [float(values.item())]):
            raise ValueError("Pressure repair needs the actual single-level MetPy execution receipt")
        clock = ds.coords.get("time")
        if (clock is None or clock.dims != ("time",) or clock.dtype.kind != "M" or not len(clock)
                or np.isnat(clock.values).any() or (np.diff(clock.values) <= np.timedelta64(0, "ns")).any()
                or not _utc_declared(ds, field)):
            raise ValueError("Pressure repair needs physical UTC time-labelled inputs")
        if pressure.ndim:
            ds = ds.isel({pressure.name:0}, drop=False)
            context = replace(context, sources=(replace(source, dataset=ds),))
        if nearest_scope:
            # Nearest may use this physical layer only for an isolated native
            # interior gap on the very same UTC frame, never a boundary fill.
            _checked_bounded_pressure(ds, context.variable, method="Nearest")
        return context

    def _daily_missing_day_scope(self,context,source):
        if self.method not in {"nearest","linear","cubic"}:
            return None
        from .daily_model_native_missing import checked_whole_missing_day
        return checked_whole_missing_day(source,context.variable,context.parameters.get("verified_station_target"),
                                         allow_spatial_holes=True)

    def compatibility(self,context):
        from ecodata.core.exceptions import SchemaError
        try:
            if self.method=="nearest":
                from .native_pressure_horizontal_gap import prepare
                if prepare(context) is not None:
                    return Compatibility(True,())
            context = self._linear_pressure_context(context)
            source = eligible(context, allow_complete=True, allow_static=True)
            from .native_daily_spatial_xclim import source as calendar_grid
            if self.method=="cubic" and calendar_grid(context,holes=True) is not None:
                return Compatibility(True,())
            if self._daily_missing_day_scope(context,source) is not None:
                return Compatibility(True,())
            from .weighted_native_interior import interior as native_weighted

            strict_weighted = self.method == "cubic" and native_weighted(context,source)
            if context.parameters.get("grid_gap_interior_only") or strict_weighted:
                if self.method == "cubic":
                    from .galileo_terrain_native_time import bounded_terrain_cubic

                    if bounded_terrain_cubic(context):
                        return Compatibility(True,())
                    if source.attrs.get("algorithm_id")=="vertical.metpy":
                        _checked_bounded_pressure(source,context.variable)
                    elif not _live_hourly_residual_cubic(context,source):
                        from .nonnegative_native_gap import checked as native_projection
                        from .semantic_native_spatial_gap import eligible as native_aggregate
                        from .hourly_nearest_spatial_cubic_scope import eligible as native_nearest
                        from .station_grid_cubic_gap import check_native
                        from .monthly_prior_cubic_gap import checked_monthly_bias

                        if (not native_aggregate(context,source) and not native_nearest(context,source)
                                and native_projection(context,projected=True) is None and not strict_weighted):
                            check_native(source,context.variable,live_monthly=checked_monthly_bias(context,source))
                elif self.method not in {"linear", "nearest"} or not isolated_interior_grid_gaps(source, context.variable):
                    raise ValueError("Interior-only recovery requires bounded isolated gaps and real surrounding cells")
            return Compatibility(True,())
        except (ValueError,KeyError,TypeError,SchemaError) as exc:
            return Compatibility(False,(str(exc),))
    def run(self,context):
        if self.method=="nearest":
            from .native_pressure_horizontal_gap import prepare,recover
            if plan:=prepare(context):
                return recover(context,self,plan,perf_counter())
        context = self._linear_pressure_context(context)
        check = self.compatibility(context)
        if not check.eligible:
            raise ValueError("; ".join(check.reasons))
        started=perf_counter();source=eligible(context,allow_complete=True,allow_static=True);out=source.copy(deep=True)
        if not np.isnan(source[context.variable].values).any():
            return finish(context,self.spec,out,dict(visible_values_preserved=True,analytic_identity=True,reference_used=False),started)
        pending_days = self._daily_missing_day_scope(context,source)
        from .native_daily_spatial_xclim import source as calendar_grid
        for_calendar=self.method=="cubic" and calendar_grid(context,holes=True) is not None
        from .weighted_native_interior import interior as native_weighted

        strict_weighted = self.method == "cubic" and native_weighted(context,source)
        bounded = (context.parameters.get("grid_gap_interior_only") or strict_weighted or pending_days is not None or for_calendar
                   or self.method == "nearest" and source.attrs.get("algorithm_id") == "vertical.metpy")
        if self.method == "nearest" or (self.method in {"linear", "cubic"} and bounded):
            # Mutating .values below needs a materialized copied data array:
            # a lazy NetCDF backend supplies a new array for each read.
            out[context.variable].load()
        from pyproj import CRS,Transformer
        lon,lat=np.meshgrid(source.lon,source.lat)
        crs=CRS(source.attrs.get('crs','EPSG:4326'))
        if crs.is_geographic:
            zone=int((float(source.lon.mean())+180)//6)+1
            projection=Transformer.from_crs(crs,f'EPSG:{32600+zone if float(source.lat.mean())>=0 else 32700+zone}',always_xy=True)
            x,y=projection.transform(lon,lat)
        else:x,y=lon,lat
        points=np.column_stack([x.ravel(),y.ravel()]);fallback=0
        data = source[context.variable].values.reshape(-1, len(points))
        result = np.array(data, dtype=float, copy=True, order='C')
        for index, values in enumerate(data):
            if pending_days is not None and pending_days[index]:
                continue  # No neighboring cells exist on this original date.
            known=np.isfinite(values);missing=~known
            if not missing.any():continue
            if known.sum()<4:raise ValueError('At least four real visible grid cells required')
            prediction=griddata(points[known],values[known],points[missing],method=self.method)
            outside=~np.isfinite(prediction);fallback+=int(outside.sum())
            if outside.any():
                if bounded:
                    raise ValueError("Interior-only recovery cannot extrapolate beyond supported observations")
                prediction[outside]=griddata(points[known],values[known],points[missing][outside],method='nearest')
            if self.method == "cubic" and (context.parameters.get("grid_gap_interior_only") or for_calendar or strict_weighted) and np.any(prediction < 0.):
                raise ValueError("Bounded cubic estimate is negative; no clipping or replacement allowed")
            if pending_days is not None and (not np.isfinite(prediction).all() or np.any(prediction < 0.)):
                raise ValueError("Bounded daily rainfall estimate is invalid; no clipping or replacement allowed")
            result[index, missing] = prediction
        out[context.variable] = out[context.variable].copy(data=result.reshape(source[context.variable].shape))
        original = source[context.variable]
        support = original.attrs.get("spatial_semantics", source.attrs.get("spatial_semantics"))
        estimated_area = support in {"cell_mean", "flux"}
        newly_estimated = original.isnull() & out[context.variable].notnull()
        actual_fills = int(newly_estimated.sum())
        receipt = dict(visible_values_preserved=True, boundary_nearest_cells=fallback,
                       reference_used=False, grid_gap_recovered_cells=actual_fills)
        if strict_weighted:
            receipt["verified_cubic_on_actual_joint_native_model_gaps"]=True
        if for_calendar:
            receipt["verified_daily_cubic_grid_before_xclim"]=True
        if self.method=="cubic" and context.parameters.get("grid_gap_interior_only") and _live_hourly_residual_cubic(context,source):
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                         spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                         spatial_support_basis="bounded cubic estimates at actual original hourly residual grid centres")
            out.attrs.update(support)
            out[context.variable].attrs.update(support)
            receipt["verified_hourly_residual_original_interior_gaps"]=True
        if self.method=="cubic" and context.parameters.get("grid_gap_interior_only"):
            from .galileo_terrain_native_time import bounded_terrain_cubic
            from .nonnegative_native_gap import checked as native_projection
            from .semantic_native_spatial_gap import eligible as native_aggregate
            from .hourly_nearest_spatial_cubic_scope import eligible as native_nearest

            if hourly_method:=native_nearest(context,source):
                receipt[f"verified_same_utc_interior_gaps_after_native_{hourly_method}"]=True
                receipt["original_native_temporal_recovery_mask"]=source[context.variable].attrs["recovery_mask"]
            if native_aggregate(context,source):
                receipt["verified_original_live_native_aggregate_holes"]=True
                out.attrs["source_role"]="model_estimate"
                out[context.variable].attrs["source_role"]="model_estimate"
            if native_projection(context,projected=True) is not None:
                receipt["verified_original_particulate_hole_after_actual_projection"]=True
            if bounded_terrain_cubic(context):
                receipt["verified_original_bounded_terrain_interior_gaps"]=True
        sigma = out.get(context.parameters.get("uncertainty_variable", "uncertainty"))
        if (actual_fills and sigma is not None and sigma.name != context.variable
                and sigma.dims == original.dims and sigma.dtype.kind in "fiu"
                and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                and sigma.attrs.get("uncertainty_for_variable", context.variable) == context.variable):
            out[sigma.name] = sigma.where(~newly_estimated).assign_attrs(sigma.attrs)
            receipt.update(original_sigma_not_transferred_to_estimate=True)
        anchor = context.sources[0].history[-1] if context.sources[0].history else None
        native_visible_gaps = (self.method == "nearest" and support == "grid_estimate" and anchor is not None
            and anchor.method == "fusion.visible_anchor_residual"
            and anchor.parameters.get("coarse_original_daily_bounds_verified") is True
            and anchor.parameters.get("coarse_daily_values_interpolated_in_time") is False
            and source.attrs.get("data_role") == "cross_sensor_residual_reconstruction"
            and source.attrs.get("source_role") == "model_estimate"
            and int(original.isnull().sum()) == anchor.parameters.get("missing_modeled_cells"))
        if bounded or estimated_area or native_visible_gaps:
            mask = newly_estimated
            if "grid_gap_recovered" in source:
                raise ValueError("Grid recovery cannot overwrite an existing recovery mask")
            out["grid_gap_recovered"] = mask
            out["grid_gap_recovered"].attrs["long_name"] = "Cells estimated by spatial gap interpolation"
            if bounded:
                out.attrs["interior_gap_cells_estimated"] = int(mask.sum())
                receipt["bounded_interior_cells_estimated"] = int(mask.sum())
            if pending_days is not None:
                out[context.variable].attrs["recovery_mask"] = "grid_gap_recovered"
                receipt["unobserved_complete_model_days_preserved"] = int(pending_days.sum())
            if native_visible_gaps:
                receipt.update(visible_anchor_estimated_cells=int(mask.sum()),
                               visible_anchor_recovery_mask="grid_gap_recovered")
            if "uncertainty" in out and out.uncertainty.dims == mask.dims:
                out["uncertainty"] = out.uncertainty.where(~mask)
            if estimated_area and bool(mask.any()):
                from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

                # The labelled original cell geometry and comparison estimand
                # remain valid, but interpolation at its centre does not
                # observe an area mean/flux on the missing footprint.
                for attrs in (out.attrs, out[context.variable].attrs):
                    attrs.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                                 spatial_support_basis=f"{self.method} grid-centre recovery includes unverified area estimates")
                receipt.update(areal_recovery_mask="grid_gap_recovered",
                               recovered_area_cells=int(mask.sum()),
                               destination_area_statistic_verified=False)
        # Publish a live receipt only for an actual bounded same-instant
        # estimate. A downstream 2D consumer cannot infer this from metadata.
        single_utc_linear_or_cubic = (self.method in {"linear", "cubic"}
            and source.attrs.get("source_role") in {"model", "simulation", "forecast", "model_estimate"}
            and bool(source.attrs.get("source_id")) and fallback == 0
            and support == "grid_estimate" and source.sizes.get("time") == 1
            and original.size <= 2_000_000
            and np.isfinite(out[context.variable]).all()
            and np.array_equal(out[context.variable].values[np.isfinite(original)],
                               original.values[np.isfinite(original)]))
        if ((self.method == "nearest" or single_utc_linear_or_cubic)
                and support == "grid_estimate" and source.sizes.get("time") == 1
                and isolated_interior_grid_gaps(source,context.variable)):
            from .open_source_stations import _is_utc_basis
            from .pressure_plane import _pressure_axes

            tick=original.time
            if (tick.dtype.kind=="M" and not np.isnat(tick.values).any()
                    and _is_utc_basis(*(meta.get(key) for meta in (source.attrs,original.attrs,tick.attrs)
                                         for key in ("time_basis","timezone")))
                    and original.attrs.get("temporal_semantics") in {"instantaneous","instant","point_in_time"}
                    and not {"time_bounds","time_bnds"} & set(source.variables)
                    and not (tick.attrs.get("bounds") or tick.encoding.get("bounds"))
                    and "z" not in original.coords and not _pressure_axes(original)):
                receipt[f"verified_single_utc_{self.method}_interior"] = dict(
                    epoch=str(tick.values[0]), reconstructed=int(original.isnull().sum()))
                if self.method == "cubic" and "grid_gap_recovered" not in out:
                    # This particular live result has proved that each changed
                    # cell is an original isolated same-UTC gap, not extrapolation.
                    if "grid_gap_recovered" in source:
                        raise ValueError("Grid recovery cannot overwrite an existing recovery mask")
                    out["grid_gap_recovered"] = newly_estimated
                    out["grid_gap_recovered"].attrs["long_name"] = "Cells estimated by spatial gap interpolation"
        return finish(context,self.spec,out,receipt,started)


MIN_PRIOR_GRID_CELLS = 20


def prior_grid_training_rows(auxiliary, names, end):
    prior = auxiliary.sel(time=slice(None, end))
    target = prior.training_target.values.ravel()
    covariates = np.column_stack([prior[name].values.ravel() for name in names])
    valid = np.isfinite(target) & np.isfinite(covariates).any(axis=1)
    return target, covariates, valid


class PriorGridForest:
    def __init__(self):
        self.spec=AlgorithmSpec('reconstruction.prior_grid_forest','Prior grid covariate forest','1',
            'raster_reconstruction','available',('timed_rectilinear_grid','prior_training_grid','covariate_grid'),('continuous',),
            requires_training=True,requires_auxiliary=True,input_contract=dict(
                source_arity=1, requires_parameters=['grid_predictor_features'],
                training_resource_profile='prior_labeled_grid_cells'),
            capabilities=('auxiliary_variable_estimation','spatial_missing_recovery'),compute='medium',
            backend='Existing fit_station_forest numerical kernel; automatic subset proposals from typed covariates',license='BSD-3-Clause')
    def no_operation(self, context):
        # A finite actual parent is sufficient to diagnose that there is no
        # remaining reconstruction to fit; it must not be scored as a new B.
        if len(context.sources) != 1 or context.semantic_type != "continuous":
            return None
        field = context.sources[0].dataset.get(context.variable)
        if field is None or field.dims != ("time", "lat", "lon") or min(
                field.sizes["lat"], field.sizes["lon"]) < 2:
            return None
        if field.dtype.kind not in "fiu" or not field.size or not np.isfinite(field.values).all():
            return None
        return dict(reason="上游格网已完整，没有待补单元；无需训练并重复重建，保留上游结果",
                    preserved_source_index=0, cells_to_reconstruct=0)

    def available_features(self,context):
        if len(context.auxiliaries)!=1:return []
        return sorted(n for n,a in context.auxiliaries[0].data_vars.items() if a.attrs.get('feature_role')=='covariate'
            and a.dims==('time','lat','lon') and a.attrs.get('units'))
    def parameter_proposals(self,context,rng):
        names=self.available_features(context)
        if not names:return []
        count=int(rng.integers(1,len(names)+1))
        subset=sorted(rng.choice(names,size=count,replace=False).tolist())
        return [dict(grid_predictor_features=choice) for choice in [names,subset] if choice]
    def inputs(self,context):
        source=eligible(context)
        if len(context.auxiliaries)!=1:raise ValueError('One typed prior-and-application covariate resource required')
        aux=context.auxiliaries[0];names=context.parameters.get('grid_predictor_features')
        from .native_nearest_edk import _protected, _PROTECTED, _ROLE_LABELS

        from .prior_grid_live_neighbors import FEATURE, INTERNAL, VerifiedNeighbours

        if (names and FEATURE in names and not isinstance(context.parameters.get(INTERNAL), VerifiedNeighbours)):
            raise ValueError("The reserved live A predictor must be calculated by actual reviewed historical replay")
        target=aux.get("training_target")
        role_arrays=[aux[k] for k in _ROLE_LABELS if k in aux]
        if ((target is not None and _protected(aux.attrs,target.attrs))
                or any(np.isin(np.char.lower(np.char.strip(a.values.astype(str))),list(_PROTECTED)).any()
                       for a in role_arrays)
                or (names and any(n in aux and _protected(aux[n].attrs) for n in names))):
            raise ValueError("Locked scoring or protected archive cannot fit the prior grid forest")
        if not names or len(set(names))!=len(names) or not set(names)<=set(self.available_features(context)):
            raise ValueError('Prediction features must be a unique subset of observed typed covariates')
        if 'training_target' not in aux or aux.training_target.attrs.get('split')!='train':raise ValueError('Explicit prior training target required')
        end=pd.Timestamp(aux.attrs['training_end']);times=pd.DatetimeIndex(aux.time.values)
        if pd.Timestamp(source.time.values.min())<=end:raise ValueError('Training/application times overlap')
        if any(n not in aux or not aux[n].attrs.get('units') for n in names):raise ValueError('Named covariates with independent units required')
        if not np.array_equal(aux.lat,source.lat) or not np.array_equal(aux.lon,source.lon):raise ValueError('Covariate grid mismatch')
        if np.isfinite(aux.training_target.sel(time=times>end)).any():raise ValueError('Future target values in fitting resource')
        if not pd.DatetimeIndex(source.time.values).isin(times).all():raise ValueError('Covariate time support incomplete')
        return source,aux,names,end
    def compatibility(self,context):
        try:self.inputs(context);return Compatibility(True,())
        except (ValueError,KeyError,TypeError,IndexError) as exc:return Compatibility(False,(str(exc),))
    def run(self,context):
        started=perf_counter();source,aux,names,end=self.inputs(context)
        truth,x,valid=prior_grid_training_rows(aux,names,end)
        if valid.sum()<MIN_PRIOR_GRID_CELLS:
            raise ValueError(f'At least twenty prior labelled grid cells required; found {int(valid.sum())} usable pairs')
        trained_features = np.isfinite(x[valid]).any(axis=0)
        imputer=SimpleImputer(strategy='median',keep_empty_features=True)
        x=imputer.fit_transform(x[valid]);pixel_count=source.sizes['lat']*source.sizes['lon']
        ids=np.tile(np.arange(pixel_count),len(truth)//pixel_count)[valid]
        table=pd.DataFrame(x,columns=names);table['value']=truth[valid];table['station_id']=['grid:'+str(i) for i in ids]
        model,_,_=fit_station_forest(table,names,compute_oof=False)
        application=aux.sel(time=source.time);query=np.column_stack([application[n].values.ravel() for n in names])
        # A prior imputer may complement a partially observed feature vector.
        # It is not evidence for a cell with no actual application feature.
        supported = (np.isfinite(query) & trained_features).any(axis=1)
        from .prior_grid_live_neighbors import FEATURE, INTERNAL

        neighbour_proof = context.parameters[INTERNAL].report if FEATURE in names else None
        if neighbour_proof:
            pos = names.index(FEATURE)
            other = [i for i in range(len(names)) if i != pos]
            independent = (np.isfinite(query[:,other]) & trained_features[other]).any(axis=1)
            supported &= np.isfinite(query[:,pos]) & trained_features[pos] & independent
            if not bool((supported.reshape(source[context.variable].shape) & source[context.variable].isnull().values).any()):
                raise ValueError("No missing cell has both genuine live A neighbours and an independent covariate")
        prediction = np.full(len(query), np.nan)
        if supported.any():
            prediction[supported] = model.predict(imputer.transform(query[supported]))
        prediction = prediction.reshape(source[context.variable].shape)
        out=source.copy(deep=True);observed=np.isfinite(out[context.variable]);out[context.variable]=xr.where(observed,out[context.variable],prediction)
        out[context.variable].attrs=dict(source[context.variable].attrs)
        mask_name = "prior_grid_forest_recovered"
        if mask_name in source or out[context.variable].attrs.get("prior_grid_forest_recovery_mask"):
            raise ValueError("Prior grid forest cannot overwrite a claimed earlier recovery mask")
        recovered = ~observed & np.isfinite(out[context.variable])
        # A fitted grid regression can predict a missing native cell, but
        # neither known geometry nor a covariate estimate observes its area.
        # Retain the comparison estimand and explicitly mark its unknown support.
        support = source[context.variable].attrs.get("spatial_semantics", source.attrs.get("spatial_semantics"))
        if bool(recovered.any()) and support in {"cell_mean", "flux"}:
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            for meta in (out.attrs, out[context.variable].attrs):
                meta.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                            spatial_support_basis="prior grid forest includes estimated cells without verified areal support")
        out[mask_name] = recovered.astype("uint8")
        out[mask_name].attrs["long_name"] = "Actual original cells filled by an earlier-only grid forest"
        out[context.variable].attrs["prior_grid_forest_recovery_mask"] = mask_name
        if context.parameters.get("verified_station_target"):
            out[context.variable].attrs.setdefault("recovery_mask", mask_name)
        sigma = out.get(context.parameters.get("uncertainty_variable", "uncertainty"))
        if (sigma is not None and sigma.name != context.variable
                and sigma.dims == observed.dims and sigma.dtype.kind in "fiu"
                and sigma.attrs.get("uncertainty_kind") == "standard_deviation"
                and sigma.attrs.get("uncertainty_for_variable", context.variable) == context.variable):
            out[sigma.name] = sigma.where(~recovered).assign_attrs(sigma.attrs)
        out.attrs['prior_grid_fit_signature']=hashlib.sha256(np.column_stack([x,truth[valid]]).tobytes()).hexdigest()
        from .native_nearest_edk import _identity

        return finish(context,self.spec,out,dict(features=names,training_end=str(end),training_grid_samples=int(valid.sum()),
            verified_prior_covariate_archive_id=_identity(aux),
            spatial_groups=int(len(set(ids))),group_kind='grid cells, not stations',reference_used=False, forest_recovered_cells=int(recovered.sum()),
            application_cells_with_no_real_covariates_retained=int(np.count_nonzero(~supported.reshape(observed.shape) & ~observed.values)),
            imputation='training-only sklearn median on partly observed vectors; no prediction without an actual application feature',
            visible_values_preserved=True,
            **({"verified_live_parent_neighbour_replay":neighbour_proof} if neighbour_proof else {})),started)


class DeclaredRangeProjection:
    spec=AlgorithmSpec('constraint.declared_range_projection','Explicit task range projection','1','raster_constraint','available',
        ('rectilinear_grid',),('continuous',),input_contract=dict(source_arity=1,
            task_bound_parameters=['target_valid_range']),
        capabilities=('physical_range_validation',),backend='NumPy clip using declared task bounds',license='BSD-3-Clause')
    def compatibility(self,context):
        bounds=context.parameters.get('target_valid_range')
        if len(context.sources)!=1 or bounds is None or len(bounds)!=2 or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]:
            return Compatibility(False,('Explicit finite physical range and one parent required',))
        source, = context.sources
        field = source.dataset.get(context.variable)
        live = bool(source.history and source.history[-1].method == "features.galileo_nano")
        declared = (source.dataset.attrs.get("algorithm") == "features.galileo_nano"
                    and source.dataset.attrs.get("processing_stage") == "feature_extraction")
        if field is not None and field.dims == ("feature_y", "feature_x", "embedding") and (live or declared):
            return Compatibility(False,("Galileo latent embeddings are features, not a measured physical quantity with a task range",))
        return Compatibility(True,())
    def run(self,context):
        if not self.compatibility(context).eligible:raise ValueError('Explicit physical range required')
        started=perf_counter();parent=context.sources[0]
        out=parent.dataset.copy(deep=True);low,high=context.parameters['target_valid_range']
        field=out[context.variable]
        changed=(field < low) | (field > high)
        out[context.variable]=field.clip(min=low,max=high)
        from .preprojection_uncertainty import mark_changed_projection, strip_diagnostic_links

        detail=dict(declared_bounds=[low,high],reference_used=False,actual_physical_projected_values=int(changed.sum()))
        detail.update(mark_changed_projection(out,context.variable,field,changed))
        if parent.history and parent.history[-1].method=="fusion.quality_aware":
            spread=out.get("fusion_uncertainty")
            if (spread is not None and spread.dims==field.dims
                    and spread.attrs.get("long_name")=="weighted source spread"):
                # This is a diagnostic of the actual preprojection QA
                # estimator, not the error of a changed constrained value.
                count=int(changed.sum())
                detail["actual_projected_values"]=count
                if count:
                    attrs={**spread.attrs,
                           "uncertainty_scope":"preprojection weighted source spread; unknown for values changed by the declared range projection"}
                    out["fusion_uncertainty"]=spread.where(~changed).assign_attrs(attrs)
                    detail["preprojection_spread_masked_at_changed_values"]=count
        result=finish(context,self.spec,out,detail,started)
        if name:=detail.get("preprojection_sigma_diagnostic"):
            strip_diagnostic_links(result.data.dataset,(name,))
        return result


def plugins():
    return [GridGapRecovery(m) for m in ('nearest','linear','cubic')]+[PriorGridForest(),DeclaredRangeProjection()]
