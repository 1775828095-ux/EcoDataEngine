"""Only verified non-fitted native modeled temperature at actual UTC seeds Weather RF."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .detail_weather_forest import TEMPERATURES
from .native_nearest_edk import _identity,_protected
from .station_rf_model_feature import _checked_raw_station
from .station_rf_native_roles import _is_surface,_covariate_instant
from .station_rf_pchip_background import SPATIAL_PREDICTOR
from .station_rf_selected_model import selected_plane
from .rf_native_spatial_predictors import TILE_MEDIAN, checked_input

FEATURE="__verified_origins_and_epoch_model_temperature"
ACTUAL="actual_approved_native_modeled_temperature_feature"
NEAR="spatial.nearest"
INTERPOLATED_TEMPERATURE_CENTRES={NEAR,"spatial.bilinear","spatial.xarray_cubic"}
SELECT="bridge.select_time"
SEMANTIC="temporal.semantic"


def bind(context,actual):
    if len(context.sources)!=1:
        return context,None
    source,=context.sources
    ds=source.dataset
    f=ds.get(context.variable)
    operation=actual.get("algorithm")
    event=source.history[-1] if source.history else None
    if f is None or f.attrs.get("physical_variable") not in TEMPERATURES or f.attrs.get("units")!="K":
        return context,None  # Ordinary pollutant Weather stays geometry-only.
    if operation in INTERPOLATED_TEMPERATURE_CENTRES:
        expected="spatial.regrid.bilinear" if operation=="spatial.bilinear" else operation
        if (not event or event.method!=expected or
                (actual.get("report") or {}).get(SPATIAL_PREDICTOR)!="grid_estimate"):
            raise SchemaError("Weather model needs actual new approved in-footprint temperature centres")
        used=operation
    elif operation==TILE_MEDIAN:
        if (not event or event.method!=TILE_MEDIAN or f.attrs.get("spatial_statistic")!="sample_median"
                or (actual.get("report") or {}).get("verified_native_model_centre_sample_median") is not True):
            raise SchemaError("Weather model needs the actual median of original Kelvin centre samples, not an area statistic")
        context=checked_input(context,TILE_MEDIAN,actual.get("report") or {})
        ds=context.sources[0].dataset
        f=ds[context.variable]
        used=TILE_MEDIAN
    elif operation==POINTS:
        from .verified_native_sample_forest import consume

        if (not event or event.method!=POINTS
                or ((actual.get("report") or {}).get(POINTS_RECEIPT) is not True and not consume(context,actual))):
            raise SchemaError("Weather modeled point temperature needs actual independent live in-hull forecast samples or original forecast points")
        used=POINTS
    elif operation==RESIDUAL:
        from .station_rf_separate_model_fit import distinct_fitted_scope

        distinct_fitted_scope(replace(context,auxiliaries=()),RESIDUAL,station=context.observations)
        used=RESIDUAL
    elif (operation==SELECT and event and len(source.history)>=2 and source.history[-2].method in {"temporal.semantic","temporal.semantic_resample"}):
        if source.history[-2].method not in {SEMANTIC,"temporal.semantic_resample"}:
            return context,None
        context,used=selected_plane(context,background_only=True)
        if used is None:
            raise SchemaError("Weather model temperature needs an actual selected new bracketed UTC, not a statistic interval")
        ds=context.sources[0].dataset
        f=ds[context.variable]
    else:
        return context,None
    groups=dict(context.parameters.get("feature_groups") or {})
    names=groups.get("weather")
    raw=context.observations
    if (not _is_surface(ds,f) or not np.isfinite(f).all() or (f<=0.).any() or f.size>4096
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,f.attrs)
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"model_estimate","forecast","simulation"}
            or not isinstance(names,(tuple,list)) or not 1<=len(names)<=4 or len(set(names))!=len(names)
            or FEATURE in names or len(context.auxiliaries)!=1 or not _checked_raw_station(raw,f)
            or str(raw.attrs.get("time_basis","")).strip().casefold() not in {"utc","z","+00:00"}
            or context.validation_reference is not None):
        raise SchemaError("Weather model temperature needs finite genuine Kelvin centres and separate original measured thermometers")
    cov,=context.auxiliaries
    if (not all(k in cov and cov[k].attrs.get("physical_variable") and cov[k].attrs.get("units") for k in names)
            or set(cov.data_vars)!=set(names) or cov.attrs.get("crs")!="EPSG:4326"
            or _protected(cov.attrs) or cov.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
            or not all(_identity(x) for x in (ds,raw,cov)) or len({_identity(x) for x in (ds,raw,cov)})!=3
            or not _covariate_instant(cov,names,f.time.values)
            or any(not np.array_equal(f[axis],cov[axis]) or not np.array_equal(f[axis],getattr(context,"target_"+axis))
                   for axis in ("lat","lon"))):
        raise SchemaError("Weather modeled temperature, actual forecast weather and original stations require distinct sources/identical support")
    if used==RESIDUAL:
        from .gp_scoped_residual_parent import KEY as RESIDUAL_FIT
        from .station_rf_edk_epoch import _fingerprint

        if _fingerprint(cov)==event.parameters[RESIDUAL_FIT]["source_fingerprint"]:
            raise SchemaError("Weather forecast should not reuse the original residual thermometer network")
    when=pd.DatetimeIndex(pd.to_datetime(raw.time,utc=True,errors="coerce")).tz_localize(None)
    if when.hasnans or not np.all(when.values==f.time.values):
        raise SchemaError("Weather modeled temperature and independent thermometers need the same exact UTC instant")
    cov=cov.assign({FEATURE:f.assign_attrs(source_role="model_estimate",spatial_semantics="grid_estimate")})
    groups["weather"]=[*names,FEATURE]
    return replace(context,auxiliaries=(cov,),parameters={**context.parameters,"feature_groups":groups}),used

POINTS="bridge.points_to_grid"
RESIDUAL="fusion.residual"
POINTS_RECEIPT="actual_forecast_K_points_in_original_hull"


def attest_points(context,output,report):
    from .bridges import PointsToGridBridge
    from .raster_reconstruction_task import _utc_declared

    if len(context.sources)!=1 or report.get("method")!="linear" or context.sources[0].history:
        return {}
    source,=context.sources
    ds=source.dataset
    f=ds.get(context.variable)
    out=output.get(context.variable)
    grid=context.parameters.get("target_grid")
    old_clock=ds.coords.get("time")
    if (f is None or out is None or not _is_surface(output,out)
            or f.dims!=("point",) or set(f.coords)!={"point","lat","lon","time"}
            or old_clock is None or old_clock.dims or old_clock.dtype.kind!="M" or np.isnat(old_clock.values)
            or not _utc_declared(ds,f) or old_clock.attrs.get("bounds") or old_clock.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(ds) or not 4<=f.size<=4096
            or f.attrs.get("physical_variable") not in TEMPERATURES or f.attrs.get("units")!="K"
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("spatial_semantics") not in {"point","point_sample","point_estimate"}
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"model_estimate","forecast","simulation"}
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,f.attrs)
            or not np.isfinite(f).all() or not np.isfinite(out).all()
            or not isinstance(grid,xr.Dataset) or grid.attrs.get("crs")!="EPSG:4326"
            or _protected(grid.attrs) or grid.data_vars or set(grid.coords)!={"lat","lon","time"}
            or not _identity(grid) or not _identity(ds) or _identity(grid)==_identity(ds)
            or grid.time.dims or grid.time.dtype.kind!="M" or grid.time.values!=old_clock.values
            or out.time.values!=old_clock.values or not _utc_declared(grid,grid.time)
            or any(ds[ax].dims!=("point",) or not np.isfinite(ds[ax]).all()
                   or not np.array_equal(grid[ax],getattr(context,"target_"+ax))
                   or not np.array_equal(grid[ax],out[ax]) for ax in ("lat","lon"))):
        return {}
    PointsToGridBridge()._require_level_footprint(context,ds,"Native independent temperature forecast")
    return {POINTS_RECEIPT:True}
