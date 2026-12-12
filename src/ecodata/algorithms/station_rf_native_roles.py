"""Verified same-hour station forest centre estimates, never area means or raw records."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .open_source_stations import verified_station_epoch
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import MEASURED

A = "fusion.station_rf_weather"
B = "spatial.bilinear"
KEY = "_weather_station_forest_before_native_bilinear"
NEAREST = "spatial.nearest"
WEATHER_MODERN_NEAREST = "spatial.regrid.nearest"
BACKGROUND = "fusion.station_rf_background"
JOINT = "fusion.station_rf_joint"
DISTINCT_JOINT_PREDICT_GRID = {
    "spatial.xarray_cubic", "raster_task.spatial.nearest", "raster_task.spatial.xarray_cubic",
    "spatial.bilinear", "spatial.nearest", "raster_task.station.metpy_linear",
    "spatial.regrid.nearest",
    "raster_task.spatial.bilinear", "raster_task.fusion.idw", "raster_task.pchip",
    "raster_task.station.pykrige_ordinary",
}
DISTINCT_WEATHER_RASTER_CENTRES={"raster_task.spatial.bilinear","raster_task.spatial.xarray_cubic",
    "raster_task.pchip","raster_task.spatial.nearest","raster_task.station.metpy_linear","raster_task.fusion.idw"}
DISTINCT_BACKGROUND_RASTER_CENTRES={"raster_task.spatial.xarray_cubic","raster_task.pchip",
    "spatial.nearest","raster_task.spatial.bilinear","raster_task.fusion.idw",
    "raster_task.station.metpy_linear","raster_task.station.pykrige_ordinary"}
JOINT_BILINEAR = "spatial.regrid.bilinear"
MODE = "_actual_station_rf_native_target_consumer"
ORDINARY = "raster_task.station.pykrige_ordinary"
ORDINARY_KEY = "_weather_station_forest_before_distinct_raster_ordinary"
CLOCK = "verified_station_rf_native_epoch"
INPUT_IDS = "verified_station_rf_original_input_ids"


def annotate(context,source,table,cov,output,fields):
    original=source[context.variable]
    f=output[context.variable]
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    for attrs in (output.attrs,f.attrs):
        attrs.update(spatial_semantics="grid_estimate",source_role="model_estimate",
                     ecodata_resource_provenance="model_estimate",
                     areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     spatial_support_basis="forecast of the station target at modeled grid centres; not area means")
    raw=context.observations
    ids=tuple(_identity(s) for s in (source,raw,cov))
    if (not all(ids) or len(set(ids))!=3 or not isinstance(raw,pd.DataFrame) or len(raw)!=len(table)
            or raw.attrs.get("source_role") not in MEASURED or raw.attrs.get("crs")!="EPSG:4326"
            or raw.attrs.get("temporal_semantics")!="instantaneous" or _protected(raw.attrs,source.attrs,cov.attrs)
            or not {"station_id","qc_flag","variable","unit","time","split"} <= set(raw)
            or not raw.split.eq("train").all() or not raw.qc_flag.eq("VALID").all()
            or raw.station_id.isna().any() or not raw.station_id.is_unique
            or raw.station_id.astype(str).str.strip().eq("").any()
            or {"pressure","pressure_unit","z","height","elevation_unit"}&set(raw)
            or any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in raw)
            or ("source_role" in raw and not raw.source_role.str.strip().str.casefold().isin(MEASURED).all())
            or not original.attrs.get("physical_variable") or set(raw.variable)!={original.attrs["physical_variable"]}
            or set(raw.unit)!={original.attrs.get("units")} or source.attrs.get("crs")!="EPSG:4326"
            or cov.attrs.get("crs")!="EPSG:4326"
            or set(original.coords)!={"lat","lon","time"} or not _is_surface(source,original)
            or not _covariate_instant(cov,fields,source.time.values)
            or verified_station_epoch(table,context)!=source.time.values or not np.isfinite(f.values).all()):
        return {}
    return {CLOCK:str(source.time.values),"verified_distinct_same_utc_model_covariates":True,
            "estimated_at_grid_centres_not_measured":True,INPUT_IDS:list(ids)}


def _covariate_instant(cov,fields,epoch):
    if ("time_bounds" in cov or "time_bnds" in cov or "time" not in cov.coords or cov.time.ndim or cov.time.dtype.kind!="M"
            or np.isnat(cov.time.values) or cov.time.values!=epoch or cov.time.attrs.get("bounds") or cov.time.encoding.get("bounds")):
        return False
    return bool(fields) and all(f in cov and not _protected(cov[f].attrs)
        and cov[f].attrs.get("temporal_semantics")=="instantaneous" and _utc_declared(cov,cov[f]) for f in fields)


def _is_surface(ds,f):
    return (f.dims==("lat","lon") and set(f.coords)=={"lat","lon","time"} and all(f.sizes[d]>=2 for d in f.dims)
            and "time_bounds" not in ds and "time_bnds" not in ds and f.time.ndim==0 and f.time.dtype.kind=="M"
            and not np.isnat(f.time.values) and _utc_declared(ds,f) and f.attrs.get("temporal_semantics")=="instantaneous"
            and not f.time.attrs.get("bounds") and not f.time.encoding.get("bounds"))


def native_before_bilinear(context, *, group=None):
    if not any(context.parameters.get(key) is True for key in (KEY,ORDINARY_KEY)):
        return context,False
    source=context.sources[0].dataset
    f=source.get(context.variable)
    final=context.parameters.get("target_grid")
    if (not isinstance(final,xr.Dataset) or final.data_vars or final.attrs.get("crs")!="EPSG:4326"
            or set(final.coords) not in ({"lat","lon"},{"lat","lon","time"}) or _protected(final.attrs)
            or not _identity(final) or _identity(final)==_identity(source)
            or context.target_lat is None or context.target_lon is None
            or f is None or not _is_surface(source,f) or f.size>4096 or not np.isfinite(f.values).all()
            or source.attrs.get("crs")!="EPSG:4326" or _protected(source.attrs,f.attrs)):
        raise ValueError("Scoped weather RF-to-new-model-centres needs a distinct checked geometry and a finite original UTC model footprint")
    mode=context.parameters.get(MODE)
    if (mode in {WEATHER_MODERN_NEAREST, JOINT_BILINEAR} or (mode in DISTINCT_JOINT_PREDICT_GRID and group=="joint")
            or (mode in {B, "raster_task.spatial.nearest",*DISTINCT_BACKGROUND_RASTER_CENTRES} and group=="background")
            or (mode in DISTINCT_WEATHER_RASTER_CENTRES and group=="weather")):
        from .station_rf_model_feature import _checked_raw_station

        if not _checked_raw_station(context.observations, f):
            raise ValueError("New centre raster requires original independent measured train stations; exclude held rows before fitting")
    if "time" in final.coords and (final.time.ndim or final.time.dtype.kind!="M" or not _utc_declared(final,final.time)
                                  or final.time.values!=f.time.values):
        raise ValueError("Scoped weather RF-to-new-model-centres final geometry UTC differs from actual raw model")
    if all(np.array_equal(source[axis],final[axis]) and np.array_equal(source[axis],wanted)
           for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
        return context,False
    new=False
    for axis,target,limit in (("lat",context.target_lat,90),("lon",context.target_lon,180)):
        x=np.asarray(source[axis].values,dtype=float);q=np.asarray(target,dtype=float)
        if (not np.all(np.diff(x)>0) or not np.isfinite(x).all() or abs(x).max()>limit
                or q.ndim!=1 or len(q)<2 or not np.all(np.diff(q)>0) or not np.isfinite(q).all()
                or final[axis].dims!=(axis,) or not np.array_equal(q,final[axis])
                or q.min()<x.min() or q.max()>x.max()):
            raise ValueError("Scoped weather RF-to-new-model-centres needs all approved target coordinates inside the actual native grid")
        new |= not np.isin(q,x).all()
    if not new or len(context.target_lat)*len(context.target_lon)>4096:
        raise ValueError("Scoped weather RF-to-new-model-centres requires truly new bounded query centres, not a repeated subset")
    return replace(context,target_lat=tuple(source.lat.values),target_lon=tuple(source.lon.values)),True


def already_nonnegative(context, *, background_series=False, joint_series=False, weather_series=False):
    if len(context.sources)!=1 or context.model_constraints.get("nonnegative") is not True:
        return None
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    expected=JOINT if joint_series else BACKGROUND if background_series else A
    if (not event or event.method!=expected or f is None or not _is_surface(ds,f) or f.size>4096
            or event.parameters.get(CLOCK)!=str(f.time.values)
            or event.parameters.get("estimated_at_grid_centres_not_measured") is not True
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or _protected(ds.attrs,f.attrs) or not np.isfinite(f.values).all() or bool((f<0).any())):
        return None
    if background_series or joint_series or weather_series:
        from ecodata.engines.units import UnitEngine

        unit=f.attrs.get("units")
        approved=context.model_constraints.get("unit")
        if (not f.attrs.get("physical_variable") or not unit or not approved or not UnitEngine().equivalent(unit,approved)
                or event.parameters.get("verified_distinct_same_utc_model_covariates") is not True):
            return None
        if any(wanted is not None and not np.array_equal(ds[axis],wanted)
               for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
            return None
        if (labels := context.parameters.get("raster_target_times")) is not None:
            try:index=pd.DatetimeIndex(labels)
            except (TypeError,ValueError,OverflowError):return None
            if len(index)!=1 or index.hasnans or index.tz is not None or index.values[0]!=f.time.values:
                return None
        if joint_series or weather_series:
            from .raster_nearest_snapshot import same_rf_snapshot_geometry

            if not same_rf_snapshot_geometry(context,ds,f.time):
                return None
        if joint_series:
            return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                        retained_values=int(f.size),verified_epoch=str(f.time.values),
                        reason="真实同UTC的联合站点模型预测已全部满足明确的非负约束，无需再投影",
                        reason_code="FINITE_VERIFIED_JOINT_STATION_RF_ALREADY_NONNEGATIVE")
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,retained_values=int(f.size),
                reason="真实同UTC的背景站点模型预测已全部满足明确的非负约束，无需再投影" if background_series
                       else "真实同UTC的天气站点模型预测已全部满足明确的非负约束，无需再投影",
                reason_code="FINITE_VERIFIED_BACKGROUND_STATION_RF_ALREADY_NONNEGATIVE" if background_series
                            else "FINITE_VERIFIED_WEATHER_STATION_RF_ALREADY_NONNEGATIVE",verified_epoch=str(f.time.values))
