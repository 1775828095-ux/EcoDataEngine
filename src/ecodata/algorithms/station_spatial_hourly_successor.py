"""Compute spatial A on each actual original UTC anchor before a separate temporal B."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity,_protected,_PROTECTED

RASTER="raster_task.station.metpy_linear"
ORDINARY="station.pykrige_ordinary"
UNIVERSAL="station.pykrige_universal"
REGRESSION="station.pykrige_regression"
KRIGING={ORDINARY,UNIVERSAL,REGRESSION}
LINEAR="station.metpy_linear"
BARNES="station.metpy_barnes"
CRESSMAN="station.metpy_cressman"
PAIRS={RASTER:{"baseline.temporal_ffill"},ORDINARY:{"baseline.temporal_linear"},
       UNIVERSAL:{"baseline.temporal_ffill"},REGRESSION:{"baseline.temporal_nearest"},
       LINEAR:{"baseline.temporal_linear","baseline.temporal_nearest"},
       BARNES:{"baseline.temporal_linear"},CRESSMAN:{"baseline.temporal_linear"}}
KEY="_executor_station_native_hourly_spatial_fit"
RECEIPT="actual_native_hourly_spatial_anchor_fit"
TOKEN=object()


def compile_rows(rows,context):
    from .raster_linear_baseline_successor import TARGETS

    out=set()
    for item in rows.values():
        if len(item["parents"])!=1:
            continue
        key,=item["parents"]
        a=rows[key]
        if ((item["parameters"].get(TARGETS) or context.parameters.get(TARGETS))
                and item["operation"] in PAIRS.get(a["operation"],()) and len(a["parents"])==1
                and rows[a["parents"][0]]["operation"]=="source"
                and sum(key in q["parents"] for q in rows.values())==1):
            out.add(key)
    return out


def _role_rows(raw,ds,f,*,max_rows=768):
    from .metpy_measured_residual import _checked

    cols={"time","station_id","latitude","longitude","value","qc_flag","unit","variable","split"}
    if (not isinstance(raw,pd.DataFrame) or not cols<=set(raw) or not _identity(raw)
            or _identity(raw)==_identity(ds) or raw.attrs.get("time_basis")!="UTC"
            or raw.attrs.get("temporal_semantics")!="instantaneous" or raw.attrs.get("crs")!="EPSG:4326"
            or len(raw)>max_rows or _protected(raw.attrs)):
        raise SchemaError("Hourly station interpolation requires an independent original measured station network and no non-instant or held data")
    utc=pd.to_datetime(raw.time,errors="raise",utc=True,format="mixed")
    if len(set(utc))!=f.time.size or not np.array_equal(np.unique(utc.dt.tz_localize(None)),f.time.values):
        raise SchemaError("Hourly station interpolation needs original measurements covering each actual UTC anchor and no other epochs")
    # A real stationary network, on the same WGS84 axes for each hour, with each
    # spatial estimate conditioned on that hour alone.
    out=[]
    anchors=None
    for date in f.time.values:
        q=raw.loc[utc.dt.tz_localize(None)==pd.Timestamp(date)].copy()
        q.time=pd.to_datetime(q.time,utc=True,format="mixed").dt.tz_localize(None)
        r=_checked(q)
        sites=r.sort_values("station_id")[["station_id","latitude","longitude"]].reset_index(drop=True)
        if (len(r)>32 or (anchors is not None and not sites.equals(anchors))
                or set(r.unit)!={f.attrs["units"]} or set(r.variable)!={f.attrs["physical_variable"]}
                or str(q.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                or any(q[k].astype(str).str.strip().str.casefold().isin(
                    _PROTECTED if k!="protected" else {"true","1","yes"}).any()
                    for k in ("dataset_split","protected") if k in q)):
            raise SchemaError("Each hourly station fit needs the same fixed independent measured sites and same physical units")
        anchors=sites
        out.append(q)
    return out


def qualify(ctx,identifier):
    source=ctx.sources[0]
    ds=source.dataset
    v=ctx.variable
    f=surface(ds,ds.get(v),cube=True)
    g=ctx.parameters.get("target_grid")
    if (source.history or ctx.semantic_type!="continuous" or (ctx.auxiliaries and identifier!=REGRESSION) or ctx.validation_reference is not None
            or ctx.model_constraints.get("require_uncertainty") or ctx.parameters.get("require_uncertainty")
            or f.time.size<3 or not np.isfinite(f).all()
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"h"))
            or not isinstance(g,xr.Dataset) or g.data_vars or set(g.coords)!={"lat","lon"}
            or g.attrs.get("source_role")!="target_geometry" or not _identity(g) or _identity(g)==_identity(ds)
            or g.attrs.get("crs")!="EPSG:4326" or _protected(g.attrs,g.lat.attrs,g.lon.attrs)
            or str(g.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(g.attrs.get("protected","")).strip().casefold() in {"true","1","yes"}
            or any(g[k].dims!=(k,) or not 2<=g[k].size<=32 or g[k].dtype.kind not in "fiu"
                   or not np.isfinite(g[k]).all() or not (np.diff(g[k])>0).all() for k in ("lat","lon"))
            or any(not f[k].values[0]<g[k].values[0]<=g[k].values[-1]<f[k].values[-1] for k in ("lat","lon"))
            or ctx.target_lat is None or ctx.target_lon is None
            or not np.array_equal(g.lat,ctx.target_lat) or not np.array_equal(g.lon,ctx.target_lon)):
        raise SchemaError("Repeated station spatial fit needs at least three real finite hourly UTC model anchors and an independent interior surface centre lattice")
    if identifier==REGRESSION:
        static_covariate(ctx,ds,g)
    if identifier in KRIGING|{LINEAR,BARNES,CRESSMAN}:
        rows=_role_rows(ctx.observations,ds,f)
        if identifier in {UNIVERSAL,REGRESSION} and (
                _identity(ctx.observations)==_identity(g)
                or ctx.observations.attrs.get("physical_definition")!=f.attrs["physical_definition"]
                or {"z","height","pressure","elevation_unit","pressure_unit"}&set(ctx.observations.columns)):
            raise SchemaError("Hourly kriging needs different geometry and actual matching surface observations, not another vertical level")
    else:
        if ctx.observations is not None or f.sizes["lon"]*f.sizes["lat"]>4096:
            raise SchemaError("Raster MetPy uses genuine model centres, not an alternative table or oversized raster")
        rows=[None]*f.time.size
    return f,g,rows


def static_covariate(ctx,source,geometry):
    from .native_preprocessed_ratio import _held

    if len(ctx.auxiliaries)!=1:
        raise SchemaError("Hourly regression kriging needs one separate original fixed physical covariate")
    aux,=ctx.auxiliaries
    if (not _identity(aux) or _identity(aux) in {_identity(source),_identity(geometry),_identity(ctx.observations)}
            or aux.attrs.get("crs")!="EPSG:4326" or aux.attrs.get("source_role")!="static_covariate"
            or set(aux.coords)!={"lat","lon"} or len(aux.data_vars)!=1):
        raise SchemaError("Hourly regression covariate must be separately identified static geometry-aligned physical data")
    f=next(iter(aux.data_vars.values()))
    if (f.dims!=("lat","lon") or f.name==ctx.variable
            or f.attrs.get("physical_variable")==source[ctx.variable].attrs.get("physical_variable")
            or f.attrs.get("data_kind")!="continuous" or not f.attrs.get("units")
            or not f.attrs.get("physical_definition") or _held(aux,f) or f.size>16384 or not np.isfinite(f).all()
            or any(not np.array_equal(source[k],f[k]) for k in ("lat","lon"))):
        raise SchemaError("Hourly regression covariate cannot be a response, held label, or a wrong spatial footprint")


def compute(ctx,plugin,spec,*,daily_metpy=False):
    from time import perf_counter
    from .contracts import AlgorithmResult
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    start=perf_counter()
    f,g,rows=spec
    opts={k:v for k,v in ctx.parameters.items() if k not in {KEY,"raster_successor_target_timestamps"}}
    predictions=[]
    per_epoch=[]
    original=ctx.sources[0]
    for i,q in enumerate(rows):
        frame=original.dataset.isel(time=i)
        # Raster A deliberately computes from the actual model numbers. The
        # station plugin deliberately fits the measured cohort (it only obtains
        # requested geometry/time from the model frame).
        local=replace(ctx,sources=(EcoDataBundle(frame),),observations=q,parameters=opts)
        native=plugin.run(local)
        out=native.data.dataset
        a=out.get(ctx.variable)
        report=native.report
        measured=plugin.spec.id in KRIGING|{LINEAR,BARNES,CRESSMAN} or daily_metpy
        if (a is None or a.dims!=("lat","lon") or not np.isfinite(a).all()
                or "time" not in a.coords or a.time.dims or a.time.values!=f.time.values[i]
                or any(not np.array_equal(a[k],g[k]) for k in ("lat","lon"))
                or report.get("boundary_extended_pixels",0)!=0
                or (measured and (report.get("dropped_records")!=0 or report.get("training_count")!=len(q)
                      or report.get("verified_observation_epoch")!=str(a.time.values)
                      or report.get("outside_station_hull_fraction")!=0))):
            raise SchemaError("Each real spatial fit must return its supported original UTC and all approved centres, without extension or lost stations")
        predictions.append(a.values.copy())
        per_epoch.append((str(a.time.values),len(q) if q is not None else int(frame[ctx.variable].size)))
    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis=("independently calculated centre estimates from same-phase daily UTC stations" if daily_metpy
                                        else "independently calculated centre estimates on actual original hourly UTC anchors"))
    attributes={k:v for k,v in f.attrs.items() if k in {"units","long_name","physical_variable","physical_definition",
                   "standard_name","time_basis","temporal_semantics","data_kind"}}
    result=xr.Dataset({ctx.variable:(("time","lat","lon"),np.stack(predictions),{**attributes,**support})},
        coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**original.dataset.attrs,**support})
    result.time.attrs.update(time_basis="UTC",timezone="UTC")
    report={RECEIPT:True,"backend":"PyKrige" if plugin.spec.id in KRIGING else "MetPy",
            "verified_spatial_fit_utc_and_input_counts":[list(x) for x in per_epoch],
            "spatial_fit_count":len(per_epoch),"temporal_estimates_in_A":False,
            "separate_static_covariate_used":plugin.spec.id==REGRESSION,
            "point_measurements_created":False,"total_uncertainty_estimated":False,
            "geometry_identity":_identity(g),"raw_source_identity":_identity(original.dataset)}
    if daily_metpy:
        from .native_metpy_daily import RECEIPT as DAILY_RECEIPT

        report.pop(RECEIPT)
        report[DAILY_RECEIPT]=dict(operator=plugin.spec.id,times=f.time.size,temporal_interpolation=False,
                                  training_observations_used=True,held_observations_used=False)
    return AlgorithmResult(EcoDataBundle(result,original.history+(TransformRecord(plugin.spec.id,report,f.size,
                       result[ctx.variable].size,perf_counter()-start),)),plugin.spec.id,report)
