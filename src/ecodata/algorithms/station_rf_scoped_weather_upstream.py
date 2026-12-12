"""Strict live training roles for physical thermal preparations before weather RF."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected
from .open_source_stations import verified_station_epoch
from .raster_reconstruction_task import _selection_context, grid_edges
from .station_rf_edk_epoch import _fingerprint
from .station_rf_native_roles import _is_surface

QP="downscale.qp"
DYNAMIC="bias.dynamic_regime"
SPIKE="quality.robust_spike_mask"
COMPILE="_verified_weather_strict_parent"
FIT="_verified_weather_thermal_training_cohort"
SPIKE_ORIGINALS="_joint_live_mad_originals"
KINDS={"air_temperature","surface_air_temperature","near_surface_air_temperature"}
MODELS={"forecast","model_estimate","simulation"}


def compiled(records):
    out=set()
    for child in records.values():
        if child["operation"]!="fusion.station_rf_weather" or len(child["parents"])!=1:
            continue
        p=child["parents"][0]
        row=records[p]
        if (row["operation"] in {DYNAMIC,QP} and len(row["parents"])==1
                and records[row["parents"][0]]["operation"]=="source"):
            out.add(p)
    return out


def prepare_fitter(context, method):
    from .station_rf_model_feature import _checked_raw_station
    from .detail_qp_area import KEY, verified_area

    src,=context.sources
    ds=src.dataset
    f=ds.get(context.variable)
    msg="Weather thermal fit requires identified original UTC Kelvin model and independent same-hour train thermometers"
    if (f is None or ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds)
            or ds.attrs.get("source_role") not in MODELS or _protected(ds.attrs,f.attrs)
            or f.attrs.get("physical_variable") not in KINDS or f.attrs.get("units")!="K"
            or f.attrs.get("temporal_semantics")!="instantaneous" or not np.isfinite(f).all()
            or np.any(f.values<=0.) or f.size>4096 or src.history or context.auxiliaries
            or context.parameters.get("observation_crs")!="EPSG:4326"):
        raise SchemaError(msg)
    selected=_selection_context(context) if method==QP else context
    native=selected.sources[0].dataset
    f=native[context.variable]
    obs=context.observations
    span={k:grid_edges(native,k) if method==QP else f[k].values for k in ("lat","lon")}
    if (not _is_surface(native,f) or not _checked_raw_station(obs,f)
            or _identity(obs)==_identity(ds) or verified_station_epoch(obs,context)!=f.time.values
            or not np.all(obs.latitude.between(float(span["lat"].min()),float(span["lat"].max())))
            or not np.all(obs.longitude.between(float(span["lon"].min()),float(span["lon"].max())))):
        raise SchemaError(msg)
    meta=cohort_receipt(selected,obs)
    if not meta.get("source_fingerprint") or not meta.get("station_keys"):
        raise SchemaError(msg)
    meta={**meta,"epoch":str(f.time.values),"source_digest":_fingerprint(ds)}
    if method==QP:
        if ds[context.variable].dims!=("time","lat","lon") or uses_unverified_centre_support(ds,context.variable):
            raise SchemaError("Weather QP needs an actual timed original cell mean footprint")
        proof=verified_area(context,{_identity(ds)},raw=True)
        meta["geometry_digest"]=_fingerprint(proof[1])
        context=replace(context,parameters={**context.parameters,KEY:proof})
    return context,meta


def finish_fitter(result,method,meta):
    if not meta:
        return
    ds=result.data.dataset
    receipt={**meta}
    if method==QP:
        err=result.report.get("coarse_consistency_max_abs_error")
        if (ds.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
                or not isinstance(err,(float,int)) or not np.isfinite(err) or not 0.<=err<=1e-5):
            raise SchemaError("Weather QP must actually run spherical native area conservation")
        receipt["verified_area_error"]=float(err)
    result.report[FIT]=receipt


def bind_fitted_weather(context,method,report,observations,covariates):
    from .station_rf_model_feature import _checked_raw_station

    ds=context.sources[0].dataset
    if method==QP:
        context=_selection_context(context)
        ds=context.sources[0].dataset
    f=ds.get(context.variable)
    p=report.get(FIT)
    roles=(_fingerprint(observations),_fingerprint(covariates)) if observations is not None and isinstance(covariates,xr.Dataset) else (None,None)
    if (not isinstance(p,dict) or f is None or not _is_surface(ds,f) or not all(roles)
            or p.get("epoch")!=str(f.time.values) or not p.get("source_digest") or not p.get("source_fingerprint")
            or not p.get("station_keys") or _fingerprint(ds)!=p["source_digest"]
            or len(set(roles))!=2 or set(roles)&{p["source_digest"],p["source_fingerprint"],p.get("geometry_digest")}
            or (method==QP and not isinstance(p.get("verified_area_error"),(int,float)))
            or not _checked_raw_station(observations,f)):
        raise SchemaError("Weather RF needs separate named same-UTC measured thermometers and meteorology after actual thermal fitting")
    keys=cohort_receipt(replace(context,observations=observations),observations)["station_keys"]
    if set(keys)&set(p["station_keys"]):
        raise SchemaError("Weather thermometers must be disjoint from original thermal fitting IDs and locations")
    return replace(context,observations=observations,auxiliaries=(covariates,))


def check_spike(context):
    """Only independently implausible thermal telemetry, not physically credible extremes."""
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    e=bundle.history[-1] if bundle.history else None
    originals=context.parameters.get(SPIKE_ORIGINALS) or ()
    orig=[x.dataset for x in originals if context.variable in x.dataset and _identity(x.dataset)==_identity(ds)]
    msg="Joint RF needs a live original same-UTC Kelvin telemetry correction, never a generic MAD tail replacement"
    if (len(orig)!=1 or not _identity(ds) or f is None or not _is_surface(ds,f) or f.size>4096
            or f.attrs.get("units")!="K" or f.attrs.get("physical_variable") not in KINDS
            or _protected(ds.attrs,f.attrs) or ds.attrs.get("source_role") not in MODELS
            or not e or e.method!=SPIKE or e.parameters.get("clip_mode")!="median"):
        raise SchemaError(msg)
    before=orig[0][context.variable]
    if (not _is_surface(orig[0],before) or _protected(orig[0].attrs,before.attrs)
            or any(not np.array_equal(f[k],before[k]) for k in ("lat","lon","time"))
            or not np.isfinite(before).all() or not np.isfinite(f).all()):
        raise SchemaError(msg)
    u,v=before.values,f.values
    replaced=(u!=v)
    outside=(u<160.)|(u>360.)
    if (int(replaced.sum()) != e.parameters.get("quarantined") or not 1<=int(replaced.sum())<=4
            or not np.array_equal(replaced,outside) or not np.all(v[replaced]==float(np.median(u)))
            or np.any((v<160.)|(v>360.))):
        raise SchemaError(msg)
