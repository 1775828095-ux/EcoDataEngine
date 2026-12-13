"""Total-error provenance for bounded calendar means and exact declared native blends."""
from hashlib import sha256
import json

import numpy as np
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared

MARKER="calibrated_native_fusion_product"
PROOF="_actual_calibrated_native_fusion_contributors"
FINGERPRINT="uncertainty_recipe_fingerprint"
PRIMARY="fusion.primary_weighted_mean"
MONTHLY="temporal.xclim_statistics"
MODELED={"model_estimate","model","forecast","simulation"}
UNKNOWN={"","unknown","none","nan"}


def _fingerprint(operation,origins,source_fields,options):
    recipe=dict(operation=operation,origins=origins,options=options,physical_sources=[])
    for ds,f in source_fields:
        info={k:f.attrs.get(k) for k in ("physical_variable","physical_definition","units",
                                          "temporal_semantics","spatial_semantics")}
        for k in ("lat","lon"):
            axis=f[k];info[k]=axis.values.tolist()
            if (name:=axis.attrs.get("bounds") or axis.encoding.get("bounds")) in ds:
                info[k+"_bounds"]=ds[name].values.tolist()
        info["crs"]=ds.attrs.get("crs")
        recipe["physical_sources"].append(info)
    return {PROOF:tuple(origins),FINGERPRINT:sha256(json.dumps(recipe,sort_keys=True,allow_nan=False,
                         separators=(",",":")).encode()).hexdigest()}


def fixed_blend(context,result,ids,weights):
    origins=[name.strip().casefold() for name in ids]
    pairs=[(b.dataset,b.dataset[context.variable]) for b in context.sources]
    if not origins or any(i in UNKNOWN for i in origins):
        return {}
    from ecodata.fusion.workflow_uncertainty import _same_support

    first,value=pairs[0]
    for ds,peer in pairs[1:]:
        _same_support(first,value,ds,peer)
    result.attrs[MARKER]=PRIMARY
    return _fingerprint(PRIMARY,origins,pairs,{"weights":weights})


def monthly_mean(context,result,report):
    source,=context.sources
    raw=source.dataset;var=context.variable;f=raw[var]
    out=result[var]
    if (source.history or f.dims!=("time","lat","lon") or out.dims!=f.dims
            or report.get("statistic")!="mean" or report.get("temporal_semantics")!="interval_mean"
            or report.get("target_frequency")!="MS" or not context.parameters.get("ape_complete_periods")
            or "time_bounds" not in result or result.time.attrs.get("bounds")!="time_bounds"
            or not _identity(raw) or raw.attrs.get("source_role") not in MODELED or _protected(raw.attrs,f.attrs)
            or raw.attrs.get("crs")!="EPSG:4326" or not _utc_declared(raw,f)):
        return {}
    result.attrs[MARKER]=MONTHLY
    return _fingerprint(MONTHLY,[_identity(raw)],[(raw,f)],
                        {"frequency":"MS","method":"complete_UTC_day_weighted_by_duration"})


def lineage(bundle):
    ds=bundle.dataset
    if (method:=ds.attrs.get(MARKER)) not in {PRIMARY,MONTHLY}:
        return (),None
    record=bundle.history[-1] if bundle.history else None
    ids=record.parameters.get(PROOF) if record else None
    if (record is None or record.method!=method or not isinstance(ids,(list,tuple))
            or len(set(ids))!=len(ids) or len(ids)<(2 if method==PRIMARY else 1)
            or not _identity(ds) or _identity(ds) not in ids or not record.parameters.get(FINGERPRINT)):
        raise SchemaError("Calibrated timing/weighting requires actual live numerical recipe lineage, not a detached archive")
    return tuple(ids),method


def check_calibration_identity(candidate,aliases):
    archive=_identity(candidate)
    reference=str(candidate.attrs.get("calibration_reference_source_id") or "").strip().casefold()
    if (not archive or archive in {*aliases,reference} or reference in {*aliases,*UNKNOWN}
            or candidate.attrs.get("calibration_reference_role")!="measured"):
        raise SchemaError("Calibrated fusion requires a distinct earlier measured error reference and archive, not a contributor")


def check_peer(bundle,var,origins):
    ds=bundle.dataset;f=ds.get(var)
    if (bundle.history or not _identity(ds) or _identity(ds) in origins or f is None
            or ds.attrs.get("source_role") not in MODELED
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODELED
            or _protected(ds.attrs,f.attrs)):
        raise SchemaError("Calibrated fusion needs a distinct original modeled estimate, not a held or reused contributor")


def check_visible_fixed_peer(context):
    from .visible_total_sigma import bridge_sigma_lineage

    from .visible_total_sigma import METHOD
    candidates=[(i,ids) for i,b in enumerate(context.sources)
                if b.history and b.history[-1].method==METHOD and (ids:=bridge_sigma_lineage(b))]
    if not candidates:
        return False
    if len(candidates)!=1 or len(context.sources)!=2:
        raise SchemaError("Native Visible fixed blend requires one live result and a distinct original model peer")
    (i,ids),=candidates
    peer=context.sources[1-i]
    check_peer(peer,context.variable,{item.strip().casefold() for item in ids})
    # Strict application shape/time/geometry; independent models do not
    # imply independent errors for a fixed-weight policy.
    from ecodata.fusion.workflow_uncertainty import _same_support

    a=context.sources[i].dataset
    v=context.variable
    _same_support(a,a[v],peer.dataset,peer.dataset[v])
    return True



def check_ordinary_fit(context,peer):
    from .open_source_stations import verified_station_epoch
    from .station_rf_model_feature import _checked_raw_station

    raw=context.observations
    ds=context.sources[0].dataset
    f=ds.get(context.variable)
    actual=(f.coords.get("time") if f is not None else None)
    if (actual is None or actual.ndim or actual.dtype.kind!="M" or not _utc_declared(ds,f)
            or not _checked_raw_station(raw,f) or not _identity(ds) or _identity(raw)==_identity(ds)
            or verified_station_epoch(raw,context)!=actual.values):
        raise SchemaError("Ordinary weighted output needs original measured QC-only stations at its actual UTC, not substitute or held values")
    check_peer(peer,context.variable,{_identity(ds),_identity(raw)})
