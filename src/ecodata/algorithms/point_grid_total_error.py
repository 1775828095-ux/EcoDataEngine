"""Attest a measured point network's actual modeled grid and independent total error."""
from hashlib import sha256
import json
import numpy as np
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected

KEY="_executor_original_measured_points_for_weighted"
PROOF="_actual_weighted_point_grid_recipe"
METHOD="bridge.points_to_grid"


def proof(context,source,field,out,fit,method,power):
    estimate=out[context.variable]
    if not np.isfinite(estimate).all() or estimate.dims!=("lat","lon") or not fit:
        raise SchemaError("Measured point-grid weighting needs a full actual in-hull grid")
    actual=dict(method=method,power=power,
                geometry=(estimate.lat.values.tolist(),estimate.lon.values.tolist()),
                original_points=fit["station_keys"],source_id=_identity(source),
                field={k:field.attrs.get(k) for k in ("physical_variable","physical_definition","units","temporal_semantics")})
    digest=sha256(json.dumps(actual,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
    for attrs in (out.attrs,estimate.attrs):
        attrs.update(algorithm_id=METHOD,source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                     spatial_semantics="grid_estimate",
                     spatial_support_basis="actual measured point interpolation to centres; not new measured areas")
    return {PROOF:fit,"uncertainty_recipe_fingerprint":digest}


def source_certification(bundle,v):
    ds=bundle.dataset
    event=bundle.history[-1] if bundle.history else None
    if not (ds.attrs.get("algorithm_id")==METHOD or event and event.parameters.get(PROOF)):
        return ()
    f=ds[v]
    p=event.parameters.get(PROOF) if event and event.method==METHOD else None
    origin=_identity(ds)
    if (not p or p.get("source_fingerprint")!=sha256(origin.encode()).hexdigest()
            or not event.parameters.get("uncertainty_recipe_fingerprint") or not p.get("station_keys")
            or "time" not in f.coords or p.get("epoch")!=str(f.time.values) or _protected(ds.attrs,f.attrs)
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"):
        raise SchemaError("Point-grid output error needs live actual measured sampling provenance, not a detached archive")
    return (origin,)
