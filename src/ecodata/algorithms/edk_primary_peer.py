"""The model drift and fitting measurements cannot reappear as the third raw model."""
from hashlib import sha256
import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .station_rf_surface_edk import A, RECEIPT

KEY="_executor_native_EDK_before_primary"
FLAG="actual_native_edk_before_primary"


def check(context):
    live=[(i,b,b.history[-1]) for i,b in enumerate(context.sources) if b.history
          and b.history[-1].method==A and b.history[-1].parameters.get(FLAG) is True]
    if not live:
        return False
    if len(live)!=1 or len(context.sources)!=2:
        raise SchemaError("Native EDK primary blend needs one actual live model and one independent original model peer")
    i,b,event=live[0]
    ds=b.dataset;v=context.variable;f=ds[v]
    other=context.sources[1-i]
    g=other.dataset
    p=g.get(v)
    fit=event.parameters.get(RECEIPT)
    if (not isinstance(fit,dict) or not fit.get("source_fingerprint") or not fit.get("station_keys")
            or "time" not in f.coords or f.time.ndim or fit.get("epoch")!=str(f.time.values)
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("source_role")!="model_estimate"
            or not event.parameters.get("parent_numeric_values_used") or _protected(ds.attrs,f.attrs)
            or p is None or other.history or not _identity(g) or _identity(g)==_identity(ds)
            or sha256(_identity(g).encode()).hexdigest()==fit["source_fingerprint"]
            or any(meta.get(k) for meta in (g.attrs,p.attrs) for k in ("fusion_method","calibration_signature"))
            or _protected(g.attrs,p.attrs)
            or g.attrs.get("source_role") not in {"model","model_estimate","forecast","simulation"}
            or p.attrs.get("source_role",g.attrs["source_role"]) not in {"model","model_estimate","forecast","simulation"}
            or not np.isfinite(p).all()):
        raise SchemaError("Native EDK primary blend requires actual numerical drift and a distinct unscored original model, not a reused fitted source or measurement")
    from ecodata.fusion.workflow_uncertainty import _same_support

    _same_support(ds,f,g,p)
    return True
