"""Verify an identified simulated peer, not another copy of the fixed Cressman inputs."""
from hashlib import sha256

import numpy as np

from ecodata.core.exceptions import SchemaError
from .gp_observation_interpolation_parent import RECEIPT
from .native_nearest_edk import _identity,_protected
from .raster_reconstruction_task import _utc_declared

A="station.metpy_cressman"
MODELED={"model","model_estimate","forecast","simulation"}


def check(context):
    live=[(i,b,b.history[-1]) for i,b in enumerate(context.sources) if b.history and b.history[-1].method==A]
    if not live:
        return False
    if len(live)!=1 or len(context.sources)!=2:
        raise SchemaError("Cressman fixed blend needs one actual modeled station estimate and one original independent model")
    i,b,event=live[0]
    ds=b.dataset
    f=ds.get(context.variable)
    other=context.sources[1-i]
    g=other.dataset
    p=g.get(context.variable)
    fit=event.parameters.get(RECEIPT) or {}
    if (f is None or p is None or not fit.get("source_fingerprint") or not fit.get("station_keys")
            or ds.attrs.get("station_interpolation_origin")!=A or f.attrs.get("source_role")!="model_estimate"
            or f.attrs.get("spatial_semantics")!="point_estimate" or f.dims!=("lat","lon")
            or "time" not in f.coords or f.time.ndim or f.time.dtype.kind!="M" or np.isnat(f.time.values)
            or not _utc_declared(ds,f) or event.parameters.get("verified_observation_epoch")!=str(f.time.values)
            or f.attrs.get("temporal_semantics")!="instantaneous" or _protected(ds.attrs,f.attrs)
            or not np.isfinite(f).all() or not np.isfinite(p).all() or "_output_uncertainty_receipt" in g.attrs
            or other.history or not _identity(g) or _identity(g)==_identity(ds)
            or sha256(_identity(g).encode()).hexdigest()==fit["source_fingerprint"]
            or _protected(g.attrs,p.attrs) or g.attrs.get("source_role") not in MODELED
            or p.attrs.get("source_role",g.attrs["source_role"]) not in MODELED
            or any(meta.get(k) for meta in (g.attrs,p.attrs) for k in ("fusion_method","calibration_signature","station_interpolation_origin"))
            or "time" not in p.coords or not _utc_declared(g,p)
            or f.time.attrs.get("bounds") or p.time.attrs.get("bounds") or "time_bounds" in ds or "time_bounds" in g):
        raise SchemaError("Cressman fixed blend requires live measured-site estimates and an original distinct unscored same-UTC model peer, not repeated geometry or fitted measurements")
    from ecodata.fusion.workflow_uncertainty import _same_support

    _same_support(ds,f,g,p)
    return True
