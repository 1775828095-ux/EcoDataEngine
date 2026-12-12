"""Only independent, fully observed Visible anchors can supply a selected Joint RF model feature."""
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges
from .workflow_station_ports import MEASURED

A="fusion.visible_anchor_residual"
KEY="_executor_visible_independent_anchors_before_joint_forest"
RECEIPT="_verified_original_visible_anchors_and_utc"


def prepare(context, i, targets):
    if context.parameters.get(KEY) is not True:
        return None
    field=context.variable
    fine, coarse=(context.sources[j] for j in (i,1-i))
    ids=[_identity(s.dataset) for s in (fine,coarse)]
    if (not all(ids) or len(set(ids))!=2 or fine.history or coarse.history
            or context.validation_reference is not None or not 0<context.parameters["residual_strength"]<1):
        raise SchemaError("Selected Visible forest needs distinct original fine and coarse sources, positive contributions and no acceptance truth")
    lhs,rhs=(s.dataset[field] for s in (fine,coarse))
    provenance=tuple(lhs.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
    if (not all(provenance) or provenance!=tuple(rhs.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
            or lhs.attrs.get("spatial_semantics")!="grid_estimate"
            or rhs.attrs.get("spatial_semantics")!="cell_mean"
            or lhs.attrs.get("source_role",fine.dataset.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or rhs.attrs.get("source_role",coarse.dataset.attrs.get("source_role")) not in MEASURED):
        raise SchemaError("Selected Visible forest needs actual original fine model and separate same-quantity coarse measured area support")
    from ecodata.spatial.regridding import uses_unverified_centre_support

    if uses_unverified_centre_support(coarse.dataset,field):
        raise SchemaError("Selected Visible cannot use a modeled centre proxy as a measured coarse area")
    clocks=[]
    for bundle,f in ((fine,lhs),(coarse,rhs)):
        ds=bundle.dataset
        if (_protected(ds.attrs,f.attrs) or ds.attrs.get("crs")!="EPSG:4326"
                or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
                or f.size>32768 or not np.isfinite(f.values).all()
                or not _utc_declared(ds,f) or f.attrs.get("temporal_semantics")!="instantaneous"
                or f.time.dtype.kind!="M" or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
                or {"time_bounds","time_bnds"}&set(ds.variables)):
            raise SchemaError("Selected Visible refuses protected data or anything not actual finite original native UTC instants")
        clock=pd.DatetimeIndex(f.time.values)
        if len(clock)<2 or clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing:
            raise SchemaError("Selected Visible needs ordered original UTC anchors")
        clocks.append(clock)
    for axis in ("lat","lon"):
        c=coarse.dataset[axis]
        name=c.attrs.get("bounds") or c.encoding.get("bounds")
        query=getattr(context,"target_"+axis)
        if (not name or name not in coarse.dataset or query is None
                or not np.array_equal(query,lhs[axis].values)
                or float(c.min())>float(lhs[axis].min()) or float(c.max())<float(lhs[axis].max())):
            raise SchemaError("Selected Visible requires original coarse boundaries covering the unchanged actual fine-center footprint")
        grid_edges(coarse.dataset,axis)
    t=pd.DatetimeIndex(targets)
    if (not 2<=len(t)<=48 or t.hasnans or t.tz is not None or not t.is_unique or not t.is_monotonic_increasing
            or min(t)<clocks[0][0] or max(t)>clocks[0][-1]
            or clocks[0][0]<clocks[1][0] or clocks[0][-1]>clocks[1][-1]):
        raise SchemaError("Selected Visible needs actual aligned native UTC brackets from both original inputs; no extrapolation")
    return dict(fine_source=sha256(ids[0].encode()).hexdigest(),coarse_source=sha256(ids[1].encode()).hexdigest(),
                actual_output_UTC=[str(x) for x in t.to_numpy(dtype="datetime64[ns]")])


def verify_selected(context, previous):
    from .station_rf_edk_epoch import _fingerprint
    from .station_rf_model_feature import _checked_raw_station

    ds=context.sources[0].dataset
    f=ds[context.variable]
    proof=previous.parameters[RECEIPT]
    coarse=proof.get("coarse_source")
    fine=proof.get("fine_source")
    raw=context.observations
    cov=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
    # scalarize only for checking the raw cohort's physical data labels
    labels=f.isel(time=0)
    actual_utc=str(f.time.values[0].astype("datetime64[ns]"))
    if (not all((fine,coarse)) or coarse==fine or _fingerprint(ds)!=fine
            or actual_utc not in proof.get("actual_output_UTC",())
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("source_role")!="model_estimate" or not _checked_raw_station(raw,labels)
            or not isinstance(cov,xr.Dataset) or not _fingerprint(cov)):
        raise SchemaError("Selected Visible joint forest needs the actual model output UTC and independent original station and weather inputs")
    if _fingerprint(raw) in {fine,coarse} or _fingerprint(cov) in {fine,coarse,_fingerprint(raw)}:
        raise SchemaError("Selected Visible original station and weather inputs cannot reuse either original coarse or fine source")
