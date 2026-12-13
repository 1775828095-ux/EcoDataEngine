"""Verified native positive coarse area constraint used solely as model drift."""
import numpy as np
import xarray as xr
from scipy import sparse

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _PROTECTED, _ROLE_LABELS, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights
from .workflow_station_ports import MEASURED

A="raster_task.coarse_consistency"
CONSUMERS={"station.metpy_barnes","station.pykrige_regression"}
MODEL={"simulation","forecast","model_estimate"}
PHYSICAL=("units","physical_variable","physical_definition")


def _fields(d,v,roles,*,raw=True):
    f=d.get(v) if isinstance(d,xr.Dataset) else None
    if (f is None or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"} or min(f.shape)<2
            or f.size>65_536 or f.dtype.kind not in "fiu" or not np.isfinite(f).all() or np.any(f.values<=0.)
            or not _identity(d) or d.attrs.get("crs")!="EPSG:4326"
            or d.attrs.get("source_role") not in roles or f.attrs.get("source_role",d.attrs["source_role"]) not in roles
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("spatial_semantics")!="cell_mean"
            or f.attrs.get("cell_methods")!="area: mean" or any(not f.attrs.get(k) for k in PHYSICAL)
            or uses_unverified_centre_support(d,v) or f.time.ndim or f.time.dtype.kind!="M" or np.isnat(f.time.values)
            or not _utc_declared(d,f) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(d.variables)
            or (raw and any(m.get(k) for m in (d.attrs,f.attrs)
                            for k in ("algorithm_id","processing_stage","fusion_method","calibration_signature")))):
        raise SchemaError("Live coarse-station route needs original positive, instantaneous UTC cell means with explicit physical area and provenance")
    for meta in (d.attrs,*(k.attrs for k in d.variables.values())):
        if (_protected(meta) or str(meta.get("dataset_split","")).casefold() in _PROTECTED
                or str(meta.get("protected","")).strip().casefold() in {"1","true","yes"}):
            raise SchemaError("Live coarse-station route excludes held observations, predictions and geometry")
    for role in (*_ROLE_LABELS,"dataset_split","protected"):
        if role in d:
            a=d[role]
            if (a.size>65_536 or set(np.char.lower(np.char.strip(a.values.astype(str))).ravel()) &
                    (_PROTECTED if role!="protected" else {"true","1","yes"})):
                raise SchemaError("Live coarse-station route excludes held role data")
    if raw and roles is MEASURED and not (d.attrs.get("ecodata_resource_provenance",d.attrs["source_role"]) in MEASURED):
        raise SchemaError("Live coarse-station route requires independent original measured coarse area")
    return f


def _bounds(d,axis):
    k=d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds")
    if not k or k not in d or not (abs(d[axis]) <= (90 if axis=="lat" else 180)).all():
        raise SchemaError("Live coarse-station route requires actual original CF latitude and longitude footprints")
    out=grid_edges(d,axis)
    if not np.max(abs(out)) <= (90 if axis=="lat" else 180):
        raise SchemaError("Live coarse-station route uses bounded nonwrapping WGS84 area edges")
    return out


def originals(context,original,b_id):
    """Verify the independent roles and original area before the candidate solve."""
    v=context.variable
    coarse=context.parameters.get("coarse_reference")
    o,b=_fields(original,v,MODEL),_fields(coarse,v,MEASURED)
    if (not b_id or len({_identity(original),_identity(coarse),b_id})!=3
            or any(o.attrs[k]!=b.attrs[k] for k in PHYSICAL)
            or not np.array_equal(o.time,b.time)
            or context.validation_reference is not None or context.auxiliaries or
            context.parameters.get("preserve_original_qp_anchor") is True):
        raise SchemaError("Coarse area, original model and B measured sites must be independent, same physical quantity/unit/UTC and not protected")
    matrices=[]
    for i,k in enumerate(("lat","lon")):
        a,c=_bounds(original,k),_bounds(coarse,k)
        j=np.searchsorted(a,c);lo=np.clip(j-1,0,a.size-1);hi=np.clip(j,0,a.size-1)
        if (b.sizes[k]>=o.sizes[k] or not np.allclose(a[[0,-1]],c[[0,-1]],atol=1e-10,rtol=0)
                or not np.all(np.minimum(abs(a[lo]-c),abs(a[hi]-c))<=1e-10)):
            raise SchemaError("Coarse area needs complete nested original CF footprints, not separate point values")
        m=overlap_weights(a,c,latitude=i==0)
        if not np.all(m.getnnz(axis=0)==1):
            raise SchemaError("Scoped station background needs actual disjoint coarse area rows")
        matrices.append(m)
    h=sparse.kron(*matrices,format="csr")
    supplied=context.parameters.get("degradation_operator")
    if supplied is not None:
        if (getattr(supplied,"shape",None)!=h.shape
                or (not sparse.issparse(supplied) and (not isinstance(supplied,np.ndarray) or supplied.size>1_000_000))):
            raise SchemaError("Existing area operator must match the verified sparse native CF footprint")
        delta=sparse.csr_matrix(supplied)-h
        if np.any(~np.isfinite(delta.data)) or np.any(abs(delta.data)>1.e-8):
            raise SchemaError("Existing area operator differs from the verified native CF footprint")
    col=o.values.reshape(-1)
    observed=b.values.reshape(-1)
    # Exact inactive positivity solution on disjoint real coarse footprints.
    expected=col+h.T@((observed-h@col)/np.asarray(h.power(2).sum(axis=1)).ravel())
    if not np.isfinite(expected).all() or np.any(expected<=0.) or not np.any(abs(expected-col)>1e-8):
        raise SchemaError("No verified positive changed coarse-area background in this small route")
    return observed,h,expected.reshape(o.shape)


def expected(context,o,f,original,rows,parent):
    observed,h,want=originals(context,original,_identity(rows))
    live=context.sources[0].dataset
    fd=f.values.reshape(-1)
    receipt=parent.get("report") or {}
    if (any(_identity(context.parameters[k])==_identity(context.parameters["coarse_reference"])
            for k in ("metpy_residual_target_grid",) if isinstance(context.parameters.get(k),xr.Dataset))
            or receipt.get("solver")!="OSQP" or receipt.get("solver_status") not in {"optimal","optimal_inaccurate"}
            or receipt.get("physical_total_conservation_asserted") is not False
            or receipt.get("coarse_max_abs_error",1.)>1e-6
            or any(k not in live or live[k].attrs.get("source_role",live.attrs.get("source_role")) not in MODEL for k in (f.name,))
            or any(not np.allclose(_bounds(live,k),_bounds(original,k),atol=1e-10,rtol=0) for k in ("lat","lon"))
            or np.max(abs(h@fd-observed))>1e-6):
        raise SchemaError("B requires the actual changed OSQP coarse-area model product on the original true UTC footprint")
    return want
