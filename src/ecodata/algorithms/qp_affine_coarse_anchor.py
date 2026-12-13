"""Explicit fixed-coarse projection only for the actual QP → prior affine graph."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from .raster_reconstruction_task import _utc_declared, grid_edges
from ..core.schemas import EcoDataBundle

OPTION = "preserve_original_qp_anchor"
ALGORITHM = "raster_task.coarse_consistency"
INDEX = "_qp_affine_original_source_index"
ANCHOR = "_qp_affine_actual_original_anchor"
_MEASURED = {"measured", "observation", "observed", "measurement", "in_situ"}
_PROTECTED = {"test", "final_test", "holdout", "heldout", "validation", "independent_validation",
              "acceptance", "evaluation", "scoring", "reference", "truth", "validation_reference"}


def original_index(records, parent):
    """Resolve from the executed graph, not a source ID supplied by the proposer."""
    for expected in ("bias.prior_series_affine", "downscale.qp"):
        row = records[parent]
        if row["operation"] != expected or len(row["parents"]) != 1:
            raise ValueError("Fixed coarse anchor requires direct original QP → prior affine → projection")
        parent, = row["parents"]
    row = records[parent]
    key = row["parameters"].get("source", "")
    if row["operation"] != "source" or not key.startswith("source") or not key[6:].isdigit():
        raise ValueError("Fixed coarse anchor requires the exact original QP coarse source")
    return int(key[6:])


def _safe_labels(attrs):
    return not (
        any(str(attrs.get(k, "")).strip().casefold() in _PROTECTED for k in (
            "split", "data_split", "partition", "role", "data_role", "source_role",
            "ecodata_resource_role", "ecodata_resource_provenance"))
        or str(attrs.get("protected", "")).strip().casefold() in {"true", "1"}
    )


def _role(ds):
    return str(ds.attrs.get("ecodata_resource_provenance") or ds.attrs.get("source_role", "")).strip().casefold()


def _sid(ds):
    return str(ds.attrs.get("source_id", "")).strip().casefold()


def guard_inputs_before_fit(context, index):
    """Fail before even QP uses an original protected field or station cohort."""
    original=context.sources[index].dataset
    reference=context.parameters.get("coarse_reference")
    target=context.parameters.get("target_grid")
    obs=context.observations
    for ds in (original,reference,target):
        if isinstance(ds,xr.Dataset):
            if not _safe_labels(ds.attrs) or any(not _safe_labels(field.attrs) for field in ds.data_vars.values()):
                raise ValueError("Locked scoring inputs cannot be used to enforce the original QP coarse anchor")
            for key in ("split","partition","data_split","data_role"):
                if key in ds and not all(_safe_labels({key:v}) for v in ds[key].values.ravel()):
                    raise ValueError("Locked scoring inputs cannot be used to enforce the original QP coarse anchor")
    for ds in (original,reference):
        if (isinstance(ds,xr.Dataset) and context.variable in ds
                and (not bool(np.isfinite(ds[context.variable]).all()) or bool((ds[context.variable]<0).any()))):
            raise ValueError("Fixed coarse anchor requires finite values and actual nonnegative measured coarse means")
        if isinstance(ds,xr.Dataset) and any(ds.attrs.get(k) for k in (
                "calibration_signature","bias_adjustment_applied","processing_stage","fusion_method")):
            raise ValueError("Fixed coarse anchor needs its original measured raster, not a processed result")
    if (not isinstance(obs,pd.DataFrame) or obs.empty or not _safe_labels(obs.attrs)
            or not _sid(obs) or _sid(obs)==_sid(original) or _role(obs) not in _MEASURED
            or "split" not in obs or not obs.split.eq("train").all()
            or any(any(not _safe_labels({k:v}) for v in obs[k]) for k in ("partition","role","data_role","data_split") if k in obs)):
        raise ValueError("Fixed coarse anchor requires a separately identified same-time measured station cohort, never holdout")


def _clock(ds, variable):
    t=ds.time
    name=t.attrs.get("bounds") or t.encoding.get("bounds")
    field=ds[variable]
    if (t.dims!=("time",) or t.dtype.kind!="M" or not _utc_declared(ds,field) or not name or name not in ds
            or field.attrs.get("temporal_semantics") not in {"mean","interval_mean"}):
        raise ValueError("Fixed coarse anchor needs explicitly bounded actual UTC interval means")
    bounds=ds[name]
    if bounds.dims[:1]!=("time",) or bounds.shape!=(t.size,2) or bounds.dtype.kind!="M":
        raise ValueError("Fixed coarse anchor needs two verified UTC bounds per actual interval")
    a,b=bounds.values.T
    if (not t.size or np.isnat(bounds.values).any() or not np.array_equal(t.values,a)
            or not np.all(a<b) or not np.array_equal(a[1:],b[:-1])
            or np.unique(b-a).size!=1):
        raise ValueError("Fixed coarse anchor needs contiguous nonoverlapping exact UTC intervals of one physical duration")
    return name, bounds.values


def _edges(ds, axis):
    if axis not in ds.coords or ds[axis].dims!=(axis,):
        raise ValueError("Fixed coarse anchor needs explicitly bounded rectilinear lat/lon")
    name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
    if not name or name not in ds:
        raise ValueError("Fixed coarse anchor needs explicit true fine and coarse CF cell bounds, never inferred centres")
    edges=grid_edges(ds,axis)
    if np.max(abs(edges))>({"lat":90,"lon":180}[axis]):
        raise ValueError("Fixed coarse anchor requires true geographic boundaries without antimeridian wrapping")
    return name,edges


def anchored_plan(context):
    if context.parameters.get(OPTION) is not True:
        return None
    if len(context.sources)!=1:
        raise ValueError("Fixed coarse anchor needs a verified actual QP and affine input")
    bundle,=context.sources
    if (len(bundle.history)<2 or bundle.history[-1].method!="bias.prior_series_affine"
            or bundle.history[-2].method not in {"downscale.constrained_baseline","downscale.peak_aware"}
            or bundle.history[-2].parameters.get("trusted_peak_constraints") is not False
            or bundle.history[-1].parameters.get("method")!="affine"
            or bundle.history[-1].parameters.get("fitted_on")!="Explicit prior state only"
            or bundle.history[-1].parameters.get("reference_used") is not False):
        raise ValueError("Fixed coarse anchor needs live baseline QP and earlier-only affine, not detached file labels")
    p=context.parameters
    src=bundle.dataset
    root, reference, target=(p.get(k) for k in (ANCHOR,"coarse_reference","target_grid"))
    if not all(isinstance(ds,xr.Dataset) for ds in (root,reference,target)):
        raise ValueError("Fixed coarse anchor needs the original coarse source, its declared coarse resource and explicit fine target footprint")
    variable=context.variable
    shape=("time","lat","lon")
    if any(variable not in ds or ds[variable].dims!=shape for ds in (root,reference,src)):
        raise ValueError("Fixed coarse anchor requires real time-lat-lon values on both original and fine grids")
    fields=[ds[variable] for ds in (root,reference,src)]
    if (not all(_safe_labels(attrs) for ds,field in zip((root,reference,src),fields) for attrs in (ds.attrs,field.attrs))
            or not _safe_labels(target.attrs)):
        raise ValueError("Locked scoring inputs cannot be used to enforce the original QP coarse anchor")
    if (root.sizes["time"]>366 or any(f.size>120_000 for f in fields)
            or "time" in target or variable in target or not all(ds.attrs.get("crs")=="EPSG:4326" for ds in (root,reference,src,target))):
        raise ValueError("Fixed coarse anchor needs bounded WGS84 raster work and a timeless fine geometry-only target")
    target_bounds={target[k].attrs.get("bounds") or target[k].encoding.get("bounds")
                   for k in ("lat","lon") if k in target.coords}
    if set(target.data_vars)-target_bounds:
        raise ValueError("Fixed coarse anchor target must contain geometry only, not observed or predicted values")
    role=_role(root)
    identity=_sid(root)
    values=(root[variable].values,reference[variable].values)
    if (not identity or identity in {"none","unknown","nan"} or _sid(reference)!=identity or _sid(src)!=identity
            or role not in _MEASURED or _role(reference) not in _MEASURED
            or not np.array_equal(*values)):
        raise ValueError("Coarse resource must be the same verified measured raster actually given to QP, not a later replacement")
    if (not all(np.isfinite(f).all() for f in fields) or np.any(values[0]<0)
            or context.model_constraints.get("nonnegative") is not True):
        raise ValueError("Fixed coarse anchor requires finite values and actual nonnegative measured coarse means")
    attrs=[f.attrs for f in fields]
    for key in ("physical_variable","units","spatial_semantics","temporal_semantics"):
        if not attrs[0].get(key) or any(a.get(key)!=attrs[0][key] for a in attrs):
            raise ValueError("Fixed coarse anchor requires the same physical quantity, units, cell average, and time meaning")
    if attrs[0]["spatial_semantics"]!="cell_mean":
        raise ValueError("Fixed coarse anchor accepts genuine measured cell means, not station points or cell totals")
    from ..spatial.regridding import uses_unverified_centre_support
    if any(uses_unverified_centre_support(d,variable) for d in (root,reference,src)):
        raise ValueError("Unverified centre estimates cannot be treated as the original coarse area support")
    bn,bd=_clock(src,variable)
    rn,rb=_clock(reference,variable)
    _,og=_clock(root,variable)
    if not (np.array_equal(bd,og) and np.array_equal(rb,og)
            and np.array_equal(src.time,root.time) and np.array_equal(reference.time,root.time)):
        raise ValueError("Fixed coarse anchor requires identical actual UTC times and interval endpoints")
    cutoff=pd.Timestamp(bundle.history[-1].parameters.get("training_end"))
    if pd.isna(cutoff) or cutoff>=pd.Timestamp(bd[0,0]):
        raise ValueError("Fixed coarse anchor requires the real affine fit to precede all tested intervals")
    fine=src.copy(deep=False)
    for axis,selected in (("lat",context.target_lat),("lon",context.target_lon)):
        name,fe=_edges(target,axis)
        _,ae=_edges(root,axis)
        _,re=_edges(reference,axis)
        if (not np.array_equal(root[axis],reference[axis]) or not np.allclose(ae,re,rtol=0,atol=1.e-10)
                or not np.array_equal(src[axis],target[axis]) or not np.array_equal(selected,target[axis])
                or root.sizes[axis]>=src.sizes[axis]
                or not np.allclose(fe[[0,-1]],ae[[0,-1]],rtol=0,atol=1.e-10)):
            raise ValueError("Fixed coarse anchor needs exactly the original verified coarse/fine footprints, without missing or extra coverage")
        # Attach only geometry supplied upstream; never infer fine widths from size or inherited coarse attrs.
        stale=src[axis].attrs.get("bounds") or src[axis].encoding.get("bounds")
        if stale and stale in src and not np.allclose(_edges(src,axis)[1],fe,rtol=0,atol=1.e-10):
            raise ValueError("Fine candidate carries conflicting previously declared cell geometry")
        fine[axis]=target[axis]
        fine[name]=target[name]
        fine[axis].attrs={**fine[axis].attrs,"bounds":name}
        fine[axis].encoding={k:v for k,v in fine[axis].encoding.items() if k!="bounds"}

    def local(i):
        def select(ds,key):
            q=ds.isel(time=i,drop=False).copy(deep=False)
            q.time.attrs={**q.time.attrs,"bounds":key}
            return q
        params={k:v for k,v in p.items() if k not in {OPTION,ANCHOR,"coarse_reference"}}
        params["coarse_reference"]=select(reference,rn)
        return replace(context,sources=(EcoDataBundle(select(fine,bn),bundle.history),),parameters=params)

    return fine,bn,local
