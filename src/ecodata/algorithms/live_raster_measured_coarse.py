"""Verified centre/statistic/QC priors affect estimates, not independent area anchors."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import uses_unverified_centre_support
from .measured_area_centre_prior import _area_op, _geometry
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges
from .workflow_station_ports import MEASURED

B="raster_task.coarse_consistency"
SPIKE="quality.robust_spike_mask"
EXTREMES={"spatial.xarray_max":"max","spatial.xarray_min":"min"}
CENTRES={"spatial.regrid.nearest","spatial.regrid.bilinear","raster_task.pchip"}
PRODUCERS={SPIKE,*EXTREMES,*CENTRES}
MODEL={"simulation","forecast","model","model_estimate"}
STAGE="_compiled_raster_measurement_prior_stage"
LIVE="_actual_raster_measured_coarse_prior"
RECEIPT="live_raster_measured_coarse_prior_receipt"
MASK="coarse_projection_used_as_numeric_prior"


def compile_stages(records,context):
    if not isinstance(context.parameters.get("target_grid"),xr.Dataset) or "coarse_reference" not in context.parameters:
        return {}
    active=[(k,r) for k,r in records.items() if r["operation"]!="source"]
    if len(active)!=2:
        return {}
    for b,row in active:
        if row["operation"]!=B or len(row["parents"])!=1:
            continue
        a,=row["parents"]
        producer=records[a]
        if (producer["operation"] in PRODUCERS and len(producer["parents"])==1
                and records[producer["parents"][0]]["operation"]=="source"):
            return {a:("prior",producer["operation"]), b:("solve",producer["operation"])}
    return {}


def _safe(ds,f):
    return (f is not None and f.dims==("lat","lon") and ds.attrs.get("crs")=="EPSG:4326"
        and bool(_identity(ds)) and not _protected(ds.attrs,f.attrs)
        and "time" in f.coords and not f.time.dims and f.time.dtype.kind=="M"
        and not np.isnat(f.time.values) and _utc_declared(ds,f)
        and f.attrs.get("temporal_semantics")=="instantaneous" and not (
            f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds.variables))
        and all(f.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
        and min(f.shape)>=2)


def _known_edges(ds):
    for ax in ("lat","lon"):
        n=ds[ax].attrs.get("bounds") or ds[ax].encoding.get("bounds")
        if not n or n not in ds:
            raise SchemaError("Coarse projection requires actual original numerical cell edges")
        yield grid_edges(ds,ax)


def _all_edges_match(existing, required):
    """Every required edge has a real existing neighbour within the absolute tolerance.

    Both axes come from increasing grid edges. The insertion point and the
    immediately preceding edge are the closest candidates on either side.
    A boundary outside the range still has to meet the same absolute tolerance.
    """
    if not existing.size:
        return not required.size
    slots = np.searchsorted(existing, required)
    left = existing[np.maximum(slots - 1, 0)]
    right = existing[np.minimum(slots, existing.size - 1)]
    return bool(np.all(np.isclose(required, left, atol=1e-9, rtol=0)
                       | np.isclose(required, right, atol=1e-9, rtol=0)))


def _scope(context):
    v=context.variable
    fine=_geometry(context.parameters.get("target_grid"),"Approved fine",4096)
    coarse=context.parameters.get("coarse_reference")
    f=coarse.get(v) if isinstance(coarse,xr.Dataset) else None
    # Absolute temperature in kelvins has a physical zero, unlike Celsius
    # or a display name "temperature". Other quantities need explicit policy.
    physical_nonnegative=(context.model_constraints.get("nonnegative") is True or
        f is not None and context.model_constraints.get("nonnegative") is not False
        and f.attrs.get("physical_variable")=="air_temperature" and f.attrs.get("units")=="K")
    if (f is None or not _safe(coarse,f) or not np.isfinite(f).all() or bool((f<0).any())
            or coarse.attrs.get("source_role") not in MEASURED
            or f.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("cell_methods")!="area: mean"
            or uses_unverified_centre_support(coarse,v)
            or _identity(fine)==_identity(coarse)
            or f.size>=fine.lat.size*fine.lon.size or not physical_nonnegative):
        raise SchemaError("Coarse projection requires independent original measured coarse cell means and the declared nonnegative physical quantity")
    for a,b in zip(_known_edges(fine),_known_edges(coarse)):
        if (not np.allclose(a[[0,-1]],b[[0,-1]],atol=1e-9,rtol=0)
                or not _all_edges_match(a,b)):
            raise SchemaError("Fine geometry must exactly partition independent measured coarse footprints")
    if any(t is None or not np.array_equal(t,fine[ax]) for ax,t in (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("Fine geometry must be the exact whole executable target lattice")
    return fine,coarse,f


def _same_support(ds,f,coarse_field):
    if (not _safe(ds,f) or f.time.values!=coarse_field.time.values
            or any(f.attrs[k]!=coarse_field.attrs[k] for k in ("units","physical_variable","physical_definition"))):
        raise SchemaError("Raster prior and independent measured areas require the same physical quantity, units and actual UTC")


def _raw(context,method,fine,coarse,anchor):
    source,=context.sources
    ds=source.dataset
    f=ds.get(context.variable)
    _same_support(ds,f,anchor)
    if (source.history or context.auxiliaries or context.observations is not None or context.validation_reference is not None
            or ds.attrs.get("source_role") not in MODEL or f.attrs.get("source_role",ds.attrs["source_role"]) not in MODEL
            or f.size>65536 or np.isinf(f).any() or bool((f.values[np.isfinite(f)]<0).any())
            or method!=SPIKE and not np.isfinite(f).all()
            or _identity(ds) in {_identity(fine),_identity(coarse)}
            or any(not np.all(np.diff(ds[ax])>0) for ax in ("lat","lon"))):
        raise SchemaError("Raster prior requires actual original unscored distinct modeled values")
    if method==SPIKE or method in EXTREMES:
        if f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("cell_methods")!="area: mean" or uses_unverified_centre_support(ds,context.variable):
            raise SchemaError("A masked/extreme prior must use actual original cell means, not unverified point samples")
        e,g=tuple(_known_edges(ds)),tuple(_known_edges(fine))
        if method==SPIKE and any(not np.array_equal(a,b) for a,b in zip(e,g)):
            raise SchemaError("Spike quarantine keeps actual original fine-cell geometry")
        if method in EXTREMES and any(not _all_edges_match(a,b) for a,b in zip(e,g)):
            raise SchemaError("Extrema require complete original bins with verified real edges")
    else:
        if f.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate"} or any(
                not float(ds[ax][0])<float(fine[ax][0]) or not float(fine[ax][-1])<float(ds[ax][-1]) for ax in ("lat","lon")):
            raise SchemaError("Centre interpolation must stay strictly inside the authentic source lattice, without extrapolation")
    return f


def prepare(context,stage,metadata):
    phase,method=stage
    p=dict(context.parameters);p.pop(LIVE,None)
    fine,coarse,anchor=_scope(context)
    if phase=="prior":
        _raw(context,method,fine,coarse,anchor)
    else:
        source,=context.sources
        proof=(metadata.get("report") or {}).get(RECEIPT)
        f=source.dataset.get(context.variable)
        _same_support(source.dataset,f,anchor)
        if (metadata.get("algorithm")!=method or not isinstance(proof,dict)
                or proof.get("method")!=method or proof.get("coarse")!=_identity(coarse)
                or proof.get("geometry")!=_identity(fine) or proof.get("origin")!=_identity(source.dataset)
                or not source.history or source.history[-1].method!=method
                or source.history[-1].parameters.get(RECEIPT)!=proof
                or proof.get("epoch")!=str(f.time.values)
                or any(not np.array_equal(f[ax],fine[ax]) for ax in ("lat","lon"))):
            raise SchemaError("Coarse projection requires the actual live original raster prior, not detached or relabelled pixels")
        p[LIVE]=proof
    return replace(context,parameters=p)


def finish_prior(context,result,stage):
    phase,method=stage
    if phase!="prior":
        return result
    fine,coarse,anchor=_scope(context)
    original=_raw(context,method,fine,coarse,anchor)
    ds=result.data.dataset
    f=ds[context.variable]
    _same_support(ds,f,anchor)
    if (any(not np.array_equal(f[ax],fine[ax]) for ax in ("lat","lon"))
            or _identity(ds)!=_identity(context.sources[0].dataset)):
        raise SchemaError("A must return its original live prior on the actual approved target cells")
    report=dict(result.report)
    proof=dict(method=method,origin=_identity(ds),coarse=_identity(coarse),geometry=_identity(fine),epoch=str(f.time.values))
    if method==SPIKE:
        usable=np.isfinite(f.values)
        valid_before=np.isfinite(original.values)
        removed=valid_before&~usable
        if (report.get("clip_mode")!="nan" or not removed.any() or int(removed.sum())!=report.get("quarantined")
                or not np.all(~usable[~valid_before]) or not np.array_equal(f.values[usable],original.values[usable])
                or np.any((_area_op(fine,coarse)>0)@(~usable).ravel().astype(int)>1)):
            raise SchemaError("Masked area solve needs real original retained pixels, actual quarantine and at most one unobserved cell per coarse mean")
        proof.update(quarantined=int(removed.sum()),already_missing=int((~valid_before).sum()),
                     retained_mask=sha256(usable.tobytes()).hexdigest())
    else:
        if not np.isfinite(f).all() or bool((f<0).any()):
            raise SchemaError("Live raster prior is incomplete or out of its nonnegative physical range")
        if method in EXTREMES:
            statistic=EXTREMES[method]
            if (f.attrs.get("spatial_semantics")!=f"cell_{statistic}" or f.attrs.get("spatial_statistic")!=statistic
                    or report.get(f"actual_destination_{statistic}imum_bounds_preserved") is not True
                    or any(not np.array_equal(a,b) for a,b in zip(_known_edges(ds),_known_edges(fine)))):
                raise SchemaError("Coarse projection needs the actual verified statistic of complete original bins, not an area mean")
        elif f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}:
            raise SchemaError("Moved raster centres must remain estimates, never original areal measurements")
        if method=="raster_task.pchip" and report.get("observed_shape_only") is not True:
            raise SchemaError("PCHIP prior may not extrapolate or extend any target centre")
    report[RECEIPT]=proof
    h=result.data.history
    if h and h[-1].method==result.algorithm_id:
        h=(*h[:-1],replace(h[-1],parameters={**h[-1].parameters,**report}))
    else:
        h=(*h,TransformRecord(result.algorithm_id,report,original.size,f.size))
    return replace(result,data=EcoDataBundle(ds,h),report=report)


def runtime(context):
    proof=context.parameters.get(LIVE)
    if proof is None:
        return None
    source,=context.sources
    if (not source.history or source.history[-1].method!=proof.get("method")
            or source.history[-1].parameters.get(RECEIPT)!=proof):
        raise SchemaError("Numerical coarse prior requires actual live raster history")
    if proof["method"]==SPIKE:
        f=source.dataset[context.variable].transpose("lat","lon")
        mask=np.isfinite(f.values)
        if sha256(mask.tobytes()).hexdigest()!=proof.get("retained_mask"):
            raise SchemaError("Quarantine mask no longer matches actual retained original cells")
    return proof
