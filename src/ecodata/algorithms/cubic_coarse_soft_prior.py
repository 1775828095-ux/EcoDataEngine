"""Resampled centre values are the numerical initial guess, not measured areas."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights
from .workflow_station_ports import MEASURED

A="raster_task.spatial.xarray_cubic"
METPY="raster_task.station.metpy_linear"
BILINEAR="raster_task.spatial.bilinear"
CORE_BILINEAR="spatial.bilinear"
NEAREST="raster_task.spatial.nearest"
RESIDUAL="fusion.residual"
MEDIAN="spatial.xarray_median"
LIVE_CENTRES={A,METPY,BILINEAR,RESIDUAL,MEDIAN,CORE_BILINEAR,NEAREST}
KEY="_actual_cubic_coarse_projection_parent_report"


def verified(context):
    proof=context.parameters.get(KEY)
    if proof is None:
        return False
    fine=context.sources[0].dataset
    v=context.variable
    f=fine.get(v)
    coarse=context.parameters.get("coarse_reference")
    field=coarse.get(v) if isinstance(coarse,xr.Dataset) else None
    target=context.parameters.get("target_grid")
    method=proof.get("actual_center_method",A) if isinstance(proof,dict) else None
    special_residual=method==RESIDUAL
    median=method==MEDIAN
    if (method not in LIVE_CENTRES or (not special_residual and not median and (
            proof.get("boundary_extended_pixels")!=0
            or proof.get("destination_area_statistic_verified") is not False
            or proof.get("source_spatial_support")!="cell_mean"))
            or f is None or f.dims!=("lat","lon")
            or f.attrs.get("spatial_semantics")!=("cell_median" if median else "grid_estimate")
            or (median and (proof.get("actual_destination_median_bounds_preserved") is not True
                            or f.attrs.get("spatial_statistic")!="median"))
            or not special_residual and not median and f.attrs.get("spatial_statistic")!="interpolated_mean"
            or fine.attrs.get("source_role") not in {"model_estimate","model","forecast","simulation"}
            or not np.isfinite(f).all() or f.size>4096 or _protected(fine.attrs,f.attrs)
            or "time" not in f.coords or f.time.ndim or f.time.dtype.kind!="M" or not _utc_declared(fine,f)
            or field is None or _protected(coarse.attrs,field.attrs)
            or coarse.attrs.get("source_role") not in MEASURED
            or field.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or field.attrs.get("spatial_semantics")!="cell_mean"
            or not f.attrs.get("temporal_semantics") or field.attrs.get("temporal_semantics")!=f.attrs["temporal_semantics"]
            or f.attrs.get("physical_definition")!=field.attrs.get("physical_definition")
            or not isinstance(target,xr.Dataset) or _protected(target.attrs)
            or "time" in target.coords or set(target.coords)-{"lat","lon","edges","bounds","bnds"}
            or any(d.attrs.get("crs")!="EPSG:4326" for d in (fine,target,coarse))):
        raise SchemaError("Coarse projection needs live in-domain modeled centres, approved fine geometry, and original measured coarse cell means")
    ids=tuple(_identity(d) for d in (fine,target,coarse))
    if not all(ids) or len(set(ids))!=3:
        raise SchemaError("Centre projection needs distinct model, geometry and original measured coarse sources")
    if special_residual:
        from hashlib import sha256
        from .gp_scoped_residual_parent import KEY as COHORT
        before=proof.get(COHORT) or {}
        original=fine.get("background_value")
        correction=fine.get("residual_correction")
        if (not proof.get("background_parent_used") or not proof.get("measured_observation_parent_used")
                or proof.get("observation_epochs")!=1 or proof.get("actual_residual_interpolation")!="linear"
                or proof.get("actual_residual_outside_hull")!="nan"
                or before.get("epoch")!=str(f.time.values) or not before.get("source_fingerprint")
                or len(before.get("station_keys",()))<3
                or before["source_fingerprint"] in {sha256(k.encode()).hexdigest() for k in ids}
                or original is None or original.dims!=f.dims or original.attrs.get("spatial_semantics")!="cell_mean"
                or correction is None or correction.dims!=f.dims or not np.isfinite(correction).all()
                or not np.array_equal(f.values,(original+correction).values)):
            raise SchemaError("Coarse projection needs live in-hull measured residual centres with distinct original station and measured area sources")
    names=set()
    for axis in ("lat","lon"):
        if any(axis not in d.coords for d in (fine,target,coarse)) or not np.array_equal(fine[axis],target[axis]):
            raise SchemaError("Centre prior and fine geometry must have the same real target centres")
        a=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
        b=coarse[axis].attrs.get("bounds") or coarse[axis].encoding.get("bounds")
        if not a or a not in target or not b or b not in coarse:
            raise SchemaError("Coarse projection needs actual recorded cell edges on both lattices")
        names.add(a)
        x,y=grid_edges(target,axis),grid_edges(coarse,axis)
        if median and not np.array_equal(grid_edges(fine,axis),x):
            raise SchemaError("Actual source-cell median bins cannot be reassigned to different area edges")
        if (not np.allclose([x[0],x[-1]],[y[0],y[-1]],atol=1e-10,rtol=0)
                or not np.allclose(np.asarray(overlap_weights(x,y,axis=="lat").sum(axis=1)),1,atol=1e-12,rtol=0)):
            raise SchemaError("Actual approved fine cells must cover original coarse areas exactly")
    if set(target.data_vars)!=names:
        raise SchemaError("Projected target describes area geometry only, no second numerical field")
    return True
