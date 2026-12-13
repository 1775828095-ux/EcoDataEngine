"""Verified mean of modeled raster centre samples, never measured area values."""
from dataclasses import replace

import numpy as np
from scipy.spatial import Delaunay, QhullError
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .dag import DAGError
from .metpy_centre_handoff import _axes, _checked_clock, _geometry
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared, edges

A="bridge.points_to_grid"
B="spatial.xarray_mean"
ROOT_KEY="_trusted_original_point_grid_mean_root"
STAGE_KEY="_compiled_independent_point_mean_producer"


def _scope(raw, original, target):
    return (raw is not None and raw.dims==("point",) and raw.attrs.get("spatial_semantics")=="point"
            and original.attrs.get("source_role") in {"measured","observation","original_measurement"}
            and isinstance(target,xr.Dataset) and ("time" in raw.coords or "time" in target.coords)
            and not any(k in {"z","vertical","level","pressure","plev"}
                        or v.attrs.get("standard_name")=="air_pressure" for k,v in raw.coords.items()))


def mark_producer(context,result):
    """A centre prediction stays modeled even when B correctly takes a no-op."""
    original=context.sources[0].dataset
    if not _scope(original.get(context.variable),original,context.parameters.get("target_grid")):
        return result
    ds=result.data.dataset
    f=ds[context.variable]
    if f.attrs.get("spatial_semantics")!="grid_estimate":
        return result
    roles=dict(source_role="model_estimate", ecodata_resource_provenance="model_estimate",
               areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               spatial_support_basis="interpolated numerical point samples; not measured cells")
    ds.attrs.update(roles)
    f.attrs.update(roles)
    return replace(result,report={**result.report,"point_gridding_centre_values_not_measured_cells":True})


def bind(context, original, parent):
    """Only the actual executor can identify this direct original measured root."""
    if original is None or parent.get("algorithm")!=A:
        return context,None
    b=context.sources[0]
    output=b.dataset
    f=output.get(context.variable)
    raw=original.get(context.variable)
    target=context.parameters.get("target_grid")
    if not _scope(raw,original,target):
        return context,None  # unchanged generic route, not the checked physical point scope
    initial_meta=parent.get("report") or {}
    record=b.history[-1] if b.history else None
    if (f is None or record is None or record.method!=A or record.parameters.get("method")!="linear"
            or initial_meta.get("method")!="linear" or initial_meta.get("shape")!=list(f.shape)
            or initial_meta.get("point_gridding_centre_values_not_measured_cells") is not True
            or f.attrs.get("source_role")!="model_estimate"
            or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"}
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or original.attrs.get("crs")!="EPSG:4326" or output.attrs.get("crs")!="EPSG:4326"
            or not _identity(original) or _identity(output)!=_identity(original)
            or _protected(original.attrs,raw.attrs,output.attrs,f.attrs) or context.auxiliaries
            or any(np.isin(np.char.lower(np.char.strip(original[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in original)
            or ("qc_flag" in original and not np.isin(original.qc_flag.values,("VALID","FUSED_VALID")).all())
            or context.observations is not None or context.parameters.get("ape_complete_cells")
            or context.parameters.get("target_spatial_semantics") in {"cell_mean","flux"}
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}
            or f.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in original or "time_bounds" in output
            or "time" not in raw.coords or raw.time.ndim or raw.time.dtype.kind!="M" or np.isnat(raw.time.values)
            or f.time.ndim or f.time.values!=raw.time.values or not _utc_declared(original,raw) or not _utc_declared(output,f)
            or not all(raw.attrs.get(k) and raw.attrs[k]==f.attrs.get(k) for k in ("physical_variable","units"))
            or not (3<=raw.size<=4096 and 4<=f.size<=16_384)
            or not np.isfinite(raw).all() or not np.isfinite(f).all()):
        raise SchemaError("Measured point-to-mean needs actual complete UTC point gridding, not a true area statistic or relabelled support")
    dst=_geometry(target,"Independent point-sample-mean bin geometry")
    _checked_clock(dst,f)
    if _identity(dst)==_identity(original):
        raise SchemaError("Point-sample mean needs independent non-protected reporting geometry")
    source,coarse=_axes(output),_axes(dst)
    if any(ax not in raw.coords or raw[ax].dims!=("point",)
           or raw[ax].dtype.kind not in "fiu" or not np.isfinite(raw[ax]).all()
           or np.max(np.abs(raw[ax].values))>lim for ax,lim in (("lat",90),("lon",180))):
        raise SchemaError("Point-sample mean requires finite paired geographic observations")
    cloud=np.column_stack([raw.lon,raw.lat])
    if len(np.unique(cloud,axis=0))!=len(cloud):
        raise SchemaError("Point-sample mean needs unique real measured locations")
    y,x=np.meshgrid(*source,indexing="ij")
    try:
        hull=Delaunay(cloud)
    except QhullError as exc:
        raise SchemaError("Point-sample mean needs a real non-collinear measured footprint") from exc
    if (hull.find_simplex(np.column_stack([x.ravel(),y.ravel()]))<0).any():
        raise SchemaError("Point-sample mean cannot use fabricated estimates outside the actual measured hull")
    if all(np.array_equal(s,t) for s,t in zip(source,coarse)):
        reason="The actual modeled grid already has all requested sample centres; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
            no_operation=dict(reason=reason,status="SKIPPED_NO_NEW_INFORMATION",executed=False,
                              reason_code="EXACT_POINT_SAMPLE_MEAN_CENTRES",preserved_source_index=0)))
    labels=[]
    for before,after in zip(source,coarse):
        ge=edges(after); native=edges(before)
        if ge[0]<native[0]-1.e-9 or ge[-1]>native[-1]+1.e-9 or len(after)>=len(before):
            raise SchemaError("Point-sample mean needs genuinely coarser bins inside the actual estimated centre support")
        selection=np.digitize(before,ge,right=False)-1
        if any(not np.any(selection==index) for index in range(len(after))):
            raise SchemaError("Point-sample mean cannot fabricate empty centre bins")
        labels.append(selection)
    clean=dst.drop_vars("time") if "time" in dst.coords else dst
    return replace(context,parameters={**context.parameters,"target_grid":clean}),(coarse,*labels)


def finish(context,result,plan):
    if plan is None:
        return result
    (y,x),ys,xs=plan
    ds=result.data.dataset; field=ds[context.variable]
    original=context.sources[0].dataset[context.variable]
    values=np.asarray([[original.values[np.ix_(ys==j,xs==k)].mean() for k in range(len(x))]
                       for j in range(len(y))])
    if (field.dims!=("lat","lon") or not np.array_equal(field.lat,y) or not np.array_equal(field.lon,x)
            or "time" not in field.coords or not field.time.equals(original.time)
            or not np.allclose(field.values,values,rtol=0,atol=1.0e-10)):
        raise SchemaError("Point-sample mean does not match independent arithmetic on actual producer centres")
    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                 ecodata_resource_provenance="model_estimate",spatial_statistic="sample_mean",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis="mean of actually interpolated centres; not a measured destination footprint")
    ds.attrs.update(support)
    field.attrs.update(support)
    return replace(result,report={**result.report,"verified_actual_point_grid_centre_mean":True,
                                 "destination_area_statistic_verified":False,"used_modeled_centres_not_observations":True})
