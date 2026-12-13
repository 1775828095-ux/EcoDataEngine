"""Use a second, independent in-domain geometry for a live native-nearest edge."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .dag import DAGError
from .metpy_centre_handoff import _axes, _checked_clock, _geometry
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .raster_bilinear_mean_target import ROLE as BILINEAR_TARGET
from .raster_reconstruction_task import _utc_declared

A="spatial.nearest"
NEAREST_TARGET="raster_nearest_target_grid"
ROLES={"raster_task.spatial.nearest":NEAREST_TARGET,"raster_task.spatial.bilinear":BILINEAR_TARGET}
MODEL_ROLES=frozenset({"forecast","simulation","model_estimate"})


def bind(context, algorithm, parent):
    role=ROLES[algorithm]
    terminal=context.parameters.get(role)
    if terminal is None:
        return context,None
    if parent.get("algorithm")!=A:
        raise SchemaError("Scoped second-stage geometry requires actual live native nearest, not an imported raster")
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    middle=_geometry(context.parameters.get("target_grid"),"Independent first nearest grid")
    target=_geometry(terminal,"Independent second raster grid")
    if (f is None or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"}
            or f.dtype.kind not in "iuf" or not np.isfinite(f).all()
            or f.attrs.get("spatial_semantics")!="grid_estimate" or ds.attrs.get("crs")!="EPSG:4326"
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODEL_ROLES
            or not _identity(ds) or _protected(ds.attrs,f.attrs,f.time.attrs)
            or any(ds[k].dims or np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in ds)
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or f.time.ndim or f.time.dtype.kind!="M" or np.isnat(f.time.values) or not _utc_declared(ds,f)
            or not bundle.history or bundle.history[-1].method!="spatial.regrid.nearest"
            or bundle.history[-1].parameters.get("method")!="nearest"
            or context.observations is not None or context.auxiliaries or context.parameters.get("paired_target")
            or context.parameters.get("target_spatial_semantics") in {"cell_mean","flux"}
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Scoped raster needs actual complete modeled nearest centres, not observations or destination area support")
    if len({_identity(x) for x in (ds,middle,target)})!=3:
        raise SchemaError("Scoped raster needs three distinct geometry identities")
    t=f.time
    bounds=t.attrs.get("bounds") or t.encoding.get("bounds")
    if f.attrs.get("temporal_semantics") in {"interval_mean","mean"}:
        interval=ds.get(bounds) if bounds else None
        if (interval is None or interval.shape!=(2,) or interval.dtype.kind!="M"
                or not interval.values[0]<interval.values[1] or not interval.values[0]<=t.values<=interval.values[1]):
            raise SchemaError("Scoped raster needs A's exact original UTC interval bounds")
    elif f.attrs.get("temporal_semantics")!="instantaneous" or bounds:
        raise SchemaError("Scoped raster needs an instantaneous value or a labelled actual UTC mean")
    for g in (middle,target):
        _checked_clock(g,f)
    current,mid,end=_axes(ds),_axes(middle),_axes(target)
    if not all(np.array_equal(x,m) for x,m in zip(current,mid)):
        raise SchemaError("First geometry must match the actual live nearest field labels")
    if any(q[0]<s[0] or q[-1]>s[-1] for s,q in zip(current,end)):
        raise SchemaError("Second raster target is outside the actual nearest-centre domain; no edge extension")
    if all(np.isin(q,s).all() for s,q in zip(current,end)):
        reason="The live nearest field already has every exact requested centre; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
                no_operation=dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,reason=reason,
                    reason_code="EXACT_NATIVE_NEAREST_CENTRES_ALREADY_AVAILABLE",preserved_source_index=0)))
    return replace(context,target_lat=tuple(end[0]),target_lon=tuple(end[1]),
                   parameters={**context.parameters,"target_grid":target}),(end,t,bounds,role)


def finish(context,result,proof):
    (lat,lon),t,bounds,role=proof
    ds=result.data.dataset
    f=ds[context.variable]
    native=context.sources[0].dataset
    if (f.dims!=("lat","lon") or not np.array_equal(f.lat,lat) or not np.array_equal(f.lon,lon)
            or "time" not in f.coords or not f.time.equals(t)
            or bounds and (bounds not in ds or not ds[bounds].equals(native[bounds]))
            or not np.isfinite(f).all() or result.report.get("boundary_extended_pixels")!=0):
        raise SchemaError("Second raster must preserve actual destination centres, unchanged UTC and no extrapolation")
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
              spatial_support_basis="second in-domain raster operation on live native nearest model centres; not areal")
    ds.attrs.update(tags,algorithm_id=result.algorithm_id)
    f.attrs.update(tags)
    report={**result.report,"used_actual_nearest_centres":True,
            "destination_area_statistic_verified":False,"target_geometry_source":role}
    record=TransformRecord(result.algorithm_id,report,int(native[context.variable].size),int(f.size))
    return replace(result,data=replace(result.data,history=context.sources[0].history+(record,)),report=report)
