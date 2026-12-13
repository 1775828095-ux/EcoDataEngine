"""Two same-UTC geometry stages for a verified mean-centres→raster bilinear edge."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .dag import DAGError
from .metpy_centre_handoff import _axes, _checked_clock, _geometry
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .raster_reconstruction_task import _utc_declared

A="spatial.xarray_mean"
B="raster_task.spatial.bilinear"
ROLE="raster_bilinear_target_grid"


def bind(context,parent):
    terminal=context.parameters.get(ROLE)
    if terminal is None:
        return context,None
    if parent.get("algorithm")!=A:
        raise SchemaError("Scoped bilinear target requires the actual live mean producer, not a saved raster")
    bundle,=context.sources
    source=bundle.dataset
    field=source.get(context.variable)
    stage=_geometry(context.parameters.get("target_grid"),"Independent A mean grid")
    target=_geometry(terminal,"Independent B bilinear grid")
    model_roles={"forecast","simulation","model_estimate"}
    actual_report=parent.get("report") or {}
    if (field is None or field.dims!=("lat","lon") or set(field.coords)!={"lat","lon","time"}
            or field.dtype.kind not in "iuf" or not np.isfinite(field).all()
            or source.attrs.get("crs")!="EPSG:4326" or not _identity(source) or _protected(source.attrs,field.attrs,field.time.attrs)
            or not all(field.attrs.get(k) for k in ("physical_variable","units"))
            or field.attrs.get("spatial_semantics")!="grid_estimate"
            or field.attrs.get("source_role",source.attrs.get("source_role")) not in model_roles
            or field.time.ndim or field.time.dtype.kind!="M" or np.isnat(field.time.values) or not _utc_declared(source,field)
            or any(source[k].dims!=() or np.isin(np.char.lower(np.char.strip(source[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in source)
            or actual_report.get("method")!="mean" or not bundle.history or bundle.history[-1].method!=A
            or bundle.history[-1].parameters.get("method")!="mean"
            or context.observations is not None or context.auxiliaries or context.parameters.get("paired_target")
            or context.parameters.get("target_spatial_semantics") in {"cell_mean","flux"}
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Scoped bilinear needs actual complete located modeled mean centres, not observations or destination area support")
    if len({_identity(obj) for obj in (source,stage,target)})!=3:
        raise SchemaError("Scoped bilinear needs different verified source, mean and terminal geometry identities")
    clock=field.time
    bounds=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    if field.attrs.get("temporal_semantics") in {"interval_mean","mean"}:
        time_bounds=source.get(bounds) if bounds else None
        if (time_bounds is None or time_bounds.shape!=(2,) or time_bounds.dtype.kind!="M"
                or not time_bounds.values[0]<=clock.values<=time_bounds.values[1]
                or not time_bounds.values[0]<time_bounds.values[1]):
            raise SchemaError("Scoped bilinear needs the actual original UTC interval")
    elif field.attrs.get("temporal_semantics")!="instantaneous" or bounds:
        raise SchemaError("Scoped bilinear cannot invent another temporal meaning")
    for obj in stage,target:
        _checked_clock(obj,field)
    raw,mid,dst=_axes(source),_axes(stage),_axes(target)
    if any(not np.array_equal(r,g) for r,g in zip(raw,mid)):
        raise SchemaError("Scoped bilinear did not receive the actual approved numerical mean lattice")
    if any(q[0]<s[0] or q[-1]>s[-1] for s,q in zip(raw,dst)):
        raise SchemaError("Scoped bilinear cannot extrapolate outside the actual upstream mean footprint")
    if all(np.isin(q,s).all() for s,q in zip(raw,dst)):
        reason="The actual upstream mean already has every exact requested centre; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
            no_operation=dict(reason=reason,status="SKIPPED_NO_NEW_INFORMATION",executed=False,
                       reason_code="EXACT_MEAN_CENTRES_BEFORE_BILINEAR",preserved_source_index=0)))
    return replace(context,target_lat=tuple(dst[0]),target_lon=tuple(dst[1]),
                   parameters={**context.parameters,"target_grid":target}),(dst,clock,bounds)


def finish(context, result, proof):
    (lat,lon),clock,bounds=proof
    ds=result.data.dataset
    output=ds[context.variable]
    parent=context.sources[0].dataset
    if (output.dims!=("lat","lon") or not np.array_equal(output.lat,lat) or not np.array_equal(output.lon,lon)
            or "time" not in output.coords or not output.time.equals(clock)
            or bounds and (bounds not in ds or not ds[bounds].equals(parent[bounds]))
            or not np.isfinite(output).all() or result.report.get("boundary_extended_pixels")!=0):
        raise SchemaError("Scoped bilinear must return actual geometry with unchanged UTC, interval, and no extrapolation")
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
              spatial_support_basis="bilinear values interpolated from actual model mean centre samples")
    ds.attrs.update(tags)
    output.attrs.update(tags)
    return replace(result,report={**result.report,"used_actual_mean_centres":True,"destination_area_statistic_verified":False,
                                  "target_geometry_source":"explicit_scoped_raster_bilinear_target_grid"})
