"""One genuine MetPy pressure surface can use the regular 2-D median kernel."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .pressure_plane import selected_metpy_pressure
from .raster_reconstruction_task import grid_edges

A="vertical.metpy"
B="spatial.median_filter"


def prepare(context,parent):
    if parent.get("algorithm")!=A:
        return context,None
    source,=context.sources
    raw=source.dataset
    field=raw.get(context.variable)
    stages=source.history
    report=parent.get("report") or {}
    if (field is None or not _identity(raw) or raw.attrs.get("crs")!="EPSG:4326"
            or raw.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or field.attrs.get("source_role",raw.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or _protected(raw.attrs,field.attrs,*(val.attrs for val in field.coords.values()))
            or any(np.isin(np.char.lower(np.char.strip(raw[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in raw)
            or not field.attrs.get("units") or not field.attrs.get("physical_variable")
            or field.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean","point_estimate"}
            or field.dtype.kind not in "iuf" or field.size>131072 or not np.isfinite(field).all()
            or not stages or stages[-1].method!=A or report.get("backend")!="MetPy"
            or context.observations is not None or context.auxiliaries):
        raise SchemaError("Spatial median needs the actual live MetPy model pressure result, without held or measured data")
    # Verify MetPy execution history, exactly one declared pressure and scalar UTC.
    local,p=selected_metpy_pressure(context)
    out=local.sources[0].dataset
    f=out[context.variable]
    if (p is None or report.get("target_levels")!=[float(p.item())]
            or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time",p.name}
            or min(f.shape)<3):
        raise SchemaError("Spatial median needs exactly one actual MetPy pressure on a single UTC 2-D plane")
    for ax,limit in (("lat",90),("lon",180)):
        bound=grid_edges(out,ax)
        original=f[ax].values
        if np.any(abs(bound)>limit) or not np.allclose(np.diff(original),np.diff(original)[0],rtol=1e-6,atol=1e-10):
            raise SchemaError("Selected pressure median requires the original regular WGS84 lattice")
        requested=context.target_lat if ax=="lat" else context.target_lon
        if requested is not None and not np.array_equal(requested,original):
            raise SchemaError("Selected pressure median cannot silently remap the physical horizontal plane")
    clock=f.time
    n=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    semantics=f.attrs.get("temporal_semantics")
    if semantics in {"interval_mean","mean"}:
        bounds=out.get(n) if n else None
        if (bounds is None or bounds.shape!=(2,) or bounds.dtype.kind!="M"
                or not bounds.values[0]<bounds.values[1] or not bounds.values[0]<=clock.values<=bounds.values[1]):
            raise SchemaError("Selected pressure median requires the actual original UTC interval")
    elif semantics!="instantaneous" or n:
        raise SchemaError("Selected pressure median requires one documented instantaneous UTC or its actual interval")
    keep={context.variable,n}|{f[axis].attrs.get("bounds") or f[axis].encoding.get("bounds") for axis in ("lat","lon")}
    removed=sorted(set(out.data_vars)-keep)
    # Same-plane sidecars are not the covariance or uncertainty of the filtered field.
    if removed:
        out=out.drop_vars(removed)
        local=replace(local,sources=(replace(source,dataset=out),))
    return local,(p,clock,n,removed)


def finish(context,result,proof):
    p,t,bounds,removed=proof
    ds=result.data.dataset
    f=ds[context.variable]
    source=context.sources[0]
    if (f.dims!=("lat","lon") or p.name not in f.coords or not f[p.name].identical(p)
            or "time" not in f.coords or not f.time.identical(t)
            or bounds and (bounds not in ds or not ds[bounds].identical(source.dataset[bounds]))):
        raise SchemaError("Filtered pressure output changed its physical pressure or UTC labels")
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
              spatial_support_basis="local 3x3 sample median of the actual selected pressure plane")
    ds.attrs.update(tags,algorithm_id=B);f.attrs.update(tags)
    report={**result.report,
        "selected_pressure":dict(coordinate=p.name,value=float(p.item()),unit=p.attrs["units"]),
        "training":False,"destination_area_statistic_verified":False,"excluded_unpropagated_fields":removed}
    record=TransformRecord(B,report,int(source.dataset[context.variable].size),int(f.size))
    return replace(result,data=replace(source,dataset=ds,history=source.history+(record,)),report=report)
