"""The actual same-support area mean can serve as QP's modeled coarse operand."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared

A="spatial.xarray_mean"
B="downscale.qp"
RESOURCE="qp_area_target_grid"
KEY="_executor_mean_before_area_qp"


def plan(context):
    target=context.parameters.get(RESOURCE)
    if target is None:
        return context,None
    if not isinstance(target,xr.Dataset) or len(context.sources)!=1:
        raise SchemaError("Area-mean QP requires one actual coarse-mean parent")
    bundle,=context.sources
    event=bundle.history[-1] if bundle.history else None
    source=bundle.dataset
    f=source.get(context.variable)
    if (event is None or event.method!=A or event.parameters.get(KEY) is not True
            or event.parameters.get("verified_area_footprint") is not True
            or f is None or f.dims!=("lat","lon") or "time" not in f.coords
            or f.time.dims or f.time.dtype.kind!="M" or np.isnat(f.time.values) or not _utc_declared(source,f)
            or _protected(source.attrs,f.attrs)
            or source.attrs.get("source_role") not in {"model","model_estimate","simulation","forecast"}
            or f.attrs.get("spatial_semantics")!="cell_mean" or not np.isfinite(f).all() or (f<0).any()
            or any(wanted is None or axis not in target.coords or not np.array_equal(wanted,target[axis])
                   for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("Area-mean QP needs live verified complete actual coarse cell means and a separate exact fine grid")
    native=source.expand_dims("time",axis=0)
    for axis in ("lat","lon"):
        n=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not n or n not in source:
            raise SchemaError("Area-mean QP needs actual certified coarse bounds")
        native[n]=source[n].variable
    if n:=f.time.attrs.get("bounds"):
        if n not in source:
            raise SchemaError("Area-mean QP needs the actual declared scalar time bounds")
        ordered=[dim for dim in source[n].dims if dim!="time"]
        native[n]=source[n].expand_dims("time").transpose("time",*ordered)
    direct=replace(context,sources=(EcoDataBundle(native),),parameters={**context.parameters,"target_grid":target})
    geometry=context.parameters.get("target_grid")
    origin_ids={_identity(source)}
    if isinstance(geometry,xr.Dataset) and _identity(geometry):
        origin_ids.add(_identity(geometry))
    area=verified_area(direct,origin_ids,raw=True)
    out=replace(direct,sources=(EcoDataBundle(native,bundle.history),),parameters={**direct.parameters,AREA_PLAN:area})
    return out,dict(actual_modeled_coarse_mean_used=True, true_measured_coarse_not_claimed=True)
