"""One live Detail result to explicitly approved new physical cell-average areas."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights

KEY="_checked_detail_modern_area_successor"

def geometry(context):
    if context.parameters.get(KEY) is not True:
        return None
    source,=context.sources
    native=source.dataset
    target=context.parameters.get("target_grid")
    var=context.variable
    data=native.get(var)
    report=source.history[-1] if source.history else None
    if (data is None or data.dims!=("time","lat","lon")
            or report is None or report.method!="fusion.spatiotemporal_detail"
            or native.attrs.get("data_role")!="spatiotemporal_reconstruction"
            or report.parameters.get("coarse_constraint")!="exact declared cell-mean operator"
            or _protected(native.attrs,data.attrs) or native.attrs.get("crs")!="EPSG:4326"
            or not _identity(native) or data.attrs.get("spatial_semantics")!="cell_mean"
            or data.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(native,data)
            or data.time.dtype.kind!="M" or np.isnat(data.time.values).any() or not np.isfinite(data).all()
            or not data.time.to_index().is_monotonic_increasing or not data.time.to_index().is_unique
            or data.time.attrs.get("bounds") or data.time.encoding.get("bounds")
            or uses_unverified_centre_support(native,var)
            or "time_bounds" in native or "time_bnds" in native
            or data.size>131072 or not data.attrs.get("units") or not data.attrs.get("physical_variable")):
        raise SchemaError("Modern conservative method requires a live Detail value with actual native UTC cell-area support")
    if (not isinstance(target,xr.Dataset) or target.attrs.get("crs")!="EPSG:4326"
            or not _identity(target) or _identity(target)==_identity(native) or _protected(target.attrs)
            or set(target.coords)!={"lat","lon"} or not {"lat","lon"} <= set(target.dims)
            or data.sizes["time"]*target.sizes["lat"]*target.sizes["lon"]>131072):
        raise SchemaError("Modern conservative Detail needs a distinctly approved bounded WGS84 destination area")
    names={};weight=[]
    changed=False
    for axis,latitude,requested in (("lat",True,context.target_lat),("lon",False,context.target_lon)):
        if target[axis].dims!=(axis,) or not np.array_equal(target[axis],requested):
            raise SchemaError("Modern conservative Detail area axes differ from the approved geometry")
        for grid in (native,target):
            label=grid[axis].attrs.get("bounds") or grid[axis].encoding.get("bounds")
            if not label or label not in grid or grid[label].ndim!=2 or grid[label].dims[0]!=axis:
                raise SchemaError("Modern conservative Detail requires actual declared native and destination cell-area bounds")
        names[axis]=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
        a,b=grid_edges(native,axis),grid_edges(target,axis)
        changed=changed or not np.array_equal(a,b)
        weight.append(overlap_weights(a,b,latitude=latitude))
    if not changed or len(set(names.values()))!=2 or set(target.data_vars)!=set(names.values()):
        raise SchemaError("Modern conservative Detail needs new geometry-only actual cell areas")
    return native,target,names,tuple(weight)

def finish(context,spec,proof,started):
    from ecodata.algorithms.contracts import AlgorithmResult
    from time import perf_counter

    native,target,names,(wy,wx)=proof
    var=context.variable
    field=native[var]
    values=np.stack([wy@value@wx.toarray().T for value in field.values],axis=0)
    output=xr.Dataset({var:(("time","lat","lon"),values,dict(field.attrs,source_role="model_estimate"))},
                      coords=dict(time=native.time,lat=target.lat,lon=target.lon),
                      attrs=dict(native.attrs,source_role="model_estimate"))
    for axis,name in names.items():
        output[name]=target[name].variable
        output[axis].attrs["bounds"]=name
        output[axis].encoding.pop("bounds",None)
    report=dict(actual_spherical_cell_overlap=True,actual_native_modelled_areas_not_observations=True,
                destination_source_id=target.attrs["source_id"],UTC_labels_preserved=int(len(output.time)))
    record=TransformRecord(spec.id,report,int(field.size),int(output[var].size),perf_counter()-started)
    return AlgorithmResult(EcoDataBundle(output,context.sources[0].history+(record,)),spec.id,report)
