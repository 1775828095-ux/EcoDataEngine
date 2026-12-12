"""Keep actual verified 2x2 native-area S2 blue coarsening footprints."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected
from .raster_reconstruction_task import _utc_declared,grid_edges,overlap_weights
from .s2_actual_optical_quantile import BLUE

TOA_BLUE="sentinel2_blue_top_of_atmosphere_reflectance"


def geometry(context, identifier):
    if identifier not in {"spatial.conservative","spatial.regrid.conservative"} or context.variable!="B2" or len(context.sources)!=1:
        return None
    source=context.sources[0].dataset
    f=source.get(context.variable)
    target=context.parameters.get("target_grid")
    if f is None or f.attrs.get("physical_variable") not in {BLUE,TOA_BLUE} or target is None:
        return None
    from ecodata.spatial.regridding import uses_unverified_centre_support

    if (not isinstance(target,xr.Dataset) or source.attrs.get("crs")!="EPSG:4326" or target.attrs.get("crs")!="EPSG:4326"
            or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"} or f.time.dims or f.time.dtype.kind!="M"
            or np.isnat(f.time.values) or not _utc_declared(source,f) or f.time.attrs.get("bounds")
            or f.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(source)
            or f.attrs.get("units")!="1" or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(source,context.variable)
            or not _identity(source) or _protected(source.attrs,f.attrs,target.attrs) or f.size>180_000
            or not np.isfinite(f).all() or np.any((f<0.)|(f>1.))):
        raise SchemaError("Conservative S2 blue reflectance must have genuine calibrated instantaneous source-area support and checked target geometry")
    if f.attrs.get("physical_variable")==TOA_BLUE:
        from .galileo_s2_radiometry import official_s2_band_scale

        if official_s2_band_scale(f,"B2")[0]!="toa_reflectance_fraction":
            raise SchemaError("Conservative TOA-blue support requires documented harmonized reflectance fractions")
    names={}
    weights=[]
    for axis,is_lat in (("lat",True),("lon",False)):
        wanted=getattr(context,"target_"+axis)
        if (axis not in target.coords or target[axis].dims!=(axis,) or wanted is None or len(target[axis])<2
                or not np.array_equal(target[axis],wanted)):
            raise SchemaError("Conservative S2 requires actual same explicit destination pixel coordinates")
        a=f[axis].attrs.get("bounds") or f[axis].encoding.get("bounds")
        b=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
        if not a or not b or a not in source or b not in target or target[b].dims[0]!=axis:
            raise SchemaError("Conservative S2 requires actual native and matched target pixel boundaries")
        sa=grid_edges(source,axis);ta=grid_edges(target,axis)
        if (f.sizes[axis]!=2*target.sizes[axis] or not np.allclose(ta,sa[::2],rtol=0,atol=1e-10)
                or not np.allclose(target[axis],(ta[1:]+ta[:-1])/2.,atol=1e-10,rtol=0)
                or not np.allclose(f[axis],(sa[1:]+sa[:-1])/2.,atol=1e-10,rtol=0)
                or not np.allclose(np.diff(sa),np.diff(sa)[0],atol=1e-10,rtol=0)):
            raise SchemaError("Conservative S2 needs complete actual aligned 2x2 area cells, not an adjusted boundary or centre grid")
        names[axis]=b
        weights.append(overlap_weights(sa,ta,latitude=is_lat))
    if set(target.coords)!={"lat","lon"} or set(target.data_vars)!=set(names.values()):
        raise SchemaError("Conservative S2 target must provide geometry only, not cached optical values")
    return target, f, names, weights


def finish(bundle, proof):
    from dataclasses import replace

    target,original,names,(ay,ax)=proof
    ds=bundle.dataset
    f=ds[original.name]
    if (not np.array_equal(f.time,original.time) or not all(np.array_equal(f[a],target[a]) for a in names)
            or not np.isfinite(f).all() or not np.allclose(f,ay@original.values@ax.toarray().T,atol=1e-7,rtol=0)):
        raise SchemaError("Conservative S2 output must verify actual area overlap numerically before publishing registered physical support")
    for axis,label in names.items():
        ds[label]=target[label].variable
        ds[axis].attrs["bounds"]=label
        ds[axis].encoding.pop("bounds",None)
    ds[original.name].attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    return replace(bundle,dataset=ds)
