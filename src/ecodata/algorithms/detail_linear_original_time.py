"""Verify that a Detail consumer keeps a real independently constrained UTC area."""
import numpy as np

from .native_nearest_edk import _identity,_protected
from .raster_linear_to_coarse import DETAIL_CLOCK
from .raster_reconstruction_task import _utc_declared,grid_edges,edges
from ecodata.spatial.regridding import uses_unverified_centre_support

DONORS=("linear_native_left_utc","linear_native_right_utc")


def check(context):
    chosen=[i for i,x in enumerate(context.sources) if x.history
            and x.history[-1].method=="temporal.raster_linear" and x.history[-1].parameters.get(DETAIL_CLOCK) is True]
    if not chosen:
        return None
    msg="Detail UTC interpolation needs original matching modeled area and independent measured coarse observations at every actual requested UTC"
    j=chosen[0]
    if len(chosen)!=1 or j!=context.parameters.get("fine_index"):
        raise ValueError(msg)
    source,peer=(context.sources[k].dataset for k in (j,1-j))
    r=context.parameters["reconstruction"]
    u=context.variable
    active=source[u]
    clocks=active.time.values
    fields=(source,peer,r.fine,r.coarse)
    for data in fields:
        f=data.get(u)
        if (f is None or f.dims!=("time","lat","lon") or f.attrs.get("spatial_semantics")!="cell_mean"
                or data.attrs.get("crs")!="EPSG:4326" or uses_unverified_centre_support(data,u)
                or not _identity(data) or _protected(data.attrs,f.attrs)
                or not np.isfinite(f.values).all() or not _utc_declared(data,f) or f.time.dtype.kind!="M"
                or not len(f.time) or np.isnat(f.time.values).any() or not np.all(np.diff(f.time.values)>np.timedelta64(0,"ns"))
                or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or "time_bounds" in data
                or f.attrs.get("temporal_semantics")!="instantaneous"
                or any(not active.attrs.get(a) or f.attrs.get(a)!=active.attrs[a] for a in ("units","physical_variable"))):
            raise ValueError(msg)
        for axis in ("lat","lon"):
            name=data[axis].attrs.get("bounds") or data[axis].encoding.get("bounds")
            if not name or name not in data or not np.allclose(grid_edges(data,axis),edges(data[axis]),rtol=0,atol=1e-10):
                raise ValueError(msg)
    if (_identity(r.coarse) in {_identity(source),_identity(peer),_identity(r.fine)} or _identity(peer)==_identity(source)
            or r.coarse.attrs.get("source_role") not in {"measured","observation","original_measurement"}
            or not np.array_equal(peer.time,clocks) or not np.array_equal(r.request["target_times"],clocks)
            or not np.isin(clocks,r.coarse.time.values).all()
            or not all(np.array_equal(source[axis],d[axis]) for axis in ("lat","lon") for d in (peer,r.fine))):
        raise ValueError(msg)
    a,b=[source.get(name) for name in DONORS]
    if (any(k is None or k.dims!=("time",) or k.dtype.kind!="M" or np.isnat(k.values).any() for k in (a,b))
            or not np.all((a.values<=clocks)&(clocks<=b.values))):
        raise ValueError(msg)
    return source
