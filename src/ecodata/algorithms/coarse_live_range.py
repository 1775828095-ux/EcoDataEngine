"""Keep an actual upstream physical interval while fitting measured coarse areas."""
import numpy as np
import xarray as xr

from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import grid_edges
from .workflow_station_ports import MEASURED

PRODUCER="constraint.declared_range_projection"
KEY="_actual_upstream_range_coarse_projection"


def certified_bounds(context):
    report=context.parameters.get(KEY)
    if report is None:
        return None
    v=context.variable
    parent=context.sources[0].dataset
    f=parent[v]
    coarse=context.parameters.get("coarse_reference")
    cf=coarse.get(v) if isinstance(coarse,xr.Dataset) else None
    g=context.parameters.get("target_grid")
    bounds=report.get("declared_bounds") if isinstance(report,dict) else None
    if (not isinstance(bounds,(tuple,list)) or len(bounds)!=2 or not np.isfinite(bounds).all()
            or not 0<=bounds[0]<bounds[1] or not np.isfinite(f).all()
            or not bool(((f>=bounds[0])&(f<=bounds[1])).all())
            or f.attrs.get("spatial_semantics")!="cell_mean"
            or parent.attrs.get("source_role") not in {"model_estimate","simulation","forecast","model"}
            or cf is None or coarse.attrs.get("source_role") not in MEASURED
            or cf.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or any(_protected(d.attrs,fld.attrs) for d,fld in ((parent,f),(coarse,cf)))
            or any(not f.attrs.get(k) or f.attrs[k]!=cf.attrs.get(k)
                   for k in ("physical_variable","units","temporal_semantics"))
            or f.attrs.get("physical_definition")!=cf.attrs.get("physical_definition")
            or not _identity(parent) or not _identity(coarse) or _identity(parent)==_identity(coarse)
            or "time" not in f.coords or "time" not in cf.coords):
        raise ValueError("Live ranged coarse projection needs actual bounded modeled cells and distinct original measured coarse means")
    if g is not None and (not isinstance(g,xr.Dataset) or g.attrs.get("crs")!="EPSG:4326"
                          or _protected(g.attrs) or "time" in g.coords):
        raise ValueError("Ranged projection requires approved geometry on the original fine footprint")
    names=set()
    for axis in ("lat","lon"):
        datasets=(parent,coarse) if g is None else (parent,coarse,g)
        for ds in datasets:
            coord=ds.coords.get(axis)
            name=(coord.attrs.get("bounds") or coord.encoding.get("bounds")) if coord is not None else None
            if not name or name not in ds:
                raise ValueError("Ranged projection needs actual coarse and original fine cell bounds")
            if ds is g:names.add(name)
        fine,large=grid_edges(parent,axis),grid_edges(coarse,axis)
        if (not np.allclose(fine[[0,-1]],large[[0,-1]],atol=1e-10,rtol=0)
                or g is not None and (not np.array_equal(g[axis],parent[axis])
                     or not np.array_equal(grid_edges(g,axis),fine))):
            raise ValueError("Ranged projection geometry must match actual full fine and coarse coverage")
    if g is not None and set(g.data_vars)!=names:
        raise ValueError("Ranged projection target must describe geometry only")
    if not bool(((cf>=bounds[0])&(cf<=bounds[1])).all()):
        raise ValueError("An original coarse mean is outside the live declared range: incompatible constraints")
    return float(bounds[0]),float(bounds[1])
