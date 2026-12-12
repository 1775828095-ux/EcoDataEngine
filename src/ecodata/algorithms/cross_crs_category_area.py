"""Local conservative area shares from original bounded categorical footprints."""
from __future__ import annotations

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from scipy import sparse

MAX_CELLS = 4096
MAX_OUTPUT = 2_000_000
COVERAGE_TOL = 2e-8
CONVERGENCE_TOL = 2e-6


def scope(context):
    """Opt in only from a different, explicitly geometry-only target CRS."""
    from .raster_reconstruction_task import grid_edges, _utc_declared
    from ecodata.spatial.regridding import uses_unverified_centre_support

    target=context.parameters.get("target_grid")
    if len(context.sources)!=1 or not isinstance(target,xr.Dataset) or not target.attrs.get("crs"):
        return None
    source=context.sources[0].dataset
    var=context.variable
    if not source.attrs.get("crs"):
        return None
    crs=CRS.from_user_input(source.attrs["crs"])
    out_crs=CRS.from_user_input(target.attrs["crs"])
    if crs==out_crs:
        return None
    f=source.get(var)
    if (context.semantic_type!="categorical" or f is None
            or f.dims not in {("lat","lon"),("time","lat","lon")}
            or crs!=CRS.from_epsg(4326) or not out_crs.utm_zone
            or not all(a.unit_conversion_factor==1. for a in out_crs.axis_info[:2])):
        raise ValueError("Cross-CRS area shares need original WGS84 area classes and a real local UTM metre target")
    if (uses_unverified_centre_support(source,var) or f.attrs.get("data_kind")!="categorical"
            or f.attrs.get("spatial_semantics") not in {"category","cell_category"}
            or not isinstance(source.attrs.get("source_id"),str) or not source.attrs["source_id"].strip()):
        raise ValueError("Cross-CRS area shares need identified original area categories, not nearest centre estimates")
    time_bounds = None
    if "time" in f.coords:
        clock=f.time
        if (clock.dims not in {(),("time",)} or clock.dtype.kind!="M" or np.isnat(clock).any()
                or not _utc_declared(source,f) or (clock.ndim and not np.all(np.diff(clock.values)>np.timedelta64(0,"ns")))):
            raise ValueError("Cross-CRS category time labels must be the actual verified original UTC")
        time_bounds=clock.attrs.get("bounds") or clock.encoding.get("bounds")
        if not time_bounds and "time_bounds" in source:
            raise ValueError("Cross-CRS area cannot guess undeclared categorical time bounds")
        if time_bounds:
            bounds=source.get(time_bounds)
            if (bounds is None or bounds.ndim!=clock.ndim+1 or bounds.dims[:-1]!=clock.dims
                    or bounds.shape[-1]!=2 or bounds.dtype.kind!="M"):
                raise ValueError("Cross-CRS area requires actual categorical UTC interval bounds")
            dates=np.asarray(bounds).reshape(-1,2)
            labels=np.asarray(clock).reshape(-1)
            if (np.isnat(dates).any() or not np.all(dates[:,0]<dates[:,1])
                    or not np.all((dates[:,0]<=labels)&(labels<=dates[:,1]))
                    or not np.all(dates[:-1,1]<=dates[1:,0])):
                raise ValueError("Cross-CRS categorical UTC intervals must be ordered and contain their original labels")
    if any(target.get(k) is None or target[k].dims!=(k,) or target[k].size<2 for k in ("x","y")):
        raise ValueError("Cross-CRS area shares require geometry-only UTM x/y axes")
    bound_names={}
    for ds,axes in ((source,("lat","lon")),(target,("y","x"))):
        names=tuple(ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds") for axis in axes)
        if any(not name or name not in ds for name in names):
            raise ValueError("Cross-CRS area shares need explicitly declared original and destination cell edges")
        bound_names[id(ds)]=names
    if set(target.data_vars)!=set(bound_names[id(target)]) or set(target.coords)!={"x","y"}:
        raise ValueError("Cross-CRS area geometry cannot carry another target field or a new clock")
    sy,sx=[grid_edges(source,axis) for axis in ("lat","lon")]
    ty,tx=[grid_edges(target,axis) for axis in ("y","x")]
    if (f.sizes["lat"]*f.sizes["lon"]>MAX_CELLS or target.sizes["x"]*target.sizes["y"]>MAX_CELLS
            or not -80.<sy[0]<sy[-1]<84. or sy[-1]-sy[0]>6 or not -179.<sx[0]<sx[-1]<179.
            or sx[-1]-sx[0]>6 or min(f.sizes["lat"],f.sizes["lon"])<2):
        raise ValueError("Cross-CRS area shares are verified only for small complete local tiles")
    if not f.size or f.size>MAX_OUTPUT or f.sizes.get("time",1)>32 or f.dtype.kind not in "fiu":
        raise ValueError("Cross-CRS area cell, clock or input dtype work budget exceeded")
    raw=f.values
    if (not np.isfinite(raw).all() or not np.equal(raw,np.floor(raw)).all()
            or raw.min()<-2**31+1 or raw.max()>2**31-1):
        raise ValueError("Cross-CRS area shares need complete original integral class codes; no fill for missing coverage")
    codes=np.unique(raw).astype("int32")
    if not 1<=codes.size<=64 or codes.size*target.sizes["x"]*target.sizes["y"]*f.sizes.get("time",1)>MAX_OUTPUT:
        raise ValueError("Cross-CRS space and class work budget exceeded")
    try:
        from shapely import STRtree  # noqa: F401
    except (ImportError, AttributeError) as exc:
        raise ValueError("Cross-CRS area shares require the available Shapely 2 polygon backend") from exc
    return source,target,f,(sy,sx),(ty,tx),crs,out_crs,codes,time_bounds


def _cells(x,y,transform,n):
    from shapely.geometry import Polygon

    cells=[]
    f=np.arange(n).reshape(1,-1,1)/n
    for y0,y1 in zip(y[:-1],y[1:]):
        for x0,x1 in zip(x[:-1],x[1:]):
            edges=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)
            ring=(edges[:,None,:]+f*(np.roll(edges,-1,axis=0)-edges)[:,None,:]).reshape(-1,2)
            xx,yy=transform.transform(ring[:,0],ring[:,1],errcheck=True)
            poly=Polygon(np.column_stack((xx,yy)))
            if not poly.is_valid or not np.isfinite(poly.area) or poly.area<=0:
                raise ValueError("Cross-CRS cell has invalid projected geometry")
            cells.append(poly)
    return cells


def _operator(source,target):
    from shapely import STRtree

    tree=STRtree(source)
    iy=[];ix=[];weight=[]
    for j,pg in enumerate(target):
        for i in tree.query(pg,predicate="intersects"):
            value=pg.intersection(source[i]).area/pg.area
            if value>0.:
                iy.append(j);ix.append(int(i));weight.append(value)
    operator=sparse.csr_matrix((weight,(iy,ix)),shape=(len(target),len(source)))
    coverage=np.asarray(operator.sum(1)).ravel()
    if not np.all(np.isfinite(coverage)) or not np.allclose(coverage,1.,atol=COVERAGE_TOL,rtol=0):
        raise ValueError("Incomplete original physical coverage for one or more target area cells; no renormalization")
    return operator,coverage


def estimate(context,plan):
    source,target,field,(sy,sx),(ty,tx),a,b,codes,time_bounds=plan
    local=CRS.from_proj4(f"+proj=laea +lat_0={(sy[0]+sy[-1])/2.} +lon_0={(sx[0]+sx[-1])/2.} +datum=WGS84 +units=m +no_defs")
    aa=Transformer.from_crs(a,local,always_xy=True)
    ab=Transformer.from_crs(b,local,always_xy=True)
    def weight(n):
        return _operator(_cells(sx,sy,aa,n),_cells(tx,ty,ab,n))
    first,_=weight(12)
    second,cov=weight(24)
    check=abs(first-second).sum(axis=1).A1
    if np.max(check)>CONVERGENCE_TOL:
        raise ValueError("Cross-CRS area estimates did not stabilize on the approved local grid")
    values=field.values.reshape(-1,second.shape[1])
    fractions=np.stack([(second@(values==code).T).T for code in codes])
    shape=(len(codes),*(field.sizes[a] for a in field.dims[:-2]),target.sizes["y"],target.sizes["x"])
    coords={**{k:v for k,v in field.coords.items() if set(v.dims).issubset(set(field.dims[:-2]))},
            "category":codes,"y":target.y,"x":target.x}
    var=context.variable
    result=xr.Dataset({var:(("category",*field.dims[:-2],"y","x"),fractions.reshape(shape),
        dict(units="1",data_kind="continuous",spatial_semantics="category_fraction",
             source_role="model_estimate",areal_support_status="explicit_polygon_overlap",
             spatial_support_basis="fractions estimated from complete known original cell polygons; not destination centre samples"))},
        coords=coords,attrs=dict(crs=target.attrs["crs"],spatial_x="x",spatial_y="y",source_role="model_estimate"))
    for axis in ("x","y"):
        name=target[axis].attrs.get("bounds") or target[axis].encoding["bounds"]
        result[name]=target[name]
    if "time" in field.coords:
        result.attrs["time_basis"]="UTC"
        if time_bounds:
            result[time_bounds]=source[time_bounds]
            result.time.attrs["bounds"]=time_bounds
    err=float(abs(fractions.sum(0)-1).max())
    if err>COVERAGE_TOL:
        raise ValueError("Area class composition did not close over the actual destination cells")
    return result,dict(backend="Shapely STRtree intersecting polygons + PROJ local equal-area",
        destination_area_statistic_verified=True,minimum_original_coverage=float(cov.min()),
        maximum_fraction_sum_error=err,polygon_step_convergence_max=float(check.max()),
        evaluated_overlap_pairs=second.nnz,source_categories=codes.tolist(),cross_crs_coverage_renormalized=False)
