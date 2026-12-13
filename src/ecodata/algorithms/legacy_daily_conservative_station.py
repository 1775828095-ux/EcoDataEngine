"""One live raw daily area model + separate native gauge, with exact overlap."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError

A="spatial.conservative"
B="fusion.station_grid_affine"
KEY="_actual_legacy_daily_conservative_for_independent_station"
TOKEN=object()
REPORT="exact_native_daily_station_conservative"
RECEIPT="verified_exact_native_daily_conservative"
_MAX_CELLS=2_000_000


def public_route(graph):
    """Narrow station workflow only, not a broader authorization for regridding."""
    nodes=graph["nodes"]
    if len(nodes)!=2:
        return False
    a,b=nodes
    return (a["algorithm"]==A and b["algorithm"]==B and b["id"]==graph["output"]
            and len(a["parents"])==1 and a["parents"][0].startswith("source:")
            and not a["parameters"] and len(b["parents"])==2 and b["parents"][0]==a["id"]
            and b["parents"][1].startswith("source:") and b["parents"][1]!=a["parents"][0]
            and b["parameters"].get("sampling","nearest")=="nearest")


def _bounds(ds,axis):
    from .prior_graph_replay import _center_bounds

    coord=ds.coords.get(axis)
    if coord is None or coord.dims!=(axis,) or np.any(np.diff(coord.values)<=0.):
        raise SchemaError("Daily station conservative requires increasing native and target rectilinear axes")
    name=coord.attrs.get("bounds") or coord.encoding.get("bounds")
    if not name or name not in ds:
        raise SchemaError("Daily station conservative needs explicit CF source and target cell bounds")
    try:
        bounds=_center_bounds(ds,axis)
    except (ValueError,TypeError) as e:
        raise SchemaError(str(e)) from e
    limit=90 if axis=="lat" else 180
    if np.any(abs(bounds)>limit):
        raise SchemaError("Explicit daily station area coordinates exceed geographic bounds")
    return name,bounds


def geometry(context):
    """Do not consume a declaration alone, a held record, or a detached raster."""
    from .native_nearest_edk import _identity,_protected
    from .raster_reconstruction_task import overlap_weights
    from .station_grid_fusion import canonical_daily_bounds,declared_utc_day
    from ecodata.spatial.regridding import uses_unverified_centre_support

    if context.parameters.get(KEY) is not TOKEN:
        return None
    bundle,=context.sources
    raw=bundle.dataset
    f=raw.get(context.variable)
    if f is None:
        raise SchemaError("Daily station conservative needs the declared original rain variable")
    tgt=context.parameters.get("target_grid")
    if not isinstance(tgt,xr.Dataset) or set(tgt.coords)!={"lat","lon"} or "time" in tgt.dims:
        raise SchemaError("Daily station conservative requires an independently checked target geometry, not values or time")
    if raw.attrs.get("crs")!="EPSG:4326" or tgt.attrs.get("crs")!="EPSG:4326":
        raise SchemaError("Daily station conservative requires the same actual EPSG:4326 geographic CRS")
    roles={str(attrs[k]).strip().casefold() for attrs in (raw.attrs,f.attrs)
           for k in ("source_role","ecodata_resource_provenance") if attrs.get(k)}
    if (bundle.history or not _identity(raw) or not roles or
            not roles<= {"model","forecast","simulation","historical_simulation","model_estimate"} or
            _protected(raw.attrs,f.attrs,tgt.attrs) or
            any(attrs.get(k) for attrs in (raw.attrs,f.attrs) for k in (
                "algorithm_id","calibration_signature","bias_adjustment_applied","fusion_method",
                "distribution_transform","recovery_mask","spatial_regridding_method"))):
        raise SchemaError("Daily station conservative needs the original modeled area, not measured, protected or detached derived fields")
    if (f.dims!=("time","lat","lon") or f.size>_MAX_CELLS or len(f.time)<1
            or f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("spatial_statistic","mean")!="mean"
            or f.attrs.get("physical_variable")!="precipitation_amount" or f.attrs.get("units")!="mm/day"
            or not f.attrs.get("physical_definition") or f.attrs.get("temporal_semantics")!="accumulation"
            or uses_unverified_centre_support(raw,context.variable)):
        raise SchemaError("Daily station conservative requires actually declared area means of modeled daily rain, not points")
    # Check cheap metadata before either sparse weights or numerical input.
    if (any(tgt[ax].dims!=(ax,) for ax in ("lat","lon"))
            or len(f.time)*tgt.sizes["lat"]*tgt.sizes["lon"]>_MAX_CELLS):
        raise SchemaError("Daily station conservative target exceeds the bounded cell budget or has invalid axes")
    names={}; edges=[]
    for axis in ("lat","lon"):
        _,x=_bounds(raw,axis)
        names[axis],y=_bounds(tgt,axis)
        expected=context.target_lat if axis=="lat" else context.target_lon
        if (not np.array_equal(tgt[axis].values,expected)
                or _protected(tgt[axis].attrs,tgt[names[axis]].attrs)):
            raise SchemaError("Approved daily station conservative target differs from the actual named geometry")
        if y.min()<x.min()-1e-9 or y.max()>x.max()+1e-9:
            raise SchemaError("Verified target area lies outside the original model footprint")
        edges.append((np.r_[x[0,0],x[:,1]],np.r_[y[0,0],y[:,1]]))
    if set(tgt.data_vars)!=set(names.values()):
        raise SchemaError("Daily station conservative target must contain only its approved CF coordinate support")
    raw=canonical_daily_bounds(raw)
    declared_utc_day(raw,context.variable)
    f=raw[context.variable]
    if not np.isfinite(f).all() or bool((f<0).any()):
        raise SchemaError("Daily station conservative needs complete physically nonnegative original daily rain")
    matrices=[overlap_weights(x,y,latitude=i==0) for i,(x,y) in enumerate(edges)]
    return raw,tgt,names,matrices


def _sweep_order(source_shape,target_shape):
    sy,sx=source_shape
    ty,tx=target_shape
    lat_first,lon_first=ty*sx,sy*tx
    return ("latitude",lat_first) if lat_first<=lon_first else ("longitude",lon_first)


def remap(context,scope,started, *, identifier=A):
    from time import perf_counter
    from ecodata.algorithms.contracts import AlgorithmResult
    from ecodata.core.schemas import EcoDataBundle,TransformRecord

    raw,target,names,matrices=scope
    v=context.variable;f=raw[v]
    wy,wx=matrices
    source_shape=tuple(f.sizes[a] for a in ("lat","lon"))
    target_shape=tuple(target.sizes[a] for a in ("lat","lon"))
    sweep,intermediate=_sweep_order(source_shape,target_shape)
    # The smaller mixed plane is at most sqrt(source_cells*target_cells).
    # Bound anyway before materialization if a new caller reuses this helper.
    if intermediate>_MAX_CELLS:
        raise SchemaError("Daily station conservative intermediate exceeds the bounded cell budget")
    out=np.empty((f.sizes["time"],*target_shape),dtype=float)
    for i,plane in enumerate(f.values):
        out[i]=(wx@(wy@plane).T).T if sweep=="latitude" else wy@(wx@plane.T).T
    if not np.isfinite(out).all() or np.any(out<0):
        raise SchemaError("Exact conservative daily area produced invalid values")
    d=xr.Dataset({v:(f.dims,out,dict(f.attrs)), "time_bounds":raw.time_bounds},
                 coords=dict(time=raw.time,lat=target.lat,lon=target.lon),attrs=raw.attrs)
    for ax,name in names.items():
        d[name]=target[name]
        d[ax].encoding.pop("bounds",None)
        d[ax].attrs["bounds"]=name
    for attrs in (d.attrs,d[v].attrs):
        for key in ("ecodata_resource_role","ecodata_resource_for","ecodata_resource_variable","workflow_resource_role"):
            attrs.pop(key,None)
        attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                     areal_support_status="exact_spherical_overlap_of_modeled_cell_means")
    d.attrs.update(algorithm_id=identifier,spatial_regridding_method="conservative")
    report=dict(backend="exact spherical overlap",**{REPORT:True},original_model_not_measurement=True,
                declared_source_and_target_cell_bounds=True,sample_day_count=len(f.time),
                first_axis_sweep=sweep,intermediate_plane_cells=intermediate)
    record=TransformRecord(identifier,report,int(f.size),int(out.size),perf_counter()-started)
    return AlgorithmResult(EcoDataBundle(d,(record,)),identifier,report)


def site_proof(grid,gauge,variable):
    """Nearest sample must really lie inside its area cell; never invent a sensor."""
    z=grid[variable]
    if (grid.attrs.get("algorithm_id")!=A or z.attrs.get("areal_support_status")!="exact_spherical_overlap_of_modeled_cell_means"
            or z.attrs.get("ecodata_resource_provenance")!="model_estimate"):
        raise SchemaError("Station fitting needs the actual live exact conservative model-area product")
    sites={}
    for axis in ("lat","lon"):
        c=grid[axis]
        _,bounds=_bounds(grid,axis)
        pos=float(gauge[axis].item())
        inside=np.flatnonzero((pos>bounds[:,0]+1.e-9)&(pos<bounds[:,1]-1.e-9))
        nearest=abs(c.values-pos)
        if len(inside)!=1 or not np.array_equal(inside,np.flatnonzero(np.isclose(nearest,nearest.min(),atol=1.e-9,rtol=0))):
            raise SchemaError("Observed station must lie unambiguously inside one verified target model cell")
        sites[axis]=int(inside[0])
    return sites
