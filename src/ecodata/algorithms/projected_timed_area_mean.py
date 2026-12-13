"""Area-weighted mean of the live, nonnegative native model cells on each UTC slice."""
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .native_preprocessed_ratio import _FIELDS as ROLE_FIELDS, _RESERVED as RESERVED_ROLES
from .raster_reconstruction_task import _utc_declared,grid_edges,overlap_weights

A="constraint.series_nonnegative"
B="spatial.xarray_mean"


def _check_model_time_roles(source, field):
    """Application predictions aren't the separately held scoring field."""
    protected_message = "Live nonnegative area mean cannot use explicitly protected evaluation rows as modeled inputs"
    for attrs in (source.attrs, field.attrs, *(coord.attrs for coord in field.coords.values())):
        if (str(attrs.get("protected", "")).strip().casefold() in {"true", "1"}
                or any(str(attrs.get(name, "")).strip().casefold() in RESERVED_ROLES for name in ROLE_FIELDS)):
            raise SchemaError(protected_message)
    for name in ROLE_FIELDS:
        roles=source.get(name)
        if roles is None:
            continue
        # These declarations cover the whole supplied cube or its actual time
        # rows. Ambiguous dimensions/encodings must not hide evaluation rows.
        if (roles.dims not in ((),("time",)) or roles.size>256
                or roles.dtype.kind not in {"S","U","O"}):
            raise SchemaError("Live nonnegative area mean needs unambiguous scalar or per-UTC input role labels")
        try:
            labels=np.char.lower(np.char.strip(roles.values.astype(str)))
        except (TypeError, ValueError, UnicodeError) as exc:
            raise SchemaError("Live nonnegative area mean could not read the explicit time role labels") from exc
        if np.isin(labels,list(RESERVED_ROLES)).any():
            raise SchemaError(protected_message)


def check_requested_raw_pair(context, graph):
    """Metadata-only gate for the exact publicly requested direct CF-area pair."""
    if (not isinstance(graph,dict) or not isinstance(context.parameters.get("target_grid"),xr.Dataset)
            or context.parameters.get("ape_complete_cells")):
        return
    nodes=graph.get("nodes")
    if not isinstance(nodes,list) or len(nodes)!=2 or any(not isinstance(node,dict) for node in nodes):
        return
    a=next((node for node in nodes if node.get("algorithm")==A),None)
    b=next((node for node in nodes if node.get("algorithm")==B),None)
    if (a is None or b is None or not isinstance(a.get("id"),str) or not isinstance(b.get("id"),str)
            or a["id"]==b["id"] or graph.get("output")!=b["id"] or b.get("parents")!=[a["id"]]):
        return
    raw=a.get("parents")
    if not isinstance(raw,list) or len(raw)!=1 or not isinstance(raw[0],str) or not raw[0].startswith("source:"):
        return
    idx=raw[0].removeprefix("source:")
    if not idx.isascii() or not idx.isdecimal() or len(idx)>8 or int(idx)>=len(context.sources):
        return
    source=context.sources[int(idx)].dataset
    f=source.get(context.variable)
    if f is not None and f.dims==("time","lat","lon") and f.attrs.get("spatial_semantics")=="cell_mean":
        _check_model_time_roles(source, f)


def attach(context, parent):
    """Enable only after the trusted executor observes the exact live A edge."""
    if parent.get("algorithm") != A or len(context.sources)!=1:
        return None
    bundle, = context.sources
    source=bundle.dataset
    f=source.get(context.variable)
    if f is None or f.dims!=("time","lat","lon") or f.attrs.get("spatial_semantics")!="cell_mean":
        return None  # a centre sample / station series is not an area input
    target=context.parameters.get("target_grid")
    if not isinstance(target,xr.Dataset) or context.parameters.get("ape_complete_cells"):
        return None  # plain arithmetic sample/bin request, not an explicit footprint
    # This scoped edge is opt-in by its explicit physical footprint. It must
    # not consume labelled assessment rows, even through the direct API.
    # Genuine formal scoring uses an independent reference against unmarked
    # model predictors; there is no caller-supplied phase exemption.
    _check_model_time_roles(source, f)
    label="Live nonnegative area mean"
    receipt=parent.get("report") or {}
    record=bundle.history[-1] if bundle.history else None
    time=f.time
    bound=time.attrs.get("bounds") or time.encoding.get("bounds")
    original_bounds=source.get(bound) if bound else None
    if (record is None or record.method!=A or context.model_constraints.get("nonnegative") is not True
            or receipt.get("projection")!="Nonnegative; no resampling" or record.parameters.get("projection")!=receipt["projection"]
            or record.parameters.get("distribution_transform")!=f.attrs.get("distribution_transform")
            or f.attrs.get("series_nonnegative_projected")!=1 or not isinstance(target,xr.Dataset)
            or context.observations is not None or context.auxiliaries
            or source.attrs.get("crs")!="EPSG:4326" or target.attrs.get("crs")!="EPSG:4326"
            or not _identity(source) or not _identity(target) or _identity(source)==_identity(target)
            or any(_protected(g.attrs,*(c.attrs for c in g.coords.values())) for g in (source,target))
            or _protected(f.attrs) or uses_unverified_centre_support(source,context.variable)
            or source.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or f.attrs.get("source_role",source.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or not all(f.attrs.get(k) for k in ("physical_variable","units"))
            or f.dtype.kind not in "fiu" or f.size>2_000_000 or not np.isfinite(f).all() or bool((f<0).any())
            or time.dtype.kind!="M" or np.isnat(time.values).any() or not _utc_declared(source,f)
            or not 2<=time.size<=256 or not np.all(np.diff(time.values)>np.timedelta64(0,"s"))
            or set(target.coords)!={"lat","lon"}):
        raise SchemaError(f"{label} requires complete actual native modeled UTC cells and independent explicit footprint")
    if f.attrs.get("temporal_semantics") in {"mean","interval_mean","total","interval_total","accumulation"}:
        if original_bounds is None or original_bounds.dtype.kind!="M" or time.name not in original_bounds.dims:
            raise SchemaError(f"{label} requires actual native UTC time intervals")
        tv=original_bounds.transpose("time",...).values
        if (tv.shape!=(time.size,2) or np.isnat(tv).any() or np.any(tv[:,0]>=tv[:,1])
                or np.any(tv[:-1,1]>tv[1:,0]) or np.any(tv[:,0]>time.values) or np.any(time.values>tv[:,1])):
            raise SchemaError(f"{label} requires actual monotone nonoverlapping UTC time intervals")
    elif f.attrs.get("temporal_semantics")!="instantaneous" or bound:
        raise SchemaError(f"{label} needs verified UTC instants or explicitly bounded intervals without mixing them")
    matrices=[]; names={}
    for axis,limit,requested in (("lat",90,context.target_lat),("lon",180,context.target_lon)):
        x,y=f[axis],target[axis]
        a=x.attrs.get("bounds") or x.encoding.get("bounds")
        b=y.attrs.get("bounds") or y.encoding.get("bounds")
        if (not a or a not in source or not b or b not in target
                or not 2<=y.size<=x.size or y.dims!=(axis,) or x.dims!=(axis,)
                or requested is not None and not np.array_equal(y,requested)
                or any(u.dtype.kind not in "fiu" or not np.isfinite(u.values).all() or not np.all(np.diff(u.values)>0)
                       for u in (x,y))
                or any(arr.ndim!=2 or arr.dims[0]!=axis or arr.shape[1]!=2 or _protected(arr.attrs)
                       for arr in (source[a],target[b]))):
            raise SchemaError(f"{label} needs two checked physical axis bounds for original and target cells")
        se,te=grid_edges(source,axis),grid_edges(target,axis)
        if (max(np.max(abs(se)),np.max(abs(te)))>limit
                or any(not np.all((vals > edge[:-1]) & (vals < edge[1:])) for vals,edge in ((x.values,se),(y.values,te)))):
            raise SchemaError(f"{label} has invalid WGS84 centre or cell footprint")
        right=np.clip(np.searchsorted(se,te),0,len(se)-1)
        left=np.maximum(right-1,0)
        j=np.where(abs(se[right]-te)<=abs(se[left]-te),right,left)
        if not np.allclose(se[j],te,atol=1e-10,rtol=0) or not np.all(np.diff(j)>0):
            raise SchemaError(f"{label} target extends outside coverage or cuts native source cells")
        m=overlap_weights(se,se[j],latitude=axis=="lat").tocsr()
        if not m.nnz or not np.allclose(np.asarray(m.sum(axis=1)),1.,atol=1e-10,rtol=0):
            raise SchemaError(f"{label} requires full coverage, not fabricated cells")
        names[axis]=b
        matrices.append(m)
    if set(target.data_vars)!=set(names.values()) or not any(m.shape[0]<m.shape[1] for m in matrices):
        raise SchemaError(f"{label} needs a genuinely coarser geometry-only target and no other data")
    return target,names,matrices


def run(context, spec, plan):
    from .open_source_spatial import finish
    from .preprojection_uncertainty import strip_diagnostic_links

    started=perf_counter()
    target,names,(y,x)=plan
    v=context.variable
    source=context.sources[0].dataset
    f=source[v]
    values=np.stack([(y@row)@x.T for row in f.values])
    result=xr.Dataset({v:(("time","lat","lon"),values,f.attrs)},
                      coords=dict(time=source.time,lat=target.lat,lon=target.lon))
    for axis,name in names.items():
        result[name]=target[name].variable
        result[axis].attrs["bounds"]=name
    support=dict(spatial_semantics="cell_mean",spatial_statistic="mean",
                 spatial_support_basis="spherical overlap of complete projected native WGS84 cells",
                 source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    result.attrs.update(support)
    result[v].attrs.update(support)
    report=dict(method="mean",backend="SciPy sparse spherical cell overlap",verified_live_nonnegative_parent=True,
                destination_area_statistic_verified=True,verified_native_cell_coverage_fraction=1.,time_slices=f.sizes["time"],
                uncertainty_propagated=False)
    finished=finish(context,spec,result,report,started)
    stale=set(source.data_vars)-{v,*names.values()}
    stale.discard(source.time.attrs.get("bounds"))
    strip_diagnostic_links(finished.data.dataset,stale)
    finished.data.dataset.attrs["algorithm_backend"]=report["backend"]
    return finished
