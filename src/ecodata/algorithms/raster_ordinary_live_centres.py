"""Bounded actual raster Ordinary Kriging only reuses model centre values, not measured sites."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT, uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _selection_context, _utc_declared, grid_edges
from .station_rf_native_roles import _is_surface, JOINT, CLOCK, INPUT_IDS

DETAIL="fusion.spatiotemporal_detail"
SELECT="bridge.select_time"
OP="raster_task.station.pykrige_ordinary"
DETAIL_SOURCE="_executor_native_detail_before_raster_ordinary"
JOINT_AFFINE_SOURCE="_executor_original_station_joint_before_affine"


def original_detail(context):
    recipe=context.parameters.get("reconstruction")
    if recipe is None:
        raise SchemaError("Scoped Raster Ordinary requires the verified original Detail reconstruction inputs")
    sources=tuple(bundle.dataset for bundle in context.sources)+(recipe.fine,recipe.coarse)
    ids={_identity(ds) for ds in sources}
    if (len(ids)!=4 or "" in ids or context.validation_reference is not None
            or any(context.variable not in ds or _protected(ds.attrs,ds[context.variable].attrs) for ds in sources)):
        raise SchemaError("Scoped Detail→Raster Ordinary refuses undifferentiated sources or protected development data")


def original_joint_before_affine(context):
    from .station_rf_model_feature import _checked_raw_station
    from .open_source_stations import verified_station_epoch

    ds=context.sources[0].dataset
    f=ds.get(context.variable)
    raw=context.observations
    if (f is None or not _is_surface(ds,f) or not _checked_raw_station(raw,f)
            or verified_station_epoch(raw,context)!=f.time.values or context.validation_reference is not None):
        raise SchemaError("Joint forest before separate affine needs the actual exact-UTC original train-only station input")


def before(context, parent, *, selected_detail):
    op=parent.get("algorithm")
    if op!=JOINT and not selected_detail:
        return None
    bundle,=context.sources
    ds=bundle.dataset
    q=ds.get(context.variable)
    target=context.parameters.get("target_grid")
    allowed={"simulation","forecast","model_estimate"}
    if (q is None or not 9<=q.size<=128 or not np.isfinite(q).all()
            or not isinstance(target,xr.Dataset) or target.data_vars
            or target.attrs.get("crs")!="EPSG:4326" or ds.attrs.get("crs")!="EPSG:4326"
            or _protected(ds.attrs,q.attrs,target.attrs) or context.validation_reference is not None
            or not _identity(ds) or not _identity(target) or _identity(target)==_identity(ds)
            or not q.attrs.get("units") or not q.attrs.get("physical_variable")
            or q.attrs.get("source_role",ds.attrs.get("source_role")) not in allowed):
        raise SchemaError("Scoped Ordinary Kriging needs actual finite independent native model centres, no protected data, and a bounded work tile")
    h=bundle.history
    if selected_detail:
        proof=h[-2].parameters if op==SELECT and len(h)>=2 and h[-2].method==DETAIL and h[-1].method==SELECT else {}
        if (proof.get("reference_used") is not False or proof.get("coarse_constraint")!="exact declared cell-mean operator"
                or len(set(proof.get("native_detail_sources_for_selected_quality",())))!=4
                or sha256(_identity(target).encode()).hexdigest() in proof["native_detail_sources_for_selected_quality"]
                or h[-1].parameters.get("selected_steps")!=1 or h[-1].parameters.get("interpolated") is not False
                or q.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(ds,context.variable)):
            raise SchemaError("Raster Ordinary needs one genuinely selected original Detail UTC with declared area support")
        for axis in ("lat","lon"):
            bound=q[axis].attrs.get("bounds") or q[axis].encoding.get("bounds")
            if not bound or bound not in ds:
                raise SchemaError("Raster Ordinary Detail needs original model cell limits")
            grid_edges(ds,axis)
        ds=_selection_context(context).sources[0].dataset
        q=ds[context.variable]
    elif (not h or h[-1].method!=JOINT or h[-1].parameters.get(CLOCK)!=str(q.time.values)
            or h[-1].parameters.get("kept_RF_native_before_raster_ordinary") is not True
            or q.attrs.get("spatial_semantics")!="grid_estimate"
            or _identity(target) in h[-1].parameters.get(INPUT_IDS,())):
        raise SchemaError("Raster Ordinary needs actual live Joint RF at native UTC on centres distinct from the independent target")
    if (not _is_surface(ds,q)
            or set(target.coords)-{"lat","lon","time"}):
        raise SchemaError("Raster Ordinary needs a single actual UTC surface, not interval or vertical samples")
    if "time" in target.coords and (target.time.ndim or target.time.dtype.kind!="M"
            or not _utc_declared(target,target.time) or target.time.values!=q.time.values):
        raise SchemaError("Raster Ordinary target UTC differs from the actual modeled UTC")
    changed=False
    n=1
    for axis,want in (("lat",context.target_lat),("lon",context.target_lon)):
        if axis not in target or target[axis].dims!=(axis,) or want is None:
            raise SchemaError("Raster Ordinary needs two independently named target axes")
        raw=q[axis].values; new=np.asarray(want,dtype=float)
        if (new.ndim!=1 or new.size<2 or not np.isfinite(new).all() or not np.all(np.diff(new)>0)
                or not np.array_equal(new,target[axis]) or new[0]<raw.min() or new[-1]>raw.max()):
            raise SchemaError("Raster Ordinary target centres must lie inside actual native model support")
        changed |= not np.isin(new,raw).all();n*=new.size
    if not changed or n>512 or q.size*n>65536:
        raise SchemaError("Raster Ordinary needs distinct target centres within bounded native operation size")
    return (DETAIL if selected_detail else JOINT,str(q.time.values))


def after(context,result,proof):
    ds=result.data.dataset
    f=ds[context.variable]
    if (not _is_surface(ds,f) or str(f.time.values)!=proof[1] or not np.isfinite(f.values).all()
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or result.report.get("upstream")!="station.pykrige_ordinary"
            or result.report.get("boundary_extended_pixels")!=0
            or "not true point observations" not in result.report.get("support_approximation","")
            or not np.array_equal(f.lat,context.target_lat) or not np.array_equal(f.lon,context.target_lon)):
        raise SchemaError("Actual Raster Ordinary model proxies must keep exact native UTC and no fabricated boundary")
    attrs=dict(source_role="model_estimate", areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               ecodata_resource_provenance="model_estimate")
    ds.attrs.update(attrs);f.attrs.update(attrs)
    return replace(result,report={**result.report,"actual_scoped_numeric_ordinary_model_parent":proof[0],
                                  "actual_model_same_UTC":proof[1],"destination_area_statistic_verified":False})
