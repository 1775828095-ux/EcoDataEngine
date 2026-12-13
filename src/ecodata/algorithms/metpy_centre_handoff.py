"""Scope two distinct grid centres across an explicit live spatial → raster kernel edge."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .raster_reconstruction_task import _selection_context, _utc_declared

INTERMEDIATE = "centre_intermediate_target_grid"
FINAL = "raster_task.station.metpy_linear"
ORDINARY = "raster_task.station.pykrige_ordinary"
RASTER_NEAREST = "raster_task.spatial.nearest"
NATURAL="station.metpy_natural_neighbor"
AREA=frozenset({"spatial.regrid.conservative","spatial.conservative"})
ALLOWED = {
    FINAL:frozenset({"spatial.xarray_mean","spatial.regrid.nearest","raster_task.pchip","raster_task.spatial.bilinear",
                     "spatial.regrid.bilinear","raster_task.fusion.idw","spatial.xarray_cubic","spatial.nearest",NATURAL}),
    RASTER_NEAREST:frozenset({NATURAL}),
    ORDINARY:frozenset({"spatial.bilinear","spatial.regrid.nearest","raster_task.spatial.bilinear",
        "spatial.xarray_cubic","raster_task.spatial.xarray_cubic","spatial.xarray_min","spatial.xarray_max",
        "raster_task.fusion.idw","raster_task.station.metpy_linear","raster_task.pchip",
        "spatial.nearest","raster_task.spatial.nearest",NATURAL}) | AREA,
}
CONSUMERS=frozenset(ALLOWED)
PARENTS=frozenset().union(*ALLOWED.values())
KEY = "_executor_centre_metpy_stage"
RECEIPT = "scoped_metpy_actual_intermediate_grid"


def compile_stages(records, context):
    if context.parameters.get(INTERMEDIATE) is None:
        return {}
    stages = {}
    for k, row in records.items():
        consumer=row["operation"]
        if consumer not in CONSUMERS or len(row["parents"]) != 1:
            continue
        p, = row["parents"]
        prev = records[p]
        if (prev["operation"] in ALLOWED[consumer] and len(prev["parents"]) == 1
                and records[prev["parents"][0]]["operation"] == "source"
                and sum(p in r["parents"] for r in records.values()) == 1):
            op=prev["operation"]
            stages[p], stages[k] = ("upstream",consumer,op), ("downstream",consumer,op)
    if not stages and any(row["operation"] in CONSUMERS for row in records.values()):
        raise SchemaError("Intermediate raster geometry needs an exact live spatial producer, not a detached or ambiguous raster")
    return stages


def _geometry(ds,label,*,allow_area_bounds=False):
    if (not isinstance(ds,xr.Dataset) or ds.attrs.get("crs")!="EPSG:4326"
            or not _identity(ds) or _protected(ds.attrs,*(coord.attrs for coord in ds.coords.values()))
            or set(ds.coords) not in ({"lat","lon"},{"lat","lon","time"})):
        raise SchemaError(f"{label} must be an identified WGS84 geometry-only grid, not numerical or scoring data")
    scalars={"lat","lon","time"}
    if allow_area_bounds:
        bound={ds[a].attrs.get("bounds") or ds[a].encoding.get("bounds") for a in ("lat","lon")}
        if (bound!=set(ds.data_vars) or len(bound)!=2 or any(name in scalars for name in bound)):
            raise SchemaError("Area intermediate geometry requires only two explicit CF cell bounds, no other numerical or scoring data")
    elif ds.data_vars:
        raise SchemaError(f"{label} needs a geometry-only grid, not numerical or scoring data")
    return ds


def _area_operator(source,target,f):
    from .raster_reconstruction_task import edges,grid_edges,overlap_weights
    from ecodata.spatial.regridding import uses_unverified_centre_support

    if f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(source,f.name):
        raise SchemaError("Conservative intermediate requires true native cell means, not centre-estimated area")
    ops=[]
    for axis in ("lat","lon"):
        x=source[axis]
        bound=x.attrs.get("bounds") or x.encoding.get("bounds")
        if not bound or bound not in source or source[bound].ndim!=2:
            raise SchemaError("Conservative intermediate requires original explicit native cell footprints")
        u,v=grid_edges(source,axis),grid_edges(target,axis)
        if (not np.allclose(u,edges(x),atol=1e-9,rtol=0)
                or not np.allclose(v,edges(target[axis]),atol=1e-9,rtol=0)
                or not np.isclose(v[:,None],u[None,:],atol=1e-9,rtol=0).any(1).all()):
            raise SchemaError("Conservative intermediate needs fully supported nested footprints matched to the executable source and target bounds")
        ops.append(overlap_weights(u,v,latitude=axis=="lat"))
    return ops


def _axes(ds):
    for a,limit in (("lat",90),("lon",180)):
        x=ds.coords.get(a)
        if (x is None or x.dims!=(a,) or not 2<=x.size<=256 or x.dtype.kind not in "fiu"
                or not np.isfinite(x).all() or not np.all(np.diff(x)>0) or float(abs(x).max())>limit):
            raise SchemaError("Scoped MetPy centres need finite increasing original WGS84 axes")
    return tuple(ds[a].values for a in ("lat","lon"))


def _checked_clock(g,f):
    if "time" in g.coords:
        val=g.time
        if (val.dims or val.dtype.kind!="M" or not _utc_declared(g,val)
                or val.values!=f.time.values):
            raise SchemaError("Scoped MetPy geometry gives a different verified UTC instant")


def scope(context, stage, parent=None):
    if stage is None:
        return context,None
    phase,consumer,producer=stage
    context=_selection_context(context)
    raw=context.sources[0].dataset
    f=raw.get(context.variable)
    mid=_geometry(context.parameters.get(INTERMEDIATE),"Intermediate target",allow_area_bounds=producer in AREA)
    final=_geometry(context.parameters.get("target_grid"),"Final raster target")
    if producer==NATURAL and (mid.sizes.get("lat",0)*mid.sizes.get("lon",0)>4096
            or context.auxiliaries or context.validation_reference is not None):
        raise SchemaError("Natural Neighbor centre routing needs bounded actual station fitting without scoring or unrelated auxiliaries")
    if consumer==ORDINARY:
        # The numerical input to Ordinary's raster adapter is modeled centres;
        # the dense covariance solve must not be exposed to large rasters.
        if ((producer!=NATURAL and context.observations is not None and not context.observations.empty)
                or context.auxiliaries or context.validation_reference is not None
                or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
            raise SchemaError("Scoped Raster Ordinary is a model-centre proxy route: no measured observations, scoring rows, auxiliary drift or total uncertainty")
        if min(mid.sizes[a] for a in ("lat","lon"))<3 or mid.sizes["lat"]*mid.sizes["lon"]>128 or final.sizes["lat"]*final.sizes["lon"]>512:
            raise SchemaError("Scoped Raster Ordinary exceeds the bounded centre workload")
        for role in ("cubic_target_grid","raster_cubic_target_grid"):
            stated=context.parameters.get(role)
            if stated is not None and (not isinstance(stated,xr.Dataset) or not stated.identical(mid)):
                raise SchemaError("Cubic target conflicts with the verified intermediate geometry")
    if (f is None or f.dims!=("lat","lon") or f.dtype.kind not in "fiu" or not np.isfinite(f).all()
            or set(f.coords)!={"lat","lon","time"} or f.time.ndim or f.time.dtype.kind!="M"
            or np.isnat(f.time.values) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(raw.variables) or not _utc_declared(raw,f)
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate","cell_mean"}
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or raw.attrs.get("crs")!="EPSG:4326" or not _identity(raw) or _protected(raw.attrs,f.attrs)
            or _protected(f.time.attrs) or raw.attrs.get("source_role",f.attrs.get("source_role")) not in
                {"simulation","forecast","model_estimate"}):
        raise SchemaError("Scoped MetPy needs finite actual model values at one verified UTC, not intervals, levels or scoring data")
    if (str(raw.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(raw.attrs.get("protected","")).strip().casefold() in {"true","1","yes"}):
        raise SchemaError("Scoped MetPy excludes protected model data")
    for name in (*_ROLE_LABELS,"dataset_split"):
        if name in raw and name!=context.variable:
            labels=raw[name]
            if labels.size>65_536 or np.isin(np.char.lower(np.char.strip(labels.values.astype(str))),
                                              list(_PROTECTED)).any():
                raise SchemaError("Scoped MetPy excludes protected model data")
    for g in mid,final:_checked_clock(g,f)
    if len({_identity(g) for g in (raw,mid,final)})!=3:
        raise SchemaError("Scoped MetPy original model, intermediate and final geometry must be distinct resources")
    for native,temp,goal,requested in zip(_axes(raw),_axes(mid),_axes(final),
                                           (context.target_lat,context.target_lon)):
        if not np.array_equal(goal,requested):
            raise SchemaError("Scoped MetPy final centres differ from the declared query")
        if not temp[0]<goal[0]<=goal[-1]<temp[-1]:
            raise SchemaError("Scoped MetPy final centres must differ and stay strictly inside intermediate support")
        if temp[0]<native[0] or temp[-1]>native[-1]:
            raise SchemaError("Scoped intermediate target leaves the original model support")
        if phase=="downstream" and not np.array_equal(native,temp):
            raise SchemaError("Scoped MetPy didn't receive the approved live intermediate axes")
    if phase=="upstream":
        if producer==NATURAL:
            from .open_source_stations import METPY_TARGET_ROLE
            from .metpy_original_cohort import validate

            validate(context)
            authorized=mid.drop_vars("time",errors="ignore")
            original=context.parameters.get(METPY_TARGET_ROLE)
            if original is not None and (not isinstance(original,xr.Dataset) or not original.identical(authorized)):
                raise SchemaError("Only the verified first-stage geometry may guide the Natural Neighbor station fit")
            return replace(context,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                           parameters={**context.parameters,"target_grid":authorized,METPY_TARGET_ROLE:authorized}),True
        if producer in AREA:
            _area_operator(raw,mid,f)
        if producer=="spatial.xarray_cubic":
            existing=context.parameters.get("cubic_target_grid")
            if existing is not None and (not isinstance(existing,xr.Dataset)
                    or not existing.identical(mid.drop_vars("time",errors="ignore"))):
                raise SchemaError("Cubic target conflicts with the verified intermediate geometry")
        if producer=="raster_task.fusion.idw" and context.parameters.get("raster_idw_target_grid") is not None:
            raise SchemaError("Cannot combine independent IDW output geometry with this separate live intermediate geometry")
        if all(np.array_equal(a,b) for a,b in zip(_axes(raw),_axes(mid))):
            raise SchemaError("Intermediate centre operator has no new positions")
        return replace(context,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                       parameters={**context.parameters,"target_grid":mid}),True
    if (not isinstance(parent,dict) or parent.get("algorithm") not in ALLOWED[consumer]
            or (parent.get("report") or {}).get(RECEIPT) is not True
            or (parent.get("report") or {}).get("boundary_extended_pixels",0)!=0):
        raise SchemaError("Scoped MetPy requires the actual live intermediate result without boundary extension")
    if producer==NATURAL:
        context=replace(context,observations=None)
    return context,True


def after(result, context, stage):
    if stage is None:return result
    phase,consumer,producer=stage
    ds=result.data.dataset
    f=ds[context.variable]
    if (f.dims!=("lat","lon") or not np.isfinite(f).all()
            or any(not np.array_equal(ds[a],q) for a,q in (("lat",context.target_lat),("lon",context.target_lon)))
            or "time" not in f.coords or f.time.ndim or f.time.values!=context.sources[0].dataset.time.values):
        raise SchemaError("Scoped MetPy product lost approved grid or actual UTC")
    if phase=="upstream":
        if producer==NATURAL:
            from .gp_observation_interpolation_parent import RECEIPT as FIT

            proof=result.report
            keys=proof.get(FIT) or {}
            if (not keys.get("station_keys") or not keys.get("source_fingerprint")
                    or proof.get("parent_input_role")!="target_geometry" or proof.get("parent_numeric_values_used") is not False
                    or proof.get("verified_observation_epoch")!=str(f.time.values) or proof.get("dropped_records")!=0
                    or proof.get("outside_station_hull_fraction")!=0 or proof.get("nan_fraction")!=0):
                raise SchemaError("Scoped Natural Neighbor must actually fit its independent original same-UTC measured cohort inside its true hull")
            return replace(result,report={**result.report,RECEIPT:True,"live_measured_fit":True})
        if producer in AREA:
            root=context.sources[0].dataset
            y,x=_area_operator(root,context.parameters["target_grid"],root[context.variable])
            numerical=y@root[context.variable].values@x.toarray().T
            if not np.allclose(f.values,numerical,rtol=0,atol=1e-8):
                raise SchemaError("Conservative intermediate values differ from the actual spherical cell overlap")
            return replace(result,report={**result.report,RECEIPT:True,"verified_true_area_intermediate":True})
        return replace(result,report={**result.report,RECEIPT:True})
    if result.report.get("boundary_extended_pixels")!=0:
        raise SchemaError("Scoped MetPy must not invent extension outside its actual upstream centre envelope")
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
    meta=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
              source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(meta)
    f.attrs.update(meta)
    used={ORDINARY:"used_distinct_actual_intermediate_ordinary_values",
          RASTER_NEAREST:"used_distinct_actual_intermediate_nearest_values",
          FINAL:"used_distinct_actual_intermediate_metpy_values"}[consumer]
    return replace(result,report={**result.report,used:True,
                                  "destination_area_statistic_verified":False})
