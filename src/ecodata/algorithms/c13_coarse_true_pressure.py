from dataclasses import replace
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity
from .open_source_spatial import finish
from .pressure_plane import _pressure_axes,_verified_values,_utc_snapshot
from .raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.spatial.regridding import uses_unverified_centre_support

A="raster_task.coarse_consistency"
B="vertical.metpy"
KEY="_c13_actual_pressure_area_projection"

def compile_at(records,key,ctx):
    a=records[key]
    if (a["operation"]!=A or len(a["parents"])!=1 or a["parameters"]
            or not any(r["operation"]==B and r["parents"]==[key] for r in records.values())):return False
    root=records[a["parents"][0]]
    if root["operation"]!="source":return False
    source=ctx.sources[int(root["parameters"]["source"][6:])].dataset
    f=source.get(ctx.variable)
    return f is not None and f.ndim==3 and bool(_pressure_axes(f))

def plan(ctx):
    old,=ctx.sources;raw=old.dataset;v=ctx.variable;f=raw[v]
    other=ctx.parameters.get("coarse_reference")
    if not isinstance(other,xr.Dataset) or v not in other:raise SchemaError("Missing actual independent coarse measured pressure profile")
    anchors=other[v]
    pa,pb=_pressure_axes(f),_pressure_axes(anchors)
    if (old.history or len(pa)!=1 or len(pb)!=1 or pa[0].name!=pb[0].name
        or "z" in f.coords or "z" in anchors.coords or ctx.validation_reference is not None
        or ctx.parameters.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty")
        or not _identity(raw) or not _identity(other) or _identity(raw)==_identity(other)
        or raw.attrs.get("source_role") not in {"forecast","simulation","model"}
        or other.attrs.get("source_role") not in {"measured","observation","original_measurement"}
        or anchors.attrs.get("source_role",other.attrs.get("source_role")) not in {"measured","observation","original_measurement"}
        or other.attrs.get("ecodata_resource_provenance",other.attrs.get("source_role")) not in {"measured","observation","original_measurement"}):
        raise SchemaError("Pressure area projection needs true distinct original model and independently measured coarse pressure areas, not held or detached data")
    axis=pa[0].name; za,zb=(_verified_values(q) for q in (pa[0],pb[0]))
    keys=("units","physical_variable","physical_definition","temporal_semantics","spatial_semantics","cell_methods")
    if (len(za)<3 or len(za)>12 or not np.array_equal(za,zb) or pa[0].attrs["units"]!=pb[0].attrs["units"]
        or tuple(f.attrs.get(k) for k in keys)!=tuple(anchors.attrs.get(k) for k in keys)
        or not all(f.attrs.get(k) for k in keys)
        or tuple(f.attrs[k] for k in keys[-3:])!=("instantaneous","cell_mean","area: mean")
        or f.size>65536 or anchors.size>=f.size or not np.array_equal(raw.time,other.time)):
        raise SchemaError("Pressure area projection needs the same exact real pressures, clock, quantity, unit and areal mean support")
    for ds,field in ((raw,f),(other,anchors)):
        if (ds.attrs.get("crs")!="EPSG:4326" or field.dims!=(axis,"lat","lon") or _held(ds,field)
            or any(marker in ds for marker in ("time_bounds","time_bnds"))
            or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
            or uses_unverified_centre_support(ds,v) or not np.isfinite(field).all() or bool((field<0).any())
            or any(attrs.get(k) for attrs in (ds.attrs,field.attrs)
                   for k in ("algorithm_id","fusion_method","bias_adjustment_applied","recovery_mask"))):
            raise SchemaError("Pressure projection needs untouched finite nonnegative original cell-area means")
        _utc_snapshot(ds,field)
    for k in ("lat","lon"):
        first,second=[ds[k].attrs.get("bounds") or ds[k].encoding.get("bounds") for ds in (raw,other)]
        if first not in raw or second not in other:raise SchemaError("Actual native and coarser pressure-cell CF bounds required")
        x,y=(grid_edges(ds,k) for ds in (raw,other))
        if len(y)>=len(x) or not np.allclose(x[[0,-1]],y[[0,-1]],rtol=0,atol=1e-10):
            raise SchemaError("Independent measured pressure areas must be genuinely coarser within the same trusted footprint")
        if (requested:=getattr(ctx,"target_"+k)) is not None and not np.array_equal(requested,raw[k]):
            raise SchemaError("Pressure area solver cannot swap or move the native fine target")
    target=ctx.parameters.get("target_grid")
    if target is not None and (not isinstance(target,xr.Dataset) or any(k not in target or not np.array_equal(target[k],raw[k])
            or not np.array_equal(grid_edges(target,k),grid_edges(raw,k)) for k in ("lat","lon"))):
        raise SchemaError("Explicit pressure solve target must match all original fine cell bounds")
    def local(j):
        # Pressure matching was already physically verified above. The
        # existing projector handles real spatial support of one plane.
        sub=raw.isel({axis:j},drop=True)
        coarse=other.isel({axis:j},drop=True)
        params={k:z for k,z in ctx.parameters.items() if k!=KEY}
        params["coarse_reference"]=coarse
        return replace(ctx,sources=(replace(old,dataset=sub),),parameters=params,
                       target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values))
    return raw,other,axis,local

def execute(ctx,plugin,planned):
    from scipy import sparse
    from time import perf_counter
    start=perf_counter()
    raw,other,axis,local=planned; v=ctx.variable
    products=[plugin.run(local(j)).data.dataset for j in range(raw.sizes[axis])]
    d=products[0].drop_vars(v).assign_coords({axis:raw[axis]})
    d[v]=xr.concat([z[v] for z in products],dim=raw[axis],coords="minimal",compat="equals",join="exact").transpose(axis,"lat","lon")
    op=sparse.kron(overlap_weights(grid_edges(d,"lat"),grid_edges(other,"lat"),latitude=True),
                   overlap_weights(grid_edges(d,"lon"),grid_edges(other,"lon")),format="csr")
    all_layers=d[v].values.reshape(raw.sizes[axis],-1)
    wanted=other[v].values.reshape(raw.sizes[axis],-1)
    error=float(np.max(abs((op@all_layers.T).T-wanted)))
    if not np.isfinite(error) or error>1.e-7 or not np.array_equal(d[axis],raw[axis]):
        raise SchemaError("Actual native pressure slices must reproduce each separate original coarse area constraint")
    role=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              areal_support_status="estimated_cell_mean_constrained_to_verified_coarse_area")
    d.attrs.update(role);d[v].attrs.update(role)
    return finish(ctx,plugin.spec,d,dict(actual_pressure_spherical_solves=len(products),
          actual_original_coarse_pressure_measurements=True,coarse_max_abs_error=error,
          actual_original_pressure_unit=raw[axis].attrs["units"],selected_native_pressure_levels=raw[axis].values.tolist(),
          fine_observations_created=False),start)
