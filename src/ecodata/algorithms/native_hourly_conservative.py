"""Native conservative model area averages followed only by bounded hourly filling."""
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.spatial.regridding import uses_unverified_centre_support
from .legacy_daily_conservative_station import _bounds, _sweep_order
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .raster_reconstruction_task import overlap_weights
from .station_series import _regular_times

A="spatial.conservative"
B="baseline.temporal_ffill"
KEY="_checked_original_conservative_hourly_route"
RECEIPT="verified_hourly_spherical_native_mean"
MODELED={"forecast","simulation","model"}
MAX_CELLS=262144


def active(f):
    return bool(f is not None and f.dims==("time","lat","lon") and all(f.attrs.get(k)==v for k,v in {
        "units":"K","physical_variable":"air_temperature","spatial_semantics":"cell_mean","temporal_semantics":"instantaneous"}.items()))


def stage(rows,key,context):
    a=rows[key]
    if (a["parameters"] or len(a["parents"])!=1 or
            sum(b["operation"]==B and b["parents"]==[key] and not b["parameters"] for b in rows.values())!=1):
        return False
    raw=rows[a["parents"][0]]
    return (raw["operation"]=="source"
            and active(context.sources[int(raw["parameters"]["source"][6:])].dataset.get(context.variable)))


def plan(context):
    if context.parameters.get(KEY) is not True:
        return None
    original,=context.sources
    d=original.dataset
    v=context.variable; f=d[v]
    g=context.parameters.get("target_grid")
    if (not active(f) or original.history or _held(d,f) or not _identity(d)
            or d.attrs.get("crs")!="EPSG:4326" or d.attrs.get("source_role") not in MODELED
            or f.attrs.get("source_role",d.attrs.get("source_role")) not in MODELED
            or not f.attrs.get("physical_definition") or uses_unverified_centre_support(d,v)
            or {"time_bounds","time_bnds"}&set(d) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or any(m.get(k) for m in (d.attrs,f.attrs) for k in
                   ("fusion_method","algorithm_id","recovery_mask","bias_adjustment_applied","ancillary_variables","uncertainty_variable"))
            or not isinstance(g,xr.Dataset) or set(g.coords)!={"lat","lon"} or not _identity(g) or _identity(g)==_identity(d)
            or g.attrs.get("crs")!="EPSG:4326" or _held(g,f) or f.size>MAX_CELLS or len(f.time)*g.lat.size*g.lon.size>MAX_CELLS
            or min(f.sizes["lat"],f.sizes["lon"],g.lat.size,g.lon.size)<2):
        raise SchemaError("Hourly native conservative needs original modeled area means and separately identified actual target cell bounds, not station points")
    t=_regular_times(d,f,np.timedelta64(1,"h"))
    if len(t)<3 or not np.array_equal(t,t.astype("datetime64[h]")) or np.isinf(f).any():
        raise SchemaError("Hourly native conservative needs actual UTC hours and NaN-only outages")
    mask=np.isfinite(f.values).reshape(len(t),-1)
    seen=mask.all(axis=1)
    if seen.sum()<2 or not np.array_equal(seen,mask.any(axis=1)) or (f.values[np.isfinite(f.values)]<=0).any():
        raise SchemaError("Hourly conservative needs real complete model planes or whole-hour gaps, not incomplete areal contributors")
    weights=[]; names={}
    for axis in ("lat","lon"):
        _,source=_bounds(d,axis); names[axis],goal=_bounds(g,axis)
        x,y=(np.r_[p[0,0],p[:,1]] for p in (source,goal))
        if (y[0]<x[0]-1e-9 or y[-1]>x[-1]+1e-9 or
                not np.array_equal(g[axis],context.target_lat if axis=="lat" else context.target_lon)):
            raise SchemaError("Hourly conservative cannot extrapolate outside approved source or target cells")
        weights.append(overlap_weights(x,y,latitude=axis=="lat"))
    if set(g.data_vars)!=set(names.values()) or all(np.array_equal(g[axis],d[axis]) for axis in ("lat","lon")):
        raise SchemaError("Hourly conservative needs independent distinct target bounds, not replacement data")
    return d,g,names,weights,seen


def run(context,proof,started):
    d,g,names,(wy,wx),seen=proof
    v=context.variable; f=d[v]
    u=np.full((len(seen),g.lat.size,g.lon.size),np.nan)
    sweep,count=_sweep_order(f.shape[-2:],u.shape[-2:])
    if count>MAX_CELLS:
        raise SchemaError("Hourly conservative intermediate exceeds bounded area budget")
    for i in np.flatnonzero(seen):
        plane=f.values[i]
        u[i]=(wx@(wy@plane).T).T if sweep=="latitude" else wy@(wx@plane.T).T
    labels=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                areal_support_status="exact_spherical_overlap_of_modeled_cell_means",**{RECEIPT:True})
    out=xr.Dataset({v:(f.dims,u,{**f.attrs,**labels})},coords=dict(time=d.time,lat=g.lat,lon=g.lon),
                   attrs={**d.attrs,**labels})
    for axis,name in names.items():
        out[name]=g[name]
        out[axis].attrs.update(bounds=name)
    report=dict(**{RECEIPT:True},preserved_cell_means=True,actual_whole_outage_hours=int((~seen).sum()),
                spatial_sweep=sweep,intermediate_plane_cells=count,measured_point_inferred=False)
    rec=TransformRecord(A,report,f.size,u.size,perf_counter()-started)
    return AlgorithmResult(EcoDataBundle(out,(rec,)),A,report)
