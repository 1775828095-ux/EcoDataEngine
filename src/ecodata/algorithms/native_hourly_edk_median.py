"""Actual same-hour external-drift fits, followed by an independent older station baseline."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .contracts import AlgorithmResult
from .hourly_raster_station_successors import location
from .live_station_residual_surface import surface
from .metpy_centre_handoff import _geometry,_axes
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .open_source_stations import verified_station_epoch
from .station_series import _regular_times
from .station_spatial_hourly_successor import _role_rows

A="fusion.kriging_edk"
B="baseline.temporal_hour_median"
MARKER="actual_independent_same_utc_edk_fits"
KEY="_executor_native_hourly_edk_median"


def compile_at(records,key,context):
    a=records[key]
    if a["operation"]!=A or len(a["parents"])!=1 or a["parameters"]:
        return False
    root=records[a["parents"][0]]
    if root["operation"]!="source":
        return False
    f=context.sources[int(root["parameters"]["source"][6:])].dataset.get(context.variable)
    if f is None or f.dims!=("time","lat","lon") or f.attrs.get("temporal_semantics")!="instantaneous":
        return False
    direct={key}
    direct.update(i for i,row in records.items() if row["operation"]=="bridge.station_series"
                  and row["parents"]==[key] and row["parameters"].get("series_kind")=="hourly")
    return sum(row["operation"]==B and len(row["parents"])==1 and row["parents"][0] in direct
               and not row["parameters"] for row in records.values())==1


def plan(ctx):
    original,=ctx.sources
    d=original.dataset;v=ctx.variable
    f=surface(d,d.get(v),cube=True)
    g=_geometry(ctx.parameters.get("target_grid"),"Actual external-drift target centres")
    target=_axes(g)
    loc=location(ctx,d,g)
    obs=ctx.observations
    if (original.history or _held(d,f) or len(f.time)<4 or not 4<=f.time.size<=24
            or d.attrs.get("source_role") not in {"forecast","simulation"} or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("units")!="K" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or np.isinf(f).any() or np.any(f.values[np.isfinite(f)]<=0)
            or ctx.auxiliaries or ctx.validation_reference is not None or ctx.model_constraints.get("require_uncertainty")
            or ctx.parameters.get("require_uncertainty")
            or ctx.parameters.get("observation_crs")!="EPSG:4326" or not isinstance(obs,pd.DataFrame)
            or obs.attrs.get("physical_definition")!=f.attrs["physical_definition"]
            or {"z","height","pressure","elevation_unit","pressure_unit"}&set(obs.columns)
            or len({_identity(d),_identity(g),_identity(obs),loc["source_id"].strip().casefold()})!=4
            or set(g.coords)!={"lat","lon"} or g.attrs.get("source_role")!="target_geometry"
            or any(a[0]<=f[k].values[0] or a[-1]>=f[k].values[-1] or not np.array_equal(a,axis)
                   for k,a,axis in zip(("lat","lon"),target,(ctx.target_lat,ctx.target_lon)))):
        raise SchemaError("EDK hourly history needs a true fixed temperature prediction geometry, separate local measurements and no locked labels")
    _regular_times(d,f,np.timedelta64(1,"h"))
    mask=np.isfinite(f.values).reshape(f.sizes["time"],-1)
    have=mask.all(axis=1)
    if have.sum()<3 or not np.array_equal(have,mask.any(axis=1)) or not have[0] or not have[-1]:
        raise SchemaError("EDK hourly recovery requires actual complete model planes and genuine whole interior outages")
    groups=_role_rows(obs,d,f.isel(time=have))
    for stamp,q in zip(f.time.values[have],groups,strict=True):
        if (len(q)<8 or not q.latitude.between(f.lat.values[0],f.lat.values[-1]).all()
                or not q.longitude.between(f.lon.values[0],f.lon.values[-1]).all()
                or verified_station_epoch(q,replace(ctx,observations=q))!=stamp):
            raise SchemaError("EDK needs actual within-domain train thermometers for each same UTC drift plane, never replacement measurements")
    return f,g,loc,have,groups


def run(ctx,plugin,scope):
    f,g,loc,have,groups=scope
    source=ctx.sources[0];d=source.dataset;v=ctx.variable
    values=np.full((len(f.time),len(g.lat),len(g.lon)),np.nan)
    count=[]
    started=perf_counter()
    for i,q in zip(np.flatnonzero(have),groups,strict=True):
        local=replace(ctx,sources=(replace(source,dataset=d.isel(time=i)),),observations=q)
        r=plugin.run(local);a=r.data.dataset.get(v)
        if (a is None or a.dims!=("lat","lon") or not np.isfinite(a).all()
                or any(not np.array_equal(a[k],g[k]) for k in ("lat","lon"))
                or r.report.get("method")!="external_drift_kriging"
                or r.report.get("training_count")!=len(q)
                or r.report.get("parent_numeric_values_used") is not True):
            raise SchemaError("Actual per-hour EDK must use the independent measurements and true same-hour numerical drift without changing target support")
        values[i]=a.values
        count.append((str(f.time.values[i]),len(q)))
    meta=dict(spatial_semantics="grid_estimate",source_role="model_estimate",ecodata_resource_provenance="model_estimate",
              areal_support_status=UNVERIFIED_CENTRE_SUPPORT,**{MARKER:True})
    ds=xr.Dataset({v:(f.dims,values,{**f.attrs,**meta})},
                  coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**d.attrs,**meta})
    ds.time.attrs.update(time_basis="UTC",timezone="UTC")
    receipt={MARKER:True,"station_site":loc,"actual_measured_fits":count,"whole_original_gap_hours":int((~have).sum()),
             "conditional_variance_not_total_or_propagated":True,"point_measurements_created":False}
    return AlgorithmResult(replace(source,dataset=ds,
        history=source.history+(TransformRecord(A,receipt,f.size,ds[v].size,perf_counter()-started),)),A,receipt)
