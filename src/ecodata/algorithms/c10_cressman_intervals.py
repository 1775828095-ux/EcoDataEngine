"""Cressman per original measured hourly average; B receives genuine CF intervals."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.algorithms.contracts import AlgorithmResult
from .live_temporal_geometry import _held
from .native_metpy_daily import _axes
from .native_nearest_edk import _identity,_protected,_PROTECTED
from .raster_reconstruction_task import _utc_declared

A="station.metpy_cressman"
LINEAR="station.metpy_linear"
PRODUCERS={A,LINEAR}
B="temporal.semantic_resample"
STAGE="_c10_verified_cressman_interval_hours"
FREQ="_c10_cressman_interval_frequency"


def compile_stages(records):
    steps={}
    for k,b in records.items():
        if b["operation"]!=B or len(b["parents"])!=1:continue
        p,=b["parents"];a=records[p]
        if (a["operation"] in PRODUCERS and len(a["parents"])==1 and records[a["parents"][0]]["operation"]=="source"
                and sum(p in row["parents"] for row in records.values())==1):
            root=records[a["parents"][0]]["parameters"]["source"]
            steps[p]=(int(root[6:]),b["parameters"].get("target_time_frequency"))
    return steps


def prepare(context,requested):
    original,=context.sources;d=original.dataset
    f=d.get(context.variable)
    target=_axes(context.parameters.get("target_grid"))
    obs=context.observations
    if (original.history or f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or f.size>131072 or not 4<=f.sizes["time"]<=192 or d.attrs.get("crs")!="EPSG:4326"
            or not _identity(d) or _identity(d)==_identity(target) or _held(d,f) or not _utc_declared(d,f)
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or f.attrs.get("temporal_semantics")!="interval_mean" or not f.attrs.get("physical_definition")
            or context.auxiliaries or context.model_constraints.get("require_uncertainty")
            or not isinstance(obs,pd.DataFrame) or not _identity(obs) or len({_identity(d),_identity(target),_identity(obs)})!=3
            or _protected(obs.attrs) or obs.attrs.get("temporal_semantics")!="interval_mean"
            or obs.attrs.get("time_basis")!="UTC" or obs.attrs.get("crs")!="EPSG:4326"
            or obs.attrs.get("physical_definition")!=f.attrs["physical_definition"]
            or obs.attrs.get("source_role") not in {"measured","observations","station_observations"}
            or obs.attrs.get("ecodata_resource_provenance")!="measured"
            or not {"time","unit","variable","interval_start","interval_end","station_id","latitude","longitude",
                    "value","split","qc_flag"}<=set(obs.columns) or obs.shape[0]>16384
            or set(obs.unit)!={"K"} or set(obs.variable)!={"air_temperature"} or set(obs.split)!={"train"}
            or not obs.qc_flag.eq("VALID").all()
            or any(obs[label].astype(str).str.strip().str.casefold().isin(_PROTECTED).any()
                   for label in ("source_role","split","partition","dataset_split","data_role") if label in obs)
            or not np.isfinite(obs[["latitude","longitude","value"]].to_numpy(float)).all()
            or any(not np.array_equal(target[k],axes) for k,axes in (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("Cressman hourly intervals need separate same-quantity measured averages, actual fixed geometry and unprotected UTC, not point snapshots")
    clock=f.time
    name=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    physical=d.get(name)
    if (clock.dtype.kind!="M" or physical is None or physical.dtype.kind!="M" or physical.shape!=(clock.size,2)
            or np.isnat(physical.values).any() or np.isnat(clock.values).any()
            or not np.all(np.diff(clock.values)==np.timedelta64(1,"h"))
            or not np.array_equal(physical.values[:,1],clock.values)
            or not np.all(physical.values[:,1]-physical.values[:,0]==np.timedelta64(1,"h"))):
        raise SchemaError("Cressman requires actual continuous end-labelled UTC hourly intervals, not inferred dates")
    frequency=pd.tseries.frequencies.to_offset(requested or context.parameters.get("target_time_frequency"))
    try:
        span=frequency.nanos//3_600_000_000_000
        exact=frequency.nanos==span*3_600_000_000_000
    except (ValueError,AttributeError):
        raise SchemaError("Measured Cressman interval aggregation needs a fixed whole number of consecutive UTC hours") from None
    if not exact or not 2<=span<=24 or len(clock)%span:
        raise SchemaError("Measured Cressman interval aggregation needs all complete requested UTC periods; no partial or invented hours")
    def decode(a):
        return pd.to_datetime(a,errors="raise",format="mixed",utc=True).dt.tz_localize(None)
    times=decode(obs.time);lo=decode(obs.interval_start);hi=decode(obs.interval_end)
    if (not np.array_equal(np.unique(times),clock.values)
            or not np.array_equal(times.values,hi.values) or not (hi-lo==pd.Timedelta(hours=1)).all()):
        raise SchemaError("Every measured source interval must match the actual UTC support, not a reported time point")
    by_hour=[]
    fixed=None
    for stamp in clock.values:
        group=obs.loc[times==pd.Timestamp(stamp)].copy()
        group.time=decode(group.time)
        sites=group.sort_values("station_id")[["station_id","latitude","longitude"]].reset_index(drop=True)
        if ((fixed is not None and not sites.equals(fixed)) or not 5<=len(group)<=64
                or group.station_id.isna().any() or group.station_id.astype(str).str.strip().eq("").any()
                or group.duplicated("station_id").any() or group.duplicated(["latitude","longitude"]).any()
                or not group.latitude.between(-90,90,inclusive="neither").all()
                or not group.longitude.between(-180,180,inclusive="neither").all()):
            raise SchemaError("Each actual UTC hour must contain the same independent valid measured station network")
        fixed=sites
        by_hour.append(group)
    return (f,target,by_hour),physical,span


def run(context,plugin,scope):
    from time import perf_counter
    from metpy.interpolate import interpolate_to_points
    from .open_source_stations import station_inputs,metpy_geometry_context

    started=perf_counter()
    method=plugin.spec.id;family="Cressman" if method==A else "Linear"
    (f,target,groups),physical,span=scope
    src=context.sources[0]
    held=src.dataset
    v=context.variable
    computed=[]
    for i,group in enumerate(groups):
        # Same registered MetPy Cressman kernel and admitted station geometry,
        # on one actual averaged cohort at a time. No instant claim is needed
        # or made in order to interpolate a time-averaged field spatially.
        frame=held.isel(time=i)
        local=replace(context,sources=(replace(src,dataset=frame),),observations=group)
        _,geo,axes,train,points,query,outside,dropped=station_inputs(metpy_geometry_context(local))
        if (axes!=("lat","lon") or dropped or len(train)!=len(group) or outside.any()
                or any(not np.array_equal(geo[k],target[k]) for k in axes)):
            raise SchemaError("Each true Cressman observation interval needs complete in-hull station support")
        options={k:context.parameters[k] for k in ("minimum_neighbors","search_radius") if k in context.parameters}
        value=(interpolate_to_points(points,train.value.to_numpy(float),query,interp_type="cressman",**options)
               if method==A else interpolate_to_points(points,train.value.to_numpy(float),query,interp_type="linear"))
        if not np.isfinite(value).all():
            raise SchemaError("Cressman cannot fabricate missing station influence for a measured interval")
        computed.append(value.reshape((target.sizes["lat"],target.sizes["lon"])))
    meta=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
        spatial_semantics="grid_estimate",temporal_semantics="interval_mean",
        areal_support_status="unverified_centre_estimate",
        spatial_support_basis=f"{family} centre estimates from each measured UTC hourly average; not constructed hours")
    ds=xr.Dataset({v:(f.dims,np.stack(computed),{**f.attrs,**meta})},
                    coords=dict(time=f.time,lat=target.lat,lon=target.lon),attrs={**held.attrs,**meta})
    ds[physical.name]=physical
    ds.time.attrs={**held.time.attrs,"bounds":physical.name,"timezone":"UTC"}
    ds.time.encoding={k:w for k,w in held.time.encoding.items() if k!="bounds"}
    report={STAGE:True,"backend":plugin.spec.backend,"actual_interval_station_method":method,"genuine_UTC_hour_intervals":len(physical),
            "complete_hours_per_requested_bin":int(span),"held_observations_used":False,
            "point_measurements_created":False,"parent_numeric_values_used":False,
            "measurement_rows":sum(len(q) for q in groups)}
    record=TransformRecord(method,report,int(f.size),int(ds[v].size),perf_counter()-started)
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(record,)),method,report)


def finish(context,result,parent):
    report=parent.get("report") or {}
    if (parent.get("algorithm") not in PRODUCERS or report.get(STAGE) is not True
            or report.get("actual_interval_station_method")!=parent["algorithm"]):return result
    source=context.sources[0].dataset
    p=source[context.variable];d=result.data.dataset;out=d[context.variable]
    n=report["complete_hours_per_requested_bin"]
    expected=p.values.reshape(-1,n,*p.shape[1:]).mean(1)
    old=source[source.time.attrs["bounds"]].values
    expected_bounds=old.reshape(-1,n,2)[:,[0,-1],[0,1]]
    if (not np.allclose(expected,out.values,atol=1e-10,rtol=0)
            or "time_bounds" not in d or not np.array_equal(d.time_bounds,expected_bounds)
            or not np.isfinite(out).all() or not all(np.array_equal(out[k],p[k]) for k in ("lat","lon"))):
        raise SchemaError("Temporal resampler must use exactly the actual Cressman interval products and support")
    tags=dict(spatial_semantics="grid_estimate",temporal_semantics="interval_mean",
            areal_support_status="unverified_centre_estimate")
    d.attrs.update(tags);out.attrs.update(tags)
    # Serialize both sides of the already verified bounds in one CF unit.
    encoded=source.time.encoding.get("units","seconds since 1970-01-01")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]=encoded
    family="cressman" if parent["algorithm"]==A else "linear"
    return replace(result,report={**result.report,f"actual_hourly_{family}_interval_products_used":True,
                  "verified_independent_hourly_station_values":True,"verified_complete_UTC_bins":len(expected)})
