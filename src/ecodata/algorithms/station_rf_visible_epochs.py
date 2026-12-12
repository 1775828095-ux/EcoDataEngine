"""Direct joint forest -> Visible: true same-hour fits, not copied or forecast hours."""
from dataclasses import replace
import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .open_source_stations import verified_station_epoch
from .raster_reconstruction_task import _utc_declared, grid_edges
from .station_rf_native_roles import CLOCK as SINGLE_CLOCK
from .workflow_station_ports import MEASURED

A = "fusion.station_rf_joint"
WEATHER = "fusion.station_rf_weather"
BACKGROUND = "fusion.station_rf_background"
BCLOCK = "actual_background_RF_train_only_UTC_epochs"
BMASK = "background_rf_native_fitted_cells"
SEMANTIC = {"temporal.semantic", "temporal.semantic_resample"}
B = "fusion.visible_anchor_residual"
KEY = "_live_joint_RF_before_direct_visible"
CLOCK = "actual_joint_RF_train_only_UTC_epochs"
MASK = "joint_rf_native_fitted_cells"
V_SOURCE = "visible_joint_rf_native_anchor_cells"
V_USED = "visible_joint_rf_contributing_anchor_cells"
WCLOCK = "actual_weather_RF_train_only_UTC_epochs"
WMASK = "weather_rf_native_fitted_cells"
WV_SOURCE = "visible_weather_rf_native_anchor_cells"
WV_USED = "visible_weather_rf_contributing_anchor_cells"


def _surface(ds, field):
    time = field.coords.get("time")
    return (field.dims == ("time", "lat", "lon") and set(field.coords) == set(field.dims)
            and field.dtype.kind in "fiu" and ds.attrs.get("crs") == "EPSG:4326"
            and 2 <= field.sizes["time"] <= 24 and field.size <= 98_304
            and time.dtype.kind == "M" and not np.isnat(time.values).any()
            and np.all(np.diff(time.values) > np.timedelta64(0, "ns"))
            and _utc_declared(ds,field) and field.attrs.get("temporal_semantics")=="instantaneous"
            and not ({"time_bounds", "time_bnds", MASK, V_SOURCE, V_USED, WMASK, WV_SOURCE, WV_USED, BMASK} & set(ds.variables))
            and not any(field.attrs.get(k) for k in ("recovery_mask","ancillary_variables","uncertainty_variable"))
            and not (time.attrs.get("bounds") or time.encoding.get("bounds"))
            and not _protected(ds.attrs,field.attrs) and np.isfinite(field.values).all())


def _axes(ds, *, declared):
    for axis,limit in (("lat",90.),("lon",180.)):
        name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if declared and (not name or name not in ds):
            raise ValueError("Native joint RF anchors require actual original grid cell boundaries")
        edges=grid_edges(ds,axis)
        if abs(edges).max()>limit:
            raise ValueError("Native joint RF anchors require finite valid regional WGS84 coordinates")


def scope(context, *, group="joint"):
    """Only the exact registered route can enable bounded same-hour job fanout."""
    if context.parameters.get(KEY) is not True or group not in {"joint", "weather","background"}:
        return None
    if len(context.sources)!=1:
        raise ValueError("Native joint RF needs one true background")
    original, = context.sources
    ds=original.dataset
    field=ds[context.variable]
    if field.dims==("lat","lon"):
        return None  # Same 2D input keeps the existing single-hour public contract.
    if len(context.auxiliaries)!=1 or context.semantic_type!="continuous":
        raise ValueError("Native joint RF needs one separate timed physical covariate resource")
    cov=context.auxiliaries[0]
    raw=context.observations
    ids=[_identity(x) for x in (ds,cov,raw)] if isinstance(raw,pd.DataFrame) else []
    if (not _surface(ds,field) or ds.attrs.get("source_role") not in {"model","model_estimate","simulation","forecast"}
            or not field.attrs.get("physical_variable") or not field.attrs.get("units") or not field.attrs.get("physical_definition")
            or not all(x is not None and np.array_equal(ds[axis],x)
                       for axis,x in (("lat",context.target_lat),("lon",context.target_lon)))
            or len(ids)!=3 or None in ids or "" in ids or len(set(ids))!=3
            or raw.attrs.get("source_role") not in MEASURED or raw.attrs.get("crs")!="EPSG:4326"
            or raw.attrs.get("temporal_semantics")!="instantaneous" or _protected(raw.attrs,cov.attrs)
            or context.parameters.get("observation_crs")!="EPSG:4326"
            or not {"station_id","time","latitude","longitude","split","qc_flag","variable","unit","value"}<=set(raw)
            or not raw.split.eq("train").all() or not raw.qc_flag.eq("VALID").all()
            or set(raw.variable)!={field.attrs["physical_variable"]} or set(raw.unit)!={field.attrs["units"]}
            or any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in raw)
            or len(raw)>6000):
        raise ValueError("Native joint RF needs complete bounded UTC surface models, distinct physical covariates, and separate train-only measured stations")
    _axes(ds,declared=True)
    features=context.parameters.get("feature_groups",{}).get(group,())
    if (not 2<=len(features)<=8 or not all(name in cov and name!=context.variable
                   and _surface(cov,cov[name]) and cov[name].attrs.get("physical_variable")
                   and cov[name].attrs.get("units") and np.array_equal(cov.time,field.time)
                   for name in features)):
        raise ValueError("Native joint RF covariates need one exact original UTC epoch per background and their own complete physical fields")
    at=pd.DatetimeIndex(pd.to_datetime(raw.time,utc=True,errors="coerce",format="mixed")).tz_localize(None)
    native=pd.DatetimeIndex(field.time.values)
    if at.hasnans or set(at)!=set(native):
        raise ValueError("Native joint RF requires original measured UTC readings at every actual epoch, not nearest times")
    chunks=[]
    for i,label in enumerate(native):
        rows=raw.iloc[np.flatnonzero(at==label)].copy()
        if not 6<=len(rows)<=250 or verified_station_epoch(rows,replace(context,observations=rows))!=label.to_datetime64():
            raise ValueError("Native joint RF needs a complete independently verified measured train cohort at each exact UTC epoch")
        sub=replace(context,sources=(replace(original,dataset=ds.isel(time=i,drop=False)),),observations=rows,
                    auxiliaries=(cov.isel(time=i,drop=False),),parameters={**context.parameters,KEY:False})
        chunks.append(sub)
    return ds,native,chunks,tuple(ids)


def run(plugin,context,proof,started):
    from .open_source_spatial import finish

    original,clock,chunks,ids=proof
    weather=plugin.spec.id==WEATHER
    back=plugin.spec.id==BACKGROUND
    group="background" if back else "weather" if weather else "joint"
    mask_name=BMASK if back else WMASK if weather else MASK
    clock_key=BCLOCK if back else WCLOCK if weather else CLOCK
    frames=[]
    for label,one in zip(clock,chunks):
        actual=plugin.run(one)
        stamp=actual.report.get(SINGLE_CLOCK)
        if (not isinstance(stamp,str) or np.datetime64(stamp)!=label.to_datetime64()
                or actual.report.get("verified_distinct_same_utc_model_covariates") is not True):
            raise ValueError("Joint RF cannot promote a run without its original verified same-UTC measured station cohort")
        frame=actual.data.dataset
        if not np.array_equal(frame.time,label.to_datetime64()) or not all(
                np.array_equal(frame[axis],original[axis]) for axis in ("lat","lon")):
            raise ValueError("Joint RF must preserve actual original model coordinates and clock")
        frames.append(frame[[context.variable]])
    out=xr.concat(frames,dim="time")
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    for axis in ("lat","lon"):
        name=original[axis].attrs.get("bounds") or original[axis].encoding.get("bounds")
        out[name]=original[name].variable
        out[axis].attrs["bounds"]=name
    field=out[context.variable]
    out[mask_name]=(field.dims,np.isfinite(field.values).astype("uint8"))
    out[mask_name].attrs["long_name"]="Cells estimated only by independent same-UTC train-only forest on actual original covariates"
    return finish(context,plugin.spec,out,dict(reference_used=False,**{clock_key:[str(t) for t in out.time.values],
        f"actual_{group}_RF_component_identities":list(ids),
        f"actual_{group}_RF_train_cohort_sizes":[len(c.observations) for c in chunks]},
        temporal_extrapolation=False,multi_epoch_RF_predicts_unobserved_times=False),started)


def before_visible(context,index,targets):
    fine,coarse=(context.sources[i] for i in (index,1-index))
    if not fine.history or fine.history[-1].method not in {A,WEATHER}:
        return None
    report=fine.history[-1].parameters
    weather=fine.history[-1].method==WEATHER
    read=report.get(WCLOCK if weather else CLOCK)
    if read is None:
        return None
    f,c=(s.dataset for s in (fine,coarse))
    ff,cf=(d[context.variable] for d in (f,c))
    mask_name=WMASK if weather else MASK
    mask=f.get(mask_name)
    plain=f.drop_vars(mask_name,errors="ignore")
    ids=report.get("actual_weather_RF_component_identities" if weather else "actual_joint_RF_component_identities",())
    coarse_id=_identity(c)
    from ecodata.spatial.regridding import uses_unverified_centre_support

    if (not _surface(plain,plain[context.variable]) or not _surface(c,cf) or len(ids)!=3 or not coarse_id
            or _identity(f)!=ids[0] or coarse_id in set(ids) or c.attrs.get("source_role") not in MEASURED
            or cf.attrs.get("source_role",c.attrs.get("source_role")) not in MEASURED
            or coarse.history or cf.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(c,context.variable)
            or ff.attrs.get("source_role")!="model_estimate" or ff.attrs.get("spatial_semantics")!="grid_estimate"
            or report.get("multi_epoch_RF_predicts_unobserved_times") is not False
            or read!=[str(t) for t in ff.time.values]
            or not all(ff.attrs.get(k) and ff.attrs[k]==cf.attrs.get(k) for k in ("units","physical_variable","physical_definition"))
            or mask is None or mask.dims!=ff.dims or mask.dtype.kind not in "bui" or not np.all(mask.values==1)
            or not context.parameters.get("residual_strength",0)>0.):
        raise ValueError("Visible needs actual verified joint RF estimates and a distinct independent same-quantity UTC measured coarse source")
    _axes(f,declared=True);_axes(c,declared=True)
    th,tl=pd.DatetimeIndex(ff.time.values),pd.DatetimeIndex(cf.time.values)
    if (not isinstance(targets,(tuple,list)) or not 2<=len(targets)<=64 or any(
            not isinstance(t,str) or ":" not in t or len(t)<=12 for t in targets)):
        raise ValueError("Native joint RF Visible needs explicit distinct UTC requests")
    requested=pd.DatetimeIndex(targets)
    if (requested.hasnans or requested.tz is not None or not requested.is_unique or not requested.is_monotonic_increasing
            or requested[0]<th[0] or requested[-1]>th[-1] or th[0]<tl[0] or th[-1]>tl[-1]):
        raise ValueError("Native joint RF Visible requests and each actual fine anchor must be bracketed by observed coarse UTC")
    for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)):
        if (wanted is None or not np.array_equal(wanted,f[axis]) or c[axis].size>=f[axis].size
                or c[axis].values[0]>f[axis].values[0] or c[axis].values[-1]<f[axis].values[-1]):
            raise ValueError("Native joint RF Visible needs genuinely coarser full coverage of the unchanged fine footprint")
    return f,mask,th,tl,requested,coarse_id,weather


def visible_output(context,out,proof):
    f,mask,th,tl,requested,coarse_id,weather=proof
    group="weather_rf" if weather else "joint_rf"
    v_source,v_used=(WV_SOURCE,WV_USED) if weather else (V_SOURCE,V_USED)
    axis_name=f"{group}_original_utc"
    if not np.array_equal(out.time,requested) or not all(np.array_equal(out[ax],f[ax]) for ax in ("lat","lon")):
        raise ValueError("Visible altered requested UTC or the actual joint RF fine footprint")
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    for axis in ("lat","lon"):
        name=f[axis].attrs.get("bounds") or f[axis].encoding.get("bounds")
        out[name]=f[name].variable
        out[axis].attrs["bounds"]=name
    out[v_source]=mask.rename(time=axis_name).astype("uint8")
    out[axis_name].attrs.update(time_basis="UTC",timezone="UTC")
    for label,index in ((group,th),("measured_coarse",tl)):
        right=index.searchsorted(requested,side="left")
        left=np.where(index.take(right)==requested,right,right-1)
        for side,t in (("left",left),("right",right)):
            out[f"visible_{label}_{side}_native_utc"]=("time",index[t].values,{"time_basis":"UTC"})
        if label==group:
            contribution=(mask.values[left]!=0)|(mask.values[right]!=0)
            out[v_used]=(out[context.variable].dims,contribution.astype("uint8"))
    label="visible_actual_weather_RF" if weather else "visible_actual_joint_RF"
    out[context.variable].attrs.update({f"{label}_anchor_mask":v_source,f"{label}_anchor_contribution_mask":v_used})
    return dict(**{("verified_actual_weather_rf_anchor_epochs" if weather else "verified_actual_joint_rf_anchor_epochs"):len(th)},
                verified_actual_station_rf_anchor_epochs=len(th),verified_observed_coarse_source_id=coarse_id,
                same_native_fine_geometry=True,temporal_extrapolation=False)


def complete_native_baseline(context,report):
    """A temporal gap routine has nothing to fill on genuine full native fits."""
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    mask=ds.get(MASK)
    final=bundle.history[-1] if bundle.history else None
    if (not final or final.method!=A or f is None or not _surface(ds.drop_vars(MASK,errors="ignore"),f)
            or mask is None or mask.dims!=f.dims or mask.dtype.kind not in "bui" or not np.all(mask.values==1)
            or report.get(CLOCK)!=[str(t) for t in f.time.values]
            or report.get("multi_epoch_RF_predicts_unobserved_times") is not False
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or any(context.parameters.get(k) is not None for k in ("target_time_frequency","target_times","target_grid"))
            or any(wanted is not None and not np.array_equal(f[axis],wanted)
                   for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)))):
        return None
    if (labels:=context.parameters.get("raster_target_times")) is not None:
        try: wanted=pd.DatetimeIndex(labels)
        except (TypeError,ValueError,OverflowError): return None
        if wanted.tz is not None or wanted.hasnans or not np.array_equal(wanted,f.time):
            return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason_code="FINITE_ACTUAL_NATIVE_STATION_RF_ALREADY_HAS_ALL_REQUESTED_CLOCKS",
                retained_values=int(f.size),verified_epochs=len(f.time))


def _verified_fitted_series(context):
    if len(context.sources)!=1:
        return None
    bundle,=context.sources
    last=bundle.history[-1] if bundle.history else None
    if not last or last.method not in {A,BACKGROUND}:
        return None
    key=BCLOCK if last.method==BACKGROUND else CLOCK
    flag=BMASK if last.method==BACKGROUND else MASK
    if key not in last.parameters:
        return None
    ds=bundle.dataset
    f=ds.get(context.variable)
    mask=ds.get(flag)
    if (f is None or not _surface(ds.drop_vars(flag,errors="ignore"),f)
            or mask is None or mask.dims!=f.dims or mask.dtype.kind not in "bui" or not np.all(mask.values==1)
            or last.parameters[key]!=[str(t) for t in f.time.values]
            or last.parameters.get("multi_epoch_RF_predicts_unobserved_times") is not False
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"):
        raise ValueError("Native RF interpolation needs actual finite same-UTC model frames and supported time interpolation")
    return ds,f,pd.DatetimeIndex(f.time.values)


def same_temporal_grid(context, ds):
    from .raster_reconstruction_task import grid_edges

    if any(w is not None and not np.array_equal(ds[a],w)
           for a,w in (("lat",context.target_lat),("lon",context.target_lon))):
        return False
    requested=context.parameters.get("target_grid")
    if requested is None:
        return True
    if (not isinstance(requested,xr.Dataset) or set(requested.coords)!={"lat","lon"}
            or requested.attrs.get("crs")!=ds.attrs.get("crs") or _protected(requested.attrs)):
        return False
    bounds=set()
    for axis in ("lat","lon"):
        if not np.array_equal(requested[axis],ds[axis]):
            return False
        name=requested[axis].attrs.get("bounds") or requested[axis].encoding.get("bounds")
        if name:
            if name not in requested or not np.array_equal(grid_edges(requested,axis),grid_edges(ds,axis)):
                return False
            bounds.add(name)
    return set(requested.data_vars)==bounds


def before_semantic(context):
    """Check only the live same-hour forest epoch series, before allocating the target clock."""
    matched=_verified_fitted_series(context)
    if matched is None:
        return None
    source,f,native=matched
    if (context.parameters.get("temporal_interpolation","linear") not in {"linear","nearest"}
            or not same_temporal_grid(context,source)):
        raise ValueError("Native RF semantic interpolation needs supported time interpolation on the same original grid")
    from ecodata.temporal.semantic import normalize_frequency
    from pandas.tseries.frequencies import to_offset

    try:
        frequency=normalize_frequency(context.parameters["target_time_frequency"])
        step=to_offset(frequency).nanos
    except (TypeError,ValueError,KeyError,OverflowError):
        raise ValueError("Native RF semantic interpolation requires a fixed reviewed UTC duration") from None
    first,last=(pd.Timestamp(f.time.values[i]) for i in (0,-1))
    if step<300_000_000_000 or (last-first).value//step>480 or f.shape[1]*f.shape[2]*(1+(last-first).value//step)>2_000_000:
        raise ValueError("Native RF semantic interpolation requires at least a 5 minute step and bounded output")
    return first,last


def semantic_output(context,output,extent):
    ready=pd.DatetimeIndex(output.time.values)
    if ready.empty or ready[0]<extent[0] or ready[-1]>extent[1] or not np.isfinite(output[context.variable]).all():
        raise ValueError("Native RF semantic interpolation cannot invent epochs outside the actual native series")
    source=context.sources[0].dataset
    original=pd.DatetimeIndex(source.time.values)
    right=original.searchsorted(ready)
    left=np.where(original.take(right)==ready,right,right-1)
    family="background" if context.sources[0].history[-1].method==BACKGROUND else "joint"
    for label,i in (("left",left),("right",right)):
        output[f"{family}_rf_semantic_{label}_original_utc"]=("time",original.take(i).values,{"time_basis":"UTC"})
    for axis in ("lat","lon"):
        name=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        output[name]=source[name].variable
        output[axis].attrs["bounds"]=name
    output.time.attrs.update(time_basis="UTC",timezone="UTC")
    return dict(verified_native_rf_semantic_original_epochs=len(original),temporal_extrapolation=False)
