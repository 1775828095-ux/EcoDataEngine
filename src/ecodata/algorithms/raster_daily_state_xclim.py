"""Daily state snapshots, never daily interval means, from checked raster interpolation."""
import re
import numpy as np
import pandas as pd
import xarray as xr

PRODUCER = "_raster_linear_to_actual_daily_xclim"
EDGE = "_actual_daily_raster_linear_xclim_edge"
CLOCK = "verified_daily_state_utc_interpolation"


def checked_producer(context, targets, *, allow_exact=False):
    if context.parameters.get(PRODUCER) is not True:
        return None
    from dataclasses import replace
    from .raster_linear_instant_scope import checked_scope, KEY
    from .raster_reconstruction_task import grid_edges

    source=context.sources[0].dataset
    field=source[context.variable]
    policy=checked_scope(replace(context,parameters=dict(context.parameters,**{KEY:True})),targets)
    if (set(field.coords)!=set(field.dims) or source.attrs.get("crs")!="EPSG:4326"
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or any(key in field.attrs for key in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise ValueError("Xclim raster interpolation needs verified native instantaneous physical data without unreviewed ancillary claims")
    for axis in ("lat","lon"):
        name=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not name or name not in source:
            raise ValueError("Xclim raster interpolation needs the original WGS84 cell footprint")
        grid_edges(source,axis)
    native=pd.DatetimeIndex(field.time.values)
    daily=pd.DatetimeIndex(targets)
    if not np.all(np.diff(daily.values)==np.timedelta64(1,"D")):
        raise ValueError("Direct Xclim requires actual regular UTC daily state snapshots, not subdaily or irregular instants")
    right=native.searchsorted(daily,side="left")
    left=np.where(native.take(right)==daily,right,right-1)
    if (not np.array_equal(native.take(left).normalize(),daily.normalize())
            or not np.array_equal(native.take(right).normalize(),daily.normalize())):
        raise ValueError("Each daily state estimate needs real same-day UTC brackets, not different-day endpoint substitution")
    phase=str(daily[0].time())
    exact=daily.equals(native)
    new=int((~daily.isin(native)).sum())
    if not new and not (allow_exact and exact):
        raise ValueError("No new daily state labels: use exact time selection before Xclim instead of raster interpolation")
    return {"utc_phase":phase,"new_state_instants":new,"source_state_instants":len(daily),"exact":exact,
            "no_full_day_mean_claim":True,"clock_attrs":policy}


def native_gp_receipt(context):
    """A live measured native GP fit changes values at clock labels, not their support."""
    from .raster_reconstruction_task import _utc_declared, grid_edges

    bundle,=context.sources
    event=bundle.history[-1] if bundle.history else None
    if (event is None or event.method!="fusion.gp_residual"
            or type(event.parameters.get("verified_native_utc_frames")) is not int):
        return None
    ds=bundle.dataset
    field=ds[context.variable]
    when=field.coords.get("time")
    if (field.dims!=("time","lat","lon") or when is None or when.dtype.kind!="M"
            or not _utc_declared(ds,field) or ds.attrs.get("crs")!="EPSG:4326"
            or field.attrs.get("temporal_semantics")!="instantaneous"
            or field.attrs.get("physical_variable")!="air_temperature"
            or field.attrs.get("units") not in {"K","degC"}
            or field.attrs.get("source_role")!="model_estimate"
            or "time_bounds" in ds or when.attrs.get("bounds") or when.encoding.get("bounds")
            or event.parameters.get("temporally_interpolated_in_A") is not False
            or when.size<2 or when.size!=event.parameters["verified_native_utc_frames"]
            or event.parameters.get("actual_independent_measured_rows",0)<when.size
            or not np.isfinite(field).all()):
        raise ValueError("Xclim after measured GP needs actual finite native air-temperature UTC state samples, not interval means")
    for axis in ("lat","lon"):
        key=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not key or key not in ds:
            raise ValueError("Xclim after measured GP needs its actual bounded WGS84 footprint")
        grid_edges(ds,axis)
    times=pd.DatetimeIndex(when.values)
    if times.hasnans or not np.all(np.diff(times.values)==np.timedelta64(1,"D")):
        raise ValueError("Xclim after measured GP needs original contiguous same-phase daily UTC state samples")
    return dict(utc_phase=str(times[0].time()),new_state_instants=len(times),
                source_state_instants=len(times),no_full_day_mean_claim=True,
                independent_measured_gp_native=True)


def complete_state_months(clock):
    days=clock.normalize()
    if days[0].day!=1 or days[-1]+pd.Timedelta(days=1)!=days[-1]+pd.offsets.MonthBegin(1):
        raise ValueError("Cressman state statistics need complete original UTC calendar months")
    first=pd.date_range(days[0],days[-1],freq="MS")
    lengths=np.diff(np.r_[days.searchsorted(first),len(days)])
    if not np.array_equal(lengths,first.days_in_month):
        raise ValueError("Cressman state statistics cannot omit native days or substitute incomplete months")
    return tuple(int(n) for n in lengths)


def checked_consumer(context):
    p=context.parameters
    if EDGE not in p:
        return None
    receipt=p[EDGE]
    if (not isinstance(receipt,dict) or receipt.get("no_full_day_mean_claim") is not True):
        raise ValueError("Xclim needs an actual raster interpolation daily-state support receipt")
    field=context.sources[0].dataset[context.variable]
    clock=pd.DatetimeIndex(field.time.values)
    if (len(clock)!=receipt.get("source_state_instants") or not np.all(np.diff(clock.values)==np.timedelta64(1,"D"))
            or any(str(t.time())!=receipt.get("utc_phase") for t in clock)
            or field.attrs.get("temporal_semantics")!="instantaneous"):
        raise ValueError("Direct Xclim requires actually sampled daily UTC phases")
    if receipt.get("independent_measured_cressman_native") and p.get("target_frequency")=="MS":
        if (p.get("temporal_semantics")!="state" or p.get("statistic")!="mean" or p.get("ape_complete_periods")):
            raise ValueError("Calendar Cressman xclim averages actual state samples, not manufactured day means or totals")
        return receipt,complete_state_months(clock)
    if (p.get("temporal_semantics")!="state" or p.get("statistic")!="mean" or p.get("ape_complete_periods")
            or not isinstance(p.get("target_frequency"),str) or not re.fullmatch(r"[2-9][0-9]*D|1[0-9]+D",p["target_frequency"])):
        raise ValueError("Direct Xclim can only average instantaneous daily state samples over explicit complete day groups, not daily interval means/totals")
    width=int(p["target_frequency"][:-1])
    if len(clock)%width:
        raise ValueError("Direct Xclim requires full groups of actually sampled daily UTC phases")
    return receipt,width


def record_consumer(context,out,verification):
    if verification is None:
        return {}
    receipt,width=verification
    ds=context.sources[0].dataset
    field=ds[context.variable]
    clocks=field.time.values
    widths=np.asarray(width) if isinstance(width,tuple) else np.full(len(clocks)//width,width)
    first=np.r_[0,np.cumsum(widths)[:-1]]
    if (out.sizes["time"]!=len(widths)
            or not np.array_equal(out.time.values,pd.DatetimeIndex(clocks[first]).normalize().values)
            or not bool((out.contributing_sample_count==xr.DataArray(widths,dims=("time",),coords={"time":out.time})).all())):
        raise ValueError("Xclim sampled-state result changed its expected groups or real contributing counts")
    from .raster_linear_baseline_successor import maintain_footprint
    out=maintain_footprint(ds,out)
    target=out[context.variable]
    original="daily_state_sample_utc"
    out[original]=(original,clocks,{"time_basis":"UTC","meaning":"modeled same-phase UTC daily state samples, not full-day means"})
    target=out[context.variable]
    target.attrs.update(source_temporal_semantics="instantaneous",temporal_semantics="period_statistic",
        physical_definition="Mean of same-phase daily instantaneous modeled samples, not continuous daily or period mean",
        daily_state_sample_utc=original,source_role="model_estimate")
    if receipt.get("independent_measured_gp_native"):
        for name in ("uncertainty_variable","ancillary_variables"):
            target.attrs.pop(name,None)
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    return out,dict(source_state_utc_phase=receipt["utc_phase"],verified_daily_sample_counts=list(width) if isinstance(width,tuple) else width,
        modeled_daily_instants=receipt["new_state_instants"],full_day_interval_mean=False,
        **({"verified_native_measured_gp_daily_samples":True,"conditional_gp_sigma_propagated":False}
           if receipt.get("independent_measured_gp_native") else {}))
