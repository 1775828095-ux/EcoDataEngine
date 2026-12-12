"""Transfer a modeled anomaly between two actual matching monthly mean supports."""
import numpy as np
import pandas as pd

_XCLIM="temporal.xclim_statistics"


def checked_monthly_mean_pair(context, fine_index, desired):
    from .raster_reconstruction_task import _utc_declared
    from .xclim_monthly_support import _one_period_per_selected_month, _START, _END, _COUNT

    sources=[context.sources[j] for j in (fine_index,1-fine_index)]
    v=context.variable
    recorded=[q.history[-1] if q.history else None for q in sources]
    if not any(ev and ev.method==_XCLIM and q.dataset[v].attrs.get("temporal_semantics")=="interval_mean"
               for ev,q in zip(recorded,sources)):
        return None
    fields=[q.dataset[v] for q in sources]
    if not all(ev and ev.method==_XCLIM and ev.parameters.get("statistic")=="mean"
               and ev.parameters.get("target_frequency") in {"MS","1MS"} for ev in recorded):
        raise ValueError("Visible monthly means require two actual Xclim calendar mean execution records")
    if (not context.parameters.get("residual_strength",0)>0
            or not all(isinstance(t,str) and len(t)>12 and ":" in t for t in desired)):
        raise ValueError("Visible monthly means require positive fine contribution and explicit actual UTC month labels")
    plan=[]
    metas=("physical_variable","physical_definition","units")
    for q,f in zip(sources,fields):
        ds=q.dataset; t=f.time; name=t.attrs.get("bounds") or t.encoding.get("bounds")
        if (f.dims!=("time","lat","lon") or set(f.coords)!=(set(f.dims)|{_START,_END,_COUNT}) or f.size>2_000_000
                or f.attrs.get("temporal_semantics")!="interval_mean" or f.attrs.get("units")!="K"
                or f.attrs.get("physical_variable") not in {"temperature","air_temperature"}
                or any(not f.attrs.get(k) or f.attrs[k]!=fields[0].attrs[k] for k in metas)
                or any(k in f.attrs for k in ("recovery_mask","uncertainty_variable","ancillary_variables"))
                or ds.attrs.get("crs")!="EPSG:4326" or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
                or not _utc_declared(ds,f) or t.dtype.kind!="M" or not name or name not in ds
                or not np.isfinite(f.values).all()):
            raise ValueError("Visible monthly needs true UTC full-month temperature and original modeled geometry, not instantaneous or unverified values")
        edges=ds[name]
        expected=_one_period_per_selected_month(f)
        if not np.array_equal(edges.values,expected):
            raise ValueError("Visible monthly needs the actual Xclim CF interval proof on each independent source")
        clock=pd.DatetimeIndex(t.values)
        start,end=edges.values.T if edges.shape==(len(t),2) else ([],[])
        if (edges.ndim!=2 or edges.dims[0]!="time" or edges.dtype.kind!="M" or len(start)!=len(t)
                or len(clock)<2 or clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing
                or not np.array_equal(clock.values,start) or not np.all(clock.is_month_start)
                or not np.array_equal(clock.normalize().values,start)
                or not np.array_equal((clock+pd.offsets.MonthBegin(1)).values,end)
                or not np.array_equal(start[1:],end[:-1])):
            raise ValueError("Visible monthly intervals must be actual matching UTC month starts and ends")
        counts=ds.get("contributing_sample_count")
        days=(end-start).astype("timedelta64[D]").astype(int)
        if (counts is None or counts.dims!=f.dims or not np.all(counts.values==days[:,None,None])):
            raise ValueError("Visible monthly needs actual original complete daily support for both monthly inputs")
        for axis in ("lat","lon"):
            raw=np.asarray(f[axis])
            if raw.ndim!=1 or len(raw)<2 or not np.isfinite(raw).all() or not np.all(np.diff(raw)>0):
                raise ValueError("Visible monthly needs actual ordered regional grid centres")
        source=ds.attrs.get("source_id")
        if not isinstance(source,str) or not source.strip():
            raise ValueError("Visible monthly needs identified independent modeled sources")
        plan.append((source,clock,edges.values))
    if (plan[0][0].strip().casefold()==plan[1][0].strip().casefold()
            or not np.array_equal(plan[0][2],plan[1][2])):
        raise ValueError("Visible monthly needs separately sourced identical full UTC month intervals")
    requested=pd.DatetimeIndex(desired)
    positions=plan[0][1].get_indexer(requested)
    if (len(requested)<2 or requested.tz is not None or requested.hasnans or not requested.is_unique
            or not requested.is_monotonic_increasing or (positions<0).any()):
        raise ValueError("Visible monthly only accepts exactly the original UTC month labels; no partial-period retiming")
    for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)):
        fine,low=[np.asarray(f[axis]) for f in fields]
        dst=np.asarray(wanted,dtype=float)
        if (dst.ndim!=1 or len(dst)<2 or not np.isfinite(dst).all() or not np.all(np.diff(dst)>0)
                or dst.min()<fine.min() or dst.max()>fine.max() or fine.min()<low.min() or fine.max()>low.max()):
            raise ValueError("Visible monthly target centres must fall within actual fine and coarse support")
    return requested,plan[0][2][positions,:],tuple(x[0] for x in plan)


def apply_monthly_mean_pair(context,fine_index,plan,spec,started):
    from .open_source_spatial import finish
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    requested,month_edges,model_ids=plan
    v=context.variable
    fine,coarse=(context.sources[j].dataset[v].sel(time=requested) for j in (fine_index,1-fine_index))
    background=coarse.interp(lat=fine.lat,lon=fine.lon,method="linear")
    out=(background+context.parameters["residual_strength"]*(fine-background)).interp(
        lat=list(context.target_lat),lon=list(context.target_lon),method="linear").to_dataset(name=v)
    if not np.isfinite(out[v]).all() or not np.array_equal(out.time.values,requested.values):
        raise ValueError("Visible monthly produced invalid values or dates instead of the actual matching intervals")
    out["time_bounds"]=(("time","bounds"),month_edges)
    out.time.attrs.update(time_basis="UTC",timezone="UTC",bounds="time_bounds")
    for n in ("time","time_bounds"):
        out[n].encoding["units"]="days since 2000-01-01 00:00:00"
    evidence=dict(spatial_semantics="grid_estimate",source_role="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                  spatial_support_basis="matched full UTC-month modeled centre estimates, not areal observations")
    out.attrs.update(evidence)
    out[v].attrs.update(dict(fine.attrs,**evidence,temporal_semantics="interval_mean"))
    result=finish(context,spec,out,dict(independently_matched_complete_monthly_means=True,
        original_utc_month_bounds_preserved=True,no_time_interpolation=True,
        native_distinct_model_sources=list(model_ids),destination_area_statistic_verified=False),started)
    ds=result.data.dataset
    for key in tuple(ds[v].attrs):
        if key.startswith("xclim_"):
            ds[v].attrs.pop(key)
    return result
