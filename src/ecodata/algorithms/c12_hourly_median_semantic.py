"""One live per-hour spatial median over explicit modeled UTC hour means."""
from time import perf_counter
import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import UnitEngine
from .live_temporal_geometry import _held
from .metpy_centre_handoff import _axes
from .native_daily_median import daily_median_result
from .native_nearest_edk import _identity
from .station_series import _regular_times,_intervals
from .raster_reconstruction_task import _utc_declared

A="spatial.median_filter"
B=frozenset({"temporal.semantic","temporal.semantic_resample"})
KEY="_executor_actual_bounded_hourly_median"
MODES=frozenset({"forecast","model_estimate","simulation"})


def compile_stages(records,ctx):
    result={}
    for b,n in records.items():
        if n["operation"] not in B or len(n["parents"])!=1:continue
        a,=n["parents"];prev=records[a]
        if prev["operation"]!=A or len(prev["parents"])!=1:continue
        node=records[prev["parents"][0]]
        if node["operation"]!="source":continue
        idx=int(node["parameters"]["source"][6:])
        ds=ctx.sources[idx].dataset;f=ds.get(ctx.variable)
        if (f is not None and f.dims==("time","lat","lon") and f.attrs.get("temporal_semantics")=="interval_mean"
                and f.sizes["time"]>2 and f.time.dtype.kind=="M" and np.any(np.diff(f.time.values)==np.timedelta64(1,"h"))):
            result[a]="produce";result[b]="consume"
    return result


def prepare(ctx):
    s=ctx.sources[0];ds=s.dataset;f=ds[ctx.variable]
    if (s.history or not _identity(ds) or _held(ds,f) or f.dtype.kind!="f"
            or ds.attrs.get("crs")!="EPSG:4326" or not _utc_declared(ds,f) or min(f.shape[1:])<3 or f.size>262144
            or ds.attrs.get("source_role") not in MODES or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODES
            or f.attrs.get("temporal_semantics")!="interval_mean" or f.attrs.get("physical_variable")!="air_temperature"
            or not UnitEngine().equivalent(f.attrs.get("units",""),"K")
            or f.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate"}
            or ctx.observations is not None or ctx.auxiliaries or not np.isfinite(f).all()):
        raise SchemaError("Independent hourly spatial median needs unprotected finite modeled Kelvin UTC fields; not held rows or observations")
    _axes(ds)
    clk=_regular_times(ds,f,np.timedelta64(1,"h"))
    _,b,label=_intervals(ds,clk,np.timedelta64(1,"h"),required=True)
    if label not in (0,1) or not np.array_equal(b.values[:,0],b.values[:,0].astype("datetime64[h]")):
        raise SchemaError("Hourly spatial median needs actual hour-aligned UTC interval endpoints, not synthetic labels")
    return ds


def run(ctx,plugin,ds):
    return daily_median_result(ctx,plugin.spec,ds,perf_counter(),hourly=True)


def check_bins(ctx,parent):
    from pandas.tseries.frequencies import to_offset
    d=ctx.sources[0].dataset
    r=parent.get("report") or {}
    name=d.time.attrs.get("bounds") or d.time.encoding.get("bounds")
    if (parent.get("algorithm")!=A or r.get("source_utc_hourly_support") is not True
            or r.get("temporal_mixing") is not False or name not in d):
        raise SchemaError("Hourly temporal overlap requires the actual still bounded live spatial median")
    b=d[name].values.astype("datetime64[ns]").astype("int64")
    off=to_offset(ctx.parameters.get("target_time_frequency"))
    hour=3600*10**9
    if (off is None or off.nanos<=hour or off.nanos>24*hour or off.nanos%hour
            or (b[-1,1]-b[0,0])%off.nanos or b[0,0]%off.nanos):
        raise SchemaError("Hourly spatial median can aggregate only complete, actually aligned UTC multi-hour intervals")
