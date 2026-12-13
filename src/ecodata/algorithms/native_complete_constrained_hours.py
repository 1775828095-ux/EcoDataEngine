"""Verified complete native QP products do not need an hourly missing-value kernel."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .raster_reconstruction_task import _utc_declared,grid_edges
from .station_series import _intervals,_regular_times

QP="downscale.qp"
COARSE="raster_task.coarse_consistency"
FFILL="baseline.temporal_ffill"
MEDIAN="baseline.temporal_hour_median"
PAIRS={(QP,FFILL),(COARSE,MEDIAN),(QP,MEDIAN)}
KEY="_actual_complete_measured_coarse_hourly_graph"


def compile_at(rows,k,context):
    row=rows[k]
    if len(row["parents"])!=1 or row["parameters"]:
        return False
    op=row["operation"]
    a=rows[row["parents"][0]]
    if op in {QP,COARSE}:
        if a["operation"]!="source" or not any((op,b["operation"]) in PAIRS and b["parents"]==[k] and not b["parameters"]
                                             for b in rows.values()):
            return False
        f=context.sources[int(a["parameters"]["source"][6:])].dataset.get(context.variable)
        return (f is not None and f.dims==("time","lat","lon") and f.attrs.get("spatial_semantics")=="cell_mean"
                and f.attrs.get("temporal_semantics")==("instantaneous" if op==QP else "interval_mean"))
    return (a["operation"],op) in PAIRS and compile_at(rows,row["parents"][0],context)


def preflight(ds,v):
    f=ds[v]
    meaning=f.attrs.get("temporal_semantics")
    if (f.dims!=("time","lat","lon") or f.attrs.get("spatial_semantics")!="cell_mean"
            or meaning not in {"instantaneous","interval_mean"} or not _utc_declared(ds,f) or not _identity(ds)
            or _held(ds,f) or not 3<=f.sizes["time"]<=48 or f.size>65536 or not np.isfinite(f).all()):
        raise SchemaError("Complete constrained hourly route requires actual finite areas on every original UTC hour")
    step=np.timedelta64(1,"h")
    t=_regular_times(ds,f,step)
    if not np.array_equal(t,t.astype("datetime64[h]")):
        raise SchemaError("Complete constrained hourly route cannot move or invent the native UTC clock")
    bound=None
    if meaning=="interval_mean":
        _,bound,pos=_intervals(ds,t,step,required=True)
        if pos!=0:
            raise SchemaError("True constrained hourly means need original start-labelled UTC boundaries")
    elif f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds):
        raise SchemaError("True instantaneous constrained areas cannot have interval bounds")
    for axis in ("lat","lon"):
        name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if name not in ds:
            raise SchemaError("Complete constrained hourly route needs actual original and target cell bounds")
        grid_edges(ds,axis)
    return t,bound


def verify_result(context,source,meta):
    from scipy import sparse
    from .raster_reconstruction_task import overlap_weights

    current=context.sources[0].dataset
    v=context.variable; f=current[v]
    coarse=context.parameters.get("coarse_reference")
    original=source.dataset
    if not isinstance(coarse,xr.Dataset):
        raise SchemaError("Complete constrained hourly route needs its actual verified original measured coarse support")
    t,b0=preflight(original,v); t1,b1=preflight(coarse,v); t2,b2=preflight(current,v)
    method=meta.get("algorithm")
    report=meta.get("report") or {}
    temporal=f.attrs.get("temporal_semantics")
    if (source.history or not np.array_equal(t,t1) or not np.array_equal(t,t2)
            or not np.array_equal(b0,b1) or not np.array_equal(b0,b2)
            or method not in {QP,COARSE} or (method==COARSE and report.get("native_hourly_solves")!=len(t))
            or (method==QP and current.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area")
            or (method==COARSE and _identity(original)==_identity(coarse))
            or coarse.attrs.get("source_role") not in {"measured","measurement","observation","observed"}
            or any(f.attrs.get(k)!=coarse[v].attrs.get(k) for k in ("physical_variable","units","temporal_semantics"))
            or temporal!=original[v].attrs.get("temporal_semantics")):
        raise SchemaError("Already-complete constrained product needs exact live solver output and real original measured coarse values on matching support")
    wy,wx=(overlap_weights(grid_edges(current,k),grid_edges(coarse,k),latitude=k=="lat") for k in ("lat","lon"))
    op=sparse.kron(wy,wx,format="csr")
    err=float(np.max(np.abs((op@f.values.reshape(len(t),-1).T).T-coarse[v].values.reshape(len(t),-1))))
    if not np.isfinite(err) or err>1e-6:
        raise SchemaError("Cannot skip a genuine hourly operation when the actual native area guarantee is absent")
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason_code="VERIFIED_NATIVE_COARSE_ALREADY_COMPLETE_EACH_HOUR",actual_coarse_error=err,
                actual_verified_hours=len(t),reason="每个真实 UTC 小时均已有符合原实测粗场的完整细格；不重复补缺。")
