"""Exact retained-UTC station ratio after real range projection or short nearest gap repair."""
import numpy as np

from .native_nearest_edk import _identity, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .station_series import _intervals, _regular_times, _same_station, _station_location

RANGE="constraint.declared_range_projection"
NEAR="reconstruction.daily_nearest"
RATIO="bias.prior_series_ratio"
MONTHLY="bias.prior_series_monthly_ratio"
KEY="_verified_preprocessed_daily_ratio"
TOKEN=object()
DAILY_NEAR_MARKER="actual_daily_nearest_gap_recovery"
NEAR_PHASE="_native_nearest_ratio_exact_phase"
_MOD={"model","forecast","simulation","model_estimate"}
_FIELDS={*_ROLE_LABELS,"role","dataset_split","ecodata_resource_role","workflow_resource_role"}
_RESERVED={*_PROTECTED,"reference","acceptance_reference","validation_reference"}


def _stage(row, nodes, *, operation):
    if row.get(operation) not in {RATIO,MONTHLY} or len(row["parents"])!=1:
        return None
    a=nodes[row["parents"][0]] if row["parents"][0] in nodes else None
    if (a is None or a[operation] not in {RANGE,NEAR} or len(a["parents"])!=1
            or (row[operation]==MONTHLY and a[operation]!=RANGE)):
        return None
    root=nodes.get(a["parents"][0])
    if operation=="operation" and (not root or root.get(operation)!="source"):
        return None
    if operation=="algorithm" and root is not None:
        return None
    return a


def internal(records,row):
    a=_stage(row,records,operation="operation")
    if a is None:
        return None
    params=a["parameters"]
    if a["operation"]==NEAR:
        if params:
            raise ValueError("Native prior ratio requires the original nearest day recipe; no alternate donors or dates")
        return {"method":NEAR}
    bounds=params.get("target_valid_range")
    if (set(params)!={"target_valid_range"} or not isinstance(bounds,(tuple,list)) or len(bounds)!=2
            or not all(type(x) in {int,float} and np.isfinite(x) for x in bounds) or bounds[0]!=0 or bounds[1]<=0):
        raise ValueError("Native prior ratio requires the explicitly confirmed instrument range with a physical zero")
    return {"method":RANGE, "range":tuple(bounds),"monthly":row["operation"]==MONTHLY}


def public(graph,row):
    return _stage(row,{n["id"]:n for n in graph["nodes"]},operation="algorithm") is not None


def _held(ds,f):
    return (any(str(m.get(k,"")).strip().casefold() in _RESERVED or
                str(m.get("protected","")).strip().casefold() in {"1","true"}
                for m in (ds.attrs,f.attrs) for k in _FIELDS)
            or any(np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_RESERVED)).any()
                   for k in _FIELDS if k in ds))


def verify_inputs(recipe,raw,old,measured,v,*,phase=False):
    from .prior_graph_replay import _daily_recovery_quantile_inputs

    clock=[]
    sites=[]
    for index,ds in enumerate((raw,old,measured)):
        f=ds[v]
        physical=f.attrs.get("physical_definition")
        if (f.dims!=("time","lat","lon") or f.shape[1:]!=(1,1) or f.dtype.kind not in "fiu"
                or ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds)
                or _held(ds,f) or not _utc_declared(ds,f)
                or f.attrs.get("physical_variable")!="precipitation_amount" or not physical
                or physical!=raw[v].attrs.get("physical_definition")
                or f.attrs.get("spatial_semantics")!="point" or f.attrs.get("units")!="mm/day"
                or f.attrs.get("temporal_semantics")!="accumulation"
                or (index<2 and (ds.attrs.get("source_role") not in _MOD or
                                  f.attrs.get("source_role",ds.attrs.get("source_role")) not in _MOD))
                or f.attrs.get("recovery_mask") or f.attrs.get(DAILY_NEAR_MARKER)
                or any(ds.attrs.get(k) for k in ("algorithm_id","calibration_signature","bias_adjustment_applied","fusion_method"))):
            raise ValueError("Preprocessed ratio needs untouched same-quantity original station rain and no held samples")
        tick=_regular_times(ds,f,np.timedelta64(1,"D"))
        _,edges,label=_intervals(ds,tick,np.timedelta64(1,"D"),required=True)
        if label!=0 or not np.array_equal(tick,tick.astype("datetime64[D]")):
            raise ValueError("Preprocessed ratio needs actual UTC midnight-start daily intervals")
        sites.append(_station_location(ds,v,measured=(index==2)))
        if index==2 and ("qc_flag" in ds and not np.all(ds["qc_flag"].values=="VALID")
                         or any(f.attrs.get(k) for k in ("estimate_kind","distribution_transform"))):
            raise ValueError("Independent earlier gauge must be untouched and have valid measured QC")
        clock.append(edges.values)
    for s in sites[1:]:_same_station(sites[0],s)
    if _identity(raw)!=_identity(old) or _identity(raw)==_identity(measured):
        raise ValueError("Preprocessed ratio needs independent measured history for the same original prediction")
    if not np.array_equal(clock[1],clock[2]):
        raise ValueError("Earlier original model and gauge must share identical actual UTC daily intervals")
    if recipe["method"]==NEAR:
        return _daily_recovery_quantile_inputs(raw,old,measured,v,NEAR,allow_complete_phase=phase)
    if "range" not in recipe:
        from .prior_graph_replay import _confirmed_monthly_point_year

        _confirmed_monthly_point_year(old, measured, raw, v)
        if any(not np.isfinite(ds[v]).all() or (ds[v]<0).any() for ds in (raw,old,measured)):
            raise ValueError("Native selected ratio requires finite original nonnegative modeled and measured daily rain")
        return None
    bounds=recipe["range"]
    for ds in (raw,old,measured):
        f=ds[v]
        if (not np.array_equal(np.asarray(f.attrs.get("confirmed_station_output_bounds")),bounds)
                or not np.isfinite(f).all()):
            raise ValueError("Range ratio requires the same explicitly declared original instrument bounds on all three fields")
    if np.any((measured[v].values<bounds[0]) | (measured[v].values>bounds[1])):
        raise ValueError("Independent gauge exceeds the confirmed physical range; do not clip observed history")
    if recipe.get("monthly"):
        from .prior_graph_replay import _confirmed_monthly_point_year

        _confirmed_monthly_point_year(old, measured, raw, v)
    return None


def attest(recipe,raw,actual,old,replayed,v,*,phase=False):
    from .prior_graph_replay import _verify_nearest_original_model_day,_bounds

    counters=[]
    for d,result in ((raw,actual),(old,replayed)):
        if _bounds(d,v) is None or not np.array_equal(_bounds(d,v),_bounds(result,v)):
            raise ValueError("Preprocessed ratio cannot relabel the original UTC interval")
        if recipe["method"]==NEAR:
            missing=int(d[v].isnull().sum())
            if phase and d is raw and not missing:
                if not np.array_equal(d[v],result[v]):
                    raise ValueError("A complete evaluation window must retain actual original modeled values")
            else:
                _verify_nearest_original_model_day(d,result,v)
            counters.append(missing)
        else:
            x=d[v].values
            expected=np.clip(x,*recipe["range"])
            if not np.array_equal(result[v],expected):
                raise ValueError("Range ratio requires actual matching projection in both model phases")
            counters.append(int(np.count_nonzero(expected!=x)))
    return dict(actual_application_count=counters[0],actual_prior_model_count=counters[1],
                original_independent_measured_history_unmodified=True, replay=recipe["method"])


def needs_proof(bundle,var,*,monthly=False):
    ds=bundle.dataset
    f=ds.get(var)
    return (f is not None and f.dims==("time","lat","lon") and f.shape[1:]==(1,1)
        and f.attrs.get("physical_variable")=="precipitation_amount"
        and f.attrs.get("spatial_semantics")=="point" and f.attrs.get("units")=="mm/day" and (
        ds.attrs.get("algorithm_id")==RANGE or (not monthly and f.attrs.get(DAILY_NEAR_MARKER) is not None)
        or any(r.method in ({RANGE} if monthly else {RANGE,NEAR}) for r in bundle.history)))
