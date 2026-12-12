"""Recheck one actually executed MAD replacement on historic and current station rain."""
import numpy as np
from pyproj import CRS

A = "quality.robust_spike_mask"
B = "bias.prior_series_ratio"
KEY = "_verified_prior_mad_ratio"
TOKEN = object()
K_SIGMA = (6., 8.5, 10., 12.)


def reviewed_parameters(params):
    k = params.get("k_sigma", 8.5)
    return (set(params) <= {"clip_mode","k_sigma"} and params.get("clip_mode") == "median"
            and type(k) in {int,float} and k in K_SIGMA)


def has_ancestor(nodes, parents, *, operation_key):
    """Review actual ancestors, not a source filename or optional operator switch."""
    pending, visited = list(parents), set()
    while pending:
        key = pending.pop()
        if key in visited or key not in nodes:
            continue
        visited.add(key)
        node = nodes[key]
        if node.get(operation_key) == A:
            return True
        pending.extend(node["parents"])
    return False


def internal_prefix(records, key):
    row = records[key]
    if row.get("operation") != B or len(row.get("parents", ())) != 1:
        return False
    a = records.get(row["parents"][0], {})
    return bool(a.get("operation") == A and len(a.get("parents", ())) == 1
                and reviewed_parameters(a.get("parameters", {}))
                and records.get(a["parents"][0], {}).get("operation") == "source")


def public_prefix(graph, row):
    if row.get("algorithm") != B or len(row.get("parents", ())) != 1:
        return False
    nodes = {n["id"]:n for n in graph["nodes"]}
    a = nodes.get(row["parents"][0], {})
    return bool(a.get("algorithm") == A and len(a.get("parents", ())) == 1
                and a["parents"][0] not in nodes
                and reviewed_parameters(a.get("parameters", {})))


def checked_daily(ds, variable, *, measured, application=False):
    from .prior_graph_replay import _bounds, _meta
    from .station_series import _station_location
    from .raster_reconstruction_task import _utc_declared

    f = ds[variable]
    roles = {"measured","observation","observations","station_observations"} if measured else {"model","model_estimate","forecast","simulation"}
    if (ds.attrs.get("source_role") not in roles or
            f.attrs.get("source_role", ds.attrs.get("source_role")) not in roles
            or not ds.attrs.get("source_id") or not f.dtype.kind in "fiu"
            or f.dims != ("time",) or not (4 if application else 24) <= f.size <= 10_000
            or f.attrs.get("spatial_semantics") != "point"
            or _meta(ds,variable,"physical_variable") != "precipitation_amount"
            or _meta(ds,variable,"temporal_semantics") not in {"accumulation","interval_total"}
            or _meta(ds,variable,"units") != "mm" or not _utc_declared(ds,f)
            or not ds.attrs.get("crs") or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326))
            or not np.isfinite(f.values).all() or (f.values<0).any()
            or f.attrs.get("recovery_mask") or f.attrs.get("distribution_transform")
            or any(isinstance(attrs.get(key),str) and attrs[key].strip().casefold() in
                   {"test","holdout","locked","acceptance","validation","final_test","independent_validation"}
                   for attrs in (ds.attrs,f.attrs) for key in ("split","source_role","data_role"))):
        raise ValueError("MAD duration-ratio replay needs genuine complete daily modeled precipitation and independent measured rain at one site")
    edges = _bounds(ds,variable)
    if (edges is None or not np.all(edges[:,1]-edges[:,0] == np.timedelta64(1,"D"))
            or not np.array_equal(edges[:-1,1], edges[1:,0]) or not np.array_equal(f.time.values,edges[:,0])
            or not np.array_equal(edges[:,0],edges[:,0].astype("datetime64[D]"))):
        raise ValueError("MAD duration-ratio replay requires actual contiguous native daily UTC endpoints")
    return _station_location(ds,variable)


def numeric_proof(before, after, variable, claimed, k, *, application=False):
    src,out = before[variable], after[variable]
    t=np.asarray(src.values)
    med=float(np.median(t));mad=float(np.median(abs(t-med)))
    q1,q3=np.percentile(t,(25,75))
    robust=max(1.4826*mad,.7413*(q3-q1),1e-9)
    flags=abs(t-med)>k*robust
    if ((not application and not flags.any()) or flags.all() or claimed.get("clip_mode")!="median"
            or claimed.get("k_sigma")!=k or claimed.get("quarantined")!=int(flags.sum())
            or not claimed.get("uncertainty_recipe_fingerprint")
            or not src.coords.equals(out.coords) or before.attrs["source_id"]!=after.attrs["source_id"]
            or not np.array_equal(out.values,np.where(flags,med,t))):
        raise ValueError("MAD duration-ratio replay must actually replace only the checked simulated spikes on both periods, not reuse an unfitted array")
    return int(flags.sum())
