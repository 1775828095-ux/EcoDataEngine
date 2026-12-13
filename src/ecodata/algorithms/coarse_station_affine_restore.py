"""Use actual station-affine estimates as the soft objective of one live re-projection."""
from hashlib import sha256

import numpy as np
import xarray as xr

from .native_nearest_edk import _identity, _PROTECTED, _ROLE_LABELS

COARSE = "raster_task.coarse_consistency"
AFFINE = "bias.station_affine"
COMPILED = "_live_coarse_station_affine_root"
RECEIPT = "_station_affine_from_actual_named_coarse_projection"
KEY = "_checked_live_station_affine_coarse_reprojection"
_TOKEN = object()
_MEASURED = {"measured", "observations", "observation", "station_observations", "original_measurement"}
_PARTITION_KEYS = {*_ROLE_LABELS, "role", "dataset_split", "ecodata_resource_role", "workflow_resource_role"}
_HELD = {*_PROTECTED, "reference", "validation_reference", "acceptance_reference"}


def compiled_root(records, key):
    """Only the exact live original → QP → affine → QP adjacency."""
    row = records[key]
    if row["operation"] == COARSE:
        if row["parameters"].get("preserve_original_qp_anchor") is True or len(row["parents"]) != 1:
            return None
        row = records[row["parents"][0]]
    elif not any(r["operation"] == COARSE and r["parents"] == [key]
                 and r["parameters"].get("preserve_original_qp_anchor") is not True for r in records.values()):
        return None
    for expected in (AFFINE, COARSE):
        if row["operation"] != expected or len(row["parents"]) != 1:
            return None
        if row["parameters"].get("preserve_original_qp_anchor") is True:
            return None
        row = records[row["parents"][0]]
    if row["operation"] == "source":
        return int(row["parameters"]["source"][6:])
    return None


def _held(ds, field=None):
    meta = (ds.attrs,) if field is None else (ds.attrs, field.attrs)
    return (any(str(a.get(key,"")).strip().casefold() in _HELD for a in meta for key in _PARTITION_KEYS)
            or any(str(a.get("protected","")).strip().casefold() in {"true","1"} for a in meta)
            or any(np.isin(np.char.lower(np.char.strip(np.asarray(ds[k]).astype(str))),
                           list(_HELD)).any() for k in _PARTITION_KEYS if k in ds))


def _edges(ds, axis):
    from .raster_reconstruction_task import grid_edges

    name = ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
    if not name or name not in ds:
        raise ValueError("Live affine restoration needs explicit actual fine and coarse cell bounds")
    return name, grid_edges(ds,axis)


def precheck(context, index):
    """Do not open held model, station, or anchor values in either fit or QP."""
    raw = context.sources[index].dataset
    v = context.variable
    coarse, geometry, stations = (context.parameters.get(k) for k in (
        "coarse_reference","target_grid","calibration_observations"))
    if (not all(isinstance(d,xr.Dataset) for d in (coarse,geometry))
            or stations is None or not hasattr(stations,"attrs") or v not in raw or v not in coarse):
        raise ValueError("Live affine restoration requires separately bound original fine, coarse, geometry, and calibration station sources")
    if any((_held(raw,raw[v]),_held(coarse,coarse[v]),_held(geometry),_held(stations))):
        raise ValueError("Live affine restoration cannot use protected or locked original model, geometry, coarse or station values")
    identities = {_identity(d) for d in (raw,coarse,geometry,stations)}
    if len(identities)!=4 or "" in identities:
        raise ValueError("Live affine restoration needs distinct original measured coarse, fit, model and geometry sources")


def _fingerprint(ds, var):
    data = ds[var]
    h = sha256(_identity(ds).encode())
    for x in (data.values, ds.time.values, ds.lat.values, ds.lon.values, *(_edges(ds,a)[1] for a in ("lat","lon"))):
        h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
    return h.hexdigest()


def attest(original_context, index, actual, affine, a_report, b_report):
    """Check the actual two executed numerics, not the provenance of a saved file."""
    from .spatial_affine_exact import _clock, _original_model, _plane, _raw_stat
    from .raster_reconstruction_task import overlap_weights
    from ecodata.spatial.regridding import uses_unverified_centre_support

    v = original_context.variable
    bundle = original_context.sources[index]
    raw = bundle.dataset
    p = original_context.parameters
    coarse, geometry, stations = (p.get(k) for k in ("coarse_reference","target_grid","calibration_observations"))
    if (bundle.history or not all(isinstance(d,xr.Dataset) for d in (coarse,geometry))
            or stations is None or not hasattr(stations,"attrs")
            or a_report.get("solver")!="OSQP" or a_report.get("solver_status") not in {"optimal","optimal_inaccurate"}
            or not 0<=a_report.get("coarse_max_abs_error",np.inf)<=1e-5
            or a_report.get("physical_total_conservation_asserted") is not False
            or b_report.get("reference_used") is not False or b_report.get("scoped_calibration_observations") is not True
            or b_report.get("fit_split")!="train" or b_report.get("training_count",0)<3):
        raise ValueError("Live affine restoration needs an actual successful first coarse QP and an independent measured station fit")
    ds = (raw, actual, affine, coarse)
    fields = tuple(d[v] for d in ds)
    name = _identity(raw)
    ids = (name, _identity(coarse), _identity(geometry), _identity(stations))
    if (not all(ids) or len(set(ids))!=4 or any(_identity(d)!=name for d in (actual,affine))
            or not _original_model(raw,fields[0]) or stations.attrs.get("source_role") not in _MEASURED
            or any(_held(d) for d in (geometry,stations))
            or coarse.attrs.get("source_role") not in _MEASURED
            or fields[-1].attrs.get("source_role",coarse.attrs["source_role"]) not in _MEASURED
            or any(meta.get(k) for meta in (coarse.attrs,fields[-1].attrs) for k in (
                "algorithm_id","fusion_method","calibration_signature","bias_adjustment_applied"))
            or any(_held(d,f) for d,f in zip(ds,fields))
            or any(uses_unverified_centre_support(d,v) for d in (raw,actual,coarse))):
        raise ValueError("Live affine restoration needs distinct original measured coarse, fit, model and geometry sources; no protected or false-area fields")
    for d,f in zip(ds,fields):
        _plane(d,f)
        if (f.dims!=("lat","lon") or not _raw_stat(f) or f.attrs.get("spatial_semantics")!="cell_mean"
                or f.attrs.get("physical_definition")!=fields[0].attrs.get("physical_definition")
                or not f.attrs.get("physical_definition")):
            raise ValueError("Live affine restoration must retain the original two-dimensional modeled temperature cell support")
    epoch = _clock(raw,fields[0])
    if any(_clock(d,f)!=epoch for d,f in zip(ds[1:],fields[1:])) or b_report.get("verified_station_affine_utc")!=str(epoch):
        raise ValueError("Live affine restoration requires identical original and station-fit UTC")
    if (geometry.attrs.get("crs")!="EPSG:4326" or ("time" in geometry.coords and
            (geometry.time.dims or geometry.time.dtype.kind!="M" or geometry.time.values!=epoch))):
        raise ValueError("Live affine restoration requires verified WGS84 fine geometry valid for the same UTC epoch")
    weights, bounds = {}, set()
    for axis in ("lat","lon"):
        key, fe = _edges(geometry,axis)
        _, ce = _edges(coarse,axis)
        if (any(not np.array_equal(d[axis],geometry[axis]) or not np.allclose(_edges(d,axis)[1],fe,rtol=0,atol=1e-10)
                for d in ds[:3]) or coarse.sizes[axis]>=geometry.sizes[axis]
                or not np.allclose(fe[[0,-1]],ce[[0,-1]],rtol=0,atol=1e-10)):
            raise ValueError("Live affine restoration needs unchanged explicit fine footprints covering the original coarser cells")
        bounds.add(key)
        weights[axis]=overlap_weights(fe,ce,latitude=axis=="lat")
    if set(geometry.data_vars)!=bounds:
        raise ValueError("Live affine restoration target may only supply the approved geometry")
    a,y,obs = (f.values for f in fields[1:])
    slope, offset = b_report.get("slope"), b_report.get("intercept")
    if (max(abs(weights["lat"]@a@weights["lon"].toarray().T-obs).ravel())>1e-5
            or not np.isfinite([slope,offset]).all() or slope<=0
            or not np.allclose(y,slope*a+offset,rtol=0,atol=1e-10)):
        raise ValueError("Live affine restoration needs actual first-QP coarse equality and exact uniform positive station affine without clipping")
    return {"actual_affine":_fingerprint(affine,v), "same_original_measured_coarse":_fingerprint(coarse,v)}


def bind(context, report):
    """Bind a transient permission only for the compiler-verified live parent receipt."""
    v = context.variable
    coarse = context.parameters["coarse_reference"]
    parent = context.sources[0].dataset
    if (not isinstance(report,dict) or report.get("actual_affine")!=_fingerprint(parent,v)
            or report.get("same_original_measured_coarse")!=_fingerprint(coarse,v)
            or _held(parent,parent[v]) or _held(coarse,coarse[v])):
        raise ValueError("Live affine restoration cannot use a detached estimate or a different or protected coarse measurement")
    return _TOKEN


def verified(context):
    return context.parameters.get(KEY) is _TOKEN
