"""Archive-backed, bounded local numerical context from the actual cubic or weighted grid."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared

CUBIC = "spatial.xarray_cubic"
WEIGHTED = "fusion.primary_weighted_mean"
FOREST = "reconstruction.prior_grid_forest"
ARCHIVE = "ecodata_forest_parent_history"
DECLARED = "same_prefix_earlier_original_models_v1"
COMPILED = "_verified_live_parent_forest_compilation"
FEATURE = "__ecodata_verified_prior_parent_neighbour_mean"
INTERNAL = "_verified_prior_parent_neighbours"
DIMS = ("time","lat","lon")
NATIVE = ("history_time","native_lat","native_lon")
_MODEL = {"model_estimate","simulation","forecast","model","historical_simulation"}


@dataclass(frozen=True)
class VerifiedNeighbours:
    report: dict


def compilation(row, records):
    if len(row["parents"]) != 1:
        return None
    a = records[row["parents"][0]]
    method = a["operation"]
    expected = 1 if method == CUBIC else 2 if method == WEIGHTED else 0
    if not expected or len(a["parents"]) != expected:
        return None
    raw = [records[id] for id in a["parents"]]
    if any(r["operation"] != "source" for r in raw):
        return None
    indices = tuple(int(r["parameters"]["source"][6:]) for r in raw)
    params = a["parameters"]
    if method == CUBIC and params or method == WEIGHTED and (
        set(params) != {"primary_index","primary_share"} or type(params["primary_index"]) is not int
        or params["primary_index"] not in (0,1) or not .5 < params["primary_share"] < 1):
        return None
    return method, indices, tuple(sorted(params.items()))


def _native(ds, f):
    def utc(c):
        return (c is not None and c.dims == ("time",) and c.dtype.kind == "M" and c.size >= 2
                and not np.isnat(c.values).any() and np.all(np.diff(c.values) == np.timedelta64(1,"h")))
    return (ds.attrs.get("crs") == "EPSG:4326" and f.dims == DIMS and f.dtype.kind == "f"
            and 4 <= min(f.shape[-2:]) and f.size <= 180_000 and not np.isinf(f.values).any()
            and f.attrs.get("units") == "K" and f.attrs.get("physical_variable") == "air_temperature"
            and f.attrs.get("spatial_semantics") == "grid_estimate"
            and f.attrs.get("temporal_semantics") == "instantaneous"
            and utc(f.coords.get("time")) and _utc_declared(ds,f) and not _protected(ds.attrs,f.attrs)
            and not ({"time_bounds","time_bnds",*_ROLE_LABELS} & set(ds.data_vars))
            and not (f.time.attrs.get("bounds") or f.time.encoding.get("bounds"))
            and all(axis in f.coords and f[axis].dims == (axis,) and np.isfinite(f[axis]).all()
                    and np.all(np.diff(f[axis].values) > 0) for axis in ("lat","lon"))
            and np.all(f.values[np.isfinite(f.values)] > 0))


def _adjacent(values):
    """Immediate N/S/E/W values at the same UTC, never self, wrap or farther extrapolation."""
    six = np.pad(values, ((0,0),(1,1),(1,1)), constant_values=np.nan)
    options = np.stack([six[:,2:,1:-1],six[:,:-2,1:-1],six[:,1:-1,2:],six[:,1:-1,:-2]])
    seen = np.isfinite(options)
    total = seen.sum(axis=0)
    return np.divide(np.where(seen,options,0.).sum(axis=0),total,
                     out=np.full(values.shape,np.nan),where=total>0)


def bind(context, native_sources, scope, registry, metadata):
    if len(context.auxiliaries) != 1:
        return context
    aux, = context.auxiliaries
    if ARCHIVE not in aux.attrs:
        return context
    if aux.attrs[ARCHIVE] != DECLARED or scope is None:
        raise ValueError("Prior forest neighbour replay requires the actual direct cubic or weighted original parent")
    method, ids, parameters = scope
    if metadata.get("algorithm") != method or len(context.sources) != 1:
        raise ValueError("Prior forest neighbour replay refuses a reopened or substituted A product")
    v = context.variable
    out = context.sources[0].dataset
    field = out[v]
    parents = tuple(native_sources[i].dataset for i in ids)
    identities = [_identity(d) for d in parents]
    target = aux.get("training_target")
    a_id = _identity(aux)
    target_id = _identity(target) if target is not None else None
    # _identity uses the named local source fields of both Dataset and DataArray.
    names = context.parameters.get("grid_predictor_features", ())
    if (not _native(out,field) or target is None or target.dims != DIMS
            or target.size > 220_000 or set(target.coords) != set(DIMS)
            or target.attrs.get("split") != "train" or target.attrs.get("source_role") not in {"measured","observations"}
            or target.attrs.get("units") != "K" or target.attrs.get("physical_variable") != "air_temperature"
            or target.attrs.get("temporal_semantics") != "instantaneous" or _protected(aux.attrs,target.attrs)
            or not a_id or not target_id or len({a_id,target_id,*identities}) != 2+len(ids) or not all(identities)
            or any(_protected(aux[name].attrs) or aux[name].attrs.get("feature_role") != "covariate"
                   or _identity(aux[name]) in {target_id,*identities,a_id}
                   or not _identity(aux[name]) or aux[name].dims != DIMS for name in names if name in aux)
            or not names or len(set(names))!=len(names) or not set(names)<=set(aux) or FEATURE in aux or FEATURE in names
            or any(not np.array_equal(aux[axis],out[axis]) for axis in ("lat","lon"))
            or aux.attrs.get("crs") != "EPSG:4326" or not _utc_declared(aux,target)
            or {"split","partition","time_bounds","time_bnds",*_ROLE_LABELS} & set(aux.data_vars)):
        raise ValueError("Prior forest needs independent original forecast, earlier measured labels and auxiliary covariates on the verified UTC target grid")
    end = pd.Timestamp(aux.attrs["training_end"])
    ticks = pd.DatetimeIndex(aux.time.values)
    wanted = pd.DatetimeIndex(out.time.values)
    older = ticks[ticks <= end]
    if (pd.isna(end) or end.tzinfo is not None or ticks.hasnans or not ticks.is_unique or not ticks.is_monotonic_increasing
            or len(older) < 8 or older[-1] != end or end >= wanted[0]
            or not np.all(np.diff(older.values) == np.timedelta64(1,"h"))
            or not wanted.isin(ticks).all() or not np.isnan(target.values[ticks > end]).all()
            or not np.array_equal(aux["history_time"].values,older.values)):
        raise ValueError("Parent neighbour history requires separate exact earlier and application UTC windows, never future target values")
    histories = []
    for j, (raw,identity) in enumerate(zip(parents,identities)):
        archive = aux[f"parent_history_model_{j}"]
        f = raw[v]
        if (not _native(raw,f) or raw.attrs.get("source_role") not in _MODEL
                or not np.array_equal(raw.time, out.time) or f.attrs.get("recovery_mask")
                or any(raw.attrs.get(x) for x in ("calibration_signature","fusion_method","bias_adjustment_applied"))
                or archive.dims != NATIVE or archive.size > 180_000
                or _identity(archive) != identity or _protected(archive.attrs)
                or not _utc_declared(aux,archive)
                or archive.attrs.get("split") != "train" or archive.attrs.get("source_role") not in _MODEL
                or tuple(archive.attrs.get(k) for k in ("units","physical_variable","spatial_semantics","temporal_semantics"))
                         != tuple(f.attrs.get(k) for k in ("units","physical_variable","spatial_semantics","temporal_semantics"))
                or not np.array_equal(archive.native_lat.values,raw.lat.values)
                or not np.array_equal(archive.native_lon.values,raw.lon.values)):
            raise ValueError("Each actual A source needs its own original, same geometry, unscored earlier model archive")
        h = xr.Dataset({v:(DIMS,archive.values,dict(f.attrs, **{"split":"train"}))},
             coords=dict(time=older,lat=raw.lat,lon=raw.lon),
             attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=identity,source_role="historical_simulation"))
        if not _native(h,h[v]):
            raise ValueError("Malformed earlier native A archive")
        histories.append(EcoDataBundle(h))
    if set(aux.data_vars) != {"training_target",*names,*(f"parent_history_model_{i}" for i in range(len(ids)))}:
        raise ValueError("Parent-neighbour archive accepts only named independent resources, no extra current labels")
    geometry=xr.Dataset(coords=dict(lat=out.lat,lon=out.lon),attrs=dict(crs="EPSG:4326"))
    local=replace(context,sources=tuple(histories),parameters={**dict(parameters),"target_grid":geometry},
                  observations=None,auxiliaries=(),validation_reference=None,validation_role=None)
    earlier=registry.get(method).run(local).data.dataset
    if (earlier[v].dims != DIMS or not np.array_equal(earlier.time.values,older.values)
            or any(not np.array_equal(earlier[axis],out[axis]) for axis in ("lat","lon"))):
        raise ValueError("The exact prior replay does not agree with actual A target geometry and day support")
    prior_feature = _adjacent(earlier[v].values)
    current_feature = _adjacent(field.values)
    missing = ~np.isfinite(field.values)
    if not (missing & np.isfinite(current_feature)).any() or not np.isfinite(prior_feature).any():
        raise ValueError("No actual missing cell has bounded same-UTC A neighbours on the verified target")
    augmented=aux.drop_dims(list(NATIVE)).copy()
    vals=np.full(target.shape,np.nan)
    vals[ticks.get_indexer(older)]=prior_feature
    vals[ticks.get_indexer(wanted)]=current_feature
    augmented[FEATURE]=(DIMS,vals,dict(units="K",feature_role="covariate",
            feature_definition="Mean of finite immediately adjacent estimates from actual live A or earlier same-prefix model"))
    old_labels=target.sel(time=older).values
    independent=np.logical_or.reduce([np.isfinite(augmented[name].sel(time=older).values) for name in names])
    used=np.isfinite(old_labels) & np.isfinite(prior_feature) & independent
    if used.sum()<20 or np.ptp(prior_feature[used]) <= 1e-9:
        raise ValueError("Earlier measured labels must pair with distinct live A neighbourhood and independent feature values")
    kept=np.full(target.shape,np.nan)
    kept[ticks.get_indexer(older)]=np.where(used,old_labels,np.nan)
    augmented["training_target"]=(DIMS,kept,target.attrs)
    note=dict(operation=method,source_ids=identities,measured_training_id=target_id,
        training_epochs=len(older),training_finite_joint_support=int(used.sum()),
        live_neighbor_cells=int((missing & np.isfinite(current_feature)).sum()),
        prior_A_replayed=True,same_UTC_neighbors=True,held_or_current_targets_used=False)
    return replace(context,auxiliaries=(augmented,),parameters={**context.parameters,
                     "grid_predictor_features":[*names,FEATURE],INTERNAL:VerifiedNeighbours(note)})
