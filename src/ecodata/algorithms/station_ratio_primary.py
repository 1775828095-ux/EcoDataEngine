"""Combine only actual model-recovered rain days; never average a retained gauge value."""
import json
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord

A = "fusion.station_grid_ratio"
AFFINE = "fusion.station_grid_affine"
AFFINE_SCOPE = "_executor_station_grid_affine_before_primary"
MONTHLY = "fusion.station_grid_monthly_ratio"
B = "fusion.primary_weighted_mean"
PRODUCTS = {A: "station_grid_prior_ratio", AFFINE: "station_grid_prior_affine",
            MONTHLY: "station_grid_prior_monthly_ratio"}
RECEIPT = "live_station_ratio_model_recovered_days"
MODELED = {"model", "model_estimate", "simulation", "forecast"}
MIXED = "mixed_station_observations_and_model_estimates"


def attest(point, grid, ds, variable, filled, *, producer=A):
    """No caller-provided parameter can create a live recovery receipt."""
    from .native_nearest_edk import _identity, _protected
    from .station_grid_fusion import check_daily_station_parent

    try:
        check_daily_station_parent(point, variable)
    except (ValueError, KeyError, TypeError, IndexError):
        return ()
    raw = point[variable]
    used = np.asarray(filled.values, dtype=bool)
    estimated = raw.isnull().values
    f = ds[variable]
    ids = (_identity(point), _identity(grid))
    if (len(set(ids)) != 2 or not all(ids) or _protected(grid.attrs, grid[variable].attrs)
            or grid.attrs.get("source_role") not in MODELED
            or not np.isfinite(f).all() or not used.any() or not np.array_equal(used, estimated)
            or not np.array_equal(f.values[~used], raw.values[~used])):
        return ()
    name = variable + "__recovered"
    ds[name] = filled.astype("uint8")
    ds[variable].attrs["recovery_mask"] = name
    info = dict(station_source=ids[0], grid_source=ids[1], count=int(used.sum()), mask=name)
    return (TransformRecord(producer, {RECEIPT: info}, raw.size + grid[variable].size, f.size, 0.0),)


def plan(context):
    """The other parent must be a distinct original forecast of this exact site/day."""
    if len(context.sources) != 2:
        return None
    live = [(i, s) for i, s in enumerate(context.sources)
            if s.history and s.history[-1].method in PRODUCTS and s.history[-1].parameters.get(RECEIPT)]
    if len(live) != 1:
        return None
    i, live_product = live[0]
    from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
    from .station_grid_fusion import _daily, declared_utc_day, station_identity
    from ecodata.fusion.weighted import aligned_fields

    info = live_product.history[-1].parameters[RECEIPT]
    v = context.variable
    parent = live_product.dataset
    other = context.sources[1 - i]
    peer = other.dataset
    f = parent.get(v)
    g = peer.get(v)
    if (context.validation_reference is not None or f is None or g is None or _protected(peer.attrs, g.attrs)
            or _protected(parent.attrs, f.attrs) or other.history
            or any(name in peer and {_word.casefold().strip() for _word in
                       np.asarray(peer[name]).astype(str).ravel()} & _PROTECTED for name in _ROLE_LABELS)
            or not (peer_id := _identity(peer)) or peer_id in {info["station_source"], info["grid_source"], _identity(parent)}
            or peer.attrs.get("source_role") not in MODELED
            or g.attrs.get("source_role", peer.attrs.get("source_role")) not in MODELED
            or g.attrs.get("recovery_mask") is not None
            or any(peer.attrs.get(k) for k in ("fusion_method", "calibration_signature", "bias_adjustment_applied"))):
        raise SchemaError("Recovered rain day blending needs a distinct, unscored original model peer")
    if (parent.attrs.get("fusion_method") != PRODUCTS[live_product.history[-1].method] or f.attrs.get("recovery_mask") != info["mask"]
            or info["mask"] not in parent or parent[info["mask"]].dims != f.dims
            or not np.isin(parent[info["mask"]].values, (0, 1)).all()
            or int(parent[info["mask"]].sum()) != info["count"]
            or not np.isfinite(f).all() or not np.isfinite(g).all()
            or f.attrs.get("spatial_semantics") != "point" or g.attrs.get("spatial_semantics") != "point"
            or f.attrs.get("physical_variable") != "precipitation_amount"
            or f.attrs.get("units") != "mm/day" or f.attrs.get("temporal_semantics") != "accumulation"
            or any(not f.attrs.get(k) or f.attrs.get(k) != g.attrs.get(k)
                   for k in ("physical_variable", "physical_definition", "units", "temporal_semantics"))):
        raise SchemaError("Recovered rain day blending needs the exact daily precipitation field and actual recovery mask")
    for ds in (parent, peer):
        _daily(ds, v)
        declared_utc_day(ds, v)
        if (ds[v].shape[1:] != (1, 1)
                or not (ds.attrs.get("station_id") or ds.attrs.get("site_id") or ds.attrs.get("entity_id"))):
            raise SchemaError("Recovered rain day blending needs an explicit surveyed one-station identity")
    if (station_identity(parent) != station_identity(peer)
            or not np.array_equal(parent.time_bounds, peer.time_bounds)):
        raise SchemaError("Recovered rain day blending needs the same real station and UTC day bounds")
    aligned_fields(context.sources, v)
    return i, info


def weighted_result(context, candidate):
    started = perf_counter()
    i, info = candidate
    source = context.sources[i]
    ds = source.dataset
    peer = context.sources[1 - i].dataset
    v = context.variable
    mask = ds[info["mask"]].astype(bool)
    weights = [1.0 - context.parameters["primary_share"]] * 2
    weights[context.parameters["primary_index"]] = context.parameters["primary_share"]
    weighted = weights[i] * ds[v] + weights[1 - i] * peer[v]
    out = ds.copy(deep=True)
    out[v] = xr.where(mask, weighted, ds[v]).assign_attrs(
        dict(ds[v].attrs, source_role=MIXED, ecodata_resource_provenance=MIXED))
    # Preserve known gauge diagnostics only where observations remain unchanged.
    # No source variance describes the average of two changed modeled estimates.
    for name, values in list(out.data_vars.items()):
        if name!=v and name!=info["mask"] and (
                values.attrs.get("uncertainty_for_variable")==v or
                values.attrs.get("uncertainty_kind") or name in {"sigma", "uncertainty"}):
            if values.dims==ds[v].dims and values.dtype.kind in "fiu":
                out[name]=values.where(~mask).assign_attrs(**dict(values.attrs,
                    uncertainty_scope="unchanged retained observations only; blended estimates have unknown uncertainty"))
            else:
                out=out.drop_vars(name)
    out.attrs.update(source_role=MIXED, ecodata_resource_provenance=MIXED,
        fusion_method="declared_primary_weighted_recovered_station_days",
        derived_from=json.dumps([info["station_source"],info["grid_source"],peer.attrs["source_id"]]),
        independently_measured_output=False, uncertainty_estimated=False)
    report = dict(primary_index=context.parameters["primary_index"], weights=weights,
        blended_only_recovered_modeled_days=info["count"], retained_observations_unchanged=True,
        measured_station_source=info["station_source"], original_grid_source=info["grid_source"],
        independent_model_peer=peer.attrs["source_id"], uncertainty_estimated=False, reference_used=False)
    record = TransformRecord(B, report, ds[v].size + peer[v].size, out[v].size, perf_counter() - started)
    return AlgorithmResult(EcoDataBundle(out, (*source.history, record)), B, report)


def verified_native_modeled_ratio_peers(context):
    """A calibrated forecast at one site cannot blend a different site by date alone."""
    v=context.variable
    allowed={"bias.prior_series_ratio","bias.prior_series_monthly_ratio","constraint.series_nonnegative"}
    live=[s for s in context.sources if s.history and s.history[-1].method in allowed
          and v in s.dataset and s.dataset[v].dims==("time",)
          and s.dataset[v].attrs.get("spatial_semantics")=="point"
          and s.dataset[v].attrs.get("temporal_semantics") in {"interval_total","accumulation"}
          and s.dataset[v].attrs.get("physical_variable")=="precipitation_amount"]
    if not live:
        return False
    if len(context.sources)!=2 or len(live)!=1 or context.validation_reference is not None:
        raise SchemaError("Modeled ratio fusion requires one actual calibrated daily forecast and one original independent peer")
    from .native_nearest_edk import _identity, _protected
    from .station_series import _intervals, _regular_times, _same_station, _station_location

    first=None
    complete=None
    identities=set()
    for bundle in context.sources:
        ds=bundle.dataset
        f=ds.get(v)
        if (f is None or f.dims!=("time",) or _protected(ds.attrs,f.attrs)
                or ds.attrs.get("source_role") not in MODELED
                or f.attrs.get("source_role",ds.attrs["source_role"]) not in MODELED
                or f.attrs.get("spatial_semantics")!="point"
                or f.attrs.get("physical_variable")!="precipitation_amount"
                or f.attrs.get("temporal_semantics") not in {"interval_total","accumulation"}
                or not np.isfinite(f).all() or bool((f<0).any())
                or bundle is not live[0] and (bundle.history or ds.attrs.get("calibration_signature"))
                or not (identity:=_identity(ds)) or identity in identities):
            raise SchemaError("Modeled ratio fusion needs a distinct original same-site model peer, not measured or protected observations")
        identities.add(identity)
        actual=_station_location(ds,v)
        day=np.timedelta64(1,"D")
        stamps=_regular_times(ds,f,day)
        _,bounds,_=_intervals(ds,stamps,day,required=True)
        if first is None:
            first=actual
            complete=bounds
        else:
            _same_station(first,actual)
            if not np.array_equal(complete,bounds):
                raise SchemaError("Modeled ratio fusion needs the same verified UTC day intervals")
    return True
