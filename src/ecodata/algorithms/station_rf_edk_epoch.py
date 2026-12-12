"""External drift from the actual single-instant weather forest; separate measured response."""
from dataclasses import replace
from hashlib import sha256

import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _grid, _identity, measured_surface_at_epoch
from .station_rf_native_roles import A as WEATHER, CLOCK, JOINT, _is_surface

RESOURCE = "edk_independent_station_observations"
DIRECT = "_direct_live_background_rf_edk"
FIT = "_verified_background_rf_measured_fit"
A = "fusion.station_rf_background"
LABEL = "Live background RF→EDK"


def _fingerprint(source):
    key = _identity(source)
    return sha256(key.encode()).hexdigest() if key else None


def attest(context, train, cov):
    return {FIT: {**cohort_receipt(context, train), "covariate_fingerprint": _fingerprint(cov)}}


def scope(context, *, label=LABEL, producer=A):
    bundle = context.sources[0] if context.sources else None
    ds = bundle.dataset if bundle is not None else None
    event = bundle.history[-1] if bundle is not None and bundle.history else None
    raw = context.parameters.get(RESOURCE)
    if event is None or event.method != producer:
        if RESOURCE in context.parameters or (event is None and ds is not None and ds.attrs.get("algorithm_id") == producer):
            raise SchemaError(f"{label} requires the actual live forest execution; a detached artifact is not admissible")
        return context, None
    if context.parameters.get(DIRECT) is not True:
        raise SchemaError(f"{label} requires the actual live forest parent in this graph, not a detached artifact")
    f = ds.get(context.variable)
    before = event.parameters.get(FIT)
    if (len(context.sources) != 1 or f is None or not _is_surface(ds, f) or f.size > 4096
            or event.parameters.get(CLOCK) != str(f.time.values)
            or f.attrs.get("spatial_semantics") != "grid_estimate"
            or f.attrs.get("source_role") != "model_estimate"
            or f.attrs.get("areal_support_status") != "unverified_centre_estimate"
            or not isinstance(before, dict)
            or not all(before.get(k) for k in ("source_fingerprint", "station_keys", "covariate_fingerprint"))
            or context.validation_reference is not None):
        raise SchemaError(f"{label} needs actual finite live center predictions on one verified UTC with original fitter lineage")
    if (len(context.auxiliaries) != 1
            or _fingerprint(context.auxiliaries[0]) != before["covariate_fingerprint"]
            or not isinstance(raw, (pd.DataFrame, xr.Dataset))
            or not _fingerprint(raw) or _fingerprint(raw) in {
                _fingerprint(ds), before["source_fingerprint"], before["covariate_fingerprint"]}
            or "height" in raw or "vertical_datum" in raw.attrs or "vertical_unit" in raw.attrs
            or raw.attrs.get("temporal_semantics") != "instantaneous"):
        raise SchemaError(f"{label} needs separately named original instantaneous measured surface stations and no substitute drift")
    # This is only the actual labeled singleton already verified above, never
    # a new inferred clock. Reuse the measured, UTC, and covered-footprint gate.
    timed = ds.expand_dims("time", axis=0)
    model = _grid(timed, context.variable, label=label)
    checked, epoch = measured_surface_at_epoch(
        replace(context, sources=(EcoDataBundle(timed, bundle.history),), observations=raw, auxiliaries=()),
        timed, model, label=label,
    )
    rows = checked.observations
    if not rows.station_id.astype(str).str.strip().str.casefold().is_unique:
        raise SchemaError(f"{label} needs distinct measured station IDs")
    rows.attrs.update(raw.attrs)
    keys = cohort_receipt(checked, rows)["station_keys"]
    if set(keys) & set(before["station_keys"]):
        raise SchemaError(f"{label} measured B station IDs and locations must be disjoint from RF fitting")
    # Only the live original forest can contribute drift, never A's covariates
    # or a second raw model. The checked B measurement frame is separate.
    return replace(checked, sources=(bundle,)), epoch


def edk_forest_scope(context):
    """Only directly executed true single-instant RF surfaces qualify for EDK."""
    live=context.sources[0].history if context.sources else ()
    scoped={JOINT:"Live joint RF→EDK",WEATHER:"Live weather RF→EDK"}
    if live and live[-1].method in scoped:
        method=live[-1].method
        return scope(context,label=scoped[method],producer=method)
    if not live and context.sources and context.sources[0].dataset.attrs.get("algorithm_id") in scoped:
        raise SchemaError("Live RF→EDK requires the actual executed forest; a detached artifact is not admissible")
    return scope(context)
