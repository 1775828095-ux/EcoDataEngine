"""Restricted historical replay of original two-source daily precision fusion.

The reviewed lane consumes only native uncertainty accompanying each checked
current or earlier field. Values or uncertainty from the application are
never injected into either historical model record.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.schemas import EcoDataBundle
from ecodata.engines.units import UnitEngine
from ecodata.fusion.workflow_uncertainty import _reject_protected, prepared_workflow_sources

from .station_series import _not_protected

WEIGHTED_BACKGROUND = "fusion.uncertainty_weighted"
_MAX_CELLS = 2_000_000
_MODEL_ROLES = {"model", "simulation", "historical_simulation", "forecast", "model_estimate"}


def validate_weighted_prefix(records, sink, operators, indexes):
    if WEIGHTED_BACKGROUND not in operators:
        return False
    actual = records[sink]
    if (operators != [WEIGHTED_BACKGROUND] or actual["operation"] != WEIGHTED_BACKGROUND
            or len(actual["parents"]) != 2 or len(indexes) != 2
            or any(records[parent]["operation"] != "source" for parent in actual["parents"])
            or actual["parameters"].get("uncertainty_variable", "uncertainty") != "uncertainty"):
        raise ValueError("Reviewed inverse-variance history requires exactly two original model parents and native uncertainty")
    return True


def _datetime(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _check_native(ds, variable, cutoff, *, phase):
    _reject_protected(ds)
    value = ds[variable]
    identity = ds.attrs.get("source_id")
    model_origin = {str(attrs[k]).strip().casefold() for attrs in (ds.attrs, value.attrs)
                    for k in ("source_role", "ecodata_resource_provenance") if attrs.get(k)}
    if (not model_origin or not model_origin <= _MODEL_ROLES or
            any(ds.attrs.get(k) for k in ("calibration_signature", "fusion_method", "bias_adjustment_applied"))
            or value.dims != ("time", "lat", "lon") or min(value.sizes["lat"], value.sizes["lon"]) < 2
            or value.size > _MAX_CELLS):
        raise ValueError(f"Inverse-variance {phase} needs an original bounded daily model grid")
    sigma = ds.get("uncertainty")
    _not_protected(ds, sigma)
    if (sigma is None or sigma.dims != value.dims or sigma.dtype.kind not in "fiu" or
            sigma.attrs.get("uncertainty_kind") != "standard_deviation" or
            sigma.attrs.get("uncertainty_for_variable") != variable or
            not isinstance(identity, str) or not identity.strip() or
            sigma.attrs.get("ecodata_resource_for") != identity or
            sigma.attrs.get("ecodata_resource_provenance") != "independent_calibration" or
            not UnitEngine().equivalent(sigma.attrs.get("units"), value.attrs.get("units"))):
        raise ValueError(f"Inverse-variance {phase} needs independently calibrated native standard deviation for its exact original source, field and units")
    try:
        cutoff = _datetime(cutoff)
        raw_end = sigma.attrs.get("calibration_end")
        end = _datetime(raw_end) if isinstance(raw_end, str) and raw_end.strip() else pd.NaT
    except (ValueError, TypeError, OverflowError):
        end = pd.NaT
    if pd.isna(end) or pd.isna(cutoff) or end >= cutoff:
        raise ValueError(f"Inverse-variance {phase} native uncertainty calibration must predate its original first day")
    return {"source_id": identity, "calibration_end": end.isoformat()}


def review_native_weighted_pair(context, pair, cutoffs, *, phase):
    """Validate both native fields independently, before any historical fit."""
    variable = context.variable
    source_receipts = [_check_native(data, variable, end, phase=phase)
                       for data, end in zip(pair, cutoffs, strict=True)]
    strict = replace(context, sources=tuple(EcoDataBundle(data) for data in pair),
                     parameters={"_workflow_weighted_parent_algorithms": ("raw", "raw")})
    prepared, _ = prepared_workflow_sources(strict)
    return tuple(bundle.dataset for bundle in prepared), source_receipts


def prove_native_weighted_result(product, variable, reviewed, *, phase):
    """Verify exact support and values of the already executed actual A product."""
    (one, two), source_receipts = reviewed
    actual = product[variable]
    expected = one[variable]
    if (actual.dims != expected.dims or set(actual.coords) != set(expected.coords)
            or any(not actual.coords[k].variable.equals(expected.coords[k].variable) for k in expected.coords)
            or "time_bounds" not in product
            or not product.time_bounds.variable.equals(one.time_bounds.variable)
            or any(actual.attrs.get(k) != expected.attrs.get(k) for k in (
                "units", "physical_variable", "physical_definition", "spatial_semantics", "temporal_semantics"))
            or product.attrs.get("fusion_method") != "inverse_variance"
            or product.attrs.get("source_count") != 2
            or product.attrs.get("uncertainty_covariance_assumption") != "independent_source_errors"
            or "uncertainty" not in product
            or product.uncertainty.dims != actual.dims):
        raise ValueError(f"Inverse-variance {phase} output changed the exact reviewed support")
    for start in range(0, actual.sizes["time"], 64):
        block = slice(start, start + 64)
        a, b, sa, sb = (field.isel(time=block).values for field in
                        (one[variable], two[variable], one.uncertainty, two.uncertainty))
        if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(sa).all()
                and np.isfinite(sb).all() and (sa > 0).all() and (sb > 0).all()):
            raise ValueError(f"Inverse-variance {phase} reviewed native path needs two finite estimates and positive sigma at every cell")
        scale = np.minimum(sa, sb)
        wa, wb = (scale / sa)**2, (scale / sb)**2
        total = wa + wb
        target = a * (wa / total) + b * (wb / total)
        sigma = scale / np.sqrt(total)
        if (not np.allclose(actual.isel(time=block).values, target, rtol=1e-12, atol=1e-12)
                or not np.allclose(product.uncertainty.isel(time=block).values, sigma, rtol=1e-12, atol=1e-12)):
            raise ValueError(f"Inverse-variance {phase} is not the actual native two-source weighted product")
    return {"sources": source_receipts, "finite_cells_verified": int(actual.size),
            "uncertainty": "each same-source and exact-support native input", "physical_scope": "independent source errors"}
