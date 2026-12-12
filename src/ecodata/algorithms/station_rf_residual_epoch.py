"""One live same-hour station forest and an independent measured residual cohort."""
from dataclasses import replace

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_frame
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected
from .station_rf_edk_epoch import FIT, _fingerprint
from .station_rf_native_roles import A, JOINT, BACKGROUND, CLOCK, _is_surface


def checked(context, epochs, clocks, observations):
    parent = context.sources[0]
    ds = parent.dataset
    current = parent.history[-1] if parent.history else None
    reviewed={A,JOINT,BACKGROUND}
    if (current and current.method not in reviewed) or (not current and ds.attrs.get("algorithm_id") not in reviewed):
        return
    f = ds[context.variable]
    old = current.parameters.get(FIT) if current and current.method in reviewed else None
    if (not _is_surface(ds, f) or f.size > 4096 or len(epochs) != 1 or f.attrs.get("source_role") != "model_estimate"
            or f.attrs.get("spatial_semantics") != "grid_estimate" or _protected(ds.attrs, f.attrs, observations.attrs)
            or not isinstance(old, dict) or current.parameters.get(CLOCK) != str(f.time.values)
            or not old.get("station_keys") or not old.get("source_fingerprint")
            or {"z", "height", "pressure"} & set(observations.variables)):
        raise SchemaError("Station RF residual needs actual live UTC forest predictions and its verified original measured fit")
    if not (clocks == epochs[0]).all():
        raise SchemaError("Station RF residual needs all independent measured values at its exact UTC")
    identity = _identity(observations)
    if not identity or identity == _identity(ds) or _fingerprint(observations) in {
            old["source_fingerprint"], old.get("covariate_fingerprint")}:
        raise SchemaError("Station RF residual needs a separately named original measured station network")
    rows = table_frame(observations)
    rows.attrs.update(observations.attrs)
    prepared = replace(context, observations=rows, parameters={**context.parameters, "observation_crs": observations.attrs["crs"]})
    second = cohort_receipt(prepared, rows)
    if set(second["station_keys"]) & set(old["station_keys"]):
        raise SchemaError("Station RF residual station IDs and coordinates must be disjoint from its original fit")
