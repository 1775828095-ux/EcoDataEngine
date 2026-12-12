"""Live source-drift EDK may predict Forest B only across independent physical inputs."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _grid, _identity, measured_surface_at_epoch
from .station_rf_native_roles import _is_surface

A = "fusion.kriging_edk"
KEY = "_executor_raw_same_utc_edk_before_joint_forest"
RECEIPT = "_actual_native_edk_station_fit_before_forest"


def prepare_edk(context):
    from .station_rf_model_feature import _checked_raw_station

    bundle,=context.sources
    model=bundle.dataset
    field=model.get(context.variable)
    raw=context.observations
    if (field is None or not _is_surface(model,field) or bundle.history or context.auxiliaries
            or context.validation_reference is not None or not 8<=field.size<=4096
            or not _checked_raw_station(raw,field) or _identity(raw)==_identity(model)):
        raise SchemaError("EDK before joint forest needs actual native scalar UTC modeled drift and independent original train stations")
    ds=model.expand_dims("time",axis=0)
    f=_grid(ds,context.variable,label="EDK before joint forest")
    scoped,clock=measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(ds),)),ds,f,label="EDK before joint forest")
    rows=scoped.observations
    rows.attrs.update(raw.attrs)
    signed=cohort_receipt(scoped,rows)
    return replace(scoped,observations=rows),clock,{**signed,"epoch":str(clock.values)}


def finish_edk(output,diag,clock,fit):
    if (diag.get("method")!="external_drift_kriging"
            or not diag.get("parent_numeric_values_used") or diag.get("drift_count")!=1
            or not np.isfinite(next(iter(output.data_vars.values()))).all()):
        raise SchemaError("EDK joint predictor requires an actual non-fallback physical source-drift fit")
    output=output.assign_coords(time=clock).drop_vars("uncertainty",errors="ignore")
    output.attrs.update(time_basis="UTC",areal_support_status="unverified_centre_estimate")
    for f in output.data_vars.values():
        f.attrs.update(temporal_semantics="instantaneous",areal_support_status="unverified_centre_estimate")
    diag.update(verified_observation_epoch=str(clock.values),conditional_kriging_uncertainty_not_published=True,
                **{RECEIPT:fit})
    return output
