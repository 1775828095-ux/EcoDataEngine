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
QP_SCOPE = "_executor_raw_same_utc_edk_before_area_qp"
AFFINE_SCOPE = "_executor_raw_same_utc_edk_before_station_affine"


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
    label="EDK before station affine" if context.parameters.get(AFFINE_SCOPE) is True else "EDK before joint forest"
    if context.parameters.get(QP_SCOPE) is True:
        # The next solver owns independently approved cell bounds. At A they
        # describe only its query centres and are not a numeric drift input.
        label="EDK before area QP"
        context=replace(context,parameters={k:x for k,x in context.parameters.items() if k!="target_grid"})
    ds=model.expand_dims("time",axis=0)
    f=_grid(ds,context.variable,label=label)
    scoped,clock=measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(ds),)),ds,f,label=label)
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


def bind_affine(context):
    """One actual source-drift EDK estimate; its calibration network is a second independent fit."""
    bundle,=context.sources
    ds=bundle.dataset
    f=ds[context.variable]
    live=bundle.history[-1] if bundle.history else None
    before=live.parameters.get(RECEIPT) if live is not None and live.method==A else None
    raw=context.parameters.get("calibration_observations")
    from hashlib import sha256

    raw_id=_identity(raw) if hasattr(raw,"attrs") else ""
    if (not isinstance(before,dict) or not _is_surface(ds,f)
            or before.get("epoch") != str(f.time.values) or not live.parameters.get("parent_numeric_values_used")
            or not raw_id or raw_id==_identity(ds)
            or sha256(raw_id.encode()).hexdigest()==before.get("source_fingerprint")):
        raise SchemaError("Live EDK affine requires the actual UTC modeled drift and a separately named independent measured cohort")
    timed=ds.expand_dims("time",axis=0)
    q=_grid(timed,context.variable,label="Live EDK station affine")
    checked,clock=measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(timed,bundle.history),),observations=raw,auxiliaries=()),
        timed,q,label="Live EDK station affine")
    rows=checked.observations
    rows.attrs.update(raw.attrs)
    if set(cohort_receipt(checked,rows)["station_keys"]) & set(before["station_keys"]):
        raise SchemaError("EDK affine original station IDs and locations must be disjoint from the EDK fit")
    return replace(checked,sources=(bundle,),parameters={**context.parameters,"calibration_observations":rows}), clock
