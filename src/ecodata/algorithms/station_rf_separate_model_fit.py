"""Only a live measured fit may be reused as a model feature, never as new raw observations."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity,_protected
from .station_rf_edk_epoch import _fingerprint
from .station_rf_native_roles import _is_surface

GP="fusion.gp_residual"
RESIDUAL="fusion.residual"
AFFINE="bias.station_affine"
AFFINE_INPUT_KEY="_executor_station_affine_before_distinct_rf"
UNIVERSAL="station.pykrige_universal"
FOREST_FIT_SCOPE="_executor_original_station_fit_before_forest"


def surface_fit_inputs(context):
    """Validate the original fit, not the geometry used to locate estimates."""
    from .station_rf_model_feature import _checked_raw_station
    from .open_source_stations import verified_station_epoch

    source = context.sources[0].dataset
    field = source.get(context.variable)
    raw = context.observations
    if (field is None or not _is_surface(source, field) or not _checked_raw_station(raw, field)
            or not _identity(source) or _identity(raw) == _identity(source)
            or _protected(source.attrs, field.attrs) or context.auxiliaries
            or context.validation_reference is not None
            or context.parameters.get("observation_crs") != "EPSG:4326"
            or verified_station_epoch(raw, context) != field.time.values):
        raise SchemaError("Station fit before forest needs genuine original same-UTC train-only measurements and separate geometry")

from .station_rf_surface_edk import A as EDK, RECEIPT as EDK_FIT
FITTED_MODELS={GP,RESIDUAL,AFFINE}


def distinct_fitted_scope(context,method,*,station,weather=None,joint=False):
    from .station_rf_model_feature import _checked_raw_station
    from .residual_scoped_gp_parent import KEY as GP_FIT
    from .gp_scoped_residual_parent import KEY as RESIDUAL_FIT

    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    proof=event.parameters if event and event.method==method else {}
    from .gp_observation_interpolation_parent import FOREST_SURFACE, RECEIPT

    key={GP:GP_FIT,RESIDUAL:RESIDUAL_FIT,AFFINE:"_verified_station_affine_native_fit",
         UNIVERSAL:"_universal_measured_cohort",EDK:EDK_FIT}.get(method, RECEIPT)
    earlier=proof.get(key)
    if (f is None or not _is_surface(ds,f) or f.size>4096 or not np.isfinite(f.values).all()
            or not isinstance(earlier,dict) or not earlier.get("source_fingerprint") or not earlier.get("station_keys")
            or earlier.get("epoch",proof.get("verified_observation_epoch"))!=str(f.time.values)
            or (method==GP and (proof.get("reference_used") is not False
                 or proof.get("verified_native_utc_gp_epoch")!=str(f.time.values)
                 or "background_plus_residual" not in proof.get("stages",())))
            or (method==RESIDUAL and not (proof.get("background_parent_used") is True
                                         and proof.get("measured_observation_parent_used") is True))
            or (method==AFFINE and (proof.get("reference_used") is not False or proof.get("fit_split")!="train"))
            or (method==EDK and (proof.get("method")!="external_drift_kriging"
                 or proof.get("parent_numeric_values_used") is not True or proof.get("drift_count")!=1
                 or proof.get("conditional_kriging_uncertainty_not_published") is not True
                 or not _checked_raw_station(context.observations, f)
                 or _fingerprint(context.observations)!=earlier["source_fingerprint"]))
            or (method in FOREST_SURFACE and (proof.get("outside_station_hull_fraction") != 0.
                 or proof.get("verified_observation_epoch") != str(f.time.values)
                 or proof.get("test_used_for_fitting") is not False
                 or not _checked_raw_station(context.observations, f)
                 or _fingerprint(context.observations) != earlier["source_fingerprint"]))
            or (method==UNIVERSAL and (proof.get("auxiliary_used") is not False
                 or proof.get("outside_station_hull_fraction")!=0.
                 or proof.get("test_used_for_fitting") is not False or not _checked_raw_station(context.observations,f)))
            or context.auxiliaries or not _checked_raw_station(station,f)
            or _protected(ds.attrs,f.attrs)
            or not _identity(ds) or _identity(ds)==_identity(station)
            or _fingerprint(station)==earlier["source_fingerprint"]):
        raise SchemaError("Station forest must use its actual live same-UTC fitted model and independent actual raw measured source")
    local=replace(context,observations=station)
    after=cohort_receipt(local,station)
    if set(earlier["station_keys"])&set(after["station_keys"]):
        raise SchemaError("Station forest B original stations and actual coordinates must be disjoint from A")
    if not joint:
        return local
    if (not isinstance(weather,xr.Dataset) or not _identity(weather) or _protected(weather.attrs)
            or _identity(weather) in {_identity(ds),_identity(station)}
            or _fingerprint(weather)==earlier["source_fingerprint"]):
        raise SchemaError("Joint forest needs separate checked original same-UTC weather, not a reuse of either measured fit")
    return replace(local,auxiliaries=(weather,))



def verified_affine_original(context,source):
    """Refuse protected/misbound original A measurements before affine fitting."""
    from ecodata.io.structures import table_frame
    from .station_rf_model_feature import _checked_raw_station

    original=context.parameters.get("calibration_observations")
    if isinstance(original,xr.Dataset):
        original_rows=table_frame(original)
        original_rows.attrs.update(original.attrs)
        original=original_rows
    f=source.get(context.variable)
    if (f is None or not _is_surface(source,f) or not _checked_raw_station(original,f)
            or not _identity(source) or _identity(original)==_identity(source)
            or _protected(source.attrs,f.attrs)
            or source.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}):
        raise SchemaError("Distinct station affine before RF must fit a genuine original same-UTC train-only network, never protected values")
    return original
