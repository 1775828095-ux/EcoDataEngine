"""One registered GP continuation: actual pressure EDK and disjoint measured cohorts."""
from dataclasses import replace
from hashlib import sha256

from ecodata.core.exceptions import SchemaError


EDK = "fusion.kriging_edk"
RESOURCE = "gp_pressure_observations"


def cohort_receipt(context, training):
    """Canonical station identifiers and WGS84 locations, never values."""
    from .open_source_stations import training_station_keys

    source = context.observations.attrs.get("source_id")
    if not isinstance(source, str) or not source.strip():
        raise SchemaError("Pressure GP needs distinct traceable measured source identities")
    keys = training_station_keys(training, context)
    return dict(source_fingerprint=sha256(source.strip().casefold().encode()).hexdigest(), station_keys=keys)


def checked_edk_pressure_gp(context):
    from pyproj import CRS
    from .pressure_plane import _pressure_axes, _utc_snapshot, _verified_values, matching_pressure_observations

    source, = context.sources
    ds = source.dataset
    field = ds.get(context.variable)
    axes = _pressure_axes(field) if field is not None else []
    event = source.history[-1] if source.history else None
    # Do not allow a lost clock/level or arbitrary NetCDF metadata to bypass
    # the receipt after an exact selected-pressure EDK computation.
    known_edk = bool((event and event.method == EDK and event.parameters.get("selected_pressure"))
        or (axes and ds.attrs.get("fusion_method") == "external_drift_kriging"))
    if not known_edk:
        if RESOURCE in context.parameters:
            raise SchemaError("Dedicated pressure GP observations require an actual selected-pressure EDK parent")
        return context, None
    if (not event or event.method != EDK or len(axes) != 1 or axes[0].dims
            or field.dims != ("lat", "lon") or "z" in field.coords):
        raise SchemaError("Pressure GP needs the actual selected-pressure EDK execution receipt")
    pressure = axes[0]
    _verified_values(pressure)
    _utc_snapshot(ds,field)
    selected = dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"])
    before = event.parameters.get("_verified_pressure_training_cohort")
    if (event.parameters.get("selected_pressure") != selected
            or event.parameters.get("measured_epoch") != str(ds.time.values)
            or not isinstance(before,dict) or not before.get("source_fingerprint") or not before.get("station_keys")):
        raise SchemaError("Pressure GP needs verified EDK time, pressure and actual earlier fitter lineage")
    obs = context.parameters.get(RESOURCE)
    if obs is None:
        raise SchemaError("Pressure GP requires a separate measured cohort; do not reuse EDK fitting stations")
    if context.parameters.get("observation_crs") and not CRS.from_user_input(ds.attrs["crs"]).equals(
            CRS.from_user_input(context.parameters["observation_crs"]),ignore_axis_order=True):
        raise SchemaError("Pressure GP observation CRS conflicts with verified measurements")
    local = replace(context, observations=obs, parameters={**context.parameters, "observation_crs":ds.attrs["crs"]})
    local = matching_pressure_observations(local,pressure,purpose="Selected-pressure GP")
    after = cohort_receipt(local, local.observations)
    if (after["source_fingerprint"] == before["source_fingerprint"]
            or set(after["station_keys"]) & set(before["station_keys"])):
        raise SchemaError("Pressure GP observation IDs and locations must be disjoint from EDK fitting stations")
    return local, dict(selected_pressure=selected, measured_epoch=str(ds.time.values), disjoint_measured_fit=True)
