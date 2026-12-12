"""A native surface GP can feed a distinct real measured residual port, not its own fit."""
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from .gp_pressure_parent import cohort_receipt
from .gp_scoped_residual_parent import surface_residual_cohort
from .open_source_stations import verified_station_epoch
from .pressure_plane import _pressure_axes, _utc_snapshot

GP = "fusion.gp_residual"
KEY = "_verified_native_surface_gp_measured_cohort"
CLOCK_TYPES = {"instantaneous","instant","point_in_time"}
MODELS = {"model","simulation","forecast","model_estimate"}
MEASURED = {"measured","observation","observations","station_observations"}


def native_surface_gp_receipt(context, dataset, train):
    """Limit the receipt to a direct native model; don't bless a composite fit lineage."""
    bundle, = context.sources
    field = dataset[context.variable]
    obs = context.observations
    from .native_nearest_edk import _protected, _PROTECTED, _ROLE_LABELS
    if (bundle.history or _protected(obs.attrs, dataset.attrs, field.attrs)
            or any(obs[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in obs)
            or dataset.attrs.get("source_role") not in MODELS
            or dataset.attrs.get("fusion_method") or dataset.attrs.get("bias_adjustment_applied")
            or field.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate","point","point_sample"}
            or field.dims != ("lat","lon") or "time" not in field.coords or field.time.ndim != 0
            or {"time_bounds","time_bnds"} & set(dataset.variables)
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
            or field.attrs.get("temporal_semantics") not in CLOCK_TYPES
            or "z" in field.coords or _pressure_axes(field)
            or obs.attrs.get("source_role") not in MEASURED or obs.attrs.get("temporal_semantics") not in CLOCK_TYPES
            or not {"station_id","qc_flag"} <= set(train) or not train.qc_flag.eq("VALID").all()
            or train.station_id.isna().any() or not train.station_id.is_unique
            or train.station_id.astype(str).str.strip().eq("").any()):
        return None
    primary, measured = dataset.attrs.get("source_id"), obs.attrs.get("source_id")
    if (not all(isinstance(s,str) and s.strip() for s in (primary,measured))
            or primary.strip().casefold() == measured.strip().casefold()
            or not obs.attrs.get("crs") or not context.parameters.get("observation_crs")):
        return None
    try:
        _utc_snapshot(dataset,field)
        if (not CRS.from_user_input(obs.attrs["crs"]).equals(
                CRS.from_user_input(context.parameters["observation_crs"]),ignore_axis_order=True)
                or verified_station_epoch(train,context) != field.time.values):
            return None
    except (SchemaError, ValueError, TypeError):
        return None
    return dict(cohort_receipt(context,train), epoch=str(field.time.values))


def check_distinct_gp_to_residual(context, stations, original_table):
    """Compare actual used B sites after its own measured port has checked timestamp/units."""
    model, _ = context.sources
    event = model.history[-1] if model.history else None
    if event is not None and event.method != GP:
        return
    before = event.parameters.get(KEY) if event and event.method == GP else None
    if not before and model.dataset.attrs.get("verified_native_surface_gp_fit") != "true":
        return
    ds = model.dataset
    field = ds[context.variable]
    _utc_snapshot(ds,field)
    if (not isinstance(before,dict) or before.get("epoch") != str(field.time.values)
            or not before.get("source_fingerprint") or not before.get("station_keys")
            or "z" in field.coords or _pressure_axes(field)):
        raise SchemaError("Residual after native surface GP requires its actual executed measured fitting cohort")
    after = surface_residual_cohort(context, stations, original_table)
    if (after["source_fingerprint"] == before["source_fingerprint"]
            or set(before["station_keys"]) & set(after["station_keys"])):
        raise SchemaError("Residual stations must be disjoint in measured source, station IDs and physical locations from the native GP fit")
