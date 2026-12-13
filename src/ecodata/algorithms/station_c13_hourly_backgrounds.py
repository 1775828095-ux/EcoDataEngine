"""Live per-field clipping and per-site calendar recovery, never newly measured values."""
import numpy as np
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED
from .raster_reconstruction_task import _utc_declared

CLIP="constraint.series_nonnegative"
CALENDAR="baseline.temporal_calendar_knn"
CLIP_COUNT="actual_model_pixels_clipped_in_A"
KNN_COUNT="actual_native_model_pixels_restored_by_calendar_at_B_UTC"
CALENDAR_RECEIPT="actual_individually_located_calendar_model_recovery"
CALENDAR_MASK="native_calendar_restoration_mask"
PM={"mass_concentration_of_pm2p5_ambient_aerosol_in_air","mass_concentration_of_pm2p5_in_air"}


def verify_timed_parent(ctx,op,raw,output,live,parent,rows,epoch):
    proof=parent.get("report") or {}
    if op==CLIP:
        from ecodata.engines.units import UnitEngine

        if (not np.all(np.asarray(rows.value)>=0) or ctx.model_constraints.get("nonnegative") is not True
                or raw.attrs.get("physical_variable") not in PM or not UnitEngine().equivalent(raw.attrs.get("units"),"ug m-3")
                or output.attrs.get("series_nonnegative_projected")!=1 or raw.attrs.get("spatial_semantics")!="grid_estimate"
                or not np.isfinite(raw).all() or not np.array_equal(output.values,np.maximum(raw.values,0))
                or int((raw.values<0).sum())!=proof.get("clipped_values") or not (raw.sel(time=epoch)<0).any()):
            raise SchemaError("Linear residual needs active genuine same-epoch native particulate clipping, not a single station, fake zeros or an unrelated window")
        return
    mask=live.get(CALENDAR_MASK)
    from .native_calendar_to_station_regression import HISTORY,recorded_site_keys

    if (proof.get(CALENDAR_RECEIPT) is not True or mask is None or mask.dims!=raw.dims
            or not np.array_equal(mask.values,np.isnan(raw.values)) or not bool(mask.sel(time=epoch).any())
            or not np.isfinite(output).all() or not np.array_equal(raw.values[~mask.values.astype(bool)],output.values[~mask.values.astype(bool)])):
        raise SchemaError("Regression needs real native missing model cells restored at its independent measured UTC")
    table=ctx.parameters.get(HISTORY)
    keys=recorded_site_keys(table)
    applied=proof.get("actual_original_calendar_sites") or {}
    if (_identity(table)==_identity(rows) or applied!=keys
            or set(keys)&set(rows.station_id.astype(str).str.strip().str.casefold())
            or set(keys.values())&{f"{y:.9f},{x:.9f}" for y,x in zip(rows.latitude,rows.longitude)}):
        raise SchemaError("Calendar history and B original same-epoch stations must be independent resources, sites and coordinates")
    if not _utc_declared(live,output):
        raise SchemaError("Calendar restored model must keep its original actual UTC")


def evidence_at_epoch(live,epoch,var,op,parent):
    if op==CALENDAR:
        return KNN_COUNT,int(live[CALENDAR_MASK].sel(time=epoch).sum())
    return CLIP_COUNT,int(parent["report"]["clipped_values"])
