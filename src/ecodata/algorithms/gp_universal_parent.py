"""Exact native surface Universal Kriging -> disjoint measured GP fit."""
from dataclasses import replace

import pandas as pd
import xarray as xr
from pyproj import CRS

from .gp_pressure_parent import cohort_receipt
from .pressure_plane import _pressure_axes, _utc_snapshot
from .workflow_station_ports import checked_observation_parent, _INSTANTANEOUS
from ecodata.io.structures import table_dataset, table_frame
from ecodata.core.exceptions import SchemaError


RESOURCE = "gp_universal_observations"
PARENT = "station.pykrige_universal"


def checked_universal_gp(context):
    bundle,=context.sources
    source=bundle.dataset
    field=source.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    declared_direct=(source.attrs.get("station_interpolation_origin")==PARENT
                     and source.attrs.get("algorithm_id")==PARENT)
    if not declared_direct and not (event and event.method==PARENT):
        if RESOURCE in context.parameters:
            raise SchemaError("Dedicated surface GP cohort requires an actual Universal Kriging parent")
        return context,None
    if (not event or event.method!=PARENT or not event.parameters.get("_universal_measured_cohort")
            or field is None or field.dims!=("lat","lon") or "z" in field.coords or _pressure_axes(field)):
        raise SchemaError("Surface Universal-to-GP needs the actual verified Universal estimate and fitting cohort")
    _utc_snapshot(source,field)
    if (event.parameters.get("verified_observation_epoch")!=str(source.time.values)
            or field.attrs.get("temporal_semantics") not in _INSTANTANEOUS
            or "time_bounds" in source or source.time.attrs.get("bounds") or source.time.encoding.get("bounds")):
        raise SchemaError("Surface Universal-to-GP needs the exact native instantaneous measured UTC support")
    raw=context.parameters.get(RESOURCE)
    if isinstance(raw,pd.DataFrame) and raw.attrs.get("crs"):
        attrs=dict(raw.attrs)
        if "time" in raw and isinstance(raw.time.dtype,pd.DatetimeTZDtype):
            raw=raw.assign(time=raw.time.map(lambda x:x.isoformat()))
        raw=table_dataset(raw,crs=attrs["crs"]).assign_attrs(attrs)
    if not isinstance(raw,xr.Dataset):
        raise SchemaError("Surface Universal-to-GP requires a separate measured cohort; cannot reuse Universal fitting stations")
    checked=checked_observation_parent(raw,field_metadata={})
    if "z" in checked or "pressure" in checked:
        raise SchemaError("Surface Universal-to-GP cannot use unverified heights or pressure measurements")
    train=table_frame(checked)
    train.attrs.update(checked.attrs)
    if (not source.attrs.get("crs") or not CRS.from_user_input(source.attrs["crs"]).equals(
            CRS.from_user_input(checked.attrs["crs"]),ignore_axis_order=True)
            or not field.attrs.get("units") or set(train.unit)!={field.attrs["units"]}
            or not field.attrs.get("physical_variable") or set(train.variable)!={field.attrs["physical_variable"]}):
        raise SchemaError("Surface Universal-to-GP needs the same measured quantity, unit and CRS")
    if not pd.to_datetime(train.time).eq(pd.Timestamp(source.time.values)).all():
        raise SchemaError("Surface Universal-to-GP requires the exact measured epoch")
    local=replace(context,observations=train,parameters={**context.parameters,"observation_crs":checked.attrs["crs"]})
    before=event.parameters["_universal_measured_cohort"]
    after=cohort_receipt(local,train)
    if before["source_fingerprint"]==after["source_fingerprint"] or set(before["station_keys"]) & set(after["station_keys"]):
        raise SchemaError("GP observation IDs and locations must be disjoint from Universal fitting stations")
    return local,dict(verified_observation_epoch=str(source.time.values), disjoint_universal_measured_fit=True)
