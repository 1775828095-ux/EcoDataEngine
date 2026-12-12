"""Exact one-instant native DQM drift and a separate measured EDK cohort."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_dataset, table_frame

DQM = "bias.xsdba_dqm"
EQM = "bias.xsdba_eqm"
_METHODS = {DQM, EQM}
_PROTECTED = {"holdout","locked","acceptance","test","final_test","validation",
              "independent_validation","scoring","score","truth"}


def scoped(context):
    """Do not infer dates from an archive/attrs or borrow values from another drift."""
    if len(context.sources) != 1:
        return context, None
    bundle, = context.sources
    ds = bundle.dataset
    parent = ds.attrs.get("bias_adjustment_applied")
    live = bundle.history[-1] if bundle.history and bundle.history[-1].method in _METHODS else None
    if live is None and parent not in _METHODS:
        return context, None
    label = ("EQM" if (live.method if live else parent) == EQM else "DQM") + "-to-EDK"
    if (live is None or parent != live.method
            or context.auxiliaries or context.validation_reference is not None):
        raise SchemaError(f"{label} needs its actual live native drift, not archived or substituted inputs")
    receipt = live.parameters
    original = ds.get(context.variable)
    if (original is None or original.dims != ("time","lat","lon") or original.sizes["time"] != 1
            or not 9 <= original.size <= 2_000_000 or min(original.shape[1:]) < 3
            or original.attrs.get("temporal_semantics") != "instantaneous" or "time_bounds" in ds
            or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
            or set(original.coords) != set(original.dims)
            or receipt.get("training_application_overlap") != 0 or receipt.get("test_used_for_fitting") is not False
            or receipt.get("application_samples") != 1
            or not np.isfinite(original.values).all()):
        raise SchemaError(f"{label} needs one actual finite native UTC instantaneous grid and a clean strict-earlier fit")
    from .raster_reconstruction_task import _selection_context
    from .workflow_station_ports import checked_observation_parent

    context = _selection_context(context)
    ds = context.sources[0].dataset
    epoch = pd.Timestamp(ds.time.values)
    if (pd.Timestamp(receipt["training_end"]) >= epoch
            or pd.Timestamp(receipt["application_start"]) != epoch or pd.Timestamp(receipt["application_end"]) != epoch):
        raise SchemaError("DQM fit receipt and actual UTC application time differ")
    source_id = ds.attrs.get("source_id")
    if (not source_id or ds.attrs.get("crs") != "EPSG:4326"
            or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or any(str(meta.get(k,"")).strip().casefold() in _PROTECTED
                   for meta in (ds.attrs, original.attrs) for k in ("split","source_role","data_role","validation_role"))
            or not original.attrs.get("physical_variable") or not original.attrs.get("units")):
        raise SchemaError(f"{label} needs identified original WGS84 modeled drift and one declared physical quantity")
    earlier_measured = None
    if live.method == EQM:
        earlier_model = receipt.get("verified_eqm_historical_model_source")
        earlier_measured = receipt.get("verified_eqm_training_measurement_source")
        if (earlier_model != source_id or not isinstance(earlier_measured,str) or not earlier_measured.strip()
                or earlier_measured.strip().casefold() == source_id.strip().casefold()
                or original.attrs.get("spatial_semantics") != "grid_estimate"):
            raise SchemaError("EQM-to-EDK requires actual earlier paired original model and independently measured sources on native model centres")
    raw = context.observations
    if isinstance(raw,pd.DataFrame) and raw.attrs.get("crs"):
        info = dict(raw.attrs)
        if "time" in raw and isinstance(raw.time.dtype,pd.DatetimeTZDtype):
            raw = raw.assign(time=raw.time.map(lambda t:t.isoformat()))
        raw = table_dataset(raw,crs=info["crs"]).assign_attrs(info)
    if not isinstance(raw,xr.Dataset):
        raise SchemaError(f"{label} needs a separately identified original measured station file")
    checked = checked_observation_parent(raw,field_metadata={})
    if (not checked.attrs.get("source_id") or checked.attrs.get("source_id") == source_id
            or not CRS.from_user_input(checked.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True)
            or (context.parameters.get("observation_crs") and not CRS.from_user_input(
                context.parameters["observation_crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True))):
        raise SchemaError(f"{label} needs a distinct measured source in the same verified WGS84 coordinates")
    if (earlier_measured is not None and checked.attrs["source_id"].strip().casefold() in
            {source_id.strip().casefold(),earlier_measured.strip().casefold()}):
        raise SchemaError("EQM-to-EDK current measured source must differ from both earlier fitting contributors")
    ob = table_frame(checked)
    if set(ob.variable) != {original.attrs["physical_variable"]} or set(ob.unit) != {original.attrs["units"]}:
        raise SchemaError(f"{label} measured quantity and unit must match the native drift's actual output; convert explicitly")
    if not pd.to_datetime(ob.time).eq(epoch).all():
        raise SchemaError(f"{label} drift and original measured times differ")
    if not 8 <= len(ob) <= 512 or ob.duplicated(["latitude","longitude"]).any():
        raise SchemaError(f"{label} requires 8–512 distinct original instrument locations")
    if (context.target_lat is None) != (context.target_lon is None):
        raise SchemaError(f"{label} needs both verified target axes or neither")
    target_geom = context.parameters.get("target_grid")
    if isinstance(target_geom,xr.Dataset) and "time" in target_geom.coords:
        from .open_source_stations import _epoch_for_targets

        if _epoch_for_targets(ds.time.values,target_geom,label=label) is None:
            raise SchemaError(f"{label} declared target time is not the actual UTC instant")
    target_size = 1
    for axis,column,target in (("lat","latitude",context.target_lat),("lon","longitude",context.target_lon)):
        native = np.asarray(ds[axis].values,dtype=float)
        lo,hi = native[0],native[-1]
        requested = np.asarray(target,dtype=float) if target is not None else native
        if (not np.isfinite(native).all() or not np.all(np.diff(native)>0)
                or requested.ndim != 1 or not requested.size or not np.isfinite(requested).all()
                or not np.all(np.diff(requested)>0) or requested.min()<lo or requested.max()>hi
                or not ob[column].between(lo,hi).all()):
            raise SchemaError(f"{label} needs distinct real positions inside the actual modeled footprint")
        target_size *= requested.size
    if target_size > 2_000_000:
        raise SchemaError(f"{label} requested footprint exceeds the checked finite working volume")
    return replace(context,observations=ob,parameters={**context.parameters,"observation_crs":"EPSG:4326"}),ds.time
