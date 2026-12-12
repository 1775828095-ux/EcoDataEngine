"""Fail closed for one direct, verified native-nearest drift into measured EDK."""
from dataclasses import replace
import re

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_frame
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import checked_observation_parent

A = "temporal.raster_nearest"
B = "fusion.kriging_edk"
KEY = "_actual_native_nearest_edk_drift"
RECEIPT = "verified_native_nearest_edk_drift"
_PROTECTED = {"holdout", "locked", "acceptance", "test", "final_test", "validation",
              "independent_validation", "scoring", "score", "truth", "evaluation", "heldout", "held_out", "formal"}
_ROLE_LABELS = ("split","data_split","data_role","validation_role","source_role","partition","ecodata_resource_provenance")


def _protected(*attrs):
    return any(str(group.get(role,"")).strip().casefold() in _PROTECTED for group in attrs
               for role in _ROLE_LABELS)


def _identity(ds):
    source_id = ds.attrs.get("source_id")
    value=source_id.strip().casefold() if isinstance(source_id,str) else ""
    return "" if value in {"unknown","none","nan"} else value


def _grid(ds, var, *, label="Native nearest→EDK"):
    field = ds.get(var)
    if (field is None or field.dims != ("time","lat","lon") or min(field.shape[1:]) < 3
            or not 1 <= field.sizes["time"] <= 128 or field.size > 2_000_000
            or set(field.coords) != set(field.dims) or field.time.dtype.kind != "M" or not _utc_declared(ds,field)
            or field.attrs.get("temporal_semantics") != "instantaneous" or field.time.attrs.get("bounds")
            or field.time.encoding.get("bounds") or {"time_bounds","time_bnds"} & set(ds.variables)
            or ds.attrs.get("crs") != "EPSG:4326" or not _identity(ds)
            or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or _protected(ds.attrs,field.attrs) or not all(field.attrs.get(k) for k in ("units","physical_variable"))
            or field.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate","cell_mean"}
            or not np.isfinite(field.values).all()):
        raise SchemaError(f"{label} needs identified finite instantaneous UTC model drift, not intervals or protected data")
    for dim,limit in (("lat",90),("lon",180)):
        x=field[dim].values
        if x.dtype.kind not in "fiu" or not np.isfinite(x).all() or not np.all(np.diff(x)>0) or np.max(np.abs(x))>limit:
            raise SchemaError(f"{label} needs ordered native finite WGS84 drift axes")
    return field


def plan(context, targets):
    if context.parameters.get(KEY) is not True:
        return None
    f=_grid(context.sources[0].dataset,context.variable)
    if (not isinstance(targets,(tuple,list)) or len(targets)!=1 or not isinstance(targets[0],str)
            or not re.search(r"[T ]\d{2}:\d{2}",targets[0])):
        raise SchemaError("Native nearest→EDK needs one explicit new UTC instant")
    wanted=pd.Timestamp(targets[0])
    anchor=pd.DatetimeIndex(f.time.values)
    if (wanted.tz is not None or pd.isna(wanted) or anchor.hasnans or not anchor.is_unique or not anchor.is_monotonic_increasing
            or len(anchor)<2 or not anchor[0]<wanted<anchor[-1] or wanted in anchor):
        raise SchemaError("Native nearest→EDK needs actual earlier and later UTC anchors bracketing the new instant; no endpoint fallback")
    right=int(anchor.searchsorted(wanted)); left=right-1
    delta_left,delta_right=wanted-anchor[left],anchor[right]-wanted
    if delta_left==delta_right:
        raise SchemaError("Native nearest→EDK cannot infer a single donor from tied native clocks")
    i=left if delta_left<delta_right else right
    return wanted,i,str(anchor[i])


def complete(context, output, proof):
    wanted,i,donor=proof
    f=output[context.variable]
    if f.sizes["time"]!=1 or f.time.values[0]!=wanted.to_datetime64() or not np.array_equal(
            f.values[0],context.sources[0].dataset[context.variable].values[i]):
        raise SchemaError("Native nearest→EDK actual chosen value or UTC instant differs from the bounded donor")
    output.time.attrs.update(time_basis="UTC",timezone="UTC")
    return {RECEIPT:True,"actual_new_utc":str(wanted),"nearest_donor_utc":donor,"temporal_extrapolation":False}


def scope(context):
    if context.parameters.get(KEY) is not True:
        return context,None
    bundle,=context.sources
    ds=bundle.dataset; f=_grid(ds,context.variable)
    live=bundle.history[-1] if bundle.history else None
    if (not live or live.method!=A or not live.parameters.get(RECEIPT) or f.sizes["time"]!=1
            or live.parameters.get("actual_new_utc")!=str(pd.Timestamp(f.time.values[0]))
            or context.auxiliaries or context.validation_reference is not None):
        raise SchemaError("Native nearest→EDK requires the actual live drift; no substituted auxiliaries or scoring")
    return measured_surface_at_epoch(context,ds,f)


def measured_surface_at_epoch(context,ds,f,*,label="Native nearest→EDK"):
    """For callers already holding a live, verified native surface-drift receipt."""
    epoch=pd.Timestamp(f.time.values[0])
    raw=context.observations
    if isinstance(raw,pd.DataFrame):
        from ecodata.io.structures import table_dataset
        attrs=dict(raw.attrs)
        if "time" in raw and isinstance(raw.time.dtype,pd.DatetimeTZDtype):
            raw=raw.assign(time=raw.time.map(lambda t:t.isoformat()))
        raw=table_dataset(raw,crs=attrs.get("crs")).assign_attrs(attrs)
    if (not isinstance(raw,xr.Dataset) or not _identity(raw) or _identity(raw)==_identity(ds)
            or _protected(raw.attrs) or {"pressure","pressure_unit","z","elevation_unit"} & set(raw.variables)
            or "value" not in raw or not 8 <= raw["value"].size <= 512):
        raise SchemaError(f"{label} needs a separate original measured surface station source (8–512), not a protected or reused source")
    if (_protected(raw["value"].attrs) or any(
            raw[key].dims not in ((),raw["value"].dims)
            or np.isin(np.char.lower(np.char.strip(raw[key].values.astype(str))),list(_PROTECTED)).any()
            for key in _ROLE_LABELS if key in raw)):
        raise SchemaError(f"{label} cannot fit protected measurement partitions")
    checked=checked_observation_parent(raw,field_metadata={})
    geo=CRS.from_epsg(4326)
    crs=context.parameters.get("observation_crs")
    if (not CRS.from_user_input(checked.attrs["crs"]).equals(geo,ignore_axis_order=True)
            or (crs and not CRS.from_user_input(crs).equals(geo,ignore_axis_order=True))):
        raise SchemaError(f"{label} station CRS must match verified WGS84")
    tr=table_frame(checked)
    if (len(tr)!=raw["value"].size or tr.duplicated(["latitude","longitude"]).any()
            or not pd.to_datetime(tr.time).eq(epoch).all()):
        raise SchemaError(f"{label} needs finite unique development measurements all at the actual model UTC instant; exclude held rows")
    if set(tr.variable)!={f.attrs["physical_variable"]} or set(tr.unit)!={f.attrs["units"]}:
        raise SchemaError(f"{label} measured variable and unit must match the actual model drift")
    target=context.parameters.get("target_grid")
    if (context.target_lat is None)!=(context.target_lon is None):
        raise SchemaError(f"{label} needs both approved target axes or neither")
    if target is not None:
        if (not isinstance(target,xr.Dataset) or target.data_vars or target.attrs.get("crs")!="EPSG:4326"
                or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"}) or _protected(target.attrs)):
            raise SchemaError(f"{label} target must be checked geometry only")
        if "time" in target.coords and (target.time.ndim or target.time.dtype.kind!="M"
                or not _utc_declared(target,target.time) or target.time.values!=epoch.to_datetime64()):
            raise SchemaError(f"{label} target geometry does not declare the actual UTC instant")
    n=1
    for dim,col,wanted in (("lat","latitude",context.target_lat),("lon","longitude",context.target_lon)):
        x=f[dim].values; q=np.asarray(wanted,dtype=float) if wanted is not None else x
        if (q.ndim!=1 or not q.size or not np.isfinite(q).all() or not np.all(np.diff(q)>0)
                or q[0]<x[0] or q[-1]>x[-1] or not tr[col].between(x[0],x[-1]).all()
                or (target is not None and not np.array_equal(target[dim],q))):
            raise SchemaError(f"{label} needs actual covered station and target coordinates, no spatial extrapolation")
        n*=q.size
    if n>2_000_000:
        raise SchemaError(f"{label} target exceeds bounded work volume")
    from .raster_reconstruction_task import _selection_context
    scoped=_selection_context(replace(context,observations=tr,
        parameters={**context.parameters,"observation_crs":"EPSG:4326"}))
    return scoped,scoped.sources[0].dataset.time
