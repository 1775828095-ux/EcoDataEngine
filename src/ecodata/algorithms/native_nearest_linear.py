"""Strict handoff between a native-hourly recovery and explicit raster clock queries."""
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NativeLinearScope:
    source: object
    original: pd.DatetimeIndex
    target: pd.DatetimeIndex
    mask: str
    exact: bool
    method: str


def verified_native_nearest_linear(context, targets, *, allow_unchanged=False, successor="linear"):
    from .raster_reconstruction_task import _utc_declared
    from .temporal_native_grid import DIMS, MAX_NATIVE_VALUES

    bundle=context.sources[0]
    if successor not in {"linear","nearest"}:
        raise ValueError("Unknown verified native successor")
    reviewed={"baseline.temporal_nearest","baseline.temporal_ffill"} if successor=="linear" else {"baseline.temporal_linear","baseline.temporal_nearest","baseline.temporal_ffill"}
    if not bundle.history or bundle.history[-1].method not in reviewed:
        return None
    method=bundle.history[-1].method.rsplit("_",1)[-1]
    receipt=bundle.history[-1].parameters
    if not (receipt.get("native_hourly_grid") and receipt.get("exact_hourly_UTC")
            and receipt.get("per_original_cell") and receipt.get("filled",0)>0):
        return None
    if successor=="nearest" and (receipt.get("method")!=method
            or receipt.get("retained_values_unchanged") is not True or receipt.get("temporal_extrapolation") is not False):
        raise ValueError(f"Native {method} followed by nearest requires the actual bounded hourly recovery receipt")
    source=bundle.dataset
    field=source[context.variable]
    time=field.time
    if (field.dims!=DIMS or field.sizes["lat"]<2 or field.sizes["lon"]<2
            or field.attrs.get("temporal_semantics",source.attrs.get("temporal_semantics"))
                 not in {"instantaneous","instant","point_in_time"}
            or field.dtype.kind!="f" or time.dims!=("time",) or time.dtype.kind!="M"
            or not _utc_declared(source,field) or time.attrs.get("bounds") or time.encoding.get("bounds")
            or "time_bounds" in source or not np.isfinite(field.values).all()):
        raise ValueError(f"Native {method} followed by {successor} requires finite actual UTC instants, not interval means or unfilled cells")
    if not all(isinstance(v, (datetime,np.datetime64)) or isinstance(v,str) and
               len(v)>10 and ":" in v for v in targets):
        raise ValueError(f"Native {method} followed by {successor} requires actual datetime query labels")
    original=pd.DatetimeIndex(time.values)
    wanted=pd.DatetimeIndex(targets)
    if (original.hasnans or not original.is_unique or not original.is_monotonic_increasing or len(original)<3
            or not np.all(np.diff(original.values)==np.timedelta64(1,"h"))
            or wanted.hasnans or not len(wanted) or wanted.tz is not None
            or not wanted.is_monotonic_increasing or not wanted.is_unique
            or wanted[0]<original[0] or wanted[-1]>original[-1]):
        raise ValueError(f"Native {method} followed by {successor} requires unique verified UTC requests bracketed by actual hourly anchors")
    if (len(wanted)+len(original))*field.sizes["lat"]*field.sizes["lon"]>MAX_NATIVE_VALUES:
        raise ValueError(f"Native {method} followed by {successor} exceeds the bounded native-grid temporal workload")
    name=field.attrs.get("recovery_mask")
    mask=source.get(name)
    if (mask is None or mask.dims!=DIMS or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,[0,1]).all() or int(mask.sum())<receipt["filled"]):
        raise ValueError(f"Native {method} followed by {successor} needs the actual conserved binary recovery mask")
    if successor=="nearest" and method=="nearest":
        from .raster_reconstruction_task import grid_edges

        if (source.attrs.get("crs")!="EPSG:4326" or field.attrs.get("source_role")!="model_estimate"
                or not field.attrs.get("units") or not field.attrs.get("physical_variable")
                or receipt.get("remaining_missing")!=0 or int(mask.sum())!=receipt["filled"]):
            raise ValueError("Native nearest followed by raster nearest needs a live finite physical grid and only its own actual recovery mask")
        for axis in ("lat","lon"):
            key=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
            if not key or key not in source or max(abs(grid_edges(source,axis)))>(90 if axis=="lat" else 180):
                raise ValueError("Native nearest followed by raster nearest must retain original declared physical bounds")
    exact=wanted.equals(original)
    if successor=="linear" and wanted.isin(original).all() and not (allow_unchanged and exact):
        raise ValueError("No new UTC instants for linear reconstruction; use the exact time selector for an existing subset")
    return NativeLinearScope(source,original,wanted,name,exact,method)


def retain_native_nearest_linear(context, output, scope, *, successor="linear"):
    import xarray as xr

    source=scope.source
    field=output[context.variable]
    mask=source[scope.mask]
    before="native_recovery_anchor_time"
    original=f"native_{scope.method}_input_recovered_cells"
    influences=f"native_{scope.method}_recovered_anchor_contribution"
    if any(name in source or name in output for name in (before,original,influences)):
        raise ValueError(f"Native {scope.method} followed by {successor} cannot overwrite an existing recovery-provenance coordinate")
    ix=scope.original.searchsorted(scope.target,side="left")
    exact=scope.original.take(ix)==scope.target
    earlier=np.where(exact,ix,ix-1)
    if successor=="nearest":
        n=scope.original.as_unit("ns").asi8
        t=scope.target.as_unit("ns").asi8
        pos=np.where(t-n[earlier]<=n[ix]-t,earlier,ix)
        if not np.array_equal(field.values,source[context.variable].values[pos]):
            raise ValueError("Nearest successor did not use the actual earlier-or-equal preferred native donor")
        used=np.asarray(mask.values,dtype=bool)[pos]
        output["raster_nearest_original_utc_donor"]=("time",scope.original.values[pos],{"time_basis":"UTC"})
    else:
        used=np.asarray(mask.values,dtype=bool)[ix] | np.asarray(mask.values,dtype=bool)[earlier]
    output[original]=mask.rename({"time":before}).assign_attrs(
        provenance="actual original per-cell recoveries on the native UTC hourly axis")
    output[influences]=xr.DataArray(used.astype("uint8"),dims=field.dims,coords=field.coords,
        attrs={"provenance":"at least one actual positive-weight interpolation anchor was a native recovered model cell"})
    output.time.attrs.update({k:v for k,v in source.time.attrs.items() if k in {"axis","standard_name","time_basis","timezone"}})
    output.time.attrs.setdefault("time_basis","UTC")
    for axis in ("lat","lon"):
        key=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not key or key not in source or not np.array_equal(output[axis].values,source[axis].values):
            raise ValueError(f"Native {scope.method} followed by {successor} must retain the actual source cell footprint")
        output[key]=source[key]
        output[axis].attrs["bounds"]=key
    attrs=dict(output[context.variable].attrs)
    attrs.pop("recovery_mask",None)
    attrs.update(native_recovery_anchor_input_mask=original,
                 native_recovered_anchor_contribution_mask=influences,
                 source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if successor=="nearest" and scope.method=="nearest":
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        support=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     spatial_support_basis="modeled new-time nearest estimate of actual recovered native field")
        attrs.update(support)
        output.attrs.update(support)
    output[context.variable].attrs=attrs
    return dict(**{f"verified_hourly_native_{scope.method}_anchors":True},temporal_extrapolation=False,
        new_estimated_UTC_instants=int((~exact).sum()),recovered_anchor_contribution_cells=int(used.sum()),
        input_mask_on_original_UTC_only=original,selected_anchor_influence_mask=influences)
