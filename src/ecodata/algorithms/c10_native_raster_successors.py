"""Native recovery after a live clip and actual hourly raster nearest after live linear."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from . import hourly_raster_station_successors as hourly
from .live_temporal_geometry import _held,_same
from .metpy_centre_handoff import _geometry,_axes
from .native_nearest_edk import _identity
from .temporal_native_grid import recover_checked_hourly_grid, verified_native_hourly, retain_native_recovery_provenance

NEAR="baseline.temporal_nearest"
LINEAR="baseline.temporal_linear"
RASTER="raster_task.spatial.nearest"
ROOT="_c10_actual_original_native_pm_for_nearest"


def clip_roots(records):
    routes={}
    for key,b in records.items():
        if b["operation"]!=NEAR or len(b["parents"])!=1:continue
        a=records[b["parents"][0]]
        if a["operation"]!=hourly.NONNEG or len(a["parents"])!=1:continue
        source=records[a["parents"][0]]
        if source["operation"]=="source":
            routes[key]=int(source["parameters"]["source"][6:])
    return routes


def clip_layout(context,native,parent):
    if (parent.get("report") or {}).get(hourly.NATIVE_PROJECTION) is not True:
        return None
    v=context.variable
    src=context.sources[0].dataset
    f=src[v]
    raw,_,_=verified_native_hourly(replace(context,sources=(native,)))
    if (parent.get("algorithm")!=hourly.NONNEG or not context.sources[0].history
            or context.sources[0].history[-1].method!=hourly.NONNEG or _held(native.dataset,raw)
            or not all(np.array_equal(f[k],raw[k]) for k in f.dims)
            or not np.array_equal(f.values,np.maximum(raw.values,0),equal_nan=True)
            or not (raw.values<0).any() or not np.isnan(f).any()):
        raise SchemaError("Hourly nearest needs the actual clipped native PM donor, genuine gaps and unchanged original UTC/area")
    return f


def recover_clip(context,f):
    result=recover_checked_hourly_grid(context,"nearest",NEAR,f,context.variable+"__recovered",None)
    report={**result.report,"actual_raster_clip_donors_used":True,"fitted_or_measured_reference_used":False}
    return replace(result,report=report)


def raster_plan(context,parent):
    if (parent.get("algorithm")!=LINEAR or (proof:=(parent.get("report") or {})).get("native_hourly_grid") is not True
            or not proof.get("filled")):
        return None
    source=context.sources[0];d=source.dataset;f=d[context.variable]
    target=context.parameters.get("target_grid")
    if target is None:return None
    target=_geometry(target,"Independent hourly raster-nearest geometry")
    if (f.dims!=("time","lat","lon") or f.sizes["time"]>512 or f.size>262144 or not np.isfinite(f).all()
            or _held(d,f) or context.observations is not None or context.auxiliaries
            or "time" in target or not _identity(d) or _identity(target)==_identity(d)
            or context.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Native raster nearest needs independent in-domain geometry and actual complete modeled UTC hours; not measurements or an area integral")
    xy=_axes(target);source_xy=_axes(d)
    if (f.sizes["time"]*len(xy[0])*len(xy[1])>262144
            or any(not np.array_equal(q,c) or q[0]<a[0] or q[-1]>a[-1] for q,a,c in
                zip(xy,source_xy,(context.target_lat,context.target_lon)))):
        raise SchemaError("Hourly raster nearest cannot extrapolate outside the actually recovered grid")
    if all(np.isin(q,a).all() for q,a in zip(xy,source_xy)):
        _same("ACTUAL_HOURLY_RASTER_NEAREST_CENTRES_ALREADY_PRESENT",f.size)
    return f,target


def raster_run(context,plugin,staged):
    original=context.sources[0];d=original.dataset;v=context.variable
    f,geo=staged
    rows=[]
    for i in range(f.sizes["time"]):
        snapshot=d.isel(time=i)
        # Run the unchanged 2-D kernel on the verified live scalar values.
        # The original cube mask is validated and attached ONCE below, not
        # misinterpreted by the 3-D provenance wrapper on each scalar call.
        r=plugin.run(replace(context,sources=(replace(original,dataset=snapshot,history=original.history[:-1]),)))
        g=r.data.dataset
        if (g[v].dims!=("lat","lon") or not np.isfinite(g[v]).all()
                or r.report.get("boundary_extended_pixels")!=0 or not np.array_equal(g.time,f.time.values[i])
                or any(not np.array_equal(g[a],geo[a]) for a in ("lat","lon"))):
            raise SchemaError("Each raster nearest call must preserve its native UTC and actual target coordinates without boundary extension")
        rows.append(g[v].values.copy())
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
            spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
            spatial_support_basis="actual restored UTC model cell values sampled at independent grid centres")
    dataset=xr.Dataset({v:(("time","lat","lon"),np.stack(rows),{**f.attrs,**tags})},
        coords=dict(time=f.time,lat=geo.lat,lon=geo.lon),attrs={**d.attrs,**tags})
    data,more=retain_native_recovery_provenance(context,replace(original,dataset=dataset))
    for axis in ("lat","lon"):
        source_name=d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds")
        coord="recovery_source_"+axis
        name=coord+"_bounds"
        if source_name not in d or coord not in data.dataset.coords:
            raise SchemaError("Raster nearest needs actual original masked-cell support recorded separately")
        b=d[source_name]
        data.dataset[name]=((coord,b.dims[1]),b.values,dict(b.attrs))
        data.dataset[coord].attrs={**data.dataset[coord].attrs,"bounds":name}
        data.dataset[coord].encoding={k:z for k,z in data.dataset[coord].encoding.items() if k!="bounds"}
    report=dict(scoped_live_temporal_linear_before_hourly_raster_nearest=True,
           native_model_hours=len(rows),boundary_extended_pixels=0,**more)
    record=TransformRecord(RASTER,report,int(f.size),int(dataset[v].size))
    return AlgorithmResult(replace(data,history=data.history+(record,)),RASTER,report)
