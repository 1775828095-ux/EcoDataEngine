"""A verified nearest-filled native hourly plane is a soft QP prior, never measured support."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .live_raster_measured_coarse import _known_edges, _same_support, _scope
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS, measured_surface_at_epoch

A="baseline.temporal_nearest"
B="downscale.qp"
KEY="_executor_live_hourly_nearest_qp"
CHECK_ORIGINAL="_executor_hourly_nearest_qp_original_checked"


def verify_original(context):
    source,=context.sources
    ds=source.dataset
    f=ds.get(context.variable)
    if (f is None or source.history or _protected(ds.attrs,f.attrs)
            or ds.attrs.get("source_role") not in {"simulation","forecast"} or not _identity(ds)
            or f.attrs.get("source_role",ds.attrs["source_role"]) not in {"simulation","forecast"}
            or f.dims!=("time","lat","lon") or f.size>65536
            or f.attrs.get("recovery_mask") or context.variable+"__recovered" in ds
            or any(np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in ds)):
        raise SchemaError("Hourly-nearest QP must start with original unscored hourly model data, never protected or already repaired values")


def bind(context, station_role):
    source,=context.sources
    ds=source.dataset
    v=context.variable
    f=ds.get(v)
    p=context.parameters
    proof=p.get(KEY)
    fine,coarse,anchor=_scope(context)
    history=source.history[-1] if source.history else None
    mask=ds.get(f.attrs.get("recovery_mask")) if f is not None else None
    checks={"method":"nearest","native_hourly_grid":True,"exact_hourly_UTC":True,"per_original_cell":True,
            "temporal_extrapolation":False,"retained_values_unchanged":True,"remaining_missing":0}
    if (not isinstance(proof,dict) or history is None or history.method!=A
            or proof.get("original_model")!=_identity(ds) or not _identity(ds)
            or any(proof.get(k)!=want or history.parameters.get(k)!=want for k,want in checks.items())
            or type(proof.get("filled")) is not int or proof["filled"]<=0
            or proof["filled"]!=history.parameters.get("filled")
            or mask is None or mask.dims!=("time","lat","lon") or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,(0,1)).all() or int(mask.sum())!=proof["filled"]
            or f.dims!=("time","lat","lon") or f.size>65536 or f.attrs.get("source_role")!="model_estimate"
            or ds.attrs.get("source_role")!="model_estimate" or ds.attrs.get("source_role_before_temporal_recovery") not in {"simulation","forecast"}
            or f.attrs.get("spatial_semantics")!="cell_mean" or _protected(ds.attrs,f.attrs)
            or not np.isfinite(f).all() or bool((f<0).any()) or context.validation_reference is not None or context.auxiliaries
            or _identity(ds) in {_identity(fine),_identity(coarse)}
            or float(p.get("alpha",1.0))<=0 or float(p.get("beta",1.0))<=0):
        raise SchemaError("QP needs the actual live bounded nearest-filled hourly modeled grid and a positive soft prior, never a measured replacement")
    if (not np.isin(anchor.time.values,f.time.values)
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"h"))
            or any(not np.array_equal(ds[ax],fine[ax]) for ax in ("lat","lon"))
            or any(not np.array_equal(a,b) for a,b in zip(_known_edges(ds),_known_edges(fine)))):
        raise SchemaError("QP needs the same verified original hourly model lattice and an actual measured UTC epoch")
    timed=ds.sel(time=[anchor.time.values])
    selected=timed.isel(time=0)
    plane=selected[v]
    _same_support(selected,plane,anchor)
    n=int(selected[mask.name].sum())
    if n==0:
        raise SchemaError("Independent coarse measurement must identify a native UTC hour that A actually recovered")
    raw=p.get(station_role,context.observations)
    if (not isinstance(raw,(pd.DataFrame,xr.Dataset)) or not _identity(raw) or _identity(raw) in {_identity(ds),_identity(coarse),_identity(fine)}
            or raw.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError("QP requires an independent original development station observation resource")
    clean={k:z for k,z in p.items() if k not in (KEY,station_role,"target_grid","qp_area_target_grid")}
    checked,_=measured_surface_at_epoch(replace(context,sources=(EcoDataBundle(timed,source.history),),
                  observations=raw,parameters=clean),timed,timed[v],label="Nearest-filled hourly soft QP")
    checked.observations.attrs.update(raw.attrs)
    # The separately identified original measured area supplies every equality;
    # the A plane remains a numerical prior only.
    native=coarse.expand_dims("time",axis=0)
    for ax in ("lat","lon"):
        name=coarse[ax].attrs.get("bounds") or coarse[ax].encoding.get("bounds")
        native[name]=coarse[name].variable
    ready=replace(checked,sources=(EcoDataBundle(native),),parameters={**clean,"target_grid":fine})
    area=verified_area(ready,{_identity(ds)},raw=True)
    materialized=replace(ready,sources=(EcoDataBundle(native,source.history),),parameters={**ready.parameters,AREA_PLAN:area})
    return materialized,plane,dict(actual_hourly_nearest_used_only_as_soft_QP_prior=True,
            original_measured_coarse_area_used=True,actual_recovered_cells_in_measured_hour=n,
            independent_measured_stations=len(ready.observations),selected_original_UTC=str(plane.time.values))
