"""A live measured MetPy centre fit may inform QP, never set measured area constraints."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .gp_observation_interpolation_parent import RECEIPT
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _grid, _identity, _protected, measured_surface_at_epoch
from .open_source_stations import verified_station_epoch
from .pressure_plane import _utc_snapshot
from .workflow_station_ports import MEASURED

NATURAL="station.metpy_natural_neighbor"


def bind(context, station_resource):
    source,=context.sources
    p=context.parameters
    ds=source.dataset
    f=ds.get(context.variable)
    event=source.history[-1] if source.history else None
    report=event.parameters if event and event.method==NATURAL else {}
    evidence=report.get(RECEIPT) or {}
    raw_a=context.observations
    obs=p.get(station_resource)
    coarse=p.get("coarse_reference")
    target=p.get("target_grid")
    w=coarse.get(context.variable) if isinstance(coarse,xr.Dataset) else None
    msg="MetPy-to-QP needs the actual live measured centre fit and distinct original measured coarse area and B stations at the same UTC"
    if (f is None or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"}
            or f.attrs.get("spatial_semantics")!="point_estimate" or f.attrs.get("source_role")!="model_estimate"
            or f.attrs.get("temporal_semantics")!="instantaneous" or ds.attrs.get("crs")!="EPSG:4326"
            or not np.isfinite(f).all() or bool((f<0).any()) or f.size>4096
            or _protected(ds.attrs,f.attrs,f.time.attrs) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or report.get("verified_observation_epoch")!=str(f.time.values) or report.get("dropped_records")!=0
            or report.get("outside_station_hull_fraction")!=0 or report.get("nan_fraction")!=0
            or report.get("parent_input_role")!="target_geometry" or report.get("parent_numeric_values_used") is not False
            or not evidence.get("station_keys") or not isinstance(raw_a,pd.DataFrame)
            or not _identity(raw_a) or verified_station_epoch(raw_a,context)!=f.time.values
            or context.auxiliaries or context.validation_reference is not None
            or not isinstance(obs,(xr.Dataset,pd.DataFrame)) or obs.attrs.get("temporal_semantics")!="instantaneous"
            or not isinstance(target,xr.Dataset)
            or w is None or w.dims!=("lat","lon") or set(w.coords)!={"lat","lon","time"}
            or uses_bad_coarse(coarse,w,f)):
        raise SchemaError(msg)
    ids={_identity(x) for x in (ds,coarse,target,obs,raw_a)}
    if len(ids)!=5 or not all(ids) or sha256(_identity(raw_a).encode()).hexdigest()!=evidence.get("source_fingerprint"):
        raise SchemaError("MetPy-to-QP may not reuse any original fitting, geometry or measurement role")
    if any(q is None or ax not in target.coords or not np.array_equal(f[ax],q) or not np.array_equal(f[ax],target[ax])
           for ax,q in (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("MetPy-to-QP needs live centre estimates on the exact approved fine target centres")
    _utc_snapshot(ds,f);_utc_snapshot(coarse,w)
    cent=ds.expand_dims("time",axis=0)
    center=_grid(cent,context.variable,label="MetPy initial model for QP")
    local,epoch=measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(cent,source.history),),observations=obs,
                parameters={k:z for k,z in p.items() if k!="target_grid"}),
        cent,center,label="MetPy initial model for QP")
    local.observations.attrs.update(obs.attrs)
    if set(evidence["station_keys"]) & set(cohort_receipt(local,local.observations)["station_keys"]):
        raise SchemaError("QP B original measurement station IDs and locations must be disjoint from A fitting")
    anchor=coarse.expand_dims("time",axis=0)
    for a in ("lat","lon"):
        name=coarse[a].attrs.get("bounds") or coarse[a].encoding.get("bounds")
        if not name or name not in coarse:
            raise SchemaError("MetPy-to-QP needs independently measured original coarse cell bounds")
        anchor[name]=coarse[name].variable
    local=replace(local,sources=(EcoDataBundle(anchor),),parameters=p)
    area=verified_area(local,ids-{_identity(target),_identity(obs)},raw=True)
    return (replace(local,sources=(EcoDataBundle(anchor,source.history),),parameters={**p,AREA_PLAN:area}),
            f,dict(actual_MetPy_used_only_as_soft_QP_prior=True,independent_measured_coarse_area=True,
                   independent_measured_stations=len(local.observations),verified_prior_UTC=str(epoch.values)))


def uses_bad_coarse(coarse,w,f):
    from .native_nearest_edk import _ROLE_LABELS,_PROTECTED
    from ecodata.spatial.regridding import uses_unverified_centre_support

    return (coarse.attrs.get("crs")!="EPSG:4326" or coarse.attrs.get("source_role") not in MEASURED
            or w.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or w.attrs.get("spatial_semantics")!="cell_mean" or w.attrs.get("temporal_semantics")!="instantaneous"
            or not np.isfinite(w).all() or bool((w<0).any()) or w.time.values!=f.time.values
            or _protected(coarse.attrs,w.attrs,w.time.attrs) or w.time.attrs.get("bounds") or w.time.encoding.get("bounds")
            or uses_unverified_centre_support(coarse,w.name)
            or any(not f.attrs.get(k) or w.attrs.get(k)!=f.attrs[k] for k in ("units","physical_variable","physical_definition"))
            or any(coarse[k].size>65_536 or np.isin(np.char.lower(np.char.strip(coarse[k].values.astype(str))),
                                                  list(_PROTECTED)).any() for k in (*_ROLE_LABELS,"dataset_split") if k in coarse and k != w.name))
