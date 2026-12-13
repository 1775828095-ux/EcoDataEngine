"""A live in-footprint nearest estimate may initialize QP, not constrain area."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .native_nearest_edk import _grid, _identity, _protected, measured_surface_at_epoch
from .qp_live_area_mean import RESOURCE
from .station_rf_native_roles import _is_surface
from .station_rf_pchip_background import NEAREST_RECEIPT
from .workflow_station_ports import MEASURED

A="spatial.nearest"
KEY="_executor_actual_nearest_area_initial_field"


def bind(context, station_resource):
    source, = context.sources
    f=source.dataset.get(context.variable)
    p=context.parameters
    proof=p.get(KEY)
    coarse=p.get("coarse_reference")
    field=coarse.get(context.variable) if isinstance(coarse,xr.Dataset) else None
    geometry=p.get("target_grid")
    target=p.get(RESOURCE)
    obs=p.get(station_resource,context.observations)
    if (not isinstance(proof,dict) or proof.get(NEAREST_RECEIPT) is not True
            or not source.history or f is None or not _is_surface(source.dataset,f)
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or source.dataset.attrs.get("source_role") not in {"model_estimate","forecast","simulation"}
            or not np.isfinite(f).all() or bool((f<0).any()) or f.size>4096
            or _protected(source.dataset.attrs,f.attrs) or context.auxiliaries or context.validation_reference is not None
            or field is None or not _is_surface(coarse,field) or field.time.values!=f.time.values
            or field.attrs.get("spatial_semantics")!="cell_mean"
            or coarse.attrs.get("source_role") not in MEASURED
            or field.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or _protected(coarse.attrs,field.attrs) or not np.isfinite(field).all() or bool((field<0).any())
            or any(not f.attrs.get(k) or field.attrs.get(k)!=f.attrs[k] for k in ("units","physical_variable"))
            or not isinstance(obs,(pd.DataFrame,xr.Dataset))
            or obs.attrs.get("temporal_semantics")!="instantaneous"
            or not isinstance(geometry,xr.Dataset) or not isinstance(target,xr.Dataset)):
        raise SchemaError("Nearest-to-QP needs verified live same-UTC model centre values and independent actual coarse/station observations")
    ids={_identity(z) for z in (source.dataset,coarse,geometry,target,obs)}
    if len(ids)!=5 or not all(ids):
        raise SchemaError("Nearest-to-QP original model, areas, approved geometry and observations must be distinct")
    if any(w is None or dim not in target.coords or not np.array_equal(f[dim],target[dim])
           or not np.array_equal(f[dim],w)
           for dim,w in (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("Nearest-to-QP needs the exact approved fine target centres")
    cent=source.dataset.expand_dims("time",axis=0)
    center=_grid(cent,context.variable,label="Nearest initial model for QP")
    local,epoch=measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(cent,source.history),),observations=obs,
                parameters={k:z for k,z in p.items() if k not in ("target_grid",RESOURCE)}),
        cent,center,label="Nearest initial model for QP")
    local.observations.attrs.update(obs.attrs)
    anchor=coarse.expand_dims("time",axis=0)
    for axis in ("lat","lon"):
        name=coarse[axis].attrs.get("bounds") or coarse[axis].encoding.get("bounds")
        if not name or name not in coarse:
            raise SchemaError("Nearest-to-QP needs independently measured original coarse cell edges")
        anchor[name]=coarse[name].variable
    materialized={k:z for k,z in p.items() if k not in (RESOURCE,KEY)}
    materialized["target_grid"]=target
    real=replace(local,sources=(EcoDataBundle(anchor),),parameters=materialized)
    area=verified_area(real,ids-{_identity(target),_identity(obs)},raw=True)
    return (replace(real,sources=(EcoDataBundle(anchor,source.history),),parameters={**materialized,AREA_PLAN:area}),f,
            dict(actual_nearest_used_only_as_soft_QP_prior=True,original_measured_coarse_area=True,
                 independent_measured_stations=len(real.observations),nearest_original_UTC=str(epoch.values)))
