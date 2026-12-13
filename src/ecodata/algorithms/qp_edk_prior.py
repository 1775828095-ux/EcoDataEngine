"""A live EDK centre field may initialize QP, never supply observed area targets."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .detail_qp_area import KEY as AREA_PLAN, verified_area
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _grid, _identity, _protected, measured_surface_at_epoch
from .station_rf_edk_epoch import _fingerprint
from .station_rf_native_roles import _is_surface
from .station_rf_surface_edk import A as EDK, RECEIPT
from .workflow_station_ports import MEASURED


def bind(context, resource):
    bundle, = context.sources
    prior = bundle.dataset
    f = prior.get(context.variable)
    event = bundle.history[-1] if bundle.history else None
    fit = event.parameters.get(RECEIPT) if event and event.method == EDK else None
    if (f is None or not isinstance(fit, dict) or not _is_surface(prior, f)
            or fit.get("epoch") != str(f.time.values) or not fit.get("source_fingerprint")
            or not fit.get("station_keys") or not event.parameters.get("parent_numeric_values_used")
            or not event.parameters.get("conditional_kriging_uncertainty_not_published")
            or f.attrs.get("source_role") != "model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("areal_support_status") != "unverified_centre_estimate"
            or not np.isfinite(f).all() or (f<0).any() or f.size>4096
            or context.auxiliaries or context.validation_reference is not None
            or _protected(prior.attrs,f.attrs) or not _identity(prior)):
        raise SchemaError("QP EDK soft prior requires an actually fitted, finite, live same-UTC EDK model, not detached/areal data")
    p = context.parameters
    measured = p.get(resource)
    coarse = p.get("coarse_reference")
    b = coarse.get(context.variable) if isinstance(coarse,xr.Dataset) else None
    if (b is None or not _is_surface(coarse,b) or _protected(coarse.attrs,b.attrs)
            or b.time.values!=f.time.values or coarse.attrs.get("crs")!="EPSG:4326"
            or coarse.attrs.get("source_role") not in MEASURED
            or b.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or b.attrs.get("spatial_semantics")!="cell_mean"
            or not np.isfinite(b).all() or (b<0).any()
            or any(not f.attrs.get(k) or b.attrs.get(k)!=f.attrs[k] for k in ("units","physical_variable"))
            or not isinstance(measured,(pd.DataFrame,xr.Dataset))
            or measured.attrs.get("temporal_semantics")!="instantaneous"
            or "height" in measured or "vertical_unit" in measured.attrs):
        raise SchemaError("QP needs independent true same-UTC measured coarse cells and independent measured surface stations")
    ids = (_fingerprint(prior), fit["source_fingerprint"], _fingerprint(coarse), _fingerprint(measured))
    if not all(ids) or len(set(ids))!=4:
        raise SchemaError("QP EDK prior needs distinct measured/model contributor identities")
    if any(wanted is None or not np.array_equal(f[axis],wanted)
           for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("QP EDK prior needs the actual approved fine cell centres")
    timed = prior.expand_dims("time",axis=0)
    field = _grid(timed,context.variable,label="Live EDK before QP")
    local, epoch = measured_surface_at_epoch(
        replace(context,sources=(EcoDataBundle(timed,bundle.history),),observations=measured,
                parameters={k:x for k,x in p.items() if k!="target_grid"}),
        timed,field,label="Live EDK before QP")
    local.observations.attrs.update(measured.attrs)
    if set(fit["station_keys"]) & set(cohort_receipt(local,local.observations)["station_keys"]):
        raise SchemaError("QP B measurement IDs and positions must be disjoint from EDK fitting stations")
    anchor = coarse.expand_dims("time",axis=0)
    for dim in ("lat","lon"):
        name=coarse[dim].attrs.get("bounds") or coarse[dim].encoding.get("bounds")
        if not name or name not in coarse:
            raise SchemaError("QP needs the original measured coarse bounds")
        anchor[name]=coarse[name].variable
    clean = replace(local,sources=(EcoDataBundle(anchor),),parameters=p)
    area = verified_area(clean,{_identity(prior),_identity(coarse)},raw=True)
    real = replace(clean,sources=(EcoDataBundle(anchor,bundle.history),),
                   parameters={**p,AREA_PLAN:area})
    return real,f,dict(actual_EDK_used_only_as_soft_QP_prior=True,
        independent_measured_coarse_area=True,independent_measured_stations=len(local.observations),
        EDK_prior_utc=str(epoch.values))
