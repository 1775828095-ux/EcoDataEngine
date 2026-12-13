"""Bound the one earlier areal fit before a two-original modeled grid mixture."""
import re

import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity,_protected,_ROLE_LABELS
from .prior_graph_replay import _center_bounds
from .quality_aware import fit_affine_source
from .station_grid_area_affine import MODEL,MEASURED,SCOPE
from .station_grid_fusion import canonical_daily_bounds,_daily,declared_utc_day

A="bias.prior_series_affine"
B="fusion.primary_weighted_mean"
_META=("units","physical_variable","physical_definition","temporal_semantics","spatial_semantics")
_ROLE={"model","simulation","forecast","model_estimate","historical_simulation"}


def roots(graph):
    if len(graph["nodes"])!=2:
        return None
    first=next((n for n in graph["nodes"] if n["algorithm"]==A),None)
    last=next((n for n in graph["nodes"] if n["algorithm"]==B),None)
    if (first is None or last is None or last["id"]!=graph["output"] or len(first["parents"])!=1
            or first["parameters"] or len(last["parents"])!=2 or last["parents"].count(first["id"])!=1):
        return None
    model=first["parents"][0]
    peer=next(r for r in last["parents"] if r!=first["id"])
    if model==peer:
        return None
    return first["id"],model,peer


def index_roots(graph):
    if (r:=roots(graph)) and all(re.fullmatch(r"source:[0-9]+",k) for k in r[1:]):
        return r[0],int(r[1][7:]),int(r[2][7:])
    return None


def _bounds(d,k):
    field=d[k]
    name=field.attrs.get("bounds") or field.encoding.get("bounds")
    if name not in d:
        raise ValueError("Weighted earlier affine needs real immutable CF area footprints")
    return _center_bounds(d,k)


def original_clock(dataset):
    """Read both actual clocks by headers; never touch full-field numeric data."""
    t=dataset.time
    name=t.attrs.get("bounds") or t.encoding.get("bounds")
    if (t.dims!=("time",) or t.dtype.kind!="M" or not 2<=t.size<=5000 or name not in dataset
            or dataset[name].dims[:1]!=("time",) or dataset[name].shape!=(t.size,2)):
        raise ValueError("Weighted earlier affine needs the actual bounded original application UTC intervals")
    labels,bounds=t.values,dataset[name].values
    if (bounds.dtype.kind!="M" or np.isnat(bounds).any() or np.isnat(labels).any()
            or not np.all(np.diff(labels)==np.timedelta64(1,"D"))
            or not any(np.array_equal(labels,bounds[:,k]) for k in (0,1))
            or not np.all(bounds[:,1]-bounds[:,0]==np.timedelta64(1,"D"))):
        raise ValueError("Weighted earlier affine needs complete native UTC interval labels on both original inputs")
    return labels,bounds


def verify(context,state,roots,first_bound):
    node, mi, pi=roots
    v=context.variable
    bundles=[context.sources[i] for i in (mi,pi)]
    ds=[canonical_daily_bounds(b.dataset) for b in bundles]
    original,peer=ds
    identity,peer_id=map(_identity,ds)
    if (not all((identity,peer_id)) or identity==peer_id
            or any(b.history for b in bundles)
            or any(d.attrs.get("source_role") not in _ROLE or _protected(d.attrs,d[v].attrs)
                   or set(_ROLE_LABELS)&set(d.data_vars)
                   or any(meta.get(k) for meta in (d.attrs,d[v].attrs) for k in (
                   "algorithm_id","fusion_method","bias_adjustment_applied","calibration_signature"))
                   for d in ds)):
        raise ValueError("Weighted earlier affine needs two distinct unprotected original model grids")
    for d in ds:
        _daily(d,v);declared_utc_day(d,v)
    fact=tuple(original[v].attrs.get(k) for k in _META)
    if (fact[:2]!=("mm/day","precipitation_amount") or not fact[2] or fact[3:]!=("accumulation","cell_mean")
            or fact!=tuple(peer[v].attrs.get(k) for k in _META)
            or min(original[v].shape[1:])<2 or not all(bool(np.isfinite(d[v]).all()) for d in ds)
            or any(not np.array_equal(original[k],peer[k]) for k in ("lat","lon","time","time_bounds"))
            or any(not np.allclose(_bounds(original,k),_bounds(peer,k),atol=1e-10,rtol=0) for k in ("lat","lon"))):
        raise ValueError("Weighted earlier affine peer must have the same verified quantities, true cell footprints and actual UTC days")
    if (not isinstance(state,xr.Dataset) or state.attrs.get("fit_scope")!=SCOPE or _protected(state.attrs)
            or state.attrs.get("split") not in {"train","training","development"} or set(_ROLE_LABELS)&set(state.data_vars)
            or state.attrs.get("state_update_mode") or state.attrs.get("crs")!=original.attrs.get("crs")
            or any(state.attrs.get(k)!=original.attrs["source_id"] for k in ("calibration_source_id","ecodata_resource_for"))
            or state.attrs.get("ecodata_resource_variable")!=v or state.attrs.get("unit")!=fact[0]
            or any(k not in state for k in (MODEL,MEASURED,"affine_slope","affine_intercept"))):
        raise ValueError("Weighted earlier affine requires one uniquely bound original areal fit with actual old model and measured pairs")
    historical=canonical_daily_bounds(state)
    fitted=state[MODEL];measured=state[MEASURED]
    if (_identity(fitted)!=identity or _identity(measured) in {"",identity,peer_id}
            or fitted.attrs.get("source_role") not in _ROLE
            or measured.attrs.get("source_role") not in {"measured","observations"}
            or any(_protected(f.attrs) or f.attrs.get("split") not in {"train","training","development"}
                   or tuple(f.attrs.get(k) for k in _META)!=fact for f in (fitted,measured))):
        raise ValueError("Earlier areal model, earlier independent measurement and original blend peer must be distinct unprotected roles")
    for var in (MODEL,MEASURED):
        _daily(historical,var);declared_utc_day(historical,var)
    if (fitted.sizes["time"]<20 or fitted.size>250_000 or not np.isfinite(fitted).all()
            or not np.isfinite(measured).all()
            or any(not np.array_equal(original[k],historical[k]) or
                   not np.allclose(_bounds(original,k),_bounds(historical,k),atol=1e-10,rtol=0) for k in ("lat","lon"))):
        raise ValueError("Actual earlier affine pairs must be complete on identical bounded native model cells")
    ended=pd.to_datetime(state.attrs.get("training_end"),errors="coerce")
    if (pd.isna(ended) or ended.tzinfo is not None or ended!=pd.Timestamp(historical.time.values[-1])
            or historical.time_bounds.values[-1,1]>=first_bound):
        raise ValueError("The actual earlier area fit must end before the original application UTC interval")
    expected=fit_affine_source(fitted.values.ravel(),measured.values.ravel())
    if (any(state[k].ndim!=0 or not bool(np.isfinite(state[k])) for k in ("affine_slope","affine_intercept"))
            or float(state.affine_slope)<=0 or
            not np.allclose(expected,(float(state.affine_slope),float(state.affine_intercept)),atol=1.e-10,rtol=1.e-10)
            or np.any(original[v].values*float(state.affine_slope)+float(state.affine_intercept)<0)):
        raise ValueError("Stored coefficients must reproduce the actual older areal fit without a negative range projection")
    return dict(assigned_to_node=node,source_index=mi,independent_modeled_peer_index=pi,
                earlier_verified_areal_pairs=int(fitted.size),all_real_earlier_UTC_bounds=True)
