"""Verified positive global monthly area correction before exact native conservative overlap."""
from dataclasses import dataclass,replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from . import legacy_daily_conservative_station as area

A="bias.prior_series_monthly_ratio"
B="spatial.conservative"
KEY="_reviewed_native_areal_monthly_conservative"
PROOF="verified_native_areal_monthly_conservative"
MODEL="monthly_area_original_model"
MEASURED="monthly_area_independent_reference"
STATE_SCOPE="strictly_earlier_native_area_monthly_ratio"


def route(graph):
    if len(graph["nodes"])!=2:
        return False
    a,b=graph["nodes"]
    return (a["algorithm"]==A and b["algorithm"]==B and len(a["parents"])==1 and
            b["parents"]==[a["id"]] and b["id"]==graph["output"] and not a["parameters"] and not b["parameters"])


@dataclass(frozen=True)
class _Scope:
    geometry: tuple
    monthly: np.ndarray


def _earlier_state(raw,state,v):
    from .native_nearest_edk import _identity,_protected,_ROLE_LABELS
    from .station_grid_fusion import canonical_daily_bounds,_daily,declared_utc_day
    from .station_grid_native_cubic import reject_protected_clock

    if not isinstance(state,xr.Dataset) or any(k not in state for k in (MODEL,MEASURED,"monthly_ratio")):
        raise SchemaError("Native monthly conservative requires retained actual earlier model and independent areal values")
    reject_protected_clock(raw,method="Monthly conservative")
    reject_protected_clock(state,method="Monthly conservative")
    if (_protected(state.attrs,*(a.attrs for a in state.data_vars.values())) or
            any(k in state or k in raw for k in _ROLE_LABELS) or
            state.attrs.get("state_update_mode") or state.attrs.get("fit_scope")!=STATE_SCOPE or
            state.attrs.get("calibration_source_id")!=raw.attrs.get("source_id") or
            state.attrs.get("unit")!="mm/day" or state.attrs.get("split")!="train" or
            state.attrs.get("crs")!=raw.attrs.get("crs")):
        raise SchemaError("Native monthly conservative needs a strictly earlier original area-derived state, not protected, stale or unrelated data")
    fit=canonical_daily_bounds(state)
    base,truth=fit[MODEL],fit[MEASURED]
    expected_id=raw.attrs.get("source_id")
    if (base.attrs.get("source_id")!=expected_id or not _identity(truth) or _identity(truth)==_identity(raw)
            or base.attrs.get("source_role") not in {"model","forecast","simulation","historical_simulation"}
            or truth.attrs.get("source_role")!="measured"
            or any(x.attrs.get("split")!="train" for x in (base,truth))):
        raise SchemaError("Area monthly fit needs distinct prior measured-area reference and actual earlier same-identity model")
    keys=("units","physical_variable","physical_definition","temporal_semantics","spatial_semantics")
    if (any(f.dims!=("time","lat","lon") or f.size>2_000_000 or len(f.time)<365 or
            tuple(f.attrs.get(k) for k in keys)!=tuple(raw[v].attrs.get(k) for k in keys) or
            f.attrs.get("spatial_semantics")!="cell_mean" for f in (base,truth))):
        raise SchemaError("Earlier monthly correction needs actual paired cell means on the native bounded field")
    for k in (MODEL,MEASURED):
        _daily(fit,k);declared_utc_day(fit,k)
    period=fit.time_bounds.values
    app=raw.time_bounds.values
    if (not np.array_equal(period[:,0],fit.time.values) or
            not np.array_equal(app[:,0],raw.time.values) or
            not np.array_equal(period[:,0],period[:,0].astype("datetime64[D]")) or
            not np.array_equal(app[:,0],app[:,0].astype("datetime64[D]")) or
            pd.Timestamp(period[0,0]).day!=1 or pd.Timestamp(period[-1,1]).day!=1 or
            pd.Timestamp(state.attrs.get("training_end"))!=pd.Timestamp(fit.time.values[-1]) or
            period[-1,1]>=app[0,0]):
        raise SchemaError("Monthly conservative needs complete earlier left-labelled UTC months strictly before original application")
    masks=pd.DatetimeIndex(period[:,0]).month.to_numpy()
    terms=[]
    for k in ("lat","lon"):
        _,x=area._bounds(raw,k);_,y=area._bounds(fit,k)
        if not np.array_equal(raw[k],fit[k]) or not np.array_equal(x,y):
            raise SchemaError("Earlier native monthly model/observed footprint differs from the actual original area grid")
        terms.append(np.diff(np.sin(np.deg2rad(x)),axis=1).ravel() if k=="lat" else np.diff(np.deg2rad(x),axis=1).ravel())
    weights=terms[0][:,None]*terms[1][None,:]
    month=fit.monthly_ratio
    if (month.dims!=("month",) or not np.array_equal(month.month.values,np.arange(1,13)) or set(masks)!=set(range(1,13))
            or not np.isfinite(base).all() or not np.isfinite(truth).all() or not np.isfinite(month).all()
            or bool((month<=0.).any())):
        raise SchemaError("Retained native monthly area state needs 12 actual ordered, positive, identifiable months")
    orig=(base.values*weights).sum(axis=(1,2))
    obs=(truth.values*weights).sum(axis=(1,2))
    denom=np.bincount(masks,weights=orig)[1:]
    if np.any(denom<=0.) or not np.allclose(month.values,np.bincount(masks,weights=obs)[1:]/denom,atol=1.e-11,rtol=0):
        raise SchemaError("Stored monthly coefficients disagree with complete independent earlier area-weighted records")
    return month.values.copy()


def prepare(context):
    raw=context.sources[0].dataset
    v=context.variable
    if raw[v].attrs.get("spatial_semantics")!="cell_mean":
        return context  # Old point/center shape continues to reject as not true area.
    plan=area.geometry(replace(context,parameters={**context.parameters,area.KEY:area.TOKEN}))
    monthly=_earlier_state(plan[0],context.parameters.get("fitted_state"),v)
    return replace(context,parameters={**context.parameters,KEY:_Scope(plan,monthly)})


def scope(context):
    item=context.parameters.get(KEY)
    if not isinstance(item,_Scope):
        return None
    bundle,=context.sources
    actual=bundle.dataset
    raw,tgt,names,operators=item.geometry
    v=context.variable
    f=actual[v]
    last=bundle.history[-1] if len(bundle.history)==1 else None
    if (last is None or last.method!=A or actual.attrs.get("calibration_signature")!="prior_series_monthly_ratio"
            or actual.attrs.get("source_id")!=raw.attrs.get("source_id") or
            f.attrs.get("spatial_semantics")!="cell_mean" or f.dims!=raw[v].dims
            or any(not np.array_equal(actual[k],raw[k]) for k in ("time","time_bounds","lat","lon"))
            or not np.array_equal(last.parameters.get("global_monthly_ratios"),item.monthly)):
        raise SchemaError("Exact conservative requires the actual live original monthly model product, not a detached file or an invented footprint")
    choice=item.monthly[pd.DatetimeIndex(raw.time.values).month.to_numpy()-1]
    if (not np.allclose(f.values,raw[v].values*choice[:,None,None],rtol=1.e-12,atol=1.e-12)
            or any(not np.array_equal(area._bounds(actual,k)[1],area._bounds(raw,k)[1]) for k in ("lat","lon"))):
        raise SchemaError("Actual monthly area product changed the verified physical support or applied a different operation")
    return actual,tgt,names,operators


def finish(context,plan,started):
    from ecodata.core.schemas import EcoDataBundle

    result=area.remap(context,plan,started)
    d=result.data.dataset
    d.attrs[PROOF]="actual physical area retained under a positive earlier uniform month factor"
    lineage=result.data.history[-1]
    report={k:v for k,v in result.report.items() if k!=area.REPORT}
    report.update({PROOF:True,"original_station_or_held_measurement_used":False})
    return replace(result,data=EcoDataBundle(d,context.sources[0].history+(replace(lineage,parameters=report),)),report=report)
