"""Replay two originally identified model streams before one earlier station fit."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .fallback_quantile_prior import FILL_COUNT
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .raster_reconstruction_task import _utc_declared
from .station_series import _intervals,_regular_times,_same_station,_station_location

WEIGHTED = "fusion.primary_weighted_mean"
FALLBACK = "fusion.series_missing_fallback"
AFFINE = "bias.prior_series_affine"
RATIO = "bias.prior_series_ratio"
MONTHLY = "bias.prior_series_monthly_ratio"
RECIPES = {AFFINE: {FALLBACK,WEIGHTED}, MONTHLY: {FALLBACK,WEIGHTED}, RATIO: {WEIGHTED}}
PEER = "historical_secondary_station_simulation"
KEY = "_verified_actual_two_model_station_affine"
TOKEN = object()
MASK = "two_model_station_affine_fallback_mask"
MODEL = {"simulation","forecast","model","model_estimate"}
MEASURED = {"measured","observation","observations","station_observations"}
_MARKS = ("algorithm_id","calibration_signature","bias_adjustment_applied","fusion_method",
          "recovery_mask","distribution_transform","modeled_fallback_mask",FILL_COUNT)


def compile_exact(records,row):
    calibration=row["operation"]
    if calibration not in RECIPES or len(row["parents"])!=1:
        return None
    step=records[row["parents"][0]]
    if step["operation"] not in RECIPES[calibration]:
        return None
    recipe=step["parameters"]
    i=recipe.get("primary_index")
    weights=None if step["operation"]==FALLBACK else recipe.get("primary_share")
    expected={"primary_index"} | ({"primary_share"} if step["operation"]==WEIGHTED else set())
    roots=[records[p] for p in step["parents"]]
    if (len(roots)!=2 or any(x["operation"]!="source" for x in roots)
            or type(i) is not int or i not in (0,1) or set(recipe)!=expected
            or (step["operation"]==WEIGHTED and (type(weights) not in (float,int) or not .5<weights<1))
            or row["parameters"].get("replay_training_prefix") is False):
        raise ValueError("Two-model prior calibration requires the exact actual two original sources and same recipe, not a detached fit")
    return dict(method=step["operation"],calibration=calibration,recipe=recipe,
                roots=tuple(int(x["parameters"]["source"][6:]) for x in roots))


def public_pair(graph):
    if len(graph["nodes"])!=2:
        return None
    by={n["id"]:n for n in graph["nodes"]}
    b=by.get(graph["output"],{})
    consumer=b.get("algorithm")
    if consumer not in RECIPES or len(b.get("parents",[]))!=1:
        return None
    a=by.get(b["parents"][0],{})
    if (a.get("algorithm") not in RECIPES[consumer] or len(a.get("parents",[]))!=2
            or len(set(a["parents"]))!=2 or any(p in by for p in a["parents"])
            or type(a["parameters"].get("primary_index")) is not int or a["parameters"]["primary_index"] not in (0,1)):
        return None
    # The declared weighted implementation retains source 0's identity.
    primary=a["parameters"]["primary_index"] if a["algorithm"]==FALLBACK else 0
    return b["id"],a["parents"][primary],a["parents"][1-primary]


def verified_natural_point(d,v,*,measured=False,gaps=False):
    f=d[v]
    origins={str(m[k]).strip().casefold() for m in (f.attrs,d.attrs)
             for k in ("source_role","ecodata_resource_provenance") if m.get(k)}
    if (_held(d,f) or not origins or not origins<=(MEASURED if measured else MODEL)
            or not _identity(d) or any(m.get(key) for key in _MARKS for m in (d.attrs,f.attrs))
            or d.attrs.get("crs")!="EPSG:4326" or not _utc_declared(d,f)
            or f.dims!=("time","lat","lon") or f.shape[1:]!=(1,1) or not 2<=f.size<=5000
            or f.dtype.kind not in "fiu" or f.attrs.get("units")!="mm/day"
            or f.attrs.get("temporal_semantics")!="accumulation" or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("physical_variable")!="precipitation_amount" or not f.attrs.get("physical_definition")
            or np.isinf(f).any() or np.any(f.values[np.isfinite(f.values)]<0.)
            or (not gaps and not np.isfinite(f).all())):
        raise ValueError("Two-model calibration requires untouched original modeled or independent measured same-station rain, no held data or repeated correction")
    qc=d.get("qc_flag")
    if measured and qc is not None and not np.all(qc.values=="VALID"):
        raise ValueError("Independent measured training rain contains non-valid values")
    tick=_regular_times(d,f,np.timedelta64(1,"D"))
    _,edges,label=_intervals(d,tick,np.timedelta64(1,"D"),required=True)
    if label!=0 or not np.array_equal(tick,tick.astype("datetime64[D]")):
        raise ValueError("Two-model calibration requires actual midnight UTC start-labeled daily intervals")
    return _station_location(d,v,measured=measured),edges.values


def bind(context,executor,spec):
    from .prior_graph_replay import _bounds,_clock,_fit_series_state,_training_only,_window,validate_replay_binding

    p=context.parameters
    earlier=p.get("prior_resources") or {}
    if (not all(isinstance(earlier.get(k),xr.Dataset) for k in ("historical_simulation",PEER,"training_reference"))
            or p.get("fitted_state") is not None or p.get("observation_state_update")
            or context.validation_reference is not None):
        raise ValueError("Two-model calibration needs both genuine earlier models and separate earlier gauge reference, never stale state")
    source_bundles=[executor.context.sources[j] for j in spec["roots"]]
    if any(x.history for x in source_bundles):
        raise ValueError("Two-model calibration needs both untouched original live models")
    cur=[x.dataset for x in source_bundles]
    method=spec["method"];recipe=spec["recipe"];primary=recipe["primary_index"]
    fixed_source=primary if method==FALLBACK else 0
    old=[None,None];old[fixed_source]=earlier["historical_simulation"];old[1-fixed_source]=earlier[PEER]
    obs=earlier["training_reference"];v=context.variable
    Id=tuple(map(_identity,cur));obsid=_identity(obs)
    if len(set((*Id,obsid)))!=3 or not all((*Id,obsid)) or tuple(map(_identity,old))!=Id:
        raise ValueError("Two-model calibration needs distinct original model identities and a third independent measured source")
    cutoff=min(_clock(d[v])[0] for d in cur)
    for i,d in enumerate(old):
        role="historical_simulation" if i==fixed_source else PEER
        _training_only(d,v,role)
        _window(d,v,cutoff)
        if d.attrs.get("ecodata_resource_for")!=cur[i].attrs["source_id"] or d.attrs.get("ecodata_resource_variable")!=v:
            raise ValueError("Two-model calibration earlier simulation is not explicitly bound to its corresponding original model")
    validate_replay_binding("training_reference",obs,cur[fixed_source],v,cutoff)
    if (obs.attrs.get("ecodata_resource_for")!=cur[fixed_source].attrs["source_id"]
            or obs.attrs.get("ecodata_resource_variable")!=v):
        raise ValueError("Independent earlier measured reference must be explicitly bound to this target and variable")
    raw_sites=[verified_natural_point(d,v,gaps=method==FALLBACK and i==primary) for i,d in enumerate(cur)]
    old_sites=[verified_natural_point(d,v,gaps=method==FALLBACK and i==primary) for i,d in enumerate(old)]
    ref,clock=verified_natural_point(obs,v,measured=True)
    site=raw_sites[0][0]
    if (not np.array_equal(raw_sites[0][1],raw_sites[1][1])
            or not all(np.array_equal(s[1],clock) for s in old_sites) or len(clock)<30
            or len({d[v].attrs["physical_definition"] for d in (*cur,*old,obs)})!=1):
        raise ValueError("Two-model calibration needs common physical quantities and the same complete earlier UTC intervals")
    for z in (*raw_sites,*old_sites,(ref,clock)):
        _same_station(site,z[0])
    if target:=p.get("verified_station_target"):
        _same_station(site,target)
    prior_context=replace(context,sources=tuple(EcoDataBundle(d) for d in old),observations=None,
        auxiliaries=(),validation_reference=None,input_quality=None,parameters=recipe)
    account=executor.account
    token=account.before(method,executor.phase,recipe,graph=executor.current_sink,requires_training=False) if account else None
    executor.calls+=1
    try:
        earlier_A=executor.registry.get(method).run(prior_context).data.dataset
    except Exception as err:
        if account: account.after(token,error=err)
        raise
    else:
        if account: account.after(token)
    product=context.sources[0].dataset
    identifiers=[]
    amask=None
    for actual,original in ((product,cur),(earlier_A,old)):
        a,b=(d[v].values for d in original)
        if method==FALLBACK:
            a,b=(a,b) if primary==0 else (b,a)
            mask=~np.isfinite(a)
            expected=np.where(mask,b,a)
            if (actual.attrs.get(FILL_COUNT,0)!=int(mask.sum())
                    or mask.any() and actual.attrs.get("ecodata_fallback_original_donor_id")!=original[1-primary].attrs["source_id"]):
                raise ValueError("Two-model calibration requires actual independent fallback in the original gaps")
            if actual is product: amask=mask
            elif not mask.any(): raise ValueError("Earlier fallback must actually consume the independent earlier donor")
            identifiers.append(int(mask.sum()))
        else:
            weights=tuple(recipe["primary_share"] if i==primary else 1.-recipe["primary_share"] for i in (0,1))
            expected=weights[0]*a+weights[1]*b
            if actual.attrs.get("fusion_method")!="declared_primary_weighted_mean":
                raise ValueError("Actual live source did not execute the same declared averaging recipe")
        if (actual[v].dims!=original[0][v].dims or any(not np.array_equal(actual[k],original[0][k]) for k in ("lat","lon","time"))
                or not np.array_equal(_bounds(actual,v),_bounds(original[0],v))
                or _identity(actual)!=Id[fixed_source] or not np.allclose(actual[v],expected,rtol=0,atol=1e-10)):
            raise ValueError("Two-model calibration must consume actual original weighted or missing-only model values on the same native station and clock")
    q=_clock(earlier_A[v])
    calibration=spec["calibration"]
    key=sha256(json.dumps((method,calibration,recipe,Id),sort_keys=True).encode()).hexdigest()
    if calibration==MONTHLY:
        from .prior_graph_replay import _confirmed_monthly_point_year

        _confirmed_monthly_point_year(earlier_A,obs,product,v)
    state=_fit_series_state(calibration,earlier_A,obs,product,v,q,key)
    state.attrs.update(retained_latitude=site["lat"],retained_longitude=site["lon"])
    if calibration==AFFINE:
        if float(state.affine_intercept)<0.:
            raise ValueError("Earlier station affine cannot produce negative precipitation at its physical zero boundary")
    else:
        factor=state["monthly_ratio" if calibration==MONTHLY else "mean_ratio"]
        if not np.isfinite(factor).all() or not (factor>0).all():
            raise ValueError("Two-model ratio needs a positive finite independently measured result for each retained factor")
    receipt=dict(operation=method,calibration=calibration,original_model_ids=list(Id),
                 independent_earlier_measured_source=obs.attrs["source_id"],
                 earlier_UTC_pairs=len(q),used_application_values_for_fitting=False,
                 original_recipe=dict(recipe),application_fills=identifiers[0] if identifiers else 0,
                 earlier_fills=identifiers[1] if identifiers else 0)
    product=product.copy(deep=False)
    if amask is not None:
        name=MASK if calibration==AFFINE else "two_original_modeled_fallback_mask"
        product[name]=xr.DataArray(amask.astype("uint8"),dims=product[v].dims,attrs=dict(
                units="1",source_id=cur[1-primary].attrs["source_id"],long_name="Actual native missing rain replaced only by independent modeled donor"))
        product[v].attrs=dict(product[v].attrs,modeled_fallback_mask=name)
    product.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    product[v].attrs=dict(product[v].attrs,source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    return replace(context,sources=(EcoDataBundle(product,context.sources[0].history),),
        parameters={**p,"fitted_state":state,KEY:TOKEN,"two_model_station_affine_receipt":receipt,
                    "resource_preparation":{**p.get("resource_preparation",{}),"verified_actual_two_model_station_affine":receipt}})
