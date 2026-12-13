"""Earlier xsdba rain fit through the actual two native weighted model streams."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

A = "fusion.uncertainty_weighted"
B = "bias.xsdba_extreme"
QUANTILES = {"bias.xsdba_eqm", "bias.xsdba_dqm", "bias.xsdba_qdm"}
SCALING = "bias.xsdba_scaling"
FIT_METHODS = QUANTILES | {SCALING}
SECOND_HISTORY = "inverse_variance_second_history"
TOKEN_KEY = "_verified_native_inverse_variance_extreme"
TOKEN = object()
QUANTILE_TOKEN_KEY = "_verified_native_inverse_variance_quantile"
QUANTILE_TOKEN = object()


def compile_exact(records,key):
    """Only an actual live two-model inverse-variance fusion without intervening edges."""
    b=records[key]
    if b["operation"] not in FIT_METHODS | {B} or len(b["parents"])!=1:
        return None
    a=records[b["parents"][0]]
    if (a["operation"]!=A or a["parameters"] or len(a["parents"])!=2
            or a["parents"][0]==a["parents"][1]):
        return None
    roots=[records[i] for i in a["parents"]]
    if any(r["operation"]!="source" for r in roots):
        return None
    names=[r["parameters"].get("source","") for r in roots]
    if not all(name.startswith("source") and name[6:].isdigit() for name in names):
        return None
    return dict(consumer=b["operation"],indices=[int(name[6:]) for name in names],
                enabled=b["parameters"].get("replay_training_prefix") is not False)


def _daily(d,v,modeled):
    from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
    from .native_modeled_fallback import _declared_model
    from .prior_graph_replay import _clock,_bounds

    f=d[v]
    if (_protected(d.attrs,f.attrs) or any(np.isin(np.char.lower(np.char.strip(d[k].values.astype(str))),
            list(_PROTECTED)).any() for k in _ROLE_LABELS if k in d)):
        raise ValueError("Protected acceptance fields cannot train or define this native modeled and measured rain replay")
    if (f.dims!=("time",) or not 365<=f.size<=4096
            or f.attrs.get("units")!="mm" or f.attrs.get("physical_variable")!="precipitation_amount"
            or f.attrs.get("spatial_semantics")!="point" or f.attrs.get("temporal_semantics")!="interval_total"
            or f.attrs.get("time_basis",d.attrs.get("time_basis"))!="UTC" or not f.attrs.get("physical_definition")
            or not np.isfinite(f).all() or np.any(f.values<0)
            or d.attrs.get("crs")!="EPSG:4326" or not d.attrs.get("entity_id") or not _identity(d)
            or any(a not in f.coords or f[a].dims or not np.isfinite(f[a]) for a in ("lat","lon"))
            or (modeled and not _declared_model(d,f))
            or any(d.attrs.get(k) or f.attrs.get(k) for k in (
                "calibration_signature","bias_adjustment_applied","fusion_method","recovery_mask","distribution_transform"))):
        raise ValueError("Prior replay requires original distinct native one-site daily rain inputs, not modeled values passed as gauge observations")
    clock=_clock(f).values
    bounds=_bounds(d,v)
    if (bounds is None or not np.array_equal(clock,clock.astype("datetime64[D]"))
            or not np.array_equal(clock,bounds[:,0])
            or not np.all(np.diff(bounds,axis=1)==np.timedelta64(1,"D"))
            or not np.array_equal(bounds[1:,0],bounds[:-1,1])):
        raise ValueError("Prior replay requires actual contiguous UTC midnight-to-midnight rain bounds")
    return bounds


def _sigma(d,v):
    f=d.get("uncertainty")
    if (f is None or f.dims != ("time",) or not f.time.equals(d[v].time)
            or f.attrs.get("uncertainty_for_variable")!=v or f.attrs.get("units")!="mm"
            or f.attrs.get("uncertainty_kind")!="standard_deviation"
            or f.attrs.get("uncertainty_provenance")!="independently_validated_native_model_error"
            or not np.isfinite(f).all() or np.any(f.values <= 0)):
        raise ValueError("Inverse-variance replay requires independently validated positive native one-sigma errors for both streams")
    iid=str(f.attrs.get("uncertainty_error_group","")).strip().casefold()
    if iid in ("","unknown","none","nan"):
        raise ValueError("Inverse-variance replay needs declared independent original model error groups")
    return f.values,iid


def _exact_result(raw,d,v,event):
    ids=tuple(x.attrs["source_id"] for x in raw)
    if (d.attrs.get("fusion_method")!="inverse_variance" or d.attrs.get("source_count")!=2
            or d.attrs.get("uncertainty_covariance_assumption")!="independent_source_errors"
            or d.attrs.get("source_id")!=ids[0]
            or event.method!=A or event.parameters.get("direct_weighted_source_identities")!=ids
            or event.parameters.get("direct_weighted_uncertainty_variable")!="uncertainty"):
        raise ValueError("Inverse-variance replay requires the actual executed inverse-variance product, not a typed or saved imitation")
    val=np.array([x[v].values for x in raw])
    sig=np.array([_sigma(x,v)[0] for x in raw])
    scale=np.min(sig,axis=0)
    w=(scale[None,:]/sig)**2
    total=w.sum(axis=0)
    if (np.any(w<1e-6) or not np.array_equal(d.time,raw[0].time)
            or not np.array_equal(d.time_bounds,raw[0].time_bounds)
            or not np.allclose((w*val).sum(axis=0)/total,d[v].values,rtol=0,atol=1e-10)
            or not np.allclose(scale/np.sqrt(total),d.uncertainty.values,rtol=1e-9,atol=0)):
        raise ValueError("Actual inverse-variance product differs from both matched numeric sources and their verified weights")


def bind(context,executor,spec):
    from .native_nearest_edk import _identity
    from .prior_graph_replay import _same_support,validate_replay_binding

    src,=context.sources
    consumer=spec["consumer"]
    label="ExtremeValues" if consumer==B else consumer.rsplit("_",1)[1].upper()
    v=context.variable
    if (not spec["enabled"] or len(src.history)!=1 or src.history[-1].method!=A
            or any(executor.context.sources[j].history for j in spec["indices"])):
        raise ValueError(f"{label} needs verified real earlier replay of both actual weighted source contributors")
    p=context.parameters
    prior=p.get("prior_resources") or {}
    if not all(isinstance(prior.get(k),xr.Dataset) for k in
                   ("historical_simulation",SECOND_HISTORY,"training_reference")):
        raise ValueError(f"{label} needs both original earlier modeled sources with their own errors and an independent measured reference")
    if (p.get("adjustment_kind","+")!="+" or
            any(x.get("fitted_state") is not None or x.get("observation_state_update")
                for x in (p,executor.context.parameters))):
        raise ValueError(f"Inverse-variance {label} requires matched earlier replay, not a fitted state or changing contemporary observations")
    current=[executor.context.sources[j].dataset for j in spec["indices"]]
    earlier=[prior["historical_simulation"],prior[SECOND_HISTORY]]
    reference=prior["training_reference"]
    c_bounds=[_daily(d,v,True) for d in current]
    h_bounds=[_daily(d,v,True) for d in earlier]
    measured_bounds=_daily(reference,v,False)
    qc=reference.get("qc_flag")
    if qc is not None and (qc.dims!=("time",) or not np.all(qc.values=="VALID")):
        raise ValueError("Weighted quantile fit requires complete independently measured rain with valid QC")
    cutoff=pd.Timestamp(min(x[0,0] for x in c_bounds))
    for raw,old in zip(current,earlier):
        validate_replay_binding("historical_simulation",old,raw,v,cutoff)
    validate_replay_binding("training_reference",reference,current[0],v,cutoff)
    if len({_identity(d) for d in (*current,reference)})!=3:
        raise ValueError(f"Weighted {label} needs two separate original models and an independent measured gauge source")
    for x,y in ((current[0],current[1]),(earlier[0],earlier[1]),(earlier[0],reference)):
        _same_support(x,y,v)
    if (not np.array_equal(*c_bounds) or not np.array_equal(*h_bounds)
            or not np.array_equal(h_bounds[0],measured_bounds)):
        raise ValueError(f"Weighted {label} needs matching actual same-phase rain/sigma daily bounds")
    current_groups=[_sigma(d,v)[1] for d in current]
    earlier_groups=[_sigma(d,v)[1] for d in earlier]
    if current_groups!=earlier_groups or len(set(current_groups))!=2 or _identity(reference) in current_groups:
        raise ValueError("The two actually independent original model error groups must each persist across application and earlier replay")
    ctx=replace(context,sources=tuple(EcoDataBundle(d) for d in earlier),parameters={"uncertainty_variable":"uncertainty"},
                validation_reference=None,validation_role=None,observations=None,auxiliaries=(),input_quality=None)
    old=executor.registry.get(A).run(ctx).data
    _exact_result(current,src.dataset,v,src.history[-1])
    _exact_result(earlier,old.dataset,v,old.history[-1])
    proof=dict(actual_earlier_inverse_variance_replayed=True,true_live_inverse_variance_product=True,
           earlier_pairs=len(reference.time),earlier_day_bounds_sha256=sha256(measured_bounds.tobytes()).hexdigest(),
           source_ids=[d.attrs["source_id"] for d in current],independent_measured_source_id=reference.attrs["source_id"],
           declared_independent_error_groups=current_groups,
           used_application_values_for_historical_model_gauge_fit=False,
           uses_unlabeled_application_distribution_for_adjustment=consumer not in {SCALING,"bias.xsdba_eqm"},
           used_acceptance_labels_for_fitting=False,output_uncertainty_preserved=False)
    if consumer==B:
        # Preserve the older receipt for known readers. "fitting" refers to
        # the historical model-vs-gauge pair, not the application-only tail.
        proof.update(used_application_values_for_fitting=False,uncertainty_propagated_through_extreme_fit=False)
    key,token=(TOKEN_KEY,TOKEN) if consumer==B else (QUANTILE_TOKEN_KEY,QUANTILE_TOKEN)
    evidence=("verified_native_weighted_extreme" if consumer==B else
              "verified_native_weighted_scaling" if consumer==SCALING else "verified_native_weighted_quantile")
    return replace(context,parameters={**p,key:token,
        "historical_simulation":old.dataset[v].assign_attrs(split="train"),
        "training_reference":reference[v].assign_attrs(split="train"),
        "calibration_source_id":current[0].attrs["source_id"],"resource_preparation":{
            **p.get("resource_preparation",{}),evidence:proof}})
