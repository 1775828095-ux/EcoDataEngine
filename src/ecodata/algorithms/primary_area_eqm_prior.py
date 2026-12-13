"""Two real earlier primary-weighted native model fields and separate measured area EQM."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from . import station_grid_areal_quantile as roles
from .legacy_daily_conservative_station import _bounds
from .primary_dynamic_prior import _prove_blend

A="fusion.primary_weighted_mean"
B="bias.xsdba_eqm"
SECOND="primary_weighted_eqm_earlier_other_model"
KEY="_verified_native_area_primary_eqm"
TOKEN=object()
PROOF="verified_two_original_weighted_area_eqm"


def find(records,key):
    b=records[key]
    if b["operation"]!=B or len(b["parents"])!=1:
        return None
    a=records[b["parents"][0]]
    if (a["operation"]!=A or len(a["parents"])!=2 or len(set(a["parents"]))!=2
            or set(a["parameters"])!={"primary_index","primary_share"}
            or b["parameters"].get("replay_training_prefix") is False):
        return None
    parents=[records[k] for k in a["parents"]]
    if any(p["operation"]!="source" for p in parents):
        return None
    keys=[p["parameters"]["source"] for p in parents]
    if not all(k.startswith("source") and k[6:].isdigit() for k in keys):
        return None
    return dict(indexes=[int(k[6:]) for k in keys],weights=a["parameters"])


def public(graph):
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if (a["algorithm"]==A and b["algorithm"]==B and b["parents"]==[a["id"]] and b["id"]==graph["output"]
            and len(a["parents"])==2 and len(set(a["parents"]))==2
            and all(p.startswith("source:") for p in a["parents"])
            and set(a["parameters"])=={"primary_index","primary_share"} and b["parameters"].get("replay_training_prefix") is not False):
        return a["parents"]
    return None


def bind(context,executor,plan):
    from .prior_graph_replay import validate_replay_binding

    v=context.variable;p=context.parameters
    prior=p.get("prior_resources",{})
    histories=[prior.get(k) for k in ("historical_simulation",SECOND)]
    obs=prior.get("training_reference")
    live=context.sources[0];origins=[executor.context.sources[i] for i in plan["indexes"]]
    if (not all(isinstance(d,xr.Dataset) for d in (*histories,obs)) or not live.history
            or live.history[-1].method not in {A,"fusion.uncertainty_weighted"}
            or any(k.history for k in origins) or p.get("fitted_state") is not None
            or p.get("observation_state_update") or p.get("adjustment_kind","+")!="+"):
        raise ValueError("Weighted area EQM needs both earlier original members and an independent earlier true area reference, never a pre-fitted state")
    raw=[b.dataset for b in origins]
    ids=[roles._identity(d) for d in (*raw,obs)]
    if not all(ids) or len(set(ids))!=3 or len({id(d) for d in (*raw,*histories,obs)})!=5:
        raise ValueError("Weighted area EQM needs two independent model streams and a third independently measured reference")
    for d in (*raw,*histories,obs):
        roles.reject_role(d,v)
    for d,k,index in zip((histories[0],obs,histories[1]),("historical_simulation","training_reference",SECOND),(0,0,1)):
        if (d.attrs.get("ecodata_resource_role")!=k or d.attrs.get("ecodata_resource_variable")!=v
                or d.attrs.get("ecodata_resource_for")!=raw[index].attrs.get("source_id")):
            raise ValueError("Each earlier model/reference requires its exact original identity, independent role and physical variable")
    fixed=[roles._prepared(d,v,None,d.attrs["source_id"]) for d in (*raw,*histories)]
    app,olds=fixed[:2],fixed[2:]
    true=roles._prepared(obs.assign_attrs(ecodata_resource_role=roles.MEASURED),v,
                         roles.MEASURED,raw[0].attrs["source_id"])
    cutoff=pd.Timestamp(app[0].time_bounds.values[0,0])
    for old,original in zip(olds,app):
        validate_replay_binding("historical_simulation",old.assign_attrs(ecodata_resource_role="historical_simulation"),original,v,cutoff)
    validate_replay_binding("training_reference",true.assign_attrs(ecodata_resource_role="training_reference"),app[0],v,cutoff)
    for d in (app[1],*olds,true):
        if (tuple(d[v].attrs.get(k) for k in roles._META)!=tuple(app[0][v].attrs.get(k) for k in roles._META)
                or any(not np.array_equal(d[k],app[0][k]) or not np.array_equal(
                    _bounds(d,k)[1],_bounds(app[0],k)[1]) for k in ("lat","lon"))):
            raise ValueError("Weighted EQM requires actual common area-cell footprints and identical physical quantities")
    if (any(not np.array_equal(app[0][k],app[1][k]) or not all(np.array_equal(olds[0][k],d[k]) for d in (olds[1],true))
            for k in ("time","time_bounds")) or olds[0].time_bounds.values[-1,1]>=app[0].time_bounds.values[0,0]):
        raise ValueError("Live modeled streams and earlier independent controls must pair their true UTC day intervals before application")
    w=plan["weights"]; primary=w["primary_index"]; share=w["primary_share"]
    if type(primary) is not int or primary not in (0,1) or type(share) not in (int,float) or not .02<=share<=.98:
        raise ValueError("Both actual weather models need nonzero material declared weights")
    values=[share if i==primary else 1-share for i in range(2)]
    _prove_blend(app,live.dataset,v,values)
    earlier=executor.registry.get(A).run(replace(context,sources=tuple(EcoDataBundle(x) for x in olds),
       parameters=w,observations=None,auxiliaries=(),validation_reference=None,validation_role=None,input_quality=None))
    if (earlier.algorithm_id!=A or not earlier.data.history
            or earlier.data.history[-1].method not in {A,"fusion.uncertainty_weighted"}):
        raise ValueError("Historical weighted EQM must run the same numerical weighting")
    hist=_prove_blend(olds,earlier.data.dataset,v,values)
    base=live.dataset.copy()
    for k in ("lat","lon"):
        name,_=_bounds(app[0],k)
        base[name]=app[0][name]
        base[k].attrs={**base[k].attrs,"bounds":name}
    proof=dict(exact_weights=values,old_measured_areal_reference=true.attrs["source_id"],earlier_days=len(hist.time),
       two_original_prior_model_members=True,used_application_values_for_fitting=False,
       used_acceptance_labels_for_fitting=False,actual_same_bounded_cells=True)
    return replace(context,sources=(EcoDataBundle(base,live.history),),parameters={**p,KEY:TOKEN,
       "calibration_source_id":base.attrs["source_id"],"historical_simulation":hist.assign_attrs(split="train"),
       "training_reference":true[v].assign_attrs(split="train"),
       "resource_preparation":{**p.get("resource_preparation",{}),PROOF:proof}})
