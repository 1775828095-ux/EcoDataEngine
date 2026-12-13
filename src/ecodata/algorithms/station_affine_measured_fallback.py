"""Use an earlier independent affine on model-only days; preserve measured backups."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import xarray as xr

from .native_nearest_edk import _identity
from .two_original_station_affine import AFFINE,FALLBACK,verified_natural_point

RECEIPT="verified_earlier_affine_for_measured_fallback"
STATE="_verified_earlier_affine_for_measured_fallback"
TOKEN=object()


def public_pair(graph):
    if len(graph["nodes"])!=2:
        return None
    by={n["id"]:n for n in graph["nodes"]}
    b=by.get(graph["output"],{})
    parents=b.get("parents",[])
    i=b.get("parameters",{}).get("primary_index")
    if b.get("algorithm")!=FALLBACK or len(parents)!=2 or type(i) is not int or i not in (0,1):
        return None
    a=by.get(parents[i],{})
    roots=a.get("parents",[])
    if a.get("algorithm")!=AFFINE or len(roots)!=1 or roots[0] in by or parents[1-i] in by:
        return None
    return a["id"],roots[0],parents[1-i]


def compile_exact(records,key):
    a=records[key]
    if a["operation"]!=AFFINE or len(a["parents"])!=1 or records[a["parents"][0]]["operation"]!="source":
        return None
    for b in records.values():
        i=b["parameters"].get("primary_index")
        parents=b["parents"]
        if (b["operation"]==FALLBACK and type(i) is int and i in (0,1) and len(parents)==2
                and parents[i]==key and records[parents[1-i]]["operation"]=="source"):
            if a["parameters"].get("replay_training_prefix") is False:
                raise ValueError("Native station affine before measured fallback requires its original earlier fit")
            return dict(root=int(records[a["parents"][0]]["parameters"]["source"][6:]),
                        backup=int(records[parents[1-i]]["parameters"]["source"][6:]))
    return None


def bind(context,executor,scope):
    from .prior_graph_replay import _clock,_fit_series_state,validate_replay_binding
    from .station_series import _same_station

    p=context.parameters;v=context.variable;prior=p.get("prior_resources") or {}
    if (not all(isinstance(prior.get(k),xr.Dataset) for k in ("historical_simulation","training_reference"))
            or p.get("fitted_state") is not None or p.get("observation_state_update") or context.validation_reference is not None):
        raise ValueError("Native affine fallback requires original earlier model and independent earlier measurements; not retained stale state")
    raw,backup=(executor.context.sources[scope[k]] for k in ("root","backup"))
    if raw.history or backup.history:
        raise ValueError("Native affine fallback needs distinct untouched original inputs")
    model,donor=raw.dataset,backup.dataset
    old,observed=(prior[k] for k in ("historical_simulation","training_reference"))
    site,t=verified_natural_point(model,v,gaps=True)
    backup_site,bt=verified_natural_point(donor,v,measured=True,gaps=True)
    prior_site,ot=verified_natural_point(old,v)
    measured_site,mt=verified_natural_point(observed,v,measured=True)
    unique={_identity(model),_identity(donor),_identity(observed)}
    if len(unique)!=3 or "" in unique or _identity(old)!=_identity(model):
        raise ValueError("Native affine fallback needs independent original forecast, backup, and training measurements")
    for b in (backup_site,prior_site,measured_site):
        _same_station(site,b)
    if (not np.array_equal(t,bt) or not np.array_equal(ot,mt) or len(ot)<30
            or len({d[v].attrs["physical_definition"] for d in (model,donor,old,observed)})!=1):
        raise ValueError("Native affine fallback needs actual same-site, same-quantity current/earlier pair UTC intervals")
    for role,d in (("historical_simulation",old),("training_reference",observed)):
        validate_replay_binding(role,d,model,v,_clock(model[v])[0])
        if d.attrs.get("ecodata_resource_for")!=model.attrs["source_id"] or d.attrs.get("ecodata_resource_variable")!=v:
            raise ValueError("Native affine fallback earlier file is not explicitly bound to this original model and quantity")
    if donor.attrs.get("ecodata_resource_for") not in (None,model.attrs["source_id"]):
        raise ValueError("Independent fallback belongs to a different application prediction")
    fit=_fit_series_state(AFFINE,old,observed,model,v,_clock(old[v]),
                          sha256(f"{AFFINE}:{_identity(model)}:{_identity(observed)}".encode()).hexdigest())
    fit.attrs.update(retained_latitude=site["lat"],retained_longitude=site["lon"])
    if float(fit.affine_intercept)<0.:
        raise ValueError("Native station affine forecast cannot predict negative precipitation at its physical zero boundary")
    evidence=dict(earlier_independent_gauge=observed.attrs["source_id"],earlier_UTC_pairs=len(ot),
                  actual_original_model=_identity(model),independent_current_gauge=_identity(donor),
                  used_application_data_for_fit=False)
    # Marker is kept in the live TransformRecord; never trust a persisted A
    # as the original application source after it has lost its raw lineage.
    return replace(context,parameters={**p,"fitted_state":fit,STATE:TOKEN,RECEIPT:evidence})
