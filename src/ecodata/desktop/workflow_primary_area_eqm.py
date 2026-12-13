"""Unique older raw inputs and measured area for the exact two-model EQM graph."""
from dataclasses import replace
from ecodata.algorithms.primary_area_eqm_prior import SECOND
from .workflow_station_grid import _history,_member

def bind(context,roots,scan,bindings,rows,stack,*,full):
    v=context.variable
    raw=[context.sources[int(k.split(":")[1])].dataset for k in roots]
    selected={}
    for role,i in (("historical_simulation",0),(SECOND,1),("training_reference",0)):
        identity=raw[i].attrs.get("source_id")
        options=[f for f in bindings if f.get("resource_role")==role and f.get("ecodata_resource_for")==identity
                 and f.get("ecodata_resource_variable")==v and f.get("variable")==v and not f.get("protected")]
        if not identity or len(options)!=1:
            raise ValueError("Weighted area EQM requires unique original earlier input for each of the two models and independent measured area")
        selected[role]=_history(options[0],role,identity,roots[i],v,_member(rows[i]),scan,stack,full,
                                check_native_clock="Areal quantile")
    members=[_member(row) for row in rows]+[d["member"] for d in selected.values()]
    if len(set(members))!=5:
        raise ValueError("Weighted area EQM requires five distinct original source members")
    proof=dict(automatic=True,member_count=5,earlier={role:d["field_id"] for role,d in selected.items()})
    return replace(context,parameters={**context.parameters,"prior_resources":{k:d["dataset"] for k,d in selected.items()},
       "resource_preparation":{**context.parameters.get("resource_preparation",{}),"desktop_primary_weighted_area_inputs":proof}})
