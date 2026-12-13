"""Exact desktop routes for complete raw centre grids and both fallback originals."""
from ecodata.algorithms import fallback_quantile_prior as fb
from ecodata.algorithms import native_extreme_bilinear as native
from ecodata.algorithms import native_cressman_calendar as calendar
from ecodata.algorithms.native_metpy_daily import LINEAR,BARNES,CRESSMAN
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS


def fallback_shape(graph):
    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        used=a["parameters"].get("primary_index")
        if (a["algorithm"]==fb.A and b["algorithm"]==fb.DQM and b["parents"]==[a["id"]]
                and len(a["parents"])==2 and len(set(a["parents"]))==2
                and type(used) is int and used in (0,1) and set(a["parameters"])=={"primary_index"}
                and b.get("parameters",{}).get("replay_training_prefix") is not False):
            return a,b,used


def scoped_kriging_hourly(graph):
    from ecodata.algorithms.station_spatial_hourly_successor import UNIVERSAL,REGRESSION

    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if (((a["algorithm"],b["algorithm"]) in {(UNIVERSAL,"baseline.temporal_ffill"),(REGRESSION,"baseline.temporal_nearest")})
                and len(a["parents"])==1 and a["parents"][0].startswith("source:")
                and b["parents"]==[a["id"]] and graph["output"]==b["id"] and not a["parameters"]
                and not set(b["parameters"])-{TARGETS}):
            return a,b


def hourly_shape(graph):
    if c13:=scoped_kriging_hourly(graph):
        return *c13,None
    rows=graph["nodes"]
    if len(rows)==2:
        a,b=rows
        if ((a["algorithm"] in {LINEAR,BARNES,CRESSMAN} and b["algorithm"]=="baseline.temporal_linear"
                  or a["algorithm"]==LINEAR and b["algorithm"]=="baseline.temporal_nearest")
                and b["parents"]==[a["id"]] and len(a["parents"])==1 and not a["parameters"]
                and b["id"]==graph["output"] and b["parameters"].get(TARGETS)):
            return a,b,None
        if (a["algorithm"] in calendar.PRODUCERS and b["algorithm"]==calendar.B and len(a["parents"])==1
                and b["parents"]==[a["id"]] and not a["parameters"] and not b["parameters"]
                and b["id"]==graph["output"]):
            return a,b,None
    if len(rows)==3:
        a,m,b=rows
        if (a["algorithm"] in calendar.PRODUCERS and b["algorithm"]==calendar.B and m["algorithm"]==calendar.BRIDGE
                and len(a["parents"])==1 and m["parents"]==[a["id"]] and b["parents"]==[m["id"]]
                and not a["parameters"] and not b["parameters"] and m["parameters"]=={"series_kind":"hourly"}
                and b["id"]==graph["output"]):
            return a,b,m


def bind(graph,sources,bindings,resources,linked,variable_matches):
    def pick(role,source,origins=None):
        chosen=[x for x in sources if source is not None and x["id"]!=source["id"]
                and not x.get("protected") and not x.get("training_view")
                and x.get("resource_role")==role and linked(x,(source,)) and variable_matches(x,(source,))
                and (origins is None or (x.get("ecodata_resource_provenance") or x.get("role")) in origins)]
        if len(chosen)>1:
            raise ValueError(f"More than one independently linked earlier/geometry {role} input; no guess")
        return chosen[0]["field_id"] if chosen else None

    from ecodata.algorithms import native_cubic_intervals

    if c13:=scoped_kriging_hourly(graph):
        from ecodata.algorithms.station_spatial_hourly_successor import REGRESSION

        a,b=c13
        active=bindings.get(a["parents"][0])
        wants=[("target_grid",a,active),("observations",a,active)]
        if a["algorithm"]==REGRESSION:
            wants.append(("auxiliary",a,active))
        if not b["parameters"].get(TARGETS):
            wants.append(("target_time",b,active))
    elif (c:=native_cubic_intervals.public(graph)) is not None:
        a,_=c
        wants=[("target_grid",a,bindings.get(a["parents"][0]))]
    elif (g:=native.public(graph)) is not None:
        a,b=g
        active=bindings.get(a["parents"][0])
        if active is not None and tuple((active.get("field_profile") or {}).get("dimensions",()))==("time","lat","lon"):
            wants=[("historical_simulation",a,active),("training_reference",a,active),("target_grid",b,active)]
        else:
            return []
    elif (f:=fallback_shape(graph)) is not None:
        a,b,i=f
        app,donor=(bindings.get(a["parents"][j]) for j in (i,1-i))
        wants=[("historical_simulation",b,app),("training_reference",b,app),(fb.DONOR_HISTORY,b,donor)]
    else:
        return []
    added={}
    for role,node,active in wants:
        fid=pick("historical_simulation" if role==fb.DONOR_HISTORY else role,active,
                 ({"geometry"} if role in {"target_grid","target_time"} else
                  {"measured","observation","station_observations"} if role=="observations" else
                  {"measured","static_covariate"} if role=="auxiliary" else None))
        if fid is None:
            if role in resources:
                raise ValueError(f"An explicit {role} is not the uniquely attached original native resource")
            return []
        if resources.get(role,fid)!=fid:
            raise ValueError(f"Declared {role} does not correspond to the actual original")
        added[role]=(node["id"],fid)
    if len(set(v[1] for v in added.values()))!=len(added):
        raise ValueError("These native histories need separate original file roles")
    hints=[dict(node=n,role=k,field=fid) for k,(n,fid) in added.items() if k not in resources]
    resources.update({k:v[1] for k,v in added.items()})
    return hints


def earlier_fallback(context,declared,roots,primary,root_rows):
    from dataclasses import replace
    import pandas as pd
    from ecodata.algorithms.prior_graph_replay import _clock,validate_replay_binding
    from ecodata.algorithms.native_nearest_edk import _identity

    required={"historical_simulation","training_reference",fb.DONOR_HISTORY}
    if set(declared)!=required or len(context.sources)!=2 or context.validation_reference is not None:
        raise ValueError("Fallback DQM needs both original prior modeled streams and a separate earlier measured reference")
    now=[context.sources[i].dataset for i in roots]
    previous={k:declared[k][0] for k in required}
    if len({_identity(x) for x in (*now,previous["training_reference"])})!=3:
        raise ValueError("Fallback DQM needs distinct original sources; mixed products are not an earlier forecast")
    v=context.variable
    earliest=[]
    for application,row in zip(now,root_rows):
        days=row.get("time_coverage")
        earliest.append(pd.Timestamp(days[0],unit="s") if days else _clock(application[v])[0])
    cut=min(earliest)
    for role,kind,origin in (("historical_simulation","historical_simulation",now[primary]),
            ("training_reference","training_reference",now[primary]),(fb.DONOR_HISTORY,"historical_simulation",now[1-primary])):
        validate_replay_binding(kind,previous[role],origin,v,cut)
    p=context.parameters
    return replace(context,parameters={**p,"prior_resources":previous,"prior_replay_application_start":str(cut),
               "resource_preparation":{**p.get("resource_preparation",{}),**{k:declared[k][1] for k in required}}})
