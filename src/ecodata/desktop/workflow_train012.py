"""Recovery of independent desktop input binds, not applied."""
from ecodata.algorithms import native_monthly_minimum,selected_semantic_idw,native_clip_cressman

def bind(graph,sources,bindings,resources,linked,variable_matches):
    measured={"measured","observation","observations","station_observations"}
    if (pair:=native_monthly_minimum.public(graph)) is not None:
        model={"model","simulation","forecast","model_estimate"}
        wants={"historical_simulation":model,"training_reference":measured,"target_grid":{"geometry"}}
    elif (pair:=native_clip_cressman.public(graph)) is not None:
        wants={"observations":measured,"target_grid":{"geometry"}}
    elif (pair:=selected_semantic_idw.public(graph)) is not None:
        wants={"target_grid":{"geometry"}}
    else:return []
    a,b=pair
    root=bindings.get(a["parents"][0])
    if root is None:return []
    matched={};hints=[]
    for role,origins in wants.items():
        choices=[x["field_id"] for x in sources if x["id"]!=root["id"] and x.get("resource_role")==role
                 and not x.get("protected") and not x.get("training_view") and linked(x,(root,))
                 and variable_matches(x,(root,)) and (x.get("ecodata_resource_provenance") or x.get("role")) in origins]
        if len(choices)!=1 or resources.get(role,choices[0])!=choices[0]:
            raise ValueError(f"Scoped native C12 graph needs one uniquely linked independent {role}; no guessed replacement")
        field=matched[role]=choices[0]
        if role not in resources:
            hints.append(dict(node=b["id"] if role in {"target_grid","observations"} else a["id"],role=role,field=field))
    if len(set(matched.values()))!=len(matched):
        raise ValueError("Current model, earlier simulated, earlier measured and target geometry files must remain separate")
    resources.update(matched)
    return hints
