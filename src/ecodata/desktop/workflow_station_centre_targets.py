"""Recognize independently issued intermediate and final raster centre geometry files."""
from ecodata.algorithms.metpy_centre_handoff import ALLOWED,CONSUMERS,INTERMEDIATE,NATURAL


def ordinary_route(graph):
    steps=graph["nodes"]
    if len(steps)!=2:
        return None
    a,b=steps

    if (((b["algorithm"] in CONSUMERS and a["algorithm"] in ALLOWED[b["algorithm"]])
          or modeled_measured_residual(a,b)) and graph["output"]==b["id"]
            and len(a["parents"])==1 and a["parents"][0].startswith("source:") and b["parents"]==[a["id"]]):
        return a,b
    return None


def modeled_measured_residual(a,b):
    return ((a["algorithm"],b["algorithm"]) in {
        ("spatial.regrid.nearest","station.metpy_cressman"),
        ("spatial.regrid.bilinear","station.metpy_cressman"),
        ("raster_task.station.metpy_linear","station.metpy_cressman"),
        ("raster_task.spatial.xarray_cubic","station.metpy_barnes"),
        ("raster_task.spatial.xarray_cubic","station.metpy_linear"),
        ("spatial.xarray_mean","station.metpy_linear"),
        ("spatial.xarray_mean","station.pykrige_regression"),
        ("spatial.regrid.conservative","station.metpy_barnes"),
        ("spatial.conservative","station.pykrige_universal"),
        ("spatial.xarray_mean","station.pykrige_universal"),
        ("raster_task.spatial.bilinear","station.metpy_barnes"),
        ("spatial.xarray_cubic","station.metpy_cressman"),
        ("raster_task.fusion.idw","station.metpy_linear"),
    })


def bind_targets(graph,sources,resources):
    from .workflow_auto_ports import _linked,_variable_matches,is_measured_station_parent

    route=ordinary_route(graph)
    if route is None:
        if INTERMEDIATE in resources:
            raise ValueError("Intermediate centre geometry is not admitted on this desktop graph")
        return _bind_mean_station_affine(graph,sources,resources)
    a,b=route
    roots=[s for s in sources if s["id"] in a["parents"]]
    if len(roots)!=1:
        return ()
    root,=roots
    candidates={}
    for role in (INTERMEDIATE,"target_grid"):
        candidates[role]=[source for source in sources
                         if source["id"]!=root["id"] and source.get("resource_role")==role
                         and source.get("ecodata_resource_provenance")=="geometry"
                         and not source.get("protected") and not source.get("training_view")
                         and _linked(source,roots) and _variable_matches(source,roots)
                         and {"lat","lon"}<=set(source.get("field_profile",{}).get("dimensions",()))]
    if INTERMEDIATE not in resources and not candidates[INTERMEDIATE]:
        return ()
    if a["algorithm"]==NATURAL or modeled_measured_residual(a,b):
        candidates["observations"]=[source for source in sources if source["id"]!=root["id"]
            and source.get("resource_role")=="observations" and is_measured_station_parent(source)
            and _linked(source,roots) and _variable_matches(source,roots)]
    if any(len(v)!=1 for v in candidates.values()):
        raise ValueError("Scoped Ordinary centre workflow needs one unique checked geometry for each of the two stages")
    chosen={role:v[0] for role,v in candidates.items()}
    if any(item["field_id"]!=resources.get(role,item["field_id"]) for role,item in chosen.items()):
        raise ValueError("Submitted Ordinary centre geometry differs from the unique checked source")
    members=[item.get("member_token") for item in (root,*chosen.values())]
    if not all(members) or len(set(members))!=len(members):
        raise ValueError("Ordinary centre geometries and the model need distinct original files")
    scoped={role:item["field_id"] for role,item in chosen.items()}
    stages=((a,INTERMEDIATE),(b,"target_grid"))
    if a["algorithm"]==NATURAL:
        stages+=((a,"observations"),)
    elif modeled_measured_residual(a,b):
        stages+=((b,"observations"),)
    added=tuple(dict(node=node["id"],role=role,field=scoped[role])
                for node,role in stages if role not in resources)
    resources.update(scoped)
    return added



def _bind_mean_station_affine(graph,sources,resources):
    from .workflow_auto_ports import _linked,_variable_matches
    from ecodata.algorithms.workflow_station_ports import MEASURED

    pair=graph["nodes"]
    if len(pair)!=2:
        return ()
    a,b=pair
    if (a["algorithm"]!="spatial.xarray_mean" or b["algorithm"]!="bias.station_affine"
            or graph["output"]!=b["id"] or len(a["parents"])!=1 or not a["parents"][0].startswith("source:")
            or b["parents"]!=[a["id"]]):
        return ()
    primary=[s for s in sources if s["id"]==a["parents"][0]]
    if len(primary)!=1:
        return ()
    chosen={}
    for role in ("target_grid","calibration_observations"):
        candidates=[s for s in sources if s["id"]!=primary[0]["id"] and s.get("resource_role")==role
                    and not s.get("protected") and not s.get("training_view") and _linked(s,primary)
                    and _variable_matches(s,primary) and (
                        str(s.get("role","")).strip().casefold() in MEASURED if role=="calibration_observations"
                        else s.get("ecodata_resource_provenance")=="geometry"
                             and {"lat","lon"}<=set(s.get("field_profile",{}).get("dimensions",())))]
        if role=="target_grid" and not candidates:
            return ()
        if len(candidates)!=1 or resources.get(role,candidates[0]["field_id"])!=candidates[0]["field_id"]:
            raise ValueError("Mean-to-affine needs one independently approved target geometry and one separate measured calibration source")
        chosen[role]=candidates[0]
    if len({s.get("member_token") for s in (*primary,*chosen.values())})!=3:
        raise ValueError("Mean-to-affine model, target geometry and calibration stations must be different original files")
    report=[]
    for role,step in (("target_grid",a),("calibration_observations",b)):
        field=chosen[role]["field_id"]
        if role not in resources:
            report.append(dict(node=step["id"],role=role,field=field))
        resources[role]=field
    return tuple(report)
