"""Automatically bind two separately declared target stages for exact reviewed routes."""
from ecodata.algorithms.raster_idw_target import OP, ROLE
from ecodata.algorithms.raster_bilinear_mean_target import ROLE as RASTER_BILINEAR
from ecodata.algorithms.raster_nearest_staged import NEAREST_TARGET

CORE_CUBIC="cubic_target_grid"
RASTER_CUBIC="raster_cubic_target_grid"
SECONDARY_GEOMETRIES=frozenset({ROLE,CORE_CUBIC,RASTER_CUBIC,RASTER_BILINEAR,NEAREST_TARGET})
CUBIC_GEOMETRIES=frozenset({CORE_CUBIC,RASTER_CUBIC})
_UPSTREAM = {
    OP: (ROLE,{"raster_task.station.metpy_linear","raster_task.spatial.bilinear","spatial.conservative","spatial.regrid.conservative",
                "spatial.nearest","spatial.xarray_median","raster_task.spatial.xarray_cubic",
                "raster_task.pchip","spatial.xarray_mean","spatial.xarray_min",
                "raster_task.spatial.nearest","raster_task.station.pykrige_ordinary"}),
    "raster_task.spatial.bilinear": (RASTER_BILINEAR,{"spatial.xarray_mean","spatial.nearest"}),
    "raster_task.spatial.nearest": (NEAREST_TARGET,{"spatial.nearest"}),
    "spatial.xarray_cubic": (CORE_CUBIC,{"spatial.xarray_min","spatial.xarray_median","spatial.regrid.nearest"}),
    "raster_task.spatial.xarray_cubic": (RASTER_CUBIC,{"raster_task.station.pykrige_ordinary","spatial.regrid.nearest","spatial.xarray_max"}),
}


def scoped_geometry_role(graph):
    edges=graph["nodes"]
    if (len(edges)==2 and graph["output"]==edges[1]["id"]
            and len(edges[0]["parents"])==1 and edges[0]["parents"][0].startswith("source:")
            and edges[1]["parents"]==[edges[0]["id"]]
            and (recipe:=_UPSTREAM.get(edges[1]["algorithm"])) and edges[0]["algorithm"] in recipe[1]):
        return recipe[0]
    return None


def scoped_raster_idw(graph):
    return scoped_geometry_role(graph)==ROLE


def bind_targets(graph, sources, resources):
    """Unique declared candidate only; there is no arbitrary nearest resource."""
    from .workflow_auto_ports import _linked, _variable_matches

    second=scoped_geometry_role(graph)
    declared=set(resources)&SECONDARY_GEOMETRIES
    if declared-({second} if second else set()):
        raise ValueError("Scoped staged resampling geometry is not admitted on this graph")
    if second is None:
        return ()
    a,b=graph["nodes"]
    roots=[item for item in sources if item["id"] in a["parents"]]
    if len(roots)!=1:
        return ()
    root,=roots
    found={}
    for role in ("target_grid",second):
        candidates=[
            item for item in sources if item["id"]!=root["id"] and item.get("resource_role")==role
            and item.get("ecodata_resource_provenance")=="geometry"
            and not item.get("protected") and not item.get("training_view")
            and _linked(item,roots) and _variable_matches(item,roots)
            and {"lat","lon"}<=set(item["field_profile"].get("dimensions",()))
        ]
        if len(candidates)==1:
            found[role]=candidates[0]["field_id"]
        elif len(candidates)>1 and role==second:
            raise ValueError(f"More than one checked {second} geometry matches; none was selected")
        elif role in resources:
            if role==second or resources.get(second):
                raise ValueError(f"Scoped resampling needs one independently declared {role} geometry")
            return ()
    if second not in found:
        return ()  # Existing ordinary behavior is unchanged.
    if "target_grid" not in found or any(resources.get(role,fid)!=fid for role,fid in found.items()):
        raise ValueError("Scoped resampling needs exactly two checked geometry declarations for different stages")
    if len(set(found.values()))!=2:
        raise ValueError("Resampling stages cannot share one scoped geometry declaration")
    added=tuple(dict(node=node["id"],role=role,field=found[role])
                for node,role in ((a,"target_grid"),(b,second)) if role not in resources)
    resources.update(found)
    return added
