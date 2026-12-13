"""Bind separately declared geometry to the reviewed live hourly raster edges."""
from ecodata.algorithms import live_temporal_geometry as live
from .workflow_pressure_minimum import root_for


def auto_bind(graph,sources,resources):
    from .workflow_auto_ports import _linked, _variable_matches

    from ecodata.algorithms import c10_native_raster_successors as c10

    from ecodata.algorithms import c11_spatial_hourly as c11
    from ecodata.algorithms import c12_native_daily_area as c12, c13_live_native_spatial as c13
    pairs=((c11.LINEAR,c11.RNEAR),(c11.NEAR,c11.RNEAR),(c11.RNEAR,c11.SN),
           *sorted((b,a) for a,b in c11.AREA_PAIRS),(c12.B,c12.A),(c13.LINEAR,c13.MED),(c13.SELECT,c13.RNEAR))
    for b,a in (*live.PAIRS.items(),(c10.RASTER,c10.LINEAR),*pairs):
        if (root:=root_for(graph,a,b)) is None:
            continue
        roots=tuple(x for x in sources if x["id"]==root)
        if not roots:
            return ()
        role="sample_points" if b==live.POINTS else "target_grid"
        candidates=[x for x in sources if x["id"]!=root and x.get("resource_role")==role
                    and x.get("ecodata_resource_provenance")=="geometry"
                    and not x.get("protected") and not x.get("training_view")
                    and _linked(x,roots) and _variable_matches(x,roots)]
        if len(candidates)>1:
            raise ValueError("Native-hourly spatial edge has multiple linked independent geometry candidates")
        if not candidates:
            return ()
        field=candidates[0]["field_id"]
        if role in resources and resources[role]!=field:
            raise ValueError("Requested geometry conflicts with the independently declared verified role")
        add=role not in resources
        resources[role]=field
        return (dict(node=graph["output"],role=role,field=field),) if add else ()
    return ()
