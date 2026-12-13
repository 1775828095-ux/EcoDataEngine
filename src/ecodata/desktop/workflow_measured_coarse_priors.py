"""Bind approved geometry and original measured anchors for the exact raster→area graph."""
from ecodata.algorithms.live_raster_measured_coarse import B, PRODUCERS


def bind(graph,sources,resources,linked,variable_matches):
    if len(graph["nodes"])!=2:
        return ()
    nodes={n["id"]:n for n in graph["nodes"]}
    consumer=nodes.get(graph["output"],{})
    parent=consumer.get("parents",())
    if consumer.get("algorithm")!=B or len(parent)!=1:
        return ()
    upstream=nodes.get(parent[0],{})
    parents=upstream.get("parents",())
    if upstream.get("algorithm") not in PRODUCERS or len(parents)!=1:
        return ()
    root=next((s for s in sources if s["id"]==parents[0]),None)
    if root is None or root.get("protected"):
        return ()
    provenance={"target_grid":{"geometry"},"coarse_reference":{"measured","observation","original_measurement"}}
    additions={}
    potential={}
    for role,roles in provenance.items():
        candidates=[item for item in sources if item is not root and not item.get("protected")
            and not item.get("training_view") and item.get("resource_role")==role
            and str(item.get("ecodata_resource_provenance","")).strip().casefold() in roles
            and linked(item,(root,)) and variable_matches(item,(root,))
            and (role!="coarse_reference" or (item.get("field_profile") or {}).get("spatial_semantics")=="cell_mean")]
        if role in resources:
            # Leave explicit selections intact; the executing area check verifies them.
            potential[role]=resources[role]
        elif len(candidates)==1:
            additions[role]=potential[role]=candidates[0]["field_id"]
        elif len(candidates)>1:
            raise ValueError("Measured coarse projection has multiple linked "+role+" resources; none auto-selected")
    if len(potential)!=2:
        return ()
    if len(set(potential.values())|{root["field_id"]})!=3:
        raise ValueError("Measured area projection cannot reuse one file field as model, geometry or coarse observation")
    resources.update(additions)
    return tuple(dict(node=consumer["id"],role=role,field=value) for role,value in additions.items())


def read_development_snapshot(row,field,stack,*,limit):
    """Keep an explicitly development-only small area; do not use a strided pixel sample."""
    import numpy as np
    import xarray as xr
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared
    from .scan import local_member
    from .sampling_plan import member_available
    from .workflow_inputs import _subset
    from .workflow_resources import reject_protected

    if (row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"}
            or (row["ref"][1] or row.get("containers")) and not member_available(row)):
        raise ValueError("Measured coarse workflow needs a seekable original development NetCDF snapshot")
    raw=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    f=raw[field["name"]]
    safe={"train","training","development"}
    declared={str(meta.get("split","")).strip().casefold() for meta in (raw.attrs,f.attrs)}-{""}
    from ecodata.algorithms.native_nearest_edk import _ROLE_LABELS
    if (not declared or not declared<=safe or any(k in raw.variables for k in (*_ROLE_LABELS,"dataset_split","protected"))
            or f.dims!=("lat","lon") or min(f.shape)<2 or f.size>limit
            or "time" not in f.coords or f.time.ndim or f.time.dtype.kind!="M" or np.isnat(f.time.values)
            or not _utc_declared(raw,f)):
        raise ValueError("Coarse workflow cannot fill missing area from sparse samples: use an intact bounded UTC development snapshot, separate from evaluation")
    reject_protected(raw[[field["name"]]])
    return _subset(raw,field,{}).load()
