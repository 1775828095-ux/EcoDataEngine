"""Small exact desktop previews for two verified pressure/hourly geometric routes."""
import numpy as np
import xarray as xr

from ecodata.algorithms import hourly_min_nearest
from ecodata.algorithms.native_nearest_edk import _PROTECTED, _ROLE_LABELS
from . import sampling_plan
from .scan import local_member
from .workflow_resources import reject_protected


def root_for(graph, a, b):
    nodes=graph["nodes"]
    if (len(nodes)==2 and [item["algorithm"] for item in nodes]==[a,b]
            and graph["output"]==nodes[-1]["id"] and len(nodes[0]["parents"])==1
            and nodes[0]["parents"][0].startswith("source:")
            and nodes[1]["parents"]==[nodes[0]["id"]]):
        return nodes[0]["parents"][0]
    return None


def bind_min_target(graph,sources,resources):
    from .workflow_auto_ports import _linked, _variable_matches

    source=root_for(graph,hourly_min_nearest.A,hourly_min_nearest.B)
    if source is None:
        return ()
    roots=tuple(src for src in sources if src["id"]==source)
    candidates=[x for x in sources if x["id"]!=source and x.get("resource_role")=="target_grid"
                and x.get("ecodata_resource_provenance")=="geometry" and not x.get("protected") and not x.get("training_view")
                and {"lat","lon"}<=set(x["field_profile"].get("dimensions", ()))
                and _linked(x,roots) and _variable_matches(x,roots)]
    if (len(candidates)!=1 or resources.get("target_grid",candidates[0]["field_id"] if candidates else None)
            !=candidates[0]["field_id"]):
        raise ValueError("Fixed hourly bin minimum needs one uniquely linked and independently declared target-grid geometry")
    field=candidates[0]["field_id"]
    added=(dict(node=graph["nodes"][0]["id"],role="target_grid",field=field),) if "target_grid" not in resources else ()
    resources["target_grid"]=field
    return added


def read_pressure_trial(row,field,stack,subset):
    """Read a bounded one-UTC profile snapshot, not strided height samples."""
    if (row["format"] not in {"NetCDF","HDF5","HDF5-NetCDF"}
            or (row["ref"][1] or row.get("containers")) and not sampling_plan.member_available(row)):
        raise ValueError("Selected pressure requires a checked seekable NetCDF model field")
    ds=stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)),cache=False))
    name=field["name"]
    value=ds[name]
    if ("time" not in value.coords or value.time.ndim or value.ndim!=3
            or not {"lat","lon"}<=set(value.dims) or value.size>131072):
        raise ValueError("Selected MetPy pressure needs one original bounded UTC pressure snapshot")
    for label in _ROLE_LABELS:
        if label in ds and label!=name:
            roles=ds[label]
            if roles.size>131072 or np.isin(np.char.lower(np.char.strip(roles.values.astype(str))),list(_PROTECTED)).any():
                raise ValueError("Protected rows are excluded before pressure numerical loading")
    reject_protected(ds[[name]])
    return subset(ds,field,{}).load()
