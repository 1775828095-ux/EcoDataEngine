"""Scope one expressly approved physical sign check, not signed Nano features."""
import numpy as np

from .galileo_projected_feature_lattice import DIMS, METHOD, VARIABLE
from .native_nearest_edk import _protected
from .raster_reconstruction_task import _utc_declared

METHODS = {"raster_task.nonnegative": ("negative_projection_count", ()),
           "constraint.series_nonnegative": ("clipped_values", ("time",))}
MARK = "verified_physical_terrain_slope_nonnegative_before_signed_features"


def scoped_result(context, parents, originals, result):
    """Only runtime has actual producer IDs and their numeric output."""
    if (context.variable != VARIABLE or context.model_constraints.get("nonnegative") is not True
            or result.algorithm_id != METHOD or len(parents) != 2
            or result.data.dataset.attrs.get("official_groups") != "SRTM"):
        return result
    matches = [i for i, p in enumerate(parents) if p.get("algorithm") in METHODS]
    if len(matches) != 1:
        return result
    i = matches[0]
    report = parents[i].get("report") or {}
    field_count, time = METHODS[parents[i]["algorithm"]]
    changed = report.get(field_count)
    if type(changed) is not int or changed <= 0:
        return result
    out = context.sources[i].dataset
    peer = context.sources[1-i].dataset
    native = [bundle.dataset for bundle in originals if "slope" in bundle.dataset]
    if len(native) != 1:
        return result
    src = native[0]
    name="slope"
    if (src.attrs.get("workflow_field_name") != name or out.attrs.get("workflow_field_name") != name
            or "slope" not in out or "elevation" not in peer or "slope" in peer
            or not src.attrs.get("source_id") or src.attrs.get("source_id") != out.attrs.get("source_id")
            or not src.attrs.get("workflow_member_token")
            or any(ds.attrs.get("workflow_member_token") != src.attrs["workflow_member_token"] for ds in (out,peer))):
        return result
    if any(not _plane(ds, variable, unit, physical, time)
           for ds, variable, unit, physical in ((src,name,"degree","terrain_slope_angle"),
                                                 (out,name,"degree","terrain_slope_angle"),
                                                 (peer,"elevation","m","surface_altitude"))):
        return result
    if any(not np.array_equal(src[k], ds[k]) for ds in (out,peer) for k in ("time","lat","lon")):
        return result
    before, after = src.slope.values, out.slope.values
    if (np.count_nonzero(before < 0) != changed or bool((after > 90.).any())
            or not np.array_equal(after, np.maximum(before,0.))):
        return result
    result.data.dataset.attrs[MARK] = changed
    return result


def _plane(ds, variable, unit, physical, time):
    f = ds[variable]
    clock = ds.coords.get("time")
    return (ds.attrs.get("crs") == "EPSG:4326" and ds.attrs.get("source_role") == "model_estimate"
            and f.dims == (*time,"lat","lon") and 0 < f.size <= 65536 and f.dtype.kind in "fiu"
            and f.attrs.get("units") == unit and f.attrs.get("physical_variable") == physical
            and f.attrs.get("data_kind") == "continuous"
            and f.attrs.get("spatial_semantics") == "grid_estimate"
            and f.attrs.get("source_role","model_estimate") == "model_estimate"
            and f.attrs.get("temporal_semantics") == "instantaneous"
            and clock is not None and clock.dims == time and clock.size == 1 and clock.dtype.kind == "M"
            and not np.isnat(clock.values).any() and not clock.attrs.get("bounds") and "time_bounds" not in ds and _utc_declared(ds, f)
            and not _protected(ds.attrs,f.attrs,clock.attrs)
            and np.isfinite(f.values).all())


def quality_scope(dataset, graph, terminal, variable):
    """No waiver for fabricated/standalone features, or for a physical sink."""
    if variable != VARIABLE or terminal.get("algorithm") != METHOD or len(graph["nodes"]) != 2:
        return None
    nodes = {node["id"]: node for node in graph["nodes"]}
    linked = [nodes[key] for key in terminal["parents"] if key in nodes]
    if (len(linked) != 1 or linked[0]["algorithm"] not in METHODS or len(terminal["parents"]) != 2
            or not all(key.startswith("source:") for key in linked[0]["parents"])):
        return None
    field = dataset.get(VARIABLE)
    count = dataset.attrs.get(MARK)
    if (type(count) is not int or count <= 0 or field is None or field.dims != DIMS
            or field.sizes["embedding"] != 128 or field.attrs.get("units") != "1"
            or field.attrs.get("physical_variable") or dataset.attrs.get("algorithm") != METHOD
            or dataset.attrs.get("processing_stage") != "feature_extraction"
            or dataset.attrs.get("official_groups") != "SRTM" or not np.isfinite(field.values).all()):
        return None
    return dict(variable="slope", original_changed_centres=count, raw_physical_nonnegative=True,
                nano_embedding_sign_not_physical=True)
