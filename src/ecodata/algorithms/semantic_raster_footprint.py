"""Keep only real unchanged native cell geometry through time-only operators."""
import numpy as np

KEY = "_live_semantic_native_cell_bounds"
TOKEN = object()


def copy_bounds(source, output, variable):
    from .raster_reconstruction_task import _utc_declared, grid_edges

    before, after = source[variable], output[variable]
    if (before.dims != ("time", "lat", "lon") or set(after.dims) != set(before.dims)
            or source.attrs.get("crs") != "EPSG:4326" or output.attrs.get("crs") != "EPSG:4326"
            or before.attrs.get("temporal_semantics") not in {"mean", "interval_mean"}
            or after.attrs.get("temporal_semantics") != before.attrs.get("temporal_semantics")
            or not _utc_declared(source, before) or not _utc_declared(output, after)
            or not all(np.array_equal(source[axis].values, output[axis].values) for axis in ("lat", "lon"))):
        return output, False
    checked = {}
    for axis in ("lat","lon"):
        key = source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not key or key not in source:
            return output, False
        bounds = source[key]
        if (bounds.ndim != 2 or bounds.dims[0] != axis or bounds.shape != (source.sizes[axis], 2)
                or bounds.dtype.kind not in "fiu"):
            return output, False
        try:
            checked_edges = grid_edges(source, axis)
        except (ValueError, KeyError, TypeError):
            return output, False
        if ((axis == "lat" and np.max(np.abs(checked_edges)) > 90)
                or (axis == "lon" and checked_edges[-1] - checked_edges[0] > 360)):
            return output, False
        if key in output and not bounds.equals(output[key]):
            return output, False
        if output.sizes.get(bounds.dims[1], 2) != 2:
            return output, False
        # CF endpoints are positional. Do not reindex them against unrelated
        # auxiliary labels on the output's new temporal-bounds dimension.
        checked[key] = bounds.variable
    result = output.assign(checked)
    for axis in ("lat", "lon"):
        result[axis].encoding.pop("bounds", None)
        result[axis].attrs["bounds"] = source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
    return result, True


def copy_after_live_semantic(context, output):
    if context.parameters.get(KEY) is not TOKEN:
        return output, {}
    result, checked = copy_bounds(context.sources[0].dataset, output, context.variable)
    if not checked:
        raise ValueError("Exact temporal selection cannot retain the actual semantic product's cell footprint")
    return result, {"unchanged_verified_native_cell_bounds": True}



def copy_after_original_bounded_nearest(context, output):
    """Original bounded cell means may keep their actual unchanged footprint."""
    from ecodata.spatial.regridding import uses_unverified_centre_support

    bundle=context.sources[0]
    source=bundle.dataset
    field=source[context.variable]
    role=source.attrs.get("source_role")
    if (bundle.history or not source.attrs.get("source_id")
            or role not in {"simulation","forecast","model","measured","observation"}
            or source.attrs.get("processing_stage") in {"spatial_regridded","fused","downscaled"}
            or field.attrs.get("spatial_semantics")!="cell_mean"
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or field.attrs.get("recovery_mask") or "grid_gap_recovered" in source
            or uses_unverified_centre_support(source,context.variable)):
        return output,{}
    result, retained=copy_bounds(source,output,context.variable)
    return result,({"unchanged_verified_original_bounded_nearest_cell_geometry":True} if retained else {})
