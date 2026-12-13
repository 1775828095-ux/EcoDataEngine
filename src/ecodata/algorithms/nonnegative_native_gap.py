"""A verified particulate sign projection may leave original holes for linear repair."""
import numpy as np

KEY = "_verified_single_hour_particulate_linear_repair"


def checked(context, *, projected=False):
    if projected:
        if len(context.sources)!=1:
            return None
        bundle=context.sources[0]
        event=bundle.history[-1] if bundle.history else None
        if (event is None or event.method!="raster_task.nonnegative"
                or event.parameters.get("verified_native_single_hour_particulate_projection") is not True):
            return None
    elif context.parameters.get(KEY) is not True:
        return None
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared, grid_edges
    from ecodata.engines.units import UnitEngine

    if len(context.sources) != 1 or context.semantic_type != "continuous":
        raise ValueError("A native particulate projection needs one continuous model grid")
    source = context.sources[0].dataset
    field = source[context.variable]
    if context.model_constraints.get("nonnegative") is not True:
        raise ValueError("Timed raster clipping needs an explicitly nonnegative physical quantity")
    if (not isolated_interior_grid_gaps(source, context.variable) or field.sizes["time"] != 1
            or source.attrs.get("crs") != "EPSG:4326"
            or source.attrs.get("source_role") not in ({"model_estimate"} if projected else {"simulation", "forecast"})
            or field.attrs.get("physical_variable") != "mass_concentration_of_pm2p5_ambient_aerosol_in_air"
            or field.attrs.get("temporal_semantics") != "interval_mean"
            or not UnitEngine().equivalent(field.attrs.get("units"), context.model_constraints.get("unit"))
            or field.attrs.get("spatial_semantics") not in {"cell_mean", "grid_estimate"}
            or set(field.coords) != {"time", "lat", "lon"}):
        raise ValueError("A native particulate projection needs an original model PM2.5 grid with only isolated actual holes")
    clock = source.time
    bounds = clock.attrs.get("bounds") or clock.encoding.get("bounds")
    edge = source.get(bounds)
    if (clock.dtype.kind != "M" or not _utc_declared(source, field) or np.isnat(clock.values).any()
            or edge is None or edge.dims[:1] != ("time",) or edge.shape != (1, 2) or edge.dtype.kind != "M"
            or np.isnat(edge.values).any() or edge.values[0, 1]-edge.values[0, 0] != np.timedelta64(1,"h")
            or not edge.values[0, 0] <= clock.values[0] <= edge.values[0, 1]):
        raise ValueError("A native particulate projection needs one actual declared UTC hourly mean interval")
    checked_names = {bounds, context.variable}
    for axis, requested in (("lat", context.target_lat), ("lon", context.target_lon)):
        label = source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not label or label not in source or (requested is not None and not np.array_equal(source[axis], requested)):
            raise ValueError("A native particulate projection must keep its original model cell footprint")
        grid_edges(source, axis)
        checked_names.add(label)
    if set(source.data_vars) != checked_names or any(key in field.attrs for key in
            ("ancillary_variables", "uncertainty_variable", "recovery_mask")):
        raise ValueError("A native particulate projection cannot certify unreviewed ancillary values after clipping")
    if projected and (bool((field<0).any()) or np.isinf(field.values).any()
                      or event.parameters.get("original_unfilled_cells")!=int(field.isnull().sum())
                      or field.attrs.get("source_role")!="model_estimate"):
        raise ValueError("The executed PM2.5 projection must preserve the actual original gaps and leave no negative donors")
    return source
