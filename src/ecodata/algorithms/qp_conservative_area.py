"""Registered exact native-area QP→conservative; no centre-point relabelling."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .detail_qp_area import KEY as AREA_PLAN
from .native_nearest_edk import _identity, _protected
from .qp_original_for_selected_joint import prepare_original_area
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights

A = "downscale.qp"
B = "spatial.conservative"
ROLE = "conservative_area_target_grid"
PRODUCER = "_executor_native_area_qp_before_conservative"
CONSUMER = "_executor_conservative_after_native_area_qp"


def compiled(records, sink, context):
    downstream = records[sink]
    if (len(records) == 3 and context.parameters.get(ROLE) is not None
            and downstream["operation"] in {B,"spatial.regrid.conservative"} and len(downstream["parents"]) == 1):
        key, = downstream["parents"]
        original = records[key]
        if (original["operation"] == A and len(original["parents"]) == 1
                and records[original["parents"][0]]["operation"] == "source"):
            return key, sink
    return None, None


def prepare(context):
    prepared, _ = prepare_original_area(context, label="QP before bounded conservative remapping")
    if not prepared.parameters.get(AREA_PLAN):
        raise SchemaError("Conservative remapping requires a verified spherical QP area operator")
    return prepared


def geometry(context):
    if context.parameters.get(CONSUMER) is not True:
        return None
    native_bundle, = context.sources
    native = native_bundle.dataset
    field = native.get(context.variable)
    target = context.parameters.get(ROLE)
    refinement = context.parameters.get("target_grid")
    stations = context.observations
    previous = native_bundle.history[-1] if native_bundle.history else None
    origins = {_identity(x) for x in (native, refinement, stations) if x is not None}
    if (not isinstance(refinement, xr.Dataset) or not isinstance(target, xr.Dataset) or len(origins) != 3
            or not _identity(target) or _identity(target) in origins
            or _protected(target.attrs) or set(target.coords) not in ({"lat","lon"}, {"lat","lon","time"})
            or target.attrs.get("crs") != "EPSG:4326"):
        raise SchemaError("Conservative QP requires a separately identified geometry-only WGS84 destination")
    if (field is None or field.dims != ("time","lat","lon") or not field.size or field.size > 131072
            or previous is None or not previous.method.startswith("downscale.")
            or previous.parameters.get("solver") != "OSQP" or set(previous.parameters.get("solver_statuses",())) != {"optimal"}
            or native.attrs.get("coarse_consistency_operator") != "verified_spherical_cell_area"
            or not 0 <= native.attrs.get("coarse_consistency_max_abs_error", np.inf) <= 1e-5
            or _protected(native.attrs,field.attrs) or native.attrs.get("crs") != "EPSG:4326"
            or field.attrs.get("source_role") != "model_estimate" or field.attrs.get("spatial_semantics") != "cell_mean"
            or field.attrs.get("temporal_semantics") != "instantaneous" or not _utc_declared(native,field)
            or field.time.dtype.kind != "M" or np.isnat(field.time.values).any()
            or not np.all(field.time.values[1:] > field.time.values[:-1])
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds") or "time_bounds" in native
            or uses_unverified_centre_support(native,context.variable) or not np.isfinite(field.values).all()):
        raise SchemaError("Conservative QP requires live converged real spherical native model areas at verified UTC")
    if "time" in target.coords and (target.time.dims != ("time",) or target.time.dtype.kind != "M"
            or not _utc_declared(target,target.time) or not np.array_equal(target.time,field.time)):
        raise SchemaError("Conservative QP destination epochs differ from the actual upstream UTC")
    names, weights, changed = {}, [], False
    cells = 1
    for axis in ("lat","lon"):
        for ds in (native, refinement, target):
            if (axis not in ds.coords or ds[axis].dims != (axis,) or ds[axis].size < 2
                    or not (label:=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds"))
                    or label not in ds or ds[label].dims[0] != axis):
                raise SchemaError("Conservative QP requires actual bounded source, refinement and destination cells")
        old, fine, out = (grid_edges(d,axis) for d in (native,refinement,target))
        if not np.array_equal(old,fine) or not np.array_equal(native[axis],refinement[axis]):
            raise SchemaError("Conservative QP upstream cells differ from the verified refinement")
        names[axis]=target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
        changed |= not np.array_equal(old,out)
        weights.append(overlap_weights(old,out,latitude=axis=="lat"))
        cells*=target.sizes[axis]
    if not changed:
        raise SchemaError("Conservative QP destination preserves the exact same cells; no new information")
    if (len(set(names.values())) != 2 or set(target.data_vars) != set(names.values())
            or cells*field.sizes["time"] > 131072):
        raise SchemaError("Conservative QP destination must have distinct bounded geometry, never replacement values")
    return native,target,names,tuple(weights)


def finish(context,spec,proof,started):
    from .detail_native_conservative import finish as area_finish

    result = area_finish(context,spec,proof,started)
    ds = result.data.dataset
    # The outgoing geometry is B's, not the exact solver grid. Preserve its
    # new bounded cells without repeating the upstream QP certification claim.
    ds.attrs.update(processing_stage="spatial_regridded",spatial_regridding_method="conservative")
    ds.attrs.pop("downscaling_method",None)
    for attrs in (ds.attrs,ds[context.variable].attrs):
        attrs.pop("coarse_consistency_operator",None)
        attrs.pop("coarse_consistency_max_abs_error",None)
    return replace(result,report={**result.report,"upstream_live_spherical_qp":True,
                                  "original_coarse_values_reused_as_predictor":False})


def reject_unverified_qp(context):
    """Legacy equal-count closure is not a geographic proof of child areas."""
    for bundle in context.sources:
        ds = bundle.dataset
        current = bundle.history[-1] if bundle.history else None
        inferred = (current is not None and current.method.startswith("downscale.")
                    or ds.attrs.get("processing_stage") == "constrained_downscaled" and ds.attrs.get("downscaling_method"))
        if inferred and ds.attrs.get("coarse_consistency_operator") != "verified_spherical_cell_area":
            raise SchemaError("Legacy equal-count QP has no verified spherical cell areas for a conservative remap")
