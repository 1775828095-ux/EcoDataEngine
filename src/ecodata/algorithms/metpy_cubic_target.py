"""Exact live measured MetPy → new cubic model centres, not areal measurements."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from .dag import DAGError
from .metpy_centre_handoff import _axes, _checked_clock, _geometry
from .raster_idw_target import _METPY, refuse_saved_metpy, verified_metpy_fit

CONSUMER = "raster_task.spatial.xarray_cubic"
ROLE = "raster_cubic_target_grid"
_LABEL = "Scoped MetPy-to-raster cubic"


def bind(context, parent):
    approved = context.parameters.get(ROLE)
    if parent.get("algorithm") != _METPY:
        if approved is not None:
            refuse_saved_metpy(context, label=_LABEL)
        return context, None
    if approved is None:
        raise SchemaError(f"{_LABEL} requires its own independent terminal geometry role")
    ds, field, stage = verified_metpy_fit(context, parent, approved, label=_LABEL)
    first, final = _geometry(stage, "Original MetPy target"), _geometry(approved, "Terminal cubic target")
    if context.auxiliaries or context.parameters.get("paired_target"):
        raise SchemaError(f"{_LABEL} only uses its original measured fit on A and modeled centres on B")
    for geometry in first, final:
        _checked_clock(geometry,field)
    source, destination = _axes(ds), _axes(final)
    if (min(map(len, source)) < 4
            or any(q[0] < s[0] or q[-1] > s[-1] for s,q in zip(source,destination))):
        raise SchemaError(f"{_LABEL} needs four real source samples per axis and cannot extrapolate outside actual upstream support")
    if all(np.array_equal(s,q) for s,q in zip(source,destination)):
        reason="Scoped MetPy-to-raster cubic already has the exact requested centres; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
            no_operation=dict(reason=reason,status="SKIPPED_NO_NEW_INFORMATION",executed=False,
                              reason_code="FINITE_METPY_ON_EXACT_CUBIC_TARGET",preserved_source_index=0)))
    clean = final.drop_vars("time") if "time" in final.coords else final
    return replace(context, observations=None, parameters={**context.parameters,ROLE:clean}), (destination,field.time.values)


def finish(context, result, proof):
    if proof is None:
        return result
    (lat,lon),clock = proof
    ds = result.data.dataset
    output = ds[context.variable]
    if (output.dims!=("lat","lon") or not np.array_equal(output.lat,lat) or not np.array_equal(output.lon,lon)
            or "time" not in output.coords or output.time.ndim or output.time.values!=clock
            or not np.isfinite(output).all() or result.report.get("boundary_extended_pixels")!=0):
        raise SchemaError(f"{_LABEL} must preserve actual UTC and fill only the approved in-domain centres")
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
               spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    ds.attrs.update(attrs)
    output.attrs.update(attrs)
    return replace(result,report={**result.report,"live_original_measured_metpy_fit_parent":True,
        "raw_measured_fit_shared_with_cubic":False,"verified_independent_cubic_target":True,
        "destination_area_statistic_verified":False})
