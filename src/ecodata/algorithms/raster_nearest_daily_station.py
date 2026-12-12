"""Retain a true 24-hour model raster clock through nearest centre remapping."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.algorithms.station_series import _as_crs, _daily_units, _not_protected, _regular_times, _target_in_crs
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.engines.units import normalize_unit
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT


def daily_station_nearest_plan(context):
    """Only the located model-rainfall route; ordinary raster scope is unchanged."""
    target = context.parameters.get("verified_station_target")
    if len(context.sources) != 1 or not target or context.semantic_type != "continuous":
        return None
    ds = context.sources[0].dataset
    field = ds.get(context.variable)
    if (field is None or field.dims != ("time", "lat", "lon") or field.sizes["time"] < 2
            or field.attrs.get("physical_variable") != "precipitation_amount"
            or field.attrs.get("temporal_semantics") not in {"accumulation", "interval_total"}
            or normalize_unit(field.attrs.get("units")) != "mm"
            or field.attrs.get("spatial_semantics") not in {"grid_estimate", "cell_mean"}):
        return None
    if not isinstance(target, dict):
        raise SchemaError("Nearest daily station remapping requires verified independent station geometry")
    _not_protected(ds, field)
    role = {"model_estimate", "simulation", "forecast"}
    if (ds.attrs.get("crs") != "EPSG:4326" or not ds.attrs.get("source_id")
            or not target.get("source_id") or target["source_id"] == ds.attrs["source_id"]
            or ds.attrs.get("source_role") not in role
            or field.attrs.get("source_role", ds.attrs["source_role"]) not in role):
        raise SchemaError("Nearest daily station modelling needs independent surveyed geometry and an identified WGS84 estimated raster")
    if (any(ds.attrs.get(key) for key in ("calibration_signature", "bias_adjustment_applied", "fusion_method"))
            or any(name in ds for name in (context.variable+"__recovered", "grid_gap_recovered"))
            or field.attrs.get("recovery_mask")):
        raise SchemaError("Nearest daily station remapping requires original model amounts, not previously repaired or adjusted values")
    site = _target_in_crs(target, _as_crs(ds.attrs["crs"]))
    geometry = []
    for axis, requested, loc in zip(("lat", "lon"), (context.target_lat, context.target_lon), site):
        old, new = field[axis], np.asarray(requested, dtype=float)
        if (old.dims != (axis,) or old.size < 2 or new.ndim != 1 or new.size < 2
                or not np.isfinite(old.values).all() or not np.isfinite(new).all()
                or not np.all(np.diff(old.values) > 0) or not np.all(np.diff(new) > 0)
                or not old.values[0] <= new[0] <= loc <= new[-1] <= old.values[-1]):
            raise SchemaError("Nearest daily station remapping needs actual in-domain rectilinear target geometry around the verified station")
        geometry.append(new)
    if all(np.array_equal(ds[k], x) for k, x in zip(("lat", "lon"), geometry)):
        raise SchemaError("Nearest daily station remapping does not repeat exactly the same raster geometry")
    dates = _regular_times(ds, field, np.timedelta64(1, "D"))
    bounds, _, _, _ = _daily_units(ds, field, field.attrs["units"], dates)
    seen = np.ones(len(dates), dtype=bool)
    for i in range(len(dates)):
        plane = field.isel(time=i).values
        finite = np.isfinite(plane)
        if not finite.any() and np.isnan(plane).all():
            seen[i] = False
        elif not finite.all() or np.any(plane < 0):
            raise SchemaError("Nearest daily station remapping needs complete nonnegative source planes or wholly missing days, not partial/invalid frames")
    if not seen[0] or not seen[-1] or np.count_nonzero(seen) < 2:
        raise SchemaError("Nearest daily station remapping cannot extrapolate a missing opening or closing day")
    return bounds, tuple(geometry), seen


def run_daily_station_nearest(context, plan, single_raster, algorithm, *, centre_method=None):
    """Reuse the approved 2D interpolator independently at each actual UTC bin."""
    bounds, (y, x), seen = plan
    source = context.sources[0]
    ds = source.dataset
    v = context.variable
    output = np.full((len(seen), len(y), len(x)), np.nan)
    constant_frames = 0
    for i in np.flatnonzero(seen):
        plane = ds.isel(time=int(i), drop=False)
        observed = plane[v].values
        if centre_method == "station.pykrige_ordinary" and np.all(observed == observed.flat[0]):
            # A mathematically constant, complete retained native plane
            # needs no variogram fit; only inside its already checked domain.
            output[i].fill(observed.flat[0])
            constant_frames += 1
            continue
        local = replace(context, sources=(EcoDataBundle(plane, source.history),))
        frame = single_raster(local)
        if centre_method in {"station.metpy_linear","station.pykrige_ordinary","fusion.idw","spatial.xarray_cubic","spatial.bilinear"} and frame.report.get("boundary_extended_pixels") != 0:
            raise SchemaError("Bounded daily centre interpolation requires actual in-domain native support at every target centre")
        temporary = frame.data.dataset[v]
        if (temporary.dims != ("lat", "lon") or not np.array_equal(temporary.lat, y)
                or not np.array_equal(temporary.lon, x) or not np.isfinite(temporary.values).all()):
            raise SchemaError("Daily nearest must return finite values on the approved target of every available native interval")
        if centre_method in {"station.pykrige_ordinary","raster_task.pchip","spatial.xarray_cubic","spatial.bilinear"} and np.any(temporary.values < 0.):
            operation = {"station.pykrige_ordinary": "ordinary Kriging", "raster_task.pchip": "PCHIP",
                         "spatial.xarray_cubic": "cubic spatial interpolation",
                         "spatial.bilinear": "bilinear spatial interpolation"}[centre_method]
            raise SchemaError(f"Daily {operation} predicted negative rainfall; no silent clamping or fallback")
        output[i] = temporary.values
    if centre_method == "station.pykrige_ordinary" and constant_frames == int(np.count_nonzero(seen)):
        raise SchemaError("Bounded daily ordinary Kriging needs at least one nonconstant original plane for a meaningful Kriging fit")
    basis = {"station.metpy_linear":"within-hull linear interpolation of original source centres",
             "station.pykrige_ordinary":"ordinary Kriging of original model centre proxies",
             "fusion.idw":"inverse-distance interpolation of original model centre proxies",
             "raster_task.pchip":"in-domain shape-preserving PCHIP on original model centres",
             "spatial.bilinear":"in-domain bilinear interpolation of original model centres",
             "spatial.xarray_cubic":"in-domain cubic spatial interpolation of original model centres"}.get(
                 centre_method,"nearest source centre")
    support = dict(spatial_semantics="grid_estimate", spatial_support_basis=basis+"; not destination areal rainfall",
                   source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                   areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    attrs = {**ds[v].attrs, **support, "physical_definition": "Modeled precipitation depth for each native 24-hour UTC interval"}
    # Sampling centres does not validate or carry the input uncertainty model.
    for key in ("ancillary_variables", "uncertainty_variable", "uncertainty_kind"):
        attrs.pop(key, None)
    out = xr.Dataset({v: (("time", "lat", "lon"), output, attrs)},
            coords={"time": ds.time, "lat": y, "lon": x}, attrs=dict(ds.attrs, **support))
    out[bounds] = ds[bounds]
    out.time.attrs["bounds"] = bounds
    evidence = dict(actual_utc_interval_hours=24, actual_native_UTC_bins_unchanged=True,
                    actual_spatial_frames_computed=int(np.count_nonzero(seen))-constant_frames,
                    fully_known_constant_frames_retained=constant_frames, unknown_model_days_preserved=int(np.count_nonzero(~seen)),
                    destination_areal_support_verified=False, reference_used=False, source_role="model_estimate")
    from .calendar_modeled_points import RASTER, attest_daily_raster

    if scope:=attest_daily_raster(context,out,algorithm,plan):
        evidence[RASTER]=scope
    record = TransformRecord(algorithm, evidence, ds[v].size, out[v].size)
    return AlgorithmResult(EcoDataBundle(out, source.history+(record,)), algorithm, evidence)
