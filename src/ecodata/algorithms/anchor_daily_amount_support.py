"""Visible-anchor modeling with two actual independently declared UTC daily inputs."""
import numpy as np
import pandas as pd

from ecodata.algorithms.station_series import _not_protected, _utc
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.engines.units import normalize_unit


def _daily_clock(ds, field):
    _not_protected(ds, field)
    _utc(ds, field)
    t = pd.DatetimeIndex(ds.time.values)
    key = ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
    bounds = ds.get(key) if key else None
    if (ds.time.dims != ("time",) or ds.time.dtype.kind != "M" or t.hasnans
            or not t.is_unique or not t.is_monotonic_increasing or bounds is None
            or bounds.shape != (len(t), 2) or bounds.dims[0] != "time" or bounds.dtype.kind != "M"):
        raise ValueError("Visible daily precipitation anchors require real explicit UTC daily time_bounds")
    edges = bounds.values
    orientation = [j for j in (0, 1) if np.array_equal(t.values, edges[:, j])]
    if (np.isnat(edges).any() or not np.all(edges[:, 1] - edges[:, 0] == np.timedelta64(1, "D"))
            or np.any(edges[:-1, 1] > edges[1:, 0]) or len(orientation) != 1):
        raise ValueError("Visible daily precipitation needs nonoverlapping true 24-hour intervals and consistent label orientation")
    return t, edges, orientation[0]


def daily_plan(context, targets):
    """A declared precipitation total cannot fall through to instantaneous interpolation."""
    d = [item.dataset for item in context.sources]
    v = context.variable
    fields = [x[v] for x in d]
    rain = {"precipitation_amount", "rainfall_amount"}
    amount = {"accumulation", "interval_total", "total"}
    if not any(x.attrs.get("physical_variable") in rain
               and x.attrs.get("temporal_semantics") in amount for x in fields):
        return None
    if (not context.parameters.get("verified_station_target") or any(
            x.attrs.get("physical_variable") not in rain or x.attrs.get("temporal_semantics") not in amount
            or normalize_unit(x.attrs.get("units")) != "mm"
            or x.attrs.get("spatial_semantics") not in {"grid_estimate", "cell_mean"}
            or np.isinf(x.values).any() or np.any(x.values[np.isfinite(x.values)] < 0) for x in fields)
            or len({x.attrs.get("physical_variable") for x in fields}) != 1):
        raise ValueError("Visible daily rainfall needs a verified station task and two original grids of nonnegative accumulated depth in mm")
    role = {"model_estimate", "simulation", "forecast"}
    if (any(ds.attrs.get("crs") != "EPSG:4326" or ds.attrs.get("source_role") not in role or not ds.attrs.get("source_id")
            or field.attrs.get("source_role", ds.attrs.get("source_role")) not in role for ds, field in zip(d, fields))
            or d[0].attrs["source_id"] == d[1].attrs["source_id"]):
        raise ValueError("Visible daily rainfall needs distinct identified WGS84 estimated grids, not original measured station values")
    for ds, field in zip(d, fields):
        markers = {field.attrs.get("recovery_mask"), v+"__recovered", "grid_gap_recovered"} - {None, ""}
        if (any(ds.attrs.get(key) for key in ("calibration_signature", "bias_adjustment_applied", "fusion_method"))
                or field.attrs.get("recovery_mask") not in (None, "") and field.attrs["recovery_mask"] not in ds
                or any(name in ds and bool(ds[name].any()) for name in markers)):
            raise ValueError("Visible daily rainfall anchors must use unmodified model inputs, not previously corrected values or prior gap estimates")
    i = context.parameters["fine_index"]
    f, fine = d[i], fields[i]
    c, coarse = d[1-i], fields[1-i]
    if not np.isfinite(fine).all():
        raise ValueError("Visible daily rainfall residuals need actual finite native fine anchors, not filled or unobserved anchors")
    ft, fb, fo = _daily_clock(f, fine)
    ct, cb, co = _daily_clock(c, coarse)
    tt = pd.DatetimeIndex(targets)
    where, anchors = ct.get_indexer(tt), ct.get_indexer(ft)
    if (len(tt) < 2 or len(ft) < 2 or tt.hasnans or tt.tz is not None or not tt.is_unique
            or not tt.is_monotonic_increasing or fo != co or np.any(where < 0) or np.any(anchors < 0)
            or not np.array_equal(fb, cb[anchors])
            or tt[0] < ft[0] or tt[-1] > ft[-1] or not np.array_equal(cb[where][:-1, 1], cb[where][1:, 0])
            or not bool(np.isfinite(coarse.isel(time=anchors)).all())):
        raise ValueError("Coarse native coverage must match every actual 24-hour target and fine residual anchor; no moved or extrapolated daily intervals")
    for name, requested in (("lat", context.target_lat), ("lon", context.target_lon)):
        a, b = fine[name].values, coarse[name].values
        if (requested is None or not np.array_equal(a, requested) or len(b) < 2
                or not all(np.isfinite(x).all() and np.all(np.diff(x)>0) for x in [a,b])
                or a[0]<b[0] or a[-1]>b[-1]):
            raise ValueError("Daily rainfall residuals need a real in-domain fine target and original coarse centres without extrapolation")
    return f,c,ft,tt,cb[where]


def apply_daily(context, plan, spec, interp):
    f,c,anchors,targets,edges = plan
    v=context.variable
    # Select native daily totals, never format an absent coarse daily
    # estimate as an interpolated or observed interval.
    fine=f[v]
    anchor_background=c[v].sel(time=anchors).interp(lat=fine.lat, lon=fine.lon, method="linear")
    residual=fine-anchor_background
    detail=interp(residual,targets,"linear")
    background=c[v].sel(time=targets).interp(lat=fine.lat, lon=fine.lon, method="linear")
    out=(background+context.parameters["residual_strength"]*detail).to_dataset(name=v)
    if np.any(out[v].values[np.isfinite(out[v].values)] < 0):
        raise ValueError("Estimated fine daily precipitation must remain nonnegative; do not hide a poor residual with silent clipping")
    out["time_bounds"]=(("time","bounds"),edges)
    out.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    out[v].attrs=dict(fine.attrs,units="mm",temporal_semantics="accumulation",
        physical_definition="Modeled precipitation depth for each actual 24-hour UTC interval",
        spatial_semantics="grid_estimate",source_role="model_estimate",
        ecodata_resource_provenance="model_estimate",time_basis="UTC")
    out.attrs.update(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate",source_id=f.attrs["source_id"],
        distinct_coarse_source_id=c.attrs["source_id"],areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
        spatial_support_basis="visible-anchor modeled centres—not observed areal precipitation",
        ecodata_resource_provenance="model_estimate",
        data_role="cross_sensor_residual_reconstruction")
    report=dict(reference_used=False,coarse_daily_values_interpolated_in_time=False,
                coarse_original_daily_bounds_verified=True,unknown_coarse_support_retained=True,
                missing_modeled_cells=int(out[v].isnull().sum().item()),
                estimates_are_not_observed=True,destination_area_statistic_verified=False,
                fine_source=f.attrs["source_id"],coarse_source=c.attrs["source_id"])
    record=TransformRecord(spec.id,report,int(f[v].size+c[v].size),out[v].size)
    return EcoDataBundle(out,context.sources[context.parameters["fine_index"]].history+(record,)),report
