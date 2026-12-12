"""Actual SRTM-modeled native terrain clocks; physical samples are not retimed observations."""
import numpy as np

from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared

METHODS = {"temporal.raster_linear", "temporal.raster_nearest"}
NAMES = {"elevation": ("surface_altitude", "m"), "slope": ("terrain_slope_angle", "degree")}


def _plane(ds, name, allow_gaps=False):
    f = ds.get(name)
    if f is None or ds.attrs.get("crs") != "EPSG:4326" or ds.attrs.get("source_role") != "model_estimate":
        return False
    physical, unit = NAMES[name]
    if (f.dims != ("time", "lat", "lon") or min(f.shape) < 1 or min(f.shape[1:]) < 4
            or f.size > 65536 or f.dtype.kind not in "fiu"
            or not {"lat","lon","time"} <= set(ds.coords)
            or f.attrs.get("units") != unit or f.attrs.get("physical_variable") != physical
            or f.attrs.get("data_kind") != "continuous" or f.attrs.get("spatial_semantics") != "grid_estimate"
            or f.attrs.get("temporal_semantics") != "instantaneous"
            or f.attrs.get("source_role", "model_estimate") != "model_estimate"
            or f.time.dtype.kind != "M" or not _utc_declared(ds, f)
            or np.isnat(f.time.values).any() or not np.all(np.diff(f.time.values) > np.timedelta64(0, "ns"))
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or {"time_bounds", "time_bnds"} & set(ds.variables) or _protected(ds.attrs, f.attrs, f.time.attrs)):
        return False
    return (all(ds[k].dims == (k,) and np.isfinite(ds[k]).all()
                and np.all(np.diff(ds[k].values) > 0.) for k in ("lat", "lon"))
            and (not np.isinf(f.values).any() if allow_gaps else np.isfinite(f.values).all()))


def verify_encoder_time(context, parents, original):
    """Hook called with actual registered parents, not their self-reported method."""
    if context.parameters.get("reference_group", "SRTM") != "SRTM":
        return
    for parent, bundle in zip(parents, context.sources):
        if parent.get("algorithm") not in METHODS:
            continue
        ds = bundle.dataset
        for name, (physical, _) in NAMES.items():
            if name not in ds or ds[name].attrs.get("physical_variable") != physical:
                continue
            origin = [s.dataset for s in original if name in s.dataset and _identity(s.dataset)
                      and _identity(s.dataset) == _identity(ds)]
            if len(origin) != 1 or not _plane(ds,name) or not _plane(origin[0],name):
                raise ValueError("Galileo SRTM needs verified original UTC terrain samples, not retimed or unverified fields")
            source = origin[0]
            if (not ds.attrs.get("workflow_member_token")
                    or source.attrs.get("workflow_member_token") != ds.attrs["workflow_member_token"]
                    or any(not np.array_equal(ds[k],source[k]) for k in ("lat","lon"))
                    or source.sizes["time"] < 2):
                raise ValueError("Galileo SRTM UTC estimates need the matched original native regional terrain support")
            now = ds.time.values.astype("datetime64[ns]")
            raw = source.time.values.astype("datetime64[ns]")
            if ((now < raw[0]).any() or (now > raw[-1]).any()
                    or (parent["algorithm"].endswith("_nearest") and not np.isin(now,raw).all())):
                raise ValueError("Galileo SRTM terrain UTC must be bracketed by original timed estimates or be an exact nearest UTC; no endpoint relabeling")
            if parent["algorithm"].endswith("_nearest"):
                want = source[name].sel(time=now).values
            else:
                want = source[name].interp(time=now).values
            if not np.allclose(ds[name].values, want, rtol=0., atol=1.e-8):
                raise ValueError("Galileo SRTM terrain must read the exact verified native estimate or actual bracketing terrain values")


def bounded_terrain_cubic(context):
    """Admit isolated genuine same-time, positive land-height gaps on known original support."""
    if (len(context.sources) != 1 or context.variable != "elevation" or context.sources[0].history
            or not context.parameters.get("grid_gap_recovery") or not context.parameters.get("grid_gap_interior_only")):
        return False
    ds = context.sources[0].dataset
    f = ds.get("elevation")
    if (f is None or f.attrs.get("physical_variable") != NAMES["elevation"][0]
            or not ds.attrs.get("workflow_member_token") or not _identity(ds)):
        return False
    from .raster_gap_prediction import isolated_interior_grid_gaps

    msg="Terrain interior cubic requires original UTC regional modeled positive land heights with isolated interior gaps"
    if not _plane(ds,"elevation",allow_gaps=True):
        raise ValueError(msg)
    y,x=ds.lat.values,ds.lon.values
    if (f.size > 4096 or f.sizes["time"] > 31
            or y.min() < -80. or y.max() > 84. or x.min() < -180. or x.max() >= 180.
            or (y.min() < 0. <= y.max()) or len(set(np.floor((x+180.)/6.))) != 1
            or not isolated_interior_grid_gaps(ds,"elevation") or np.nanmin(f.values) <= 0.):
        raise ValueError(msg)
    gap=np.isnan(f.values)
    if (gap[:,1:-1,1:-1] & (gap[:,:-2,:-2] | gap[:,:-2,2:] | gap[:,2:,:-2] | gap[:,2:,2:])).any():
        raise ValueError("Terrain interior cubic cannot use adjacent diagonal gaps as original supporters")
    return True
