"""CAMx 7.40 O3 snapshot checks. Never infer concentrations from emission units."""
from datetime import datetime, timedelta, timezone
from operator import index

import numpy as np


def _hhmmss(value, *, duration=False):
    value = index(value)
    h, rem = divmod(value, 10000)
    m, s = divmod(rem, 100)
    if h < 0 or (not duration and h > 23) or m > 59 or s > 59:
        raise ValueError("Invalid CAMx HHMMSS")
    return timedelta(hours=h, minutes=m, seconds=s)


def utc_flag(ds, name):
    """Read the first record. CAMx ITZON is hours west of UTC."""
    var = ds[name]
    if var.dimensions != ("TSTEP", "VAR", "DATE-TIME") or var.shape[-1] != 2 or not 1 <= var.shape[1] <= 4096:
        raise ValueError("Invalid dimensions for " + name)
    flags = var[0]
    if np.ma.is_masked(flags) or not np.all(flags == flags[0]):
        raise ValueError("Missing or inconsistent species times in " + name)
    yday, clock = map(index, flags[0])
    if name == "TFLAG" and (yday, clock) != (index(ds.SDATE), index(ds.STIME)):
        raise ValueError("TFLAG conflicts with SDATE/STIME")
    year, day = divmod(yday, 1000)
    start = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day-1)
    if start.year != year or abs(index(ds.ITZON)) > 14:
        raise ValueError("Invalid CAMx Julian day or ITZON")
    return start + _hhmmss(clock) + timedelta(hours=index(ds.ITZON))


def grid_conflicts(ds):
    """Check declared auxiliary centres against the same sphere as CAMx lcpgeo."""
    from pyproj import Proj

    if (ds.GDTYP, ds.CPROJ) != (2, 2) or ds.XCENT != ds.P_GAM:
        raise ValueError("Expected a CAMx Lambert grid")
    lon, lat = ds["longitude"], ds["latitude"]
    if any(v.dimensions != ("ROW", "COL") for v in (lon, lat)) or lon.shape != (ds.NROWS, ds.NCOLS):
        raise ValueError("Invalid CAMx auxiliary coordinate dimensions")
    if max(lon.shape) > 200 or min(ds.XCELL, ds.YCELL) <= 0:
        raise ValueError("Outside the CAMx external runner grid contract")
    proj = Proj(proj="lcc", R=6370000, lon_0=ds.XCENT, lat_0=ds.YCENT,
                lat_1=ds.P_ALP, lat_2=ds.P_BET)
    x, y = proj(lon[:], lat[:])
    bad = np.zeros(lon.shape, dtype=bool)
    for axis, grid, step, origin in (("X", x, ds.XCELL, ds.XORIG), ("Y", y, ds.YCELL, ds.YORIG)):
        expected = origin + (np.arange(ds.NCOLS if axis == "X" else ds.NROWS) + .5) * step
        if axis == "Y":
            expected = expected[:, None]
        # Match the downstream extraction tolerance for single-precision centres.
        bad |= ~np.isclose(np.ma.filled(grid, np.nan), expected, rtol=0, atol=min(10., step * .01))
    return int(bad.sum())


def inspect_ozone(path, local_start, time_zone):
    """Separate unmodified baseline eligibility from concentration replacement."""
    from netCDF4 import Dataset

    problems = []
    result = {"issues": problems, "allow_ozone_change": False, "solver_unit": "ppmv",
              "time_support": "instant", "hourly_mean_is_initial": False}
    try:
        with Dataset(path) as ds:
            if str(ds.CAMx_NAME).strip() != "INITIAL":
                raise ValueError("Expected CAMx INITIAL")
            o3 = ds["O3"]
            unit = str(getattr(o3, "units", "")).strip()
            result["declared_unit"] = unit
            if unit not in ("ppm", "ppmV"):
                problems.append("Unverified CAMx INITIAL O3 concentration unit: " + (unit or "missing"))
            if (o3.dimensions != ("TSTEP", "LAY", "ROW", "COL") or
                    o3.shape != (1, ds.NLAYS, ds.NROWS, ds.NCOLS) or
                    not 1 <= ds.NLAYS <= 35 or not 1 <= min(ds.NROWS, ds.NCOLS) <= max(ds.NROWS, ds.NCOLS) <= 200):
                raise ValueError("Expected one complete CAMx INITIAL O3 record")
            values = o3[0]
            if np.ma.is_masked(values) or not np.isfinite(values).all() or (values < 0).any():
                problems.append("Invalid CAMx INITIAL O3 concentrations")
            first, end = utc_flag(ds, "TFLAG"), utc_flag(ds, "ETFLAG")
            result.update(snapshot_utc=first.isoformat(), record_end_utc=end.isoformat())
            if end <= first or end-first != _hhmmss(ds.TSTEP, duration=True):
                problems.append("Inconsistent CAMx INITIAL record interval")
            if time_zone is None or abs(int(time_zone)) > 14:
                raise ValueError("Missing or invalid CAMx Time_Zone")
            start = local_start.replace(tzinfo=timezone.utc) + timedelta(hours=int(time_zone))
            result["control_start_utc"] = start.isoformat()
            if first != start or int(time_zone) != ds.ITZON:
                problems.append("CAMx INITIAL time or zone conflicts with control")
            if {"latitude", "longitude"} & ds.variables.keys():
                result["conflicting_grid_cells"] = grid_conflicts(ds)
                if result["conflicting_grid_cells"]:
                    problems.append("CAMx INITIAL auxiliary coordinates conflict with projected grid")
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OSError,
            KeyError, OverflowError, ImportError) as exc:
        problems.append("Unverified CAMx INITIAL O3: " + str(exc))
    result["allow_ozone_change"] = not problems
    return result
