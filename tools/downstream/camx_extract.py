"""Sample CAMx hourly average O3 at the frozen Texas AQS monitors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Proj
import xarray as xr

if __package__:
    from .camx_ozone import METHODS, ONE_HOUR, digest, frozen_holdout
else:
    from camx_ozone import METHODS, ONE_HOUR, digest, frozen_holdout

LOCATION = ["site", "latitude", "longitude", "datum"]


def stations(path, start):
    """Read coordinates and sampling coverage only, never observations for selection."""
    frame = pd.read_csv(path, usecols=LOCATION + ["role", "start_utc", "end_utc"])
    for col in ("start_utc", "end_utc"):
        if any(pd.Timestamp(t).tzinfo is None for t in frame[col]):
            raise ValueError("Missing observation time zone")
        frame[col] = pd.to_datetime(frame[col], utc=True)
    if (set(frame.role) != {"holdout"} or frame.isna().any().any()
            or not frame.datum.isin(["NAD83", "WGS84"]).all()
            or not frame.start_utc.isin(pd.date_range(start, periods=24, freq="h")).all()
            or not (frame.end_utc - frame.start_utc).eq(ONE_HOUR).all()
            or frame.duplicated(["site", "start_utc"]).any()):
        raise ValueError("Invalid frozen station hours")
    full = frame[frame.groupby("site").site.transform("size") == 24]
    sites = full[LOCATION].drop_duplicates().reset_index(drop=True)
    if sites.empty or sites.site.duplicated().any():
        raise ValueError("Need stationary complete held-out station days")
    return sites


def variable(ds, name, dims):
    if name not in ds or ds[name].dims != dims:
        raise ValueError(f"Missing or misdimensioned {name}, expected {dims}")
    return ds[name]


def hour(date, clock):
    year, day = divmod(int(date), 1000)
    h, rest = divmod(int(clock), 10000)
    if not (1900 <= year <= 2100 and 1 <= day <= 366 and 0 <= h <= 24 and rest == 0):
        raise ValueError("Invalid CAMx hourly date or time")
    stamp = pd.Timestamp(year=year, month=1, day=1, tz="UTC") + pd.Timedelta(days=day - 1)
    if stamp.year != year:
        raise ValueError("Invalid CAMx day of year")
    return stamp + h * ONE_HOUR


def time_slice(ds, start):
    a = ds.attrs
    zone = a.get("ITZON")
    if (not isinstance(zone, (int, np.integer)) or abs(int(zone)) > 14
            or a.get("TSTEP") != 10000 or a.get("NSTEPS") != ds.sizes["TSTEP"]):
        raise ValueError("Invalid CAMx ITZON, TSTEP or NSTEPS")
    flags = []
    for name in ("TFLAG", "ETFLAG"):
        values = variable(ds, name, ("TSTEP", "VAR", "DATE-TIME")).values
        if (values.shape[-1] != 2 or not values.shape[1] or not values.shape[0]
                or not np.isfinite(values).all() or not (values == np.floor(values)).all()
                or not (values == values[:, :1]).all()):
            raise ValueError(f"Invalid or inconsistent {name}")
        flags.append(pd.DatetimeIndex([hour(*row) + int(zone) * ONE_HOUR for row in values[:, 0]]))
    begin, end = flags
    if (hour(a["SDATE"], a["STIME"]) + int(zone) * ONE_HOUR != begin[0]
            or not (end - begin == ONE_HOUR).all() or not begin[1:].equals(end[:-1])):
        raise ValueError("Expected consecutive hourly mean intervals")
    offset = begin.get_indexer([start])[0]
    if offset < 0 or offset + 24 > len(begin):
        raise ValueError("CAMx does not cover the frozen UTC window")
    return slice(offset, offset + 24)


def grid_cells(ds, sites, *, subset=False):
    """CAMx 7.20 lcpgeo.f90 uses a 6370 km sphere. Origin is the SW corner."""
    a = ds.attrs
    if (a.get("GDTYP"), a.get("CPROJ")) != (2, 2) or a.get("XCENT") != a.get("P_GAM"):
        raise ValueError("Expected CAMx Lambert conformal grid")
    keys = "GRID_ID NCOLS NROWS NLAYS P_ALP P_BET P_GAM XCENT YCENT XORIG YORIG XCELL YCELL ITZON".split()
    if not all(k in a and np.isfinite(a[k]) for k in keys) or min(a["XCELL"], a["YCELL"]) <= 0:
        raise ValueError("Invalid Lambert grid metadata")
    if any(ds.sizes[dim] != a["N" + dim + "S"] for dim in ("ROW", "COL", "LAY")):
        raise ValueError("Mismatched CAMx grid dimensions")
    layers = variable(ds, "layer", ("LAY",)).values
    if not layers.size or not np.array_equal(layers, np.arange(1, len(layers) + 1)):
        raise ValueError("CAMx layer 1 must be the first surface layer")
    proj = Proj(proj="lcc", R=6370000, lon_0=a["XCENT"], lat_0=a["YCENT"],
                lat_1=a["P_ALP"], lat_2=a["P_BET"])
    lon, lat = [variable(ds, k, ("ROW", "COL")).values for k in ("longitude", "latitude")]
    gx, gy = proj(lon, lat, errcheck=True)
    for axis, dim, grid in (("X", "COL", gx), ("Y", "ROW", gy)):
        centres = a[axis + "ORIG"] + (np.arange(ds.sizes[dim]) + .5) * a[axis + "CELL"]
        expected = centres if dim == "COL" else centres[:, None]
        # CAMx computes latitude/longitude in single precision before export.
        if not np.allclose(grid, expected, atol=min(10., a[axis + "CELL"] * .01), rtol=0):
            raise ValueError(f"Inconsistent CAMx {axis} grid centres")
    # Use the published station angles on the CAMx sphere, retaining AQS datum labels.
    x, y = proj(sites.longitude.tolist(), sites.latitude.tolist(), errcheck=True)
    cols = np.floor((np.array(x) - a["XORIG"]) / a["XCELL"]).astype(int)
    rows = np.floor((np.array(y) - a["YORIG"]) / a["YCELL"]).astype(int)
    outside = (cols < 0) | (cols >= a["NCOLS"]) | (rows < 0) | (rows >= a["NROWS"])
    if outside.any() and not subset:
        raise ValueError(f"Stations outside CAMx grid: {sites.site[outside].tolist()}")
    if subset:
        sites, rows, cols = sites.loc[~outside], rows[~outside], cols[~outside]
    mapped = sites.assign(row_0=rows, col_0=cols, model_layer=1,
                          grid_lon=lon[rows, cols], grid_lat=lat[rows, cols])
    return mapped, {k: float(a[k]) for k in keys}


def sample(path, sites, start):
    with xr.open_dataset(path, decode_times=False) as ds:
        a = ds.attrs
        ozone = variable(ds, "O3", ("TSTEP", "LAY", "ROW", "COL"))
        if (any(a.get(k, "").strip() != "AVERAGE" for k in ("CAMx_NAME", "FILEDESC"))
                or ozone.attrs.get("cell_methods", "time: mean").strip() != "time: mean"):
            raise ValueError("Require CAMx AVERAGE concentrations")
        units = ozone.attrs.get("units", "").strip().lower()
        factor = {"ppmv": 1000, "ppm": 1000, "ppbv": 1, "ppb": 1}.get(units)
        if factor is None:
            raise ValueError("Unsupported O3 units")
        window = time_slice(ds, start)
        mapped, grid = grid_cells(ds, sites)
        frames = []
        for i, station in mapped.iterrows():
            values = ozone.isel(TSTEP=window, LAY=0, ROW=station.row_0,
                                COL=station.col_0).values.astype(float) * factor
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1e9).any():
                raise ValueError(f"Invalid O3 at {station.site}")
            hours = pd.date_range(start, periods=24, freq="h")
            frames.append(pd.DataFrame({**sites.loc[i].to_dict(), "start_utc": hours,
                                        "end_utc": hours + ONE_HOUR, "o3_ppb": values}))
        grid.update(version=a.get("GDNAM", "").strip(), chemistry=a.get("CHEMISTRY", "").strip())
    return pd.concat(frames, ignore_index=True), mapped, grid, units


def extract(work, case, paths, output):
    cohort, start = frozen_holdout(work, case)
    sites = stations(cohort, start)
    if set(paths) != set(METHODS) or len({p.resolve() for p in paths.values()}) != len(METHODS):
        raise ValueError("Provide separate files for all four methods")
    tables, files = [], {}
    for method in METHODS:
        path = paths[method]
        table, mapped, grid, units = sample(path, sites, start)
        if grid["version"] != "CAMx v7.20" or not grid["chemistry"].lower().startswith("cb6r5"):
            raise ValueError("Expected Texas CAMx v7.20 CB6r5")
        if not tables:
            reference, cells = grid, mapped
        elif grid != reference or not cells.equals(mapped):
            raise ValueError("Different CAMx grids or configurations")
        tables.append(table.assign(method=method))
        files[method] = {"file": str(path.resolve()), "sha256": digest(path), "units": units}
    output.mkdir(parents=True, exist_ok=False)
    cells.to_csv(output / "cells.csv", index=False)
    pd.concat(tables).to_csv(output / "model.csv", index=False)
    (output / "extraction.json").write_text(json.dumps({
        "case": case, "start_utc": start.isoformat(), "heldout_sha256": digest(cohort),
        "grid": reference, "inputs": files, "verified_native_execution": False,
        "model_sha256": digest(output / "model.csv"), "cells_sha256": digest(output / "cells.csv")
    }, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for method in METHODS:
        parser.add_argument("--" + method.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    extract(args.work, args.case, {m: getattr(args, m) for m in METHODS}, args.output)
