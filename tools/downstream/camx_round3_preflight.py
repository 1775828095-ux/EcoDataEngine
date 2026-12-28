"""Read-only 13 UTC O3 restart and next-day forcing audit. Never invoke CAMx."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
from netCDF4 import Dataset

if __package__:
    from . import camx_round3 as report, camx_restart_audit as audit
else:
    import camx_round3 as report
    import camx_restart_audit as audit

native = report.previous.native
MET = ("Met3D_Grid(1)", "Met2D_Grid(1)", "Vdiff_Grid(1)")
STAMP = struct.pack(">ifif", 16162, 13., 16162, 13.1)


def read_restart(stream):
    """Same master05 Fortran layout as 01 UTC. Require both 13 UTC time labels."""
    header = audit.record(stream, 304)
    if (header[:40:4].decode("ascii").strip() != "INSTANT"
            or header[280:] != struct.pack(">ii", 0, 116) + STAMP):
        raise ValueError("Expected the end of the 13 UTC run")
    if (struct.unpack(">ffiffffiiiiifff", audit.record(stream, 60)) != audit.GRID
            or struct.unpack(">iiii", audit.record(stream, 16)) != (1, 1, 158, 91)):
        raise ValueError("Changed restart grid")
    packed = audit.record(stream, 116 * 40)
    names = [packed[k:k+40:4].decode("ascii").strip() for k in range(0, len(packed), 40)]
    if len(set(names)) != 116 or "" in names or "O3" not in names or audit.record(stream, 16) != STAMP:
        raise ValueError("Incomplete species or wrong time label")
    ozone = np.empty((20, 91, 158), dtype=float)
    for name in names:
        for layer in range(20):
            data = audit.record(stream, 44 + 91*158*4)
            if data[:4] != struct.pack(">I", 1) or data[4:44:4].decode("ascii").strip() != name:
                raise ValueError("Out-of-order restart species")
            if name == "O3":
                ozone[layer] = np.frombuffer(data, dtype=">f4", offset=44).reshape(91, 158)
    if stream.read(1) or not np.isfinite(ozone).all() or ozone.min() < 0:
        raise ValueError("Invalid 13 UTC ozone")
    return ozone


def cell_volume(met):
    """Same Lambert map factor and interior mass domain as camx_restart_audit.convert."""
    if (audit.grid_conflicts(met) or met.ITZON != 0 or met["z"].units.strip() != "m AGL"
            or (met.XCENT, met.YCENT, met.XORIG, met.YORIG, met.XCELL, met.YCELL)
            != audit.GRID[:2] + audit.GRID[3:7] or sorted([met.P_ALP, met.P_BET]) != [33., 45.]):
        raise ValueError("Wrong meteorology")
    z = met["z"][13]
    if z.shape != (20, 91, 158) or np.ma.is_masked(z):
        raise ValueError("Invalid 13 UTC heights")
    dz = np.diff(np.asarray(z, dtype=float), axis=0, prepend=0.)
    a, b = np.deg2rad([90 - met.P_ALP, 90 - met.P_BET])
    x = np.deg2rad(90 - np.asarray(met["latitude"][:], dtype=float))
    exponent = np.log(np.sin(a)/np.sin(b)) / np.log(np.tan(a/2)/np.tan(b/2))
    scale = np.sin(b) / np.sin(x) * (np.tan(x/2)/np.tan(b/2))**exponent
    volume = met.XCELL * met.YCELL * dz / scale**2
    if not np.isfinite(volume).all() or volume.min() <= 0:
        raise ValueError("Invalid grid volumes")
    return volume


def check_flags(ds, key, day):
    """Point inventory dates are reported explicitly under Ignore_Emission_Dates."""
    starts, ends = ds["TFLAG"][:], ds["ETFLAG"][:]
    if (ds.ITZON != 0 or np.ma.is_masked(starts) or np.ma.is_masked(ends)
            or not np.all(starts == starts[:, :1]) or not np.all(ends == ends[:, :1])):
        raise ValueError("Ambiguous forcing times")
    source = int(starts[0, 0, 0])
    if source != day and not key.startswith("Point_Sources"):
        raise ValueError("Wrong forcing day")
    if key in MET:
        intervals = [(h, h) for h in range(25)]
    elif key == "Surface_Grid(1)":
        intervals = [(0, 0)]
    else:
        step = 6 if key == "Boundary_Conditions" else 1
        intervals = [(h, h+step) for h in range(0, 24, step)]
    for index, flags in enumerate((starts, ends)):
        expected = [[source+h//24, (h % 24)*10000] for h in (r[index] for r in intervals)]
        if flags[:, 0].tolist() != expected:
            raise ValueError("Changed time coverage of " + key)
    return dict(first_day=source, offset_days=source-day, steps=len(intervals))


def seam(left, right):
    """Compare the shared midnight samples, including maps and missing value masks."""
    conflicts = {}
    with Dataset(left) as a, Dataset(right) as b:
        if set(a.variables) != set(b.variables):
            raise ValueError("Different drivers")
        for name, var in a.variables.items():
            peer = b[name]
            if (var.dimensions != peer.dimensions or var.shape != peer.shape
                    or getattr(var, "units", None) != getattr(peer, "units", None)):
                raise ValueError("Different forcing geometry or units")
            if var.dimensions[:1] == ("TSTEP",):
                x, y = var[-1], peer[0]
            else:
                x, y = var[:], peer[:]
            if not np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y)):
                raise ValueError("Different midnight masks")
            invalid = int(np.ma.count_masked(x))
            dx = np.ma.compressed(x).astype(float) - np.ma.compressed(y).astype(float)
            if not np.isfinite(dx).all():
                raise ValueError("Nonfinite midnight driver")
            if np.any(dx):
                conflicts[name] = dict(changed=int(np.count_nonzero(dx)), masked=invalid,
                                       max_abs=float(abs(dx).max()), units=getattr(var, "units", "").strip())
    return conflicts


def preflight(root, work):
    proof = report.verify_files()
    panel = report.load_panel()
    sites = pd.read_csv(report.WINDOW / "coverage.csv")
    master, receipt = native.source(root)
    job = root / "public740/runfiles" / native.public.JOB
    text = native.public.control(job, 11, False)
    if "Ignore_Emission_Dates  = .true." not in text or "Restart          = .true." not in text:
        raise ValueError("Changed case convention")
    drivers, conflicts, paths = {}, {}, {}
    for key, entry in receipt["days"][0]["inputs"].items():
        if key == "Initial_Conditions":
            continue
        left = (master / native.DAY / entry["path"]).resolve(strict=True)
        right = left.with_name(left.name.replace("20160610", "20160611"))
        if native.digest(left) != entry["sha256"] or "'" + entry["path"].replace("20160610", "20160611") + "'" not in text:
            raise ValueError("Unexpected day 10 hash or day 11 job path")
        paths[key] = left
        drivers[key] = {}
        for day, path in zip((2016162, 2016163), (left, right)):
            if not path.stat().st_size:
                raise ValueError("Empty driver")
            row = dict(name=path.name, sha256=native.digest(path))
            if path.suffix == ".nc":
                with Dataset(path) as ds:
                    row.update(check_flags(ds, key, day))
            drivers[key][str(day)] = row
        if key in MET:
            conflicts[key] = seam(left, right)
    if len(drivers) != 15:
        raise ValueError("Missing drivers")
    with Dataset(paths[MET[0]]) as ds:
        volume = cell_volume(ds)
    runs = {}
    for arm, pinned in proof["runs"].items():
        folder = work / arm
        if native.digest(folder / "run.json") != pinned["receipt_sha256"]:
            raise ValueError("Changed native receipt")
        files = {s: folder / "outputs" / (native.PREFIX+s) for s in pinned["files"]}
        if any(native.digest(p) != pinned["files"][s] for s, p in files.items()):
            raise ValueError("Changed native output")
        with files["inst"].open("rb") as stream:
            ozone = read_restart(stream)
        mol = float((ozone * volume * 1e-6)[:, 1:-1, 1:-1].sum())
        final, = [line.split()[5] for line in files["mass"].read_text(encoding="ascii").splitlines()
                  if line.split()[:4] == ["O3", "1", "16/06/10", "13:00:00"]]
        if f"{mol:.4E}" != final or final != pinned["final_native_mol"]:
            raise ValueError(f"13 UTC mass mismatch in {arm}: {mol} / {final}")
        hourly, _ = report.previous.base.read_hour(files["avrg.grd01.nc"], sites, False, extended=True)
        actual = hourly[panel.hour_utc-1, panel.row_0, panel.col_0]
        if not np.allclose(actual, panel[arm + "_ppb"], atol=report.TOL, rtol=0):
            raise ValueError("Held data differs from native output")
        duration = datetime.fromisoformat(pinned["finished_utc"]) - datetime.fromisoformat(pinned["started_utc"])
        runs[arm] = dict(restart_sha256=pinned["files"]["inst"], o3_mol=mol, final_native_mol=final,
                         verified_station_hours=len(actual), duration_seconds=duration.total_seconds(),
                         min_free_ram_and_commit_mib=pinned["min_free_ram_and_commit_mib"])
    return dict(status="PREFLIGHT_ONLY", plan_sha256=report.PINS["plan.md"], new_runs=0,
                overlap_differences=conflicts, drivers=drivers, restarts=runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "work", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    native.save(args.out, preflight(args.root, args.work))
