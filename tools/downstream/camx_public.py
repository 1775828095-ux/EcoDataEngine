"""Run the public CAMx v7.40 two-day case, or a distinctly labelled first-hour check."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from string import Template

import numpy as np
import pandas as pd
import xarray as xr

if __package__:
    from .camx_extract import hour
    from .camx_ozone import digest
else:
    from camx_extract import hour
    from camx_ozone import digest

JOB = "CAMx_v7.40.36.12.20160610-11.noMPI.job"
JOB_SHA = "d842cf0fdc454c5df700922fde4135d8ca84ff6167e1d8d936a5308cb93da131"
EXE = "CAMx.v7.40.noMPI.NCF4.gfortran.exe"
PREFIX = "CAMx.v7.40.36.12."
FOLDERS = ["icbc", "inputs", "met", "emiss", "ptsrce"]


def control(job, day, check, master_only=False):
    """Expand the official job's namelist only. Never execute downloaded shell code."""
    if digest(job) != JOB_SHA:
        raise ValueError("Unexpected official noMPI job")
    if day not in (10, 11) or (check and day != 10) or (master_only and not check):
        raise ValueError("Invalid run day")
    raw = job.read_text(encoding="ascii").split("cat << ieof > CAMx.in\n")[1].split("\nieof\n")[0]
    values = dict(CAL=str(day), CALDAY=f"201606{day}", YESTERDAY=f"201606{day - 1:02}",
                  RESTART="true" if day == 11 else "false", OUTPUT="../outputs", RUN="v7.40.36.12")
    values.update({name.upper(): "../../../" + name for name in FOLDERS})
    values["INPUT"] = values.pop("INPUTS")
    values["EMIS"] = values.pop("EMISS")
    text = Template(raw).substitute(values)
    if check:
        if text.count("2016,06,10,2400,") != 1:
            raise ValueError("Unexpected control interval")
        text = text.replace("2016,06,10,2400,", "2016,06,10,0100,")
    if master_only:
        text = text.replace("Number_of_Grids      = 2,", "Number_of_Grids      = 1,")
        text = re.sub(r"^\s*(?:Nest_\w+|Surface_Grid|Met3D_Grid|Met2D_Grid|Vdiff_Grid|Emiss_Grid)"
                      r"\(2(?:,\d+)?\)[^\n]*", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*Nested_Grid_Restart[^\n]*", "", text, flags=re.MULTILINE)
    return text


def inputs(folder, text, day, master_only=False):
    rows = {}
    for field, path in re.findall(r"^\s*([\w(),]+)\s*=\s*'(\.\./[^']+)'", text, re.MULTILINE):
        if (field == "Root_Output_Name" or (day == 10 and field.endswith("_Restart"))
                or (day == 11 and field == "Initial_Conditions")):
            continue
        src = (folder / path).resolve(strict=True)
        if not src.is_file() or src.stat().st_size == 0:
            raise ValueError(f"Missing {field}")
        rows[field] = {"path": path, "bytes": src.stat().st_size, "sha256": digest(src)}
        if src.suffix == ".nc":
            rows[field]["header"] = input_header(src)
    if len(rows) != (16 if master_only else 24 if day == 10 else 25):
        raise ValueError("Incomplete CAMx input inventory")
    return rows


def input_header(path):
    """Preserve the official metadata, including off-date point sources and IC units."""
    with xr.open_dataset(path, decode_times=False) as ds:
        record = {"CAMx_NAME": ds.attrs["CAMx_NAME"].strip(), "ITZON": int(ds.attrs["ITZON"]),
                  "dimensions": dict(ds.sizes), "first_TFLAG": ds.TFLAG.values[0, 0].tolist(),
                  "last_ETFLAG": ds.ETFLAG.values[-1, 0].tolist()}
        if "O3" in ds:
            record["O3_units"] = ds.O3.attrs.get("units", "").strip()
        return record


def read_ozone(path, day, grid, hours):
    with xr.open_dataset(path, decode_times=False) as ds:
        a = ds.attrs
        if (a.get("GDNAM") != "CAMx v7.40" or a.get("CAMx_NAME") != "AVERAGE"
                or a.get("GRID_ID") != grid or a.get("ITZON") != 0 or a.get("TSTEP") != 10000
                or ds.sizes["TSTEP"] != hours or ds.O3.attrs["units"].strip() != "ppmv"
                or ds.O3.dims != ("TSTEP", "LAY", "ROW", "COL")
                or ds.O3.shape[1:] != ((1, 91, 158) if grid == 1 else (1, 147, 150))
                or ds.layer.values.tolist() != [1]):
            raise ValueError(f"Wrong CAMx output {path}")
        first = pd.Timestamp(f"2016-06-{day}T00:00Z")
        for i, key in enumerate(("TFLAG", "ETFLAG")):
            raw = ds[key].values
            if not (raw == raw[:, :1]).all() or any(
                    hour(*row) != first + pd.Timedelta(hours=n+i) for n, row in enumerate(raw[:, 0])):
                raise ValueError(f"Wrong {key} in {path}")
        data = ds.O3.values.astype(float) * 1000
        if not np.isfinite(data).all() or (data < 0).any() or (data > 1e9).any():
            raise ValueError(f"Invalid O3 in {path}")
        return data


def audit(root, outputs, day, check, master_only=False):
    prefix = PREFIX + str(20160600 + day)
    runlog = outputs / (prefix + ".out")
    log = runlog.read_text(encoding="ascii", errors="replace")
    if "END SIMULATION" not in log or "Diagnostic Initialization Test Complete" in log:
        raise ValueError("Missing CAMx completion marker")
    results = []
    for grid in ([1] if master_only else [1, 2]):
        name = prefix + f".avrg.grd{grid:02}.nc"
        path, reference = outputs / name, root / "reference740" / name
        actual = read_ozone(path, day, grid, 1 if check else 24)
        results.append({"file": name, "sha256": digest(path), "reference_sha256": digest(reference),
                        "hours": len(actual), "cell_hours": actual.size,
                        "min_ppb": float(actual.min()), "max_ppb": float(actual.max())})
        if not master_only:
            expected = read_ozone(reference, day, grid, 24)[:len(actual)]
            error = actual - expected
            results[-1].update(reference_rmse_ppb=float(np.sqrt(np.mean(error ** 2))),
                               reference_max_abs_ppb=float(np.max(np.abs(error))))
    return {"runlog_sha256": digest(runlog), "ozone": results}


def available_memory():
    """Free RAM and current process commit headroom in MiB on Windows."""
    data = (ctypes.c_ulonglong * 8)()
    data[0] = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise OSError("Cannot read memory status")
    return data[2] // 2**20, data[4] // 2**20


def execute(exe, folder, env, details, watch):
    if watch:
        details["start_free_ram_and_commit_mib"] = available_memory()
        if min(details["start_free_ram_and_commit_mib"]) < 5120:
            raise MemoryError("Less than 5120 MiB free RAM or commit headroom")
    details["started_utc"] = datetime.now(timezone.utc).isoformat()
    with (folder / "stdout.log").open("wb") as logfile:
        with subprocess.Popen([str(exe)], cwd=folder, env=env, stdout=logfile,
                              stderr=subprocess.STDOUT) as process:
            try:
                if watch:
                    low = details["start_free_ram_and_commit_mib"]
                    while process.poll() is None:
                        low = tuple(map(min, low, available_memory()))
                        details["min_free_ram_and_commit_mib"] = low
                        if min(low) <= 2048:
                            raise MemoryError("Free RAM or commit headroom fell to 2048 MiB")
                        try:
                            process.wait(timeout=.25)
                        except subprocess.TimeoutExpired:
                            pass
                else:
                    process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                details["exit_code"] = process.wait()
                details["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if details["exit_code"]:
        raise subprocess.CalledProcessError(details["exit_code"], [str(exe)])


def run(root, name, check, master_only=False, watch=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use a fresh run name")
    root = root.resolve()
    case = root / "public740"
    job = case / "runfiles" / JOB
    exe = root / "src.v7.40" / EXE
    env = dict(os.environ, PATH=str(root / "cyg/bin") + os.pathsep + os.environ["PATH"],
               HOME="/home/model", TMPDIR="/tmp", TEMP=str(root), TMP=str(root),
               LANG="C", LC_ALL="C", OMP_NUM_THREADS="1", NCPUS="1")
    scope = "master_only_first_hour" if master_only else "first_hour_check" if check else "public_two_day_baseline"
    report = {"scope": scope,
              "executable": str(exe), "sha256": digest(exe), "job_sha256": digest(job),
              "texas_2019": False, "days": [], "completed": False}
    out = case / "runs" / name
    out.mkdir(exist_ok=False, parents=True)
    (out / "outputs").mkdir()
    try:
        for day in ([10] if check else [10, 11]):
            folder = out / f"201606{day}"
            folder.mkdir()
            cfg = folder / "CAMx.in"
            text = control(job, day, check, master_only)
            cfg.write_text(text, encoding="ascii", newline="\n")
            details = {"date": folder.name, "control_sha256": digest(cfg), "command": [str(exe)]}
            report["days"].append(details)
            details["inputs"] = inputs(folder, text, day, master_only)
            execute(exe, folder, env, details, watch)
            details.update(audit(root, out / "outputs", day, check, master_only))
        report["completed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        (out / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--first-hour-check", action="store_true")
    cli.add_argument("--master-only", action="store_true", help="omit the nest for the first-hour check only")
    cli.add_argument("--watch-memory", action="store_true", help="monitor Windows RAM and commit headroom")
    args = cli.parse_args()
    if args.master_only and not args.first_hour_check:
        cli.error("--master-only requires --first-hour-check")
    run(args.root, args.name, args.first_hour_check, args.master_only, args.watch_memory)
