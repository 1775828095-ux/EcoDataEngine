"""Audit the archived CAMx case, verify a new native restart, and keep 2019 separate."""
from pathlib import Path
import argparse
import json

from ecodata.interface.camx7_windows import inspect_window, texas
from camx_restart_native import DAY, PREFIX, digest, source


def inspect_pair(data, current):
    master, source_info = source(data)
    cold = inspect_window(master / DAY / "CAMx.in", roots=[data])
    resume = inspect_window(current / DAY / "CAMx.in", roots=[data, current])
    if (cold["control_sha256"] != source_info["days"][0]["control_sha256"]
            or cold["end_utc"] != resume["start_utc"]
            or cold["start_utc"] != "2016-06-10T00:00:00+00:00"
            or resume["end_utc"] != "2016-06-10T02:00:00+00:00"):
        raise ValueError("Unrecognized 2016 clock")
    warnings = [f"Point_Sources({i}): ignored emission date" for i in (1,2,3)]
    for r in (cold, resume):
        if r["issues"] or r["warnings"] != warnings:
            raise ValueError("Unexpected benchmark input change")
    return dict(cold=cold, restart=resume, texas2019=texas([cold, resume]))


def archived(data, previous, extended, current):
    """Verify the original restart over the common hour, without claiming a new run."""
    from netCDF4 import Dataset
    import numpy as np
    from camx_restart_native import build_control, PLAN_SHA, WINDOW_SHA
    from camx_public import EXE

    result, fields = [], []
    expected_exe = source(data)[1]["sha256"]
    if digest(data / "src.v7.40" / EXE) != expected_exe:
        raise ValueError("Changed archived executable")
    for directory, hours in ((previous, 1), (extended, 12), (current, 1)):
        folder = directory / DAY
        control, bindings = build_control(data, folder, directory / "input.inst")
        if hours == 12:
            control = control.replace("2016,06,10,0200,", "2016,06,10,1300,")
        if control != (folder / "CAMx.in").read_text(encoding="ascii"):
            raise ValueError("Unexpected archived control")
        if directory == previous:
            original = {k: v["sha256"] for k, v in bindings.items()}
        elif original != {k: v["sha256"] for k, v in bindings.items()}:
            raise ValueError("Input mismatch")
        if directory == current:
            break
        checks = inspect_window(folder / "CAMx.in", roots=[data, directory])
        receipt = json.loads((directory / "run.json").read_bytes())
        if (not receipt["completed"] or receipt["exit_code"] or receipt["arm"] != "original"
                or receipt["exe_sha256"] != expected_exe or receipt["inputs"] != bindings
                or receipt["plan_sha256"] != PLAN_SHA or checks["issues"]
                or receipt["control_sha256"] != checks["control_sha256"]
                or (hours == 12 and receipt.get("window_sha256") != WINDOW_SHA)):
            raise ValueError("Invalid archived receipt")
        for name in ("inst", "avrg.grd01.nc", "mass", "out"):
            if digest(directory / "outputs" / (PREFIX + name)) != receipt["files"][name]:
                raise ValueError("Archived output changed")
        with Dataset(directory / "outputs" / (PREFIX + "avrg.grd01.nc")) as ds:
            field = ds.variables["O3"][:]
            if (field.shape != (hours, 1, 91, 158) or np.ma.is_masked(field)
                    or not np.isfinite(field).all()):
                raise ValueError("Invalid O3 field")
            for attr, offset in (("TFLAG", 1), ("ETFLAG", 2)):
                flag = ds.variables[attr][:]
                if (np.ma.is_masked(flag) or not (flag[:, :, 0] == 2016162).all()
                        or not (flag[:, :, 1] == ((np.arange(hours)+offset)*10000)[:, None]).all()):
                    raise ValueError("Output clock mismatch")
            fields.append(field[0])
        result.append(dict(hours=hours, receipt_sha256=digest(directory / "run.json"),
                           output_sha256=receipt["files"], end_utc=checks["end_utc"],
                           original_finish=receipt["finished_utc"]))
    if len(fields) != 2 or not np.array_equal(*fields):
        raise ValueError("Archived first hours disagree")
    return dict(archive_only=True, inputs_per_control=len(original), prepared_inputs_identical=True,
                common_ozone_values=fields[0].size, identical_first_hour=True, runs=result)


def native(data, previous, current, inventory):
    previous = Path(previous)
    old, new = (json.loads((path / "run.json").read_bytes()) for path in (previous, current))
    if (not old["completed"] or not new["completed"] or old["exit_code"] or new["exit_code"]
            or old["arm"] != new["arm"] or old["arm"] != "original"
            or new["control_sha256"] != inventory["restart"]["control_sha256"]
            or new["exe_sha256"] != source(data)[1]["sha256"]
            or old["exe_sha256"] != new["exe_sha256"]):
        raise ValueError("Expected original master05 restart with the archived engine")
    if set(old["inputs"]) != set(new["inputs"]) or set(new["inputs"]) != set(inventory["restart"]["dependencies"]):
        raise ValueError("Input roster changed")
    for name, binding in new["inputs"].items():
        if (binding["sha256"] != old["inputs"][name]["sha256"]
                or binding["sha256"] != digest(current / DAY / binding["path"])):
            raise ValueError("Input changed: " + name)
    files = {}
    for key in ("inst", "avrg.grd01.nc", "mass"):
        hashes = [digest(path / "outputs" / (PREFIX+key)) for path in (previous, current)]
        if hashes != [old["files"][key], new["files"][key]]:
            raise ValueError("File no longer matches run receipt")
        files[key] = dict(previous=hashes[0], current=hashes[1], identical=hashes[0] == hashes[1])
    return dict(year=2016, arm=new["arm"], exit=new["exit_code"], completed=new["completed"],
                exe_sha256=new["exe_sha256"], restart_sha256=new["restart_sha256"],
                inputs_checked=len(new["inputs"]), files=files, texas_native_runs=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "current", "dest"):
        p.add_argument(field, type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--archive", type=Path, nargs=2, metavar=("ONE_HOUR", "TWELVE_HOURS"))
    args = p.parse_args()
    result = inspect_pair(args.data, args.current)
    if args.archive:
        result["archived"] = archived(args.data, *args.archive, args.current)
    if args.previous:
        result["native"] = native(args.data, args.previous, args.current, result)
    with args.dest.open("x", encoding="utf8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
