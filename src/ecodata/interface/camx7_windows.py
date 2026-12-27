"""Read-only CAMx namelist and clock inventory. No scripts are run."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from ecodata.interface.camx_external_project import PATTERN

UTC = timezone.utc
TEXAS = [datetime(2019, m, d, 6, tzinfo=UTC) for m, d in ((5, 15), (7, 12), (9, 7))]
STATIC = {"Chemistry_Parameters", "Photolysis_Rates", "Ozone_Column"}
STATE = {"Initial_Conditions", "Master_Grid_Restart", "Nested_Grid_Restart"}


def clock(value):
    y, m, d, stamp = map(int, value.split(","))
    h, minute = divmod(stamp, 100)
    if not (0 <= stamp <= 2400 and minute < 60):
        raise ValueError("Invalid control HHMM")
    return datetime(y, m, d) + timedelta(hours=h, minutes=minute)


def parse(path):
    if path.stat().st_size > 1024**2:
        raise ValueError("Oversized namelist")
    lines = [r.strip() for r in path.read_text(encoding="utf-8-sig").splitlines()
             if r.strip() and not r.lstrip().startswith("!")]
    if not lines or lines[0].lower() != "&camx_control" or lines[-1] != "/":
        raise ValueError("Require one CAMx_Control namelist")
    values, seen = {}, set()
    for line in lines[1:-1]:
        match = PATTERN.fullmatch(line)
        if not match or "$" in line or "\x00" in line:
            raise ValueError("Require resolved single-line assignments")
        key, value = match.groups()
        key = re.sub(r"\s", "", key)
        if key.casefold() in seen and not key.startswith("Output_Species_Names("):
            raise ValueError("Duplicate control assignment")
        seen.add(key.casefold())
        values[key] = value
    return values


def enabled(values, field):
    flag = values[field].lower()
    if flag not in (".true.", ".false."):
        raise ValueError("Unresolved " + field)
    return flag == ".true."


def dependencies(values):
    grids = int(values["Number_of_Grids"])
    if not 1 <= grids <= 10:
        raise ValueError("Unsupported grid count")
    needed = STATIC | {"Boundary_Conditions"}
    if enabled(values, "Restart"):
        needed.add("Master_Grid_Restart")
        if grids > 1:
            needed.add("Nested_Grid_Restart")
    else:
        needed.add("Initial_Conditions")
    for g in range(1, grids + 1):
        needed.update(f"{key}({g})" for key in ("Surface_Grid", "Met3D_Grid", "Met2D_Grid", "Vdiff_Grid"))
    for flag, prefixes in (("Point_Emissions", ["Point_Sources("]),
                           ("Gridded_Emissions", [f"Emiss_Grid({g}," for g in range(1, grids + 1)])):
        if not enabled(values, flag):
            continue
        for prefix in prefixes:
            indices = {int(key[len(prefix):-1]) for key in values if key.startswith(prefix) and key.endswith(")")}
            if len(indices) > 1000 or indices != set(range(1, len(indices)+1)):
                raise ValueError("Invalid stream sequence " + prefix)
            needed.update(prefix + str(i) + ")" for i in (indices or {1}))
    return needed


def flag_time(day, value):
    year, doy = divmod(int(day), 1000)
    hour, mmss = divmod(int(value), 10000)
    minute, second = divmod(mmss, 100)
    date = datetime(year, 1, 1) + timedelta(days=doy-1)
    if date.year != year or not (0 <= value <= 240000 and minute < 60 and second < 60):
        raise ValueError("Invalid TFLAG")
    return date + timedelta(hours=hour, minutes=minute, seconds=second)


def time_check(path, name, start, end, zone, ignore_dates):
    from netCDF4 import Dataset
    import numpy as np

    with Dataset(path) as ds:
        if int(ds.ITZON) != zone:
            raise ValueError("ITZON mismatch")
        flag = ds.variables["TFLAG"]
        if (flag.ndim != 3 or flag.shape[-1] != 2 or not all(flag.shape)
                or flag.size > 4_000_000):
            raise ValueError("Invalid TFLAG shape")
        data = flag[:]
        if np.ma.is_masked(data) or not (data == data[:, :1]).all():
            raise ValueError("Missing or conflicting TFLAG")
        stamps = [flag_time(*r) for r in data[:, 0]]
        if stamps[0] != flag_time(ds.SDATE, ds.STIME):
            raise ValueError("Inconsistent first TFLAG")
        delta = flag_time(2000001, ds.TSTEP) - datetime(2000, 1, 1)
        if len(stamps) > 1 and (delta <= timedelta() or any(b-a != delta for a, b in zip(stamps, stamps[1:]))):
            raise ValueError("Missing, repeated or irregular timestamps")
    info = dict(first=stamps[0].isoformat(), last=stamps[-1].isoformat(), count=len(stamps))
    if name == "Initial_Conditions":
        if stamps[0] != start:
            raise ValueError("Initial time mismatch")
    elif name.startswith("Surface_Grid"):
        info["static"] = True
    elif name.startswith(("Point_Sources", "Emiss_Grid")):
        # An emissions interval covers [time, time + TSTEP).
        if delta <= timedelta():
            raise ValueError("Missing emission interval")
        if stamps[0] > start or stamps[-1] + delta < end:
            shifted = datetime.combine(start.date(), stamps[0].time())
            if not ignore_dates or shifted > start or shifted + delta * len(stamps) < end:
                raise ValueError("Emissions time gap")
            info["date_override"] = True
    elif stamps[0] > start or stamps[-1] < end:
        raise ValueError("Temporal coverage incomplete")
    return info


def _restart_layout(path, start, zone):
    """Check CAMx 7.20/7.40 IO_bin/wrtcon.f records without loading field arrays."""
    def record(size):
        marker = struct.pack(">i", size)
        if stream.read(4) != marker:
            raise ValueError("Missing or invalid CAMx restart record")
        data = stream.read(size)
        if len(data) != size or stream.read(4) != marker:
            raise ValueError("Damaged CAMx restart record")
        return data

    with path.open("rb") as stream:
        head = record(304)
        if head[:40:4].strip() != b"INSTANT":
            raise ValueError("Unsupported restart header")
        z, count, day, hour = struct.unpack_from(">iiif", head, 280)
        if (not math.isfinite(hour) or z != zone or count < 1 or int(start.strftime("%y%j")) != day
                or abs(start.hour + start.minute/60 - hour) > 1e-5):
            raise ValueError("Restart time or timezone mismatch")
        nx, ny, layers = struct.unpack_from(">iii", record(60), 28)
        if min(nx, ny, layers) < 1 or struct.unpack(">iiii", record(16)) != (1, 1, nx, ny):
            raise ValueError("Inconsistent CAMx master-grid dimensions")
        field_size = 44 + 4*nx*ny
        # Count all record markers. Reject impossible layouts before iterating over fields.
        expected = stream.tell() + 8 + 40*count + 24 + (field_size+8)*count*layers
        if max(field_size, 40*count) > 2**31 - 1 or expected != path.stat().st_size:
            raise ValueError("CAMx restart size disagrees with grid, species or layers")
        # Read the species table through a separate cursor to bound memory on large files.
        names_offset = stream.tell() + 4
        table_marker = struct.pack(">I", 40*count)
        if stream.read(4) != table_marker:
            raise ValueError("Missing CAMx restart species table")
        stream.seek(40*count, 1)
        if stream.read(4) != table_marker or record(16) != head[288:]:
            raise ValueError("Inconsistent CAMx restart time record")
        marker = struct.pack(">i", field_size)
        with path.open("rb") as names:
            names.seek(names_offset)
            for _ in range(count):
                label = names.read(40)
                if not label[::4].strip():
                    raise ValueError("Missing CAMx species label")
                prefix = marker + struct.pack(">i", 1) + label
                for _ in range(layers):
                    if stream.read(len(prefix)) != prefix:
                        raise ValueError("CAMx restart species or layer record out of order")
                    stream.seek(field_size - 44, 1)
                    if stream.read(4) != marker:
                        raise ValueError("Damaged CAMx restart layer marker")
    return dict(check="restart_record_layout", nx=nx, ny=ny, layers=layers, species=count)


def _reference(value, control, roots):
    if not re.fullmatch(r"'[^'\\:\r\n]+'", value) or value[1:].startswith("/"):
        raise ValueError("Require a relative local file")
    source = (control.parent / value[1:-1]).resolve()
    if not any(source.is_relative_to(root) for root in roots):
        raise ValueError("File outside authorized project roots")
    if not source.is_file() or not source.stat().st_size:
        raise ValueError("Missing or empty input")
    return source


def inspect_window(control, *, roots):
    control = Path(control).resolve()
    roots = tuple(Path(root).resolve() for root in roots)
    if not any(control.is_relative_to(root) for root in roots):
        raise ValueError("Control outside project")
    cfg = parse(control)
    start, end = (clock(cfg[k]) for k in ("Start_Date_Hour", "End_Date_Hour"))
    zone = int(cfg["Time_Zone"])
    if not -14 <= zone <= 14 or end <= start:
        raise ValueError("Invalid time window or zone")
    # CAMx Time_Zone is hours west of UTC, fixed standard time.
    tz = timezone(timedelta(hours=-zone))
    inputs, issues, warnings = {}, {}, []
    active = dependencies(cfg)
    if enabled(cfg, "Diagnostic_Error_Check"):
        issues["Diagnostic_Error_Check"] = "Setup only"
    for key, val in cfg.items():
        if key not in active | STATE | {"Root_Output_Name"} and ("/" in val or "\\" in val):
            issues[key] = "Unrecognized file reference"
    ignore = enabled(cfg, "Ignore_Emission_Dates") if "Ignore_Emission_Dates" in cfg else False
    for name in sorted(active):
        try:
            p = _reference(cfg.get(name, ""), control, roots)
            detail = inputs[name] = dict(bytes=p.stat().st_size)
            if name == "Chemistry_Parameters":
                with p.open("rb") as f:
                    header = f.readline(256).decode("ascii").strip()
                match = re.fullmatch(r"CAMx Version\s*\|VERSION(7\.\d+)", header)
                if not match:
                    raise ValueError("Unexpected chemistry header")
                detail["version"] = match.group(1)
            elif name in STATIC:
                detail["check"] = "presence_only"
            elif p.suffix.lower() in {".nc", ".nc4"}:
                if name.endswith("_Restart"):
                    raise ValueError("NetCDF restart requires separate review")
                detail.update(time_check(p, name, start, end, zone, ignore))
                if detail.get("date_override"):
                    warnings.append(name + ": ignored emission date")
            elif name == "Master_Grid_Restart":
                detail.update(_restart_layout(p, start, zone))
            else:
                raise ValueError("Unsupported time-dependent format")
        except (OSError, KeyError, ValueError, RuntimeError, AttributeError, OverflowError, TypeError) as exc:
            issues[name] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    return dict(control_sha256=hashlib.sha256(control.read_bytes()).hexdigest(),
                start_utc=start.replace(tzinfo=tz).astimezone(UTC).isoformat(),
                end_utc=end.replace(tzinfo=tz).astimezone(UTC).isoformat(),
                hours_west=zone, dependencies=inputs, issues=issues, warnings=warnings,
                status="blocked" if issues else "review_dates" if warnings else "prechecked",
                native_verified=False)


def inventory(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a project directory")
    reports = []
    for path in sorted(root.rglob("CAMx.in")):
        try:
            row = inspect_window(path, roots=[root])
        except (OSError, KeyError, ValueError, OverflowError) as exc:
            row = dict(status="blocked", issues={"control": str(exc)})
        reports.append(dict(control=path.relative_to(root).as_posix(), **row))
    return reports


def texas(reports):
    rows = []
    for date in TEXAS:
        candidates = [r for r in reports if r.get("start_utc") == date.isoformat()
                      and r.get("end_utc") == (date + timedelta(days=1)).isoformat()]
        status = "no_match" if not candidates else "ambiguous"
        if len(candidates) == 1:
            r = candidates[0]
            version = r["dependencies"].get("Chemistry_Parameters", {}).get("version")
            status = ("needs_native_review" if r["status"] == "prechecked" and r["hours_west"] == 6
                      and version in {"7.2", "7.20"} else "blocked")
        rows.append(dict(start_utc=date.isoformat(), matches=len(candidates), status=status))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    reports = inventory(parser.parse_args().project)
    print(json.dumps(dict(controls=reports, texas2019=texas(reports)), indent=2))
