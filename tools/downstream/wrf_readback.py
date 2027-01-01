"""Audit a d01 initialization snapshot. Does not run WRF or certify solver success."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset, chartostring

if __package__:
    from .wrf_archive import fixed_probe, numeric, oisst_lookup, sha, sst_delta
else:
    from wrf_archive import fixed_probe, numeric, oisst_lookup, sha, sst_delta

ARMS = ("single", "fixed", "delivered")
STAGES = ("met_em", "wrfinput", "wrfout")
CONTROLS = ("namelist.input", "wrfbdy_d01")


def snapshot(path, stage, start):
    """Read the first record, never a later forecast or a nearest-time substitute."""
    with Dataset(path) as ds:
        if getattr(ds, "GRID_ID", getattr(ds, "grid_id", None)) != 1:
            raise ValueError(f"{path}: expected d01")
        labels = [datetime.fromisoformat(str(t)) for t in chartostring(ds["Times"][:])]
        if not labels or labels[0] != start or labels.count(start) != 1:
            raise ValueError(f"{path}: missing or duplicate initialization time")
        if stage in ("wrfinput", "wrfout"):
            if datetime.fromisoformat(ds.START_DATE) != start:
                raise ValueError(f"{path}: wrong START_DATE")
            title = "REAL_EM" if stage == "wrfinput" else "WRF V"
            if title not in ds.TITLE:
                raise ValueError(f"{path}: unexpected {stage} title")
        if ds["SST"].units.strip() != "K":
            raise ValueError(f"{path}: expected SST in K")
        field = {}
        for key in ("XLAT", "XLONG", "LANDMASK", "SEAICE", "SST"):
            name = key + "_M" if stage == "met_em" and key in ("XLAT", "XLONG") else key
            if ds[name].dimensions != ("Time", "south_north", "west_east"):
                raise ValueError(f"{path}: unexpected {name} dimensions")
            field[key] = numeric(ds[name], 0)
        if not np.isin(field["LANDMASK"], [0, 1]).all():
            raise ValueError(f"{path}: invalid land mask")
        ice = field["SEAICE"]
        if not ((0 <= ice) & (ice <= 1)).all():
            raise ValueError(f"{path}: invalid sea ice fraction")
        if not ((abs(field["XLAT"]) <= 90) & (abs(field["XLONG"]) <= 360)).all():
            raise ValueError(f"{path}: invalid coordinates")
        return field


def met_changes(original, other):
    """Find differences in decoded forcing variables outside SST."""
    with Dataset(original) as a, Dataset(other) as b:
        changes = set(a.variables) ^ set(b.variables)
        for key in (set(a.variables) & set(b.variables)) - {"SST"}:
            x, y = a[key], b[key]
            if x.dimensions != y.dimensions or getattr(x, "units", "") != getattr(y, "units", ""):
                changes.add(key)
                continue
            if x.dtype.kind in "iuf" and y.dtype.kind in "iuf":
                same = np.array_equal(numeric(x, ...), numeric(y, ...), equal_nan=True)
            else:
                same = np.array_equal(x[:], y[:])
            if not same:
                changes.add(key)
        return sorted(changes)


def audit(manifest):
    plan = json.loads(manifest.read_text(encoding="utf-8-sig"))
    start = datetime.fromisoformat(plan["start_utc"])
    if start.tzinfo is not None:
        start = start.astimezone(timezone.utc).replace(tzinfo=None)
    decision = plan["decision"]
    if decision not in ("applied", "fallback"):
        raise ValueError("need a confirmed applied or fallback decision")
    files = {}
    issues = []

    def record(key, name):
        path = (manifest.parent / name).resolve(strict=True)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing or empty {key}")
        files[key] = dict(path=str(path), sha256=sha(path))
        return path

    paths = {arm: {key: record(f"{arm}/{key}", plan[arm][key]) for key in (*STAGES, *CONTROLS)}
             for arm in ARMS}
    for stage in STAGES:
        if any(paths[a][stage].samefile(paths[b][stage]) for a, b in combinations(ARMS, 2)):
            raise ValueError(f"{stage}: reused file across arms")
    target_path = record("delivery", plan["delivery"])
    if any(target_path.samefile(paths[arm][s]) for arm in ARMS for s in STAGES):
        raise ValueError("need independent pre-run delivery snapshot")
    target = snapshot(target_path, "delivery", start)
    fields = {arm: {s: snapshot(paths[arm][s], s, start) for s in STAGES} for arm in ARMS}
    base = fields["single"]["met_em"]
    aux, ice = oisst_lookup(record("oisst", plan["oisst"]), start, base)
    fixed, support = fixed_probe(base, aux, ice)
    # Quantize the half-weight update to the float32 metgrid storage precision.
    fixed[support] = fixed[support].astype("f4")
    expected = {"single": base, "fixed": dict(base, SST=fixed), "delivered": target}
    rows = []
    for arm in ARMS:
        if arm != "single":
            for key in CONTROLS:
                if files[f"single/{key}"]["sha256"] != files[f"{arm}/{key}"]["sha256"]:
                    issues.append(f"{arm}: changed {key}")
            for key in met_changes(paths["single"]["met_em"], paths[arm]["met_em"]):
                issues.append(f"{arm}: changed met_em {key}")
        wanted = sst_delta(base, expected[arm], support)
        should_change = arm == "fixed" or (arm == "delivered" and decision == "applied")
        if bool(wanted["changed"]) != should_change:
            issues.append(f"{arm}: intended SST change inconsistent with decision")
        if wanted["changed_outside"] or wanted["mask_diff"] or wanted["ice_diff"]:
            issues.append(f"{arm}: unexpected target change outside support or in masks")
        previous = expected[arm]
        for stage in STAGES:
            current = fields[arm][stage]
            contrast = sst_delta(fields["single"][stage], current, support)
            transfer = sst_delta(previous, current, support)
            residual = sst_delta(expected[arm], current, support)
            if contrast["mask_diff"] or contrast["ice_diff"] or contrast["changed_outside"]:
                issues.append(f"{arm}/{stage}: control masks or excluded SST differ")
            if transfer["mask_diff"] or transfer["ice_diff"]:
                issues.append(f"{arm}/{stage}: masks differ from preceding stage")
            if transfer["changed"] or residual["changed"] or bool(contrast["changed"]) != should_change:
                issues.append(f"{arm}/{stage}: SST change missing or inconsistent")
            rows.append(dict(arm=arm, stage=stage, vs_single=contrast, vs_previous=transfer,
                             vs_target=residual))
            previous = current
    return dict(scope="d01_initial_sst_only", start_utc=start.isoformat(), decision=decision,
                files=files, stages=rows, issues=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.manifest)
    except (KeyError, ValueError, OSError, AttributeError, IndexError, TypeError, RuntimeError) as exc:
        report = dict(scope="d01_initial_sst_only", issues=[f"{type(exc).__name__}: {exc}"])
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if report["issues"]:
        raise SystemExit(f"SST readback incomplete or inconsistent, see {args.out}")


if __name__ == "__main__":
    main()
