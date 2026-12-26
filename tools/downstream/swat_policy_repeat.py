"""Verify freshwater experiment replays against locked SWAT+ forcing, before using flow scores."""
import argparse
from collections import Counter
import csv
from datetime import date, timedelta
import hashlib
import io
import json
import math
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/swat/calendar"
ARMS = ("single", "fixed", "uniform", "candidate", "delivered")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def forcing(folder, zone, decision, year):
    data = (folder / (zone + ".csv")).read_bytes()
    if decision["application_year"] != year or digest(data) != decision["sha256"]:
        raise ValueError("Changed forcing or evaluation year " + zone)
    rows = list(csv.reader(io.StringIO(data.decode("utf8"))))
    if not rows or rows.pop(0) != ["date", *ARMS] or len(rows) != 365:
        raise ValueError("Incorrect forcing dimensions")
    for offset, row in enumerate(rows):
        if (len(row) != 6 or row[0] != str(date(year, 1, 1) + timedelta(days=offset))
                or any(not math.isfinite(float(v)) or float(v) < 0 for v in row[1:])):
            raise ValueError("Invalid calendar or precipitation")
        if not decision["accepted"] and float(row[-1]) != float(row[1]):
            raise ValueError("Unapproved enhancement in default product")
    return [tuple(map(float, r[1:])) for r in rows]


def compare(previous, current, year, huc, zones):
    old = previous / "swat" / huc
    new = current / "swat" / huc
    before, after = [(p / "policy/decisions.json").read_bytes() for p in (old, new)]
    lock = old / "flow-input.json"
    if lock.exists() and json.loads(lock.read_bytes())["policy"] != digest(before):
        raise ValueError("Original forcing differs from native run")
    left, right = map(json.loads, (before, after))
    if set(left) != set(right) or set(left) != set(zones):
        raise ValueError("Missing zone or different basin")
    result = Counter()
    for z in sorted(left):
        x, y = left[z], right[z]
        for key in ("source_sha256", "gauge_sha256", "reference", "donors_km"):
            if x.get(key) != y.get(key):
                raise ValueError("Source or donor changed " + z)
        baseline = forcing(old / "policy", z, x, year)
        repeat = forcing(new / "policy", z, y, year)
        result["decision_changes"] += int(any(x.get(k) != y.get(k) for k in
                                              ("accepted", "trial", "verdict", "stage")))
        result["accepted"] += int(y["accepted"])
        result["trial"] += int(y["trial"])
        result["delivered_zones"] += int(any(row[-1] != row[0] for row in repeat))
        result["delivered_zone_days"] += sum(row[-1] != row[0] for row in repeat)
        for a, b in zip(baseline, repeat):
            for arm, u, v in zip(ARMS, a, b):
                result[arm + "_differences"] += int(u != v)
    if result["single_differences"] or result["fixed_differences"]:
        raise ValueError("Baseline control changed")
    return dict(year=year, huc=huc, zones=len(zones), forcing_values=365*len(zones)*len(ARMS),
                old_policy_sha256=digest(before), new_policy_sha256=digest(after), **result)


def main(previous, current, year, output):
    with (SOURCE / str(year) / "zone_audit.csv").open(encoding="utf-8-sig", newline="") as f:
        panel = list(csv.DictReader(f))
    ids = sorted({r["huc"] for r in panel})
    if len(ids) != 30 or len({r["zone"] for r in panel}) != 1161 or len(panel) != 1161:
        raise ValueError("Cohort changed")
    rows = [compare(previous, current, year, h, [r["zone"] for r in panel if r["huc"] == h]) for h in ids]
    with output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print({k: sum(row[k] for row in rows) for k in rows[0] if k != "year" and isinstance(rows[0][k], int)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("current", type=Path)
    cli.add_argument("year", type=int, choices=(2014, 2019))
    cli.add_argument("output", type=Path)
    main(**vars(cli.parse_args()))
