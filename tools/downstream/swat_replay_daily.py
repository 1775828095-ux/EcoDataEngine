"""Audit the historical SWAT+ sample and replay the same locked weather cohorts, never discharge."""
import argparse
from collections import defaultdict
import csv
import json

import pandas as pd
from pathlib import Path

from swat_policy import InsufficientSupport, digest, keep_unsupported, local_inputs, route, support
from swat_weather import BASINS, region_for

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT/"docs/validation/downstream/swat/expanded/weather_review.csv"


def run_case(data, out, huc, rows, *, independent=None):
    old = data/"swat"/huc
    project = old/("original" if huc in BASINS else "single")
    source = data/((region_for(huc) if huc in BASINS else "expand")+".parquet")
    year = 2014 if independent else 2019
    if independent:
        source = independent/(source.stem+"_2014.parquet")
        manifest = json.loads((independent/"manifest.json").read_bytes())
        if digest(source) != manifest["outputs"][source.name]["sha256"]:
            raise ValueError("Independent gauge archive changed")
    dates = pd.date_range(f"{year-4}-01-01",f"{year}-12-31")
    panel, loc = support(source, projects=None if huc in BASINS else project, dates=dates)
    source_sha = digest(source)
    new = out/"swat"/huc/"policy"
    new.mkdir(parents=True, exist_ok=True)
    if any(new.iterdir()):
        raise FileExistsError("Use a new replay folder for "+huc)
    results = {}
    for row in rows:
        zone = row["zone"]
        prior = json.loads((old/"policy"/(zone+".json")).read_text(encoding="utf8"))
        pcp = project/(zone+".pcp")
        # The three legacy Missouri control runs predate the parquet fingerprint.
        # Check their original forcing and all four frozen arms, and record the live hash.
        legacy = huc in {"07110005", "07110006", "07110008"} and not prior.get("gauge_sha256")
        if (prior["source_sha256"] != digest(pcp)
                or prior["sha256"] != digest(old/"policy"/(zone+".csv"))
                or (not independent and not legacy and prior.get("gauge_sha256") != source_sha)):
            raise ValueError("Frozen source changed for " + zone)
        try:
            frame, available, info = local_inputs(pcp, panel, loc, dates=dates)
            table, detail = route(frame, available, new/zone, year=year)
        except InsufficientSupport as reason:
            info = {}
            table, detail = keep_unsupported(pcp, new/zone, reason, dates=dates)
        dst = new/(zone+".csv")
        table.to_csv(dst, index_label="date", float_format="%.2f")
        if not independent:
            controls = pd.read_csv(old/"policy"/dst.name, index_col=0)
            audit = json.loads((new/zone/"audit.json").read_bytes())
            # Only genuine prescore reallocations can change learned comparators.
            immutable = ["single","fixed"]
            if not audit.get("rain_allocation"):
                immutable.extend(("uniform","candidate"))
            for arm in immutable:
                if not (controls[arm].to_numpy() == table[arm].to_numpy()).all():
                    raise ValueError(f"{zone} {arm} differs from the registered control")
        meta = dict(**info, **detail, sha256=digest(dst), source_sha256=prior["source_sha256"],
                    application_year=year, gauge_sha256=source_sha, legacy_panel=legacy, program=digest(Path(__file__)))
        results[zone] = meta
        (new/(zone+".json")).write_text(json.dumps(meta, default=str), encoding="utf8")
        print(zone, row["verdict"], detail["verdict"], detail["stage"], int(detail["accepted"]), flush=True)
    (new/"decisions.json").write_text(json.dumps(results, default=str), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--basins", nargs="+")
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--priority", nargs="+", default=[])
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("worker must be in [0, workers)")
    cases = defaultdict(list)
    with PANEL.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            cases[row["huc"]].append(row)
    weights = [0] * args.workers
    for huc, rows in sorted(cases.items(), key=lambda item: (item[0] not in args.priority, -len(item[1]))):
        which = min(range(args.workers), key=weights.__getitem__)
        weights[which] += len(rows)
        if which == args.worker and (not args.basins or huc in args.basins):
            run_case(args.data, args.out, huc, rows, independent=args.independent)


if __name__ == "__main__":
    main()
