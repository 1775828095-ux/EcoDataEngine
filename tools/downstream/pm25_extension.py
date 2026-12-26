"""Station-disjoint PM2.5 extension. Reuse the original station selection and seven arms."""
import argparse
import json
import inspect
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from check_pm25_transfer import HASHES, PRIOR, PLANS, extend, prepare, digest, evaluate_arm, go

YEARS = (2021, 2020, 2019, 2018)
FOLDER = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm4"


def groups(data, extra, years):
    excluded = []
    # Recompute both exclusion panels. Do not use any previous test score.
    for year in PRIOR:
        ids = []
        path = data/f"daily_81102_{year}.zip"
        frames, info = prepare(path, year=year, exclude=excluded, identities=ids, allow_empty=year < 2022)
        original = json.loads((FOLDER.parent/"updated-extra_report.json").read_bytes())["manifest"]["source"]
        if dict(info, sha256=digest(path)) != original[str(year)]:
            raise ValueError(f"PM10 prior changed in {year}")
        extend(excluded, ids, len(frames))
    if len(excluded) != 189:
        raise ValueError("Unexpected PM10 exclusions")
    for year in [*HASHES, *years]:
        path = (data if year in HASHES else extra)/f"daily_88101_{year}.zip"
        stamp = digest(path)
        if year in HASHES and stamp != HASHES[year]:
            raise ValueError("Old EPA input changed")
        ids = []
        frames, info = prepare(path, year=year, exclude=excluded, identities=ids,
                               allow_empty=True, variable="PM25")
        info.update(excluded=len(excluded), sha256=stamp)
        extend(excluded, ids, len(frames))
        yield year, frames, info


def evaluate(frames, mode, arm):
    observed = []
    original = go._optimize
    def record(*a, **kw):
        if "bounded_pollutant" in inspect.signature(original).parameters:
            kw["bounded_pollutant"] = True
        tree, log = original(*a, **kw)
        comparison = log["repair_comparison"]
        selected = log["groups"]
        attempts = comparison.get("attempted_groups", selected)
        capped = [g for g in attempts if any(r.get("peak_constrained") for r in g["rounds"])]
        observed.append(dict(
            risk_groups=len(comparison.get("risk_groups", [])), bounded_groups=len(capped),
            accepted_bounds=sum(g["selected"] in log["recipes"] and any(
                r.get("peak_constrained") and all(r[k] == v for k,v in log["recipes"][g["selected"]].items())
                for r in g["rounds"]) for g in capped)))
        return tree, log
    result = []
    with patch.object(go, "_optimize", record):
        for frame in frames:
            observed.clear()
            _, rows = evaluate_arm([frame], mode, arm)
            if len(observed)>1:
                raise ValueError("More than one primary optimization")
            info = observed[0] if observed else dict(risk_groups=0, bounded_groups=0, accepted_bounds=0)
            result.append({**rows[0], **info})
    return result


def run(data, extra, dest, count):
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(bounded="bounded_pollutant" in inspect.signature(go._optimize).parameters,
                    optimizer=digest(Path(go.__file__)), protocol=digest(FOLDER/"plan.md"), panel={})
    all_rows, stations = [], []
    for year, frames, info in groups(data, extra, YEARS[:count]):
        manifest["panel"][year] = info
        print(year, info, flush=True)
        for i, frame in enumerate(frames, 1):
            for role, (station, (lat, lon)) in zip(("target","first","second"), frame.attrs["sites"], strict=True):
                stations.append(dict(year=year, site=i, role=role, aqs=f"{station:09d}", latitude=lat, longitude=lon,
                    paired_days=len(frame), last_fit=str(frame.grid_time.iloc[59].date()),
                    first_confirmation=str(frame.grid_time.iloc[-120].date()),
                    first_evaluation=str(frame.grid_time.iloc[-60].date())))
        for mode, arm in PLANS:
            detail = evaluate(frames, mode, arm)
            all_rows.extend(dict(year=year, mode=mode, arm=arm, site=i, **row) for i,row in enumerate(detail,1))
            print(year, mode, arm, len(detail), flush=True)
        pd.json_normalize(all_rows, sep="_").to_csv(dest/"sites.csv", index=False, lineterminator="\n")
        pd.DataFrame(stations).to_csv(dest/"roster.csv", index=False, lineterminator="\n")
        (dest/"report.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "extra", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--count", type=int, choices=range(5), default=4)
    run(**vars(cli.parse_args()))
