"""Particulate matter transfer protocol. Same scoring, no callbacks to online models."""
import argparse
import json
from pathlib import Path

import pandas as pd

from ecodata.desktop import recommendations, paired_regimes
from check_air_transfer import digest, evaluate_arm, prepare, paired_risk, dr, go

FOLDER = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
PRIOR = (2023, 2024, 2025, 2022, 2021, 2020, 2019)
HASHES = {2024: "409c2d884935bd0a4099d640b7c526ecb0af1d3aac049697e34c2f9f69dbe91d",
          2025: "cc8cb80bcc0317705202d12a472918438b8bee60316f54777d6f748c58ac2661",
          2023: "4b40502e8147419643a1120c666c4aa952633094f21f65475844172bcc78833b",
          2022: "82f5035943a447f8edebf1f0b3f774e08b81a250a86295871a8574726d6b2f94"}
PLANS = [("auto", "combined"), ("tree", "combined")] + [
    ("auto", arm) for arm in ("balanced", "random", "neither", "replacement", "rollback")]


def extend(excluded, ids, count):
    if len(ids) != count*3:
        raise ValueError("Unmatched station triples")
    for i in (0, 1):
        keys = {p[i] for p in ids}
        if len(keys) != len(ids) or keys.intersection(p[i] for p in excluded):
            raise ValueError("Reused station or coordinates")
    excluded.extend(ids)


def panel(pm10, pm25):
    prior = json.loads((FOLDER/"updated-extra_report.json").read_bytes())["manifest"]["source"]
    excluded = []
    for year, source in zip(PRIOR, pm10, strict=True):
        ids = []
        frames, info = prepare(source, year=year, exclude=excluded, identities=ids, allow_empty=year < 2022)
        if dict(info, sha256=digest(source)) != prior[str(year)]:
            raise ValueError(f"Prior panel changed in {year}")
        extend(excluded, ids, len(frames))
    for year, source in zip(HASHES, pm25, strict=True):
        if digest(source) != HASHES[year]:
            raise ValueError("EPA archive changed")
        ids = []
        frames, info = prepare(source, year=year, exclude=excluded, identities=ids, allow_empty=True,
                               variable="PM25")
        info.update(excluded=len(excluded), sha256=HASHES[year])
        extend(excluded, ids, len(frames))
        yield year, frames, info


def run(pm10, pm25, dest):
    dest.mkdir(parents=True)
    manifest = dict(modules={m.__name__: digest(Path(m.__file__)) for m in (paired_risk, dr, go, recommendations, paired_regimes)},
                    plan=digest(FOLDER/"pm25_plan.md"), review=digest(FOLDER/"root_review_plan.md"), panel={}, runs=[])
    rows, roster = [], []
    for year, frames, info in panel(pm10, pm25):
        manifest["panel"][year] = info
        print(year, info, flush=True)
        if not frames:
            continue
        for i, frame in enumerate(frames, 1):
            for role, (station, (lat, lon)) in zip(("target","first","second"), frame.attrs["sites"], strict=True):
                roster.append(dict(year=year, site=i, role=role, aqs=f"{station:09d}", latitude=lat, longitude=lon,
                    paired_days=len(frame), last_fit=str(frame.grid_time.iloc[59].date()),
                    first_confirmation=str(frame.grid_time.iloc[-120].date()),
                    first_evaluation=str(frame.grid_time.iloc[-60].date())))
        for mode, arm in PLANS:
            report, detail = evaluate_arm(frames, mode, arm)
            key = dict(year=year, mode=mode, arm=arm)
            manifest["runs"].append(dict(**key, **report))
            rows.extend(dict(**key, site=i, **row) for i,row in enumerate(detail,1))
            print(key, report["products"], report["default_rule"], flush=True)
    pd.json_normalize(rows, sep="_").to_csv(dest/"sites.csv", index=False, lineterminator="\n")
    pd.DataFrame(roster).to_csv(dest/"roster.csv", index=False, lineterminator="\n")
    (dest/"report.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pm10", nargs=7, type=Path, required=True, help="2023 2024 2025 2022 2021 2020 2019")
    cli.add_argument("--pm25", nargs=4, type=Path, required=True, help="2024 2025 2023 2022")
    cli.add_argument("--dest", required=True, type=Path)
    run(**vars(cli.parse_args()))
