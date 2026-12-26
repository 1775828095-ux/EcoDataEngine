"""Re-pair the WRF 30-process archive with a third station panel. No tuning or solver calls."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import pandas as pd
import wrf_new_sites as prev
import wrf_archive as wa
from wrf4_fetch import SITES

WRF = prev.FOLDER
W24 = WRF.parent / "followup/wrf3"


def score(root, weather, out):
    prev.require(not set(SITES).intersection(prev.SITES + wa.SITES), "Repeated station")
    runs = {}
    for path in (WRF/"trial_runs.json", WRF/"trial_extra_runs.json", WRF/"expand_runs.json", W24/"expand_runs.json"):
        runs.update(json.loads(path.read_bytes()))
    runs = {d: r for d, r in runs.items() if r["role"] == "new_weather_process"}
    meta = pd.read_csv(W24/"changes.csv", dtype={"cycle": str})
    meta = meta[meta.role.eq("new_weather_process")]
    days = sorted(set(meta.cycle))
    prev.require(len(days) == 30 and set(days) == set(runs), "Unexpected dates")
    files = json.loads((weather/"weather.json").read_bytes())
    obs = {}
    for year in (2023, 2024):
        for sid in SITES:
            name = f"GHCNh_{sid}_{year}.psv"
            if name not in files:
                continue
            prev.require(wa.sha(weather/name) == files[name]["sha256"], "Changed observation file")
            obs[year, sid] = wa.observations(weather/name, sid, datetime(year, 1, 1),
                                              datetime(year, 12, 31, 23))["passed"]
    rows, scores, ledger = [], [], []
    for day in days:
        stamp = datetime.strptime(day, "%Y%m%d") + timedelta(hours=3)
        base, = [root/d for d in ("wrf", "wrf-expand", "round3-wrf") if (root/d/day).is_dir()]
        info = runs[day]
        prev.require(info["role"] == "new_weather_process" and info["cycle"] == day
                     and info["adopted"] is False and info["gfs_fraction"] == .75, "Wrong run")
        frames = prev.fields(base, day, stamp, info, base)
        grouped = {arm: [] for arm in prev.ARMS}
        for station in SITES:
            data = obs.get((stamp.year, station))
            point = wa.nearest_observation(data or [], stamp)
            status = "missing_file" if data is None else "no_passing_observation"
            if point:
                pairs = {a: wa.pair(f, stamp, point) for a, f in frames.items()}
                status = "unmatched"
                if all(pairs.values()):
                    prev.require(len({(p["row"], p["col"]) for p in pairs.values()}) == 1, "Changed cell")
                    status = "paired"
                    for arm, pair in pairs.items():
                        row = dict(cycle=day, station=station, arm=arm, **pair)
                        grouped[arm].append(row)
                        rows.append(row)
            ledger.append(dict(cycle=day, station=station, status=status))
        for arm, matched in grouped.items():
            scores.append(dict(arm=arm, **wa.summarize(day, "passed", matched, len(SITES))))
        print(day, len(grouped["single"]), flush=True)
    prev.require(rows, "No paired observations")
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [("pairs", rows), ("scores", scores), ("coverage", ledger)]:
        pd.DataFrame(data).to_csv(out/f"{name}.csv", index=False, lineterminator="\n")
    (out/"weather.json").write_bytes((weather/"weather.json").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weather", "out"):
        parser.add_argument(key, type=Path)
    score(**vars(parser.parse_args()))
