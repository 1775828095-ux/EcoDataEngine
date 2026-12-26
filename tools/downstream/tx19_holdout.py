"""Reconcile frozen 2019 CAMx held-out hours with EPA AQS records. No model scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import camx_ozone as ozone
else:
    import camx_ozone as ozone

SHA = "04b98a2622acc718bd41d9d2d3830d23e0d4d765d252d80dc759088dc4e8c44e"
STARTS = {"TX19-0515": "2019-05-15", "TX19-0712": "2019-07-12", "TX19-0907": "2019-09-07"}


def check(frame, role, start, registry):
    if not np.isfinite(frame.o3_ppb).all() or not frame.datum.isin(["NAD83", "WGS84"]).all():
        raise ValueError("Invalid ozone concentration or location datum")
    if frame.empty or set(frame.role) != {role} or frame.duplicated(ozone.KEY).any():
        raise ValueError("Missing, repeated, or mixed-role monitor")
    for field in ("start_utc", "end_utc"):
        frame[field] = pd.to_datetime(frame[field], errors="raise")
        if str(frame[field].dt.tz) != "UTC":
            raise ValueError("Require GMT")
    lo, hi = ((0, 24) if role == "holdout" else (-720, 0))
    if (frame.start_utc.min() < start + lo*ozone.ONE_HOUR or
            frame.end_utc.max() > start + hi*ozone.ONE_HOUR or
            not (frame.end_utc-frame.start_utc).eq(ozone.ONE_HOUR).all() or
            not frame.start_utc.dt.floor("h").eq(frame.start_utc).all()):
        raise ValueError("Time overlap or off-hour timestamp")
    for row in frame[["site", "latitude", "longitude", "datum"]].drop_duplicates().itertuples():
        cell = f"{int(np.floor(row.latitude*4))}/{int(np.floor(row.longitude*4))}"
        bucket = int(sha256(("tx19/v1/" + cell).encode()).hexdigest(), 16) % 5
        expected = {0:"holdout", 1:"review"}.get(bucket, "development")
        identity = (role, row.latitude, row.longitude, row.datum)
        if expected != role or registry.setdefault(row.site, identity) != identity:
            raise ValueError("Moved station or changed spatial role")


def diagnosis(raw):
    if raw.empty:
        return "absent"
    poc = raw[raw["POC"]=="1"]
    if poc.empty:
        return "no_primary"
    if not poc.Qualifier.str.strip().eq("").any():
        return "flagged"
    return "other_exclusions"


def main(archive, work, output):
    manifest = json.loads((work/"manifest.json").read_bytes())
    if manifest["sha256"] != SHA or ozone.digest(archive) != SHA:
        raise ValueError("Frozen archive changed")
    starts = {k: pd.Timestamp(v + " 06:00:00", tz="UTC") for k, v in STARTS.items()}
    registry, held = {}, {}
    for case, start in starts.items():
        for role in ("development", "review", "holdout"):
            path = f"{role}/{case}.csv"
            if ozone.digest(work/path) != manifest["files"][path]:
                raise ValueError("Edited observation file")
            frame = pd.read_csv(work/path)
            check(frame, role, start, registry)
            if role == "holdout":
                held[case] = set(zip(frame.site, frame.start_utc, strict=True))
    watchers = sorted(s for s, v in registry.items() if v[0]=="holdout")
    if len(watchers) != 9:
        raise ValueError("Changed held-out network")
    raw, _ = ozone.read_texas(archive)
    raw["site"] = "TX-"+raw["County Code"]+"-"+raw["Site Num"]
    raw = raw[raw.site.isin(watchers) & raw["Parameter Code"].eq("44201")].copy()
    raw["stamp"] = pd.to_datetime(raw["Date GMT"]+" "+raw["Time GMT"], utc=True)
    records = []
    for case, start in starts.items():
        for station in watchers:
            times = pd.date_range(start, periods=24, freq="h")
            missing = [t for t in times if (station, t) not in held[case]]
            subset = raw[raw.site==station]
            causes = Counter(diagnosis(subset[subset.stamp==t]) for t in missing)
            records.append(dict(case=case, site=station, usable_hours=24-len(missing),
                                absent=causes["absent"], flagged=causes["flagged"],
                                no_primary=causes["no_primary"], other=causes["other_exclusions"],
                                missing_utc=" ".join(t.strftime("%m%dT%H") for t in missing)))
    result = pd.DataFrame(records)
    result.to_csv(output/"coverage.csv", index=False, lineterminator="\n")
    print(result.groupby("case").sum(numeric_only=True))
    print("complete all three", int(result.groupby("site").usable_hours.min().eq(24).sum()))
    print("complete any", int(result.groupby("site").usable_hours.max().eq(24).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        cli.add_argument(key, type=Path)
    main(**vars(cli.parse_args()))
