"""Replay frozen PM2.5 windows, including the ordinary desktop delivery and seal checks.

Use the same cleaned EPA 88101 yearly extracts as pm25_targets17. A local frame cache is
optional and is accepted only when the entire paired input matches the pinned digest.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_midyear8 import match_period
from pm25_network17 import one

BASE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm22"
ROLES = ("target", "first", "second")


def cases(base=BASE):
    raw = (base / "windows.csv").read_bytes()
    spec = json.loads((base / "inputs.json").read_bytes())
    if sha256(raw).hexdigest() != spec["roster"]:
        raise ValueError("The comparison roster changed")
    rows = list(csv.DictReader(raw.decode("utf8").splitlines()))
    if len(rows) != len({r["key"] for r in rows}) or len(rows) != sum(spec["counts"].values()):
        raise ValueError("Missing or repeated station windows")
    return rows, spec["sources"]


def roster(row):
    return pd.DataFrame([dict(role=k, aqs=int(row[k]),
                              latitude=float(row[k+"_lat"]), longitude=float(row[k+"_lon"]))
                         for k in ROLES])


def rebuild(source, cache, rows, expected):
    """Keep only the selected triples in memory after reading each year."""
    wanted = {int(r[k]) for r in rows for k in ROLES}
    tables = {}

    def load(year):
        if year not in tables:
            path = source / f"{year}.csv"
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != expected[str(year)]:
                raise ValueError(f"EPA extract changed: {year}")
            data = pd.read_csv(BytesIO(raw), keep_default_na=False)
            subset = data[data.aqs.isin(wanted)].copy()
            subset["date"] = pd.to_datetime(subset["Date Local"])
            tables[year] = {code: group for code, group in subset.groupby("aqs")}
        return tables[year]

    cache.mkdir(exist_ok=True, parents=True)
    for row in sorted(rows, key=lambda r: -int(r["year"])):
        year = int(row["year"])
        tables = {key: val for key, val in tables.items() if key in (year-1, year)}
        sites = roster(row)
        data = pd.concat([load(y)[a] for y in (year-1, year) for a in sites.aqs if a in load(y)])
        end = pd.Timestamp(year, int(row["month"]), 1) + pd.offsets.MonthEnd(1)
        start = end + pd.Timedelta(days=1) - pd.DateOffset(years=1)
        # The external roster was sorted after pairing. Keep the original
        # within-batch identifier in the frame, not its output position.
        frame, why = match_period(data, sites, start, end, int(row["input_station"]),
                                  donor_layout=row.get("donor_layout"))
        if frame is None:
            raise ValueError(f"{row['key']}: {why}")
        raw = frame.to_csv(index=False, lineterminator="\n").encode()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Paired data drift: {row['key']}")
        dest = cache / (row["key"]+".csv")
        if not dest.exists():
            dest.write_bytes(raw)
        elif dest.read_bytes() != raw:
            raise ValueError(f"Unexpected file in cache: {dest}")


def read_frame(cache, row):
    raw = (cache / (row["key"]+".csv")).read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Paired observations changed")
    # Parse each stored decimal once, without pandas' legacy rounding on older versions.
    fields = ("observed", "background", "latitude", "longitude", "idw", "disagreement")
    frame = pd.read_csv(BytesIO(raw), parse_dates=["grid_time"], dtype={"station": str},
                        converters=dict.fromkeys(fields, float))
    dates = frame.grid_time
    if (len(frame) < 250 or not dates.is_unique or not dates.is_monotonic_increasing
            or str(dates.iloc[-120].date()) != row["confirmation"]
            or str(dates.iloc[-60].date()) != row["start"]):
        raise ValueError("Invalid window or holdout dates")
    frame.attrs.update(pollutant="PM25", sites=[
        (x.aqs, (x.latitude, x.longitude)) for x in roster(row).itertuples()])
    return frame


def evaluate(row, frame, *, site_table=None):
    evidence = {}
    if site_table is not None:
        from downstream.epa_day_support import IncompatibleLocalDay, utc_offset
        try:
            offset = utc_offset(frame, site_table)
        except IncompatibleLocalDay as error:
            # Retain the original date-only benchmark for non-coincident
            # days. This is not a verified interval or an extra graph trial.
            evidence.update(verified_day=False, offset="", restriction=str(error))
            site_table = None
        else:
            evidence.update(verified_day=True, offset=offset, restriction="")
    info, _, daily = one(frame, int(row["year"]), int(row["index"]), "auto", "combined",
                         site_table=site_table)
    if evidence and not evidence["verified_day"] and info["product"]:
        raise ValueError("Unverified daily support cannot certify an enhanced product")
    if evidence:
        evidence.update(info["graph_audit"])
    test = frame.iloc[-60:]
    np.testing.assert_array_equal(pd.to_datetime(daily.day), test.grid_time)
    np.testing.assert_array_equal(daily.observed, test.observed)
    np.testing.assert_array_equal(daily.background, test.background)
    pred = daily.delivered.to_numpy()
    np.testing.assert_array_equal(pred, daily.candidate if info["product"] else daily.background)
    actual = test.observed.to_numpy()
    high = actual >= frame.observed.iloc[:60].quantile(.9)
    base = np.abs(test.background.to_numpy() - actual)
    err = np.abs(pred - actual)
    delta = err - base
    severe = delta > .2 * np.maximum(base, np.sqrt(np.mean(base**2)))
    extra = {} if row["category"] in {"seasonal", "stress", "fresh"} else dict(
        idw_days=int(info["idw_changed"]), three_way=info["three_way"])
    return dict(key=row["key"], product=bool(info["product"]), verdict=info["verdict"], **extra, **evidence,
                trial=bool(info["trial"]), checked=int(info["checked_rows"]),
                confirm=info["key"], output=sha256(np.asarray(pred, dtype="<f8").tobytes()).hexdigest(),
                background_sse=float(base @ base), sse=float(err @ err), sae=float(err.sum()),
                wins=int((delta < -1e-6).sum()), high=int((high & (delta > 1e-6)).sum()),
                ordinary=int((~high & (delta > 1e-6)).sum()), severe=int(severe.sum()),
                severe_high=int((high & severe).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Cleaned yearly CSV folder. Omit if cached.")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    batches = ("pm25main", "pm25mid", "pm25reserve", "back1", "earlier", "back3", "older", "back5", "back6")
    parser.add_argument("--panel", choices=["seasonal", "stress", "fresh", *batches], required=True)
    parser.add_argument("--window", help="Single window key within this panel")
    parser.add_argument("--epa-sites", type=Path, help="Verify local daily intervals for station graph trials")
    args = parser.parse_args()
    table = None
    if args.epa_sites:
        from downstream.epa_day_support import read_sites
        if sha256(args.epa_sites.read_bytes()).hexdigest() != "56b322f6a3d5368d055bce53d0988275c0b27fbcced3d57a6ce8f2e2b539e15a":
            parser.error("EPA station inventory changed")
        table = read_sites(args.epa_sites)
    if os.getenv("ECODATA_PM25_STUDY_POLICY") != "stable" or os.getenv("ECODATA_DS_MAX_CALLS") != "0":
        parser.error("Requires stable offline protocol")
    rows, expected = cases(BASE.with_name("pm24") if args.panel in batches else BASE)
    rows = [r for r in rows if r["category"] == args.panel and
            (not args.window or r["key"] == args.window)]
    if not rows:
        parser.error("Unknown window")
    if args.source:
        rebuild(args.source, args.cache, rows, expected)
    used = set()
    with args.output.open("x", encoding="utf8", newline="") as output:
        for i, row in enumerate(rows):
            frame = read_frame(args.cache, row)
            keys = {(row["target"], d) for d in frame.grid_time.iloc[-60:]}
            if not keys.isdisjoint(used):
                raise ValueError("Repeated target day")
            used.update(keys)
            record = evaluate(row, frame, site_table=table)
            if i == 0:
                writer = csv.DictWriter(output, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            output.flush()


if __name__ == "__main__":
    main()
