"""Verify historic station inputs against TCEQ Release 3, strictly before TX19."""
import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

if __package__:
    from . import air5_compare as a, air6_download as dl, tx19_series5 as tx
else:
    import air5_compare as a
    import air6_download as dl
    import tx19_series5 as tx

BASE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
LOCK = json.loads((BASE / "tx19/manifest.json").read_bytes())
ROLES = ("development", "review")
MONTHS = [str(m) for m in range(201904, 201910)]


def history(source):
    groups, records = {k: set() for k in ROLES}, []
    for run in LOCK["cases"]:
        case, start = run["case"], pd.Timestamp(run["proposed_start_utc"])
        for role in ROLES:
            key = f"{role}/{case}.csv"
            if a.digest(source / key) != LOCK["files"][key]:
                raise ValueError("Prior records changed")
            frame = pd.read_csv(source / key, parse_dates=["start_utc", "end_utc"])
            if (not frame.role.eq(role).all() or frame.duplicated(["site", "start_utc"]).any()
                    or not (frame.end_utc == frame.start_utc + a.HOUR).all()
                    or frame.end_utc.max() > start or frame.start_utc.min() < start-pd.Timedelta(days=30)):
                raise ValueError("Invalid historic split")
            frame["code"] = "48" + frame.site.str[3:].str.replace("-", "")
            groups[role].update(frame.code)
            frame["month"] = (frame.start_utc + a.OFFSET*a.HOUR).dt.strftime("%Y%m")
            frame["window"] = case
            records.append(frame)
    if (groups["development"] & groups["review"] or any(s & set(a.targets()) for s in groups.values())
            or any(len(v) != LOCK["sites"][k] for k, v in groups.items())):
        raise ValueError("Invalid role assignment")
    return pd.concat(records, ignore_index=True)


def fetch(frame, work, prior):
    dest = work / "tx"
    dest.mkdir(parents=True, exist_ok=True)
    def pull(path):
        output = dest / path.split("/")[-1]
        if not output.exists():
            for folder in prior:
                sample = folder / output.name
                if sample.is_file():
                    shutil.copyfile(sample, output)
                    break
        return tx.load(dest, path, True)

    log = pull(tx.RUNS)
    pull(tx.STATIONS)
    names = dl.registry(work)
    paths = []
    for month in MONTHS:
        obs = pull(tx.obs_path(month))
        codes = sorted(set(frame[frame.month == month].code).intersection(names, obs["sites"]))
        paths.extend(tx.urls(log, month, {k: names[k] for k in codes}).values())
    print("Station months requested", len(paths), flush=True)
    with ThreadPoolExecutor(5) as pool:
        for i, data in enumerate(pool.map(pull, paths), 1):
            if i % 20 == 0:
                print(i, flush=True)


def read_month(cache, month, code, registry, obs, path):
    """The same geometry and clocks as air5, before cutting to historic dates."""
    f = cache / "tx" / path.split("/")[-1]
    item = json.loads(f.read_bytes())
    header = item["header"]
    site, name = obs["sites"][code], registry[code]
    series = item[name]
    n = calendar.monthrange(int(month[:4]), int(month[4:]))[1]
    keys = ("cell_size_x", "cell_size_y", "origin_x", "origin_y", "cell_number_x", "cell_number_y")
    if (header["siteList"] != [name] or site["Model_Code"] != name
            or tuple(header[k] for k in keys) != (4, 4, -324, -1584, 189, 234)
            or site["GMT_Offset"] != a.OFFSET or series["gmt_offset"] != a.OFFSET
            or obs["dataType"] != "1h" or any(doc["dateStart"] != month+"01" or
               doc["dateEnd"] != month+str(n) for doc in (obs, header))):
        raise ValueError("TCEQ date, site, offset or grid mismatch")
    x, y = a.grid(series["longitude"], series["latitude"], a.MODELS[1])
    if (abs(x-series["i"]) > .005 or abs(y-series["j"]) > .005 or
            (series["latitude"], series["longitude"]) != (site["Latitude"], site["Longitude"])):
        raise ValueError("TCEQ published coordinates disagree")
    model, measurement = series["data"]["O3"]["bilinear"], obs["data"]["O3"][name]
    if len(model) != 24*n or len(measurement) != 24*n:
        raise ValueError("Incomplete TCEQ month")
    times = pd.date_range(month+"01", periods=n*24, freq="h", tz="UTC") - a.OFFSET*a.HOUR
    return pd.DataFrame(dict(start_utc=times, modeled=model, tceq=measurement)), site


def pair(frame, work):
    names = dl.registry(work)
    source = work / "tx"
    sources, audits, pairs = [], [], []

    def add(path):
        sources.append(dict(url=tx.ROOT+path, sha256=a.digest(source / path.split("/")[-1])))

    log = tx.load(source, tx.RUNS)
    add(tx.RUNS)
    add(tx.STATIONS)
    for month, group in frame.groupby("month"):
        obs = tx.load(source, tx.obs_path(month))
        add(tx.obs_path(month))
        paths = tx.urls(log, month, names)
        for code, block in group.groupby("code"):
            row = block.iloc[0]
            audit = dict(window=row.window, month=month, site=row.site, role=row.role,
                         observations=len(block), accepted=0, complete_days=0)
            audits.append(audit)
            if code not in names or code not in obs["sites"]:
                audit["status"] = "no_unique_cams_match"
                continue
            sim, site = read_month(work, month, code, names, obs, paths[code])
            add(paths[code])
            if (len(block[["longitude", "latitude"]].drop_duplicates()) != 1 or
                    not a.position(site["Longitude"], site["Latitude"], row.longitude,
                                   row.latitude, a.MODELS[1])[1]):
                audit["status"] = "different_footprint"
                continue
            joined = block.merge(sim, on="start_utc", how="left", validate="one_to_one")
            values = joined[["o3_ppb", "modeled", "tceq"]].to_numpy(dtype=float)
            good = (np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
                    & (np.abs(values[:, 0] - np.trunc(values[:, 2])) <= 1e-6))
            accepted = joined[good].copy()
            days = (accepted.start_utc + a.OFFSET*a.HOUR).dt.date
            audit.update(status="checked", accepted=len(accepted),
                         complete_days=int(days.value_counts().eq(24).sum()))
            pairs.append(accepted)
    if len({r["url"] for r in sources}) != len(sources):
        raise ValueError("Duplicate source URL")
    pairs = pd.concat(pairs, ignore_index=True)
    if pairs.duplicated(["site", "start_utc"]).any():
        raise ValueError("Duplicate pair")
    return pairs, pd.DataFrame(audits), pd.DataFrame(sources)


def freeze(pairs):
    dev = pairs[pairs.role.eq("development")].copy()
    if dev.empty or set(dev.code) & set(a.targets()):
        raise ValueError("Incomplete or contaminated development sample")
    starts = {v["case"]: pd.Timestamp(v["proposed_start_utc"]) for v in LOCK["cases"]}
    limit = dev.window.map(starts)
    values = dev[["o3_ppb", "modeled"]].to_numpy(dtype=float)
    # Recheck the paired input itself. NaT comparisons otherwise miss unknown cases.
    if (limit.isna().any() or dev.start_utc.isna().any()
            or not dev.start_utc.eq(dev.start_utc.dt.floor("h")).all()
            or not dev.end_utc.eq(dev.start_utc + a.HOUR).all()
            or (dev.start_utc < limit - pd.Timedelta(days=30)).any()
            or (dev.end_utc > limit).any()
            or dev.duplicated(["site", "start_utc"]).any()
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Invalid historic sample in development window")
    dev["hour"] = dev.start_utc.dt.hour
    dev["residual"] = dev.o3_ppb - dev.modeled
    group = dev.groupby(["window", "site", "hour", "longitude", "latitude"])
    rules = group.residual.agg(["count", "median"]).reset_index()
    if rules.duplicated(["window", "site", "hour"]).any():
        raise ValueError("Unstable development position")
    return rules[rules["count"] >= 15].copy()


def weighted_residual(candidates, site, lon, lat):
    """Apply the round-six IDW kernel to prior medians, never to target observations."""
    if candidates.site.duplicated().any() or candidates.site.eq(site).any():
        raise ValueError("Invalid historic donor")
    values = candidates[["longitude", "latitude", "median"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite([lon, lat]).all():
        raise ValueError("Invalid donor calibration")
    p, q = np.radians(lat), np.radians(candidates.latitude)
    angle = np.sin((q-p)*.5)**2 + np.cos(q)*np.cos(p)*np.sin(np.radians(candidates.longitude-lon)*.5)**2
    km = 12742*np.arcsin(np.sqrt(np.clip(angle, 0, 1)))
    nearest = candidates.assign(km=km).loc[km.gt(0) & km.le(150)].sort_values(["km", "site"]).head(3)
    if len(nearest) != 3:
        return 0., ""
    return float(np.average(nearest["median"], weights=nearest.km**-2)), "|".join(nearest.site)


def apply(rules):
    import hashlib

    controls = {"air5/paired.csv": "e789e64eb9108ff83e7e3b412af162e91b2722b328164cbf4f51b6544cbabfde",
                "air6/targets.csv": "4e055fb38397146a9552ac58b8763a4a54e64e0ea99879412063e837bff93b11"}
    for name, expected in controls.items():
        if hashlib.sha256((BASE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError("Frozen evaluation cohort changed")
    panel = pd.read_csv(BASE / "air5/paired.csv", dtype={"window": str}, parse_dates=["utc"])
    targets = pd.read_csv(BASE / "air6/targets.csv", dtype={"window": str}).set_index(["window", "site"])
    out = []
    for case in LOCK["cases"]:
        start = pd.Timestamp(case["proposed_start_utc"])
        month = start.strftime("%Y%m")
        cohort = panel[panel.window.eq(month) & panel.model.eq(a.MODELS[1])]
        history = rules[rules.window.eq(case["case"])]
        for site, data in cohort.groupby("site"):
            loc = targets.loc[(month, site)]
            part = data.sort_values("utc")
            if not pd.DatetimeIndex(part.utc).equals(pd.date_range(start, periods=24, freq="h")):
                raise ValueError("Incomplete original station day")
            for row in part.itertuples():
                # Use only the frozen historic residual as input to the same spatial averaging.
                candidates = history[history.hour.eq(row.utc.hour)]
                delta, donors = weighted_residual(candidates, site, loc.longitude, loc.latitude)
                out.append(dict(window=month, site=site, utc=row.utc, donors=donors,
                                observed_ppb=row.observed_ppb, raw_ppb=row.modeled_ppb,
                                correction_ppb=delta, proposed_ppb=max(0., row.modeled_ppb + delta)))
    if len(out) != 288:
        raise ValueError("Expected twelve complete held days")
    return pd.DataFrame(out)


def summary(result):
    scores = []
    for window, data in [*result.groupby("window"), ("all", result)]:
        for method in ("raw", "proposed"):
            column = method + "_ppb"
            error = data[column] - data.observed_ppb
            peaks = []
            for _, rows in data.groupby(["window", "site"]):
                delta = abs(rows[column].to_numpy().argmax() - rows.observed_ppb.to_numpy().argmax())
                peaks.append([abs(rows[column].max()-rows.observed_ppb.max()), delta])
            scores.append(dict(window=window, method=method, station_days=len(peaks), hours=len(data),
                               supported=int(data.donors.ne("").sum()), rmse=np.sqrt((error**2).mean()),
                               mae=error.abs().mean(), bias=error.mean(), peak_mae=np.mean(peaks, axis=0)[0],
                               peak_hour_mae=np.mean(peaks, axis=0)[1]))
    return pd.DataFrame(scores)


def evaluate(frame, work, dest):
    pairs, coverage, sources = pair(frame, work)
    expected = pd.read_csv(BASE / "camx8/sources.csv")
    if len(expected) != len(sources) or set(map(tuple, expected.values)) != set(map(tuple, sources.values)):
        raise ValueError("TCEQ inputs changed. Review as a separate snapshot.")
    frozen = freeze(pairs)
    scored = apply(frozen)
    scores = summary(scored)
    dest.mkdir(parents=True, exist_ok=False)
    for name, report in (("sources", sources), ("coverage", coverage), ("frozen", frozen),
                         ("applied", scored), ("scores", scores)):
        report.to_csv(dest / (name + ".csv"), index=False, lineterminator="\n", float_format="%.9f")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--reuse", type=Path, nargs="*", default=[])
    cli.add_argument("--report", type=Path)
    args = cli.parse_args()
    df = history(args.source)
    if args.fetch:
        fetch(df, args.work, args.reuse)
    if args.report:
        evaluate(df, args.work, args.report)
