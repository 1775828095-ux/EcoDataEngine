"""Test frozen TX19 CAMx surface corrections on subsequent days, alongside CMAQ.

Use the unchanged Air5 site archives and station checks. No model integrations.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import camx8_history as h, camx_ozone as aqs
else:
    import camx8_history as h
    import camx_ozone as aqs

a, tx = h.a, h.tx
CMAQ, CAMX = a.MODELS
ADJUSTED = "CAMx_720_history"
DAY = 24 * a.HOUR
PINS = {
    "camx8/frozen.csv": "e2d413a9fd3b341172bdfc015566a1b79cb71acb3be4ee6ce5e7c789d046fd0c",
    "air6/targets.csv": "4e055fb38397146a9552ac58b8763a4a54e64e0ea99879412063e837bff93b11",
    "air5/archive.json": "af4a5b7bcdda4f0296705948ebc021a0b832732d54db7af7c39fc1c39ce1f978",
    "tx19/manifest.json": "dc0300f20b41c438f4f954d1b9ef7e1a7af58c68d4d01b189608473a2c952830",
}


def periods():
    for month in tx.DATES:
        original = a.ref.STARTS[month]
        end = original + pd.offsets.MonthEnd()
        yield month, pd.date_range(original + DAY, end, freq="D")


def freeze():
    for name, expected in PINS.items():
        if sha256((h.BASE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Changed archive input {name}")
    rules = pd.read_csv(h.BASE / "camx8/frozen.csv")
    targets = pd.read_csv(h.BASE / "air6/targets.csv", dtype={"window": str})
    # One station has no AQS row on the original May day. Its registered
    # position is stable in July and September; do not drop later May days.
    targets = targets.loc[targets.window.isin(tx.DATES), ["site", "longitude", "latitude"]].drop_duplicates()
    if len(targets) != 9 or targets.site.duplicated().any():
        raise ValueError("Missing or unstable target position")
    if set(rules.site) & set(targets.site):
        raise ValueError("Held station in the frozen correction")
    changes = []
    for month, starts in periods():
        original = starts[0] - DAY
        by_hour = rules[rules.window == original.strftime("TX19-%m%d")].groupby("hour")
        for target in targets.sort_values("site").itertuples():
            for hour, group in by_hour:
                delta, donors = h.weighted_residual(group, target.site, target.longitude, target.latitude)
                changes.append(dict(month=month, site=target.site, utc_hour=hour, correction_ppb=delta, donors=donors))
    result = pd.DataFrame(changes)
    if len(result) != 9 * 3 * 24 or result.duplicated(["month", "site", "utc_hour"]).any():
        raise ValueError("Incomplete frozen schedule")
    return result


def holdout(archive):
    if aqs.digest(archive) != h.LOCK["sha256"]:
        raise ValueError("AQS archive changed")
    raw, total = aqs.read_texas(archive)
    valid = aqs.clean(raw)
    if (total != h.LOCK["national_rows"] or len(valid) != h.LOCK["eligible_texas_rows"]
            or valid.groupby("role").site.nunique().to_dict() != h.LOCK["sites"]):
        raise ValueError("Original AQS selection changed")
    return valid[valid.role == "holdout"]


def sources(cache):
    # Check all objects used, including the model directory and the 3 observation files.
    required = json.loads((h.BASE / "air5/archive.json").read_bytes())["sources"]
    records = {row["url"]: row for row in required}
    folder = cache / "tx"
    roster, log = tx.names(folder), tx.load(folder, tx.RUNS)
    paths = [tx.RUNS, tx.STATIONS]
    for month in tx.DATES:
        paths += [tx.obs_path(month), *tx.urls(log, month, roster).values()]
    for path in paths:
        if a.digest(folder / path.split("/")[-1]) != records[tx.ROOT + path]["sha256"]:
            raise ValueError("TCEQ station file changed")
    for month in tx.DATES:
        cmaq, meta = a.read_cmaq_month(cache, month)
        source = records[meta["url"]]
        if any(source[key] != meta[key] for key in ("sha256", "etag", "records")):
            raise ValueError("EQUATES extract changed")
        obs = tx.load(folder, tx.obs_path(month))
        for code, path in tx.urls(log, month, roster).items():
            sim, loc = h.read_month(cache, month, code, roster, obs, path)
            camx = sim.rename(columns={"start_utc": "utc", "modeled": "O3_mod", "tceq": "O3_ob"})
            camx = camx.assign(Longitude=loc["Longitude"], Latitude=loc["Latitude"])
            station = "TX-" + code[2:5] + "-" + code[5:]
            yield month, station, {CAMX: camx, CMAQ: cmaq[cmaq.SiteId == code]}


def day_score(truth, prediction):
    if len(truth) != 24 or len(prediction) != 24 or not np.isfinite([truth, prediction]).all():
        raise ValueError("Incomplete station-day")
    error = prediction - truth
    return dict(hours=24, rmse=np.sqrt(np.mean(error**2)), mae=np.mean(abs(error)),
                bias=np.mean(error), peak_ae=abs(prediction.max()-truth.max()),
                peak_time_ae=abs(prediction.argmax()-truth.argmax()))


def measure(held, cache, schedule):
    """Track every station-day, including those excluded before scoring."""
    days, coverage, hourly = [], [], []
    targets = pd.read_csv(h.BASE / "air6/targets.csv", dtype={"window": str})
    locations = targets[targets.window.isin(tx.DATES)].set_index("site")
    expected = locations[["longitude", "latitude"]].groupby(level=0).first()
    for site, rows in held.groupby("site"):
        if site not in expected.index or not (rows[["longitude", "latitude"]] == expected.loc[site]).all().all():
            raise ValueError("AQS held location changed")
    dates = dict(periods())
    for month, site, fields in sources(cache):
        observations = held[held.site == site]
        rules = schedule[(schedule.month == month) & (schedule.site == site)].set_index("utc_hour")
        for lag, start in enumerate(dates[month], 1):
            key = dict(window=month, site=site, lag=lag, date=start.strftime("%Y-%m-%d"))
            frame = observations[observations.start_utc.between(start, start+DAY, inclusive="left")]
            for model, field in fields.items():
                sim = field[field.utc.between(start, start+DAY, inclusive="left")]
                record = dict(**key, model=model, observations=len(frame),
                              matched=len(set(frame.start_utc) & set(sim.utc)))
                try:
                    matched, status = a.align_day(model, month, site, frame, sim, start)
                except a.ObservationMismatch:
                    matched, status = None, dict(status="observation_mismatch")
                except a.MissingEndpoint:
                    matched, status = None, dict(status="missing_value")
                coverage.append({**record, **status})
                if matched is None:
                    continue
                pair = matched.sort_values("utc")
                if not pd.DatetimeIndex(pair.utc).equals(pd.date_range(start, periods=24, freq="h")):
                    raise ValueError("Changed assessment hours")
                truth, raw = pair.observed_ppb.to_numpy(), pair.modeled_ppb.to_numpy()
                days.append(dict(**key, model=model, **day_score(truth, raw)))
                hourly.append(pair[["site", "utc", "observed_ppb"]].assign(
                    longitude=frame.longitude.iloc[0], latitude=frame.latitude.iloc[0],
                    **{model: raw}))
                if model == CAMX:
                    adjustments = rules.loc[pair.utc.dt.hour]
                    adjusted = np.maximum(0., raw + adjustments.correction_ppb.to_numpy())
                    hourly[-1][ADJUSTED] = adjusted
                    days.append(dict(**key, model=ADJUSTED, supported=int(adjustments.donors.ne("").sum()),
                                     **day_score(truth, adjusted)))
    paired = pd.concat(hourly, ignore_index=True)
    columns = ["site", "utc", "longitude", "latitude", "observed_ppb"]
    if paired.groupby(["site", "utc"]).observed_ppb.nunique().gt(1).any():
        raise ValueError("CAMx and CMAQ endpoints disagree")
    return pd.DataFrame(coverage), pd.DataFrame(days), paired.groupby(columns, as_index=False).first()


def summarize(days):
    if days.duplicated(["site", "date", "model"]).any() or not days.hours.eq(24).all():
        raise ValueError("Duplicate or incomplete station-day")
    endpoints = days.groupby(["site", "date"]).model.agg(set)
    if not all((CAMX in names) == (ADJUSTED in names) for names in endpoints):
        raise ValueError("Mismatched CAMx comparisons")
    common = days.groupby(["site", "date"]).model.transform("nunique") == 3
    scores = []
    for scope, table in [("eligible", days), ("common", days[common])]:
        for model, g in table.groupby("model"):
            lag = pd.cut(g.lag, [0, 7, 14, 31], labels=["D01-07", "D08-14", "D15+"])
            for window, block in [*g.groupby("window"), *g.groupby(lag, observed=True), ("all", g)]:
                scores.append(a.combine(scope, model, window, block))
    return pd.DataFrame(scores)


def verify_coverage(coverage, days):
    keys = ["date", "site", "model"]
    expected = {(t.strftime("%Y-%m-%d"), "TX-" + code[2:5] + "-" + code[5:], model)
                for _, times in periods() for t in times for code in a.targets() for model in a.MODELS}
    if set(map(tuple, coverage[keys].values)) != expected or coverage.duplicated(keys).any():
        raise ValueError("Coverage audit incomplete")
    complete = coverage[coverage.status.eq("complete")]
    scored = days[days.model.ne(ADJUSTED)]
    if (not complete[["observations", "matched"]].eq(24).all().all()
            or set(map(tuple, complete[keys].values)) != set(map(tuple, scored[keys].values))):
        raise ValueError("Scored station-days disagree with complete coverage")


def site_report(days):
    camx = days[days.model.isin([CAMX, ADJUSTED])]
    result = []
    for site, records in camx.groupby("site"):
        raw = records[records.model.eq(CAMX)].set_index("date").sort_index()
        adjusted = records[records.model.eq(ADJUSTED)].set_index("date").sort_index()
        if not raw.index.equals(adjusted.index):
            raise ValueError("Mismatched station dates")
        delta = adjusted.rmse - raw.rmse
        result.append(dict(site=site, days=len(raw), supported_hours=int(adjusted.supported.sum()),
                           improved=int(delta.lt(0).sum()), unchanged=int(delta.eq(0).sum()),
                           worse=int(delta.gt(0).sum()), rmse_raw=np.sqrt(raw.rmse.pow(2).mean()),
                           rmse_history=np.sqrt(adjusted.rmse.pow(2).mean()),
                           bias_raw=raw.bias.mean(), bias_history=adjusted.bias.mean(),
                           peak_raw=raw.peak_ae.mean(), peak_history=adjusted.peak_ae.mean()))
    return pd.DataFrame(result)


def run(archive, cache, output):
    schedule = freeze()
    output.mkdir(parents=True, exist_ok=False)
    schedule.to_csv(output / "frozen.csv", index=False, float_format="%.12f", lineterminator="\n")
    schedule = pd.read_csv(output / "frozen.csv", dtype={"month": str}, keep_default_na=False)
    coverage, days, paired = measure(holdout(archive), cache, schedule)
    verify_coverage(coverage, days)
    scores = summarize(days)
    for name, frame in [("coverage", coverage), ("paired", paired), ("days", days),
                        ("scores", scores), ("sites", site_report(days))]:
        frame.to_csv(output / (name + ".csv"), index=False, float_format="%.9f", lineterminator="\n")
    print(scores[scores["sample"].eq("eligible")].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "cache", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
