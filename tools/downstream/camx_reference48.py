"""Audit two days of official CAMx 7.40 reference averages, never as local fusion runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Proj

if __package__:
    from . import camx_aqs2016 as aqs, camx_public as official, camx_restart_review as prior
else:
    import camx_aqs2016 as aqs, camx_public as official, camx_restart_review as prior


PLAN = Path(__file__).resolve().parents[2] / "docs/validation/downstream/camx/reference48_plan.md"
PLAN_SHA = "15b5922e23c00b7133c9b176751901f20fad31722923ddc546f2a1ad333e0e9d"
REPLAY = "35df7d59e7f38e629ed537345940046bf7e2a06ccf9a4d7abfd76b02fb15fdf3"
HASHES = {
    10: ["a7ce773c682c8eb23bf29c1eefa8bdd7a613cde57f8639179fdaf3b0365df0c6",
         "e2aa03c971d6a9f996d05bc8c6f2601ed0d344f78ed0d5b9c8d91ea298e6b139",
         "7e1a2c7ac174f13755663c213405361f586c63f8f232f5390ec839ccd684151b"],
    11: ["1f39d599c5c5bbd43c37f9861c5457de71d827b17aa0057459d67b4a514df48a",
         "f080bb8c42c46674552d87403831bb840113f55d3ecef878b8b64537f9a0b90b",
         "e1e95f402c4646e9b9343173bbddc4c7d2060ba17d16eb47b89504ca9edf4cfd"]}
HOURS = pd.date_range(aqs.START, periods=48, freq="h")
KEYS = ["site", "start_utc"]


def extract_archive(archive, frozen):
    if aqs.digest(archive) != aqs.ARCHIVE_SHA256:
        raise ValueError("Wrong AQS 2016 archive")
    with ZipFile(archive) as z:
        if z.namelist() != [aqs.CSV]:
            raise ValueError("Unexpected AQS files")
        with z.open(aqs.CSV) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="latin1", newline=""))
            cols = next(reader)
            date, state, county, site = [cols.index(k) for k in ("Date GMT", "State Code", "County Code", "Site Num")]
            ids = set(frozen.site)
            rows = [row for row in reader if row[date] in ("2016-06-10", "2016-06-11")
                    and "-".join([row[state], row[county], row[site]]) in ids]
    data = pd.DataFrame(rows, columns=cols)
    return pd.concat([aqs.clean(data, t).assign(start_utc=t) for t in HOURS], ignore_index=True)


def cohort(data, frozen):
    if (data.duplicated(KEYS).any() or frozen.site.duplicated().any() or
            not data.site.isin(frozen.site).all() or not data.start_utc.isin(HOURS).all() or
            not np.isfinite(data.observed_ppb).all()):
        raise ValueError("Unexpected observations or station identities")
    fixed = ["latitude", "longitude", "datum"]
    joined = data.merge(frozen[["site", *fixed]], on="site", validate="m:1", suffixes=("", "_prior"))
    changed = set(joined.loc[np.logical_or.reduce([joined[k] != joined[k+"_prior"] for k in fixed]), "site"])
    counts = data.groupby("site").size()
    complete = set(counts[counts == 48].index) - changed
    if not complete:
        raise ValueError("No unchanged 48-hour station records")
    report = dict(frozen=len(frozen), changed=len(changed), complete=len(complete),
                  incomplete_unchanged=len(frozen)-len(complete)-len(changed), eligible_hours=len(data))
    return data.loc[data.site.isin(complete)].copy(), frozen.loc[frozen.site.isin(complete)].copy(), report


def grid_check(ds):
    """Apply the existing ten-metre tolerance before touching station scores."""
    a = ds.attrs
    proj = Proj(proj="lcc", R=6370000, lon_0=a["XCENT"], lat_0=a["YCENT"],
                lat_1=a["P_ALP"], lat_2=a["P_BET"])
    x, y = proj(ds.longitude.values, ds.latitude.values, errcheck=True)
    dx = x - (a["XORIG"] + (np.arange(ds.sizes["COL"])+.5)*a["XCELL"])
    dy = y - (a["YORIG"] + (np.arange(ds.sizes["ROW"])[:, None]+.5)*a["YCELL"])
    if not np.isfinite(dx).all() or not np.isfinite(dy).all():
        raise ValueError("Unusable grid coordinates")
    return dict(conflicts=int(((abs(dx) > 10) | (abs(dy) > 10)).sum()), cells=int(dx.size),
                max_x_m=float(abs(dx).max()), max_y_m=float(abs(dy).max()),
                aux_x=list(map(float, ds.X.values[:3])), aux_y=list(map(float, ds.Y.values[:3])))


def reference(root, sites):
    grids, tables, files = {}, {1: [], 2: []}, {}
    checks = {}
    for day in (10, 11):
        for grid, suffix in enumerate(("out", "avrg.grd01.nc", "avrg.grd02.nc")):
            path = root / "reference740" / (official.PREFIX + f"201606{day}." + suffix)
            files[path.name] = aqs.digest(path)
            if files[path.name] != HASHES[day][grid]:
                raise ValueError("Unexpected official output " + path.name)
            if grid == 0:
                log = path.read_text(encoding="ascii", errors="replace")
                if ("END SIMULATION" not in log or f"Date/time: 16/06/{day+1} 00:00:00" not in log
                        or (day == 11 and "Read fine grid restart file" not in log)):
                    raise ValueError("No official two-day completion evidence")
                continue
            model = official.read_ozone(path, day, grid, 24)[:, 0]
            with xr.open_dataset(path, decode_times=False) as ds:
                if (ds.attrs.get("FILEDESC") != "AVERAGE" or not ds.attrs["CHEMISTRY"].startswith("CB6r5")
                        or ds.attrs["XCELL"] != ds.attrs["YCELL"] or ds.attrs["XCELL"] != {1: 36000, 2: 12000}[grid]):
                    raise ValueError("Changed grid, mechanism or time support")
                checks[path.name] = grid_check(ds)
                if checks[path.name]["conflicts"]:
                    if grid == 1:
                        raise ValueError("Invalid master coordinates")
                    continue
                mapped, geometry, _ = aqs.interior(ds, sites[["site", "latitude", "longitude", "datum"]],
                                                    aqs.START + pd.Timedelta(days=day-10))
            if grid == 1 and not mapped.set_index("site")[prior.CELLS].equals(sites.set_index("site")[prior.CELLS]):
                raise ValueError("Unexpected master station mapping")
            if grids.setdefault(grid, geometry) != geometry or mapped.empty:
                raise ValueError("Grid changed or no interior sites")
            base = mapped[["site", *prior.CELLS, "grid_lat", "grid_lon", "model_layer"]]
            for h, stamp in enumerate(HOURS[(day-10)*24:(day-9)*24]):
                tables[grid].append(base.assign(start_utc=stamp, model_ppb=model[h, mapped.row_0, mapped.col_0]))
    return {k: pd.concat(v, ignore_index=True) for k, v in tables.items() if len(v) == 48}, files, grids, checks


def match(observed, model):
    rows = observed.merge(model, on=KEYS, validate="1:1", how="left")
    if rows.isna().any().any() or not np.isfinite(rows.model_ppb).all():
        raise ValueError("Incomplete model coverage")
    return rows.assign(delta_ppb=rows.model_ppb-rows.observed_ppb,
                       end_utc=rows.start_utc + aqs.HOUR, day=rows.start_utc.dt.strftime("%Y-%m-%d"))


def daily_peaks(data):
    rows = []
    for (site, day), block in data.groupby(["site", "day"]):
        block = block.sort_values("start_utc")
        start = pd.Timestamp(day, tz="UTC")
        if not pd.DatetimeIndex(block.start_utc).equals(pd.date_range(start, periods=24, freq="h")):
            raise ValueError("Peak evaluation needs complete UTC days")
        peaks = {}
        for kind in ("observed", "model"):
            series = block[kind + "_ppb"].to_numpy()
            if not np.isfinite(series).all():
                raise ValueError("Nonfinite peak data")
            peaks[kind + "_peak_ppb"] = float(series.max())
            peaks[kind + "_peak_hour_utc"] = int(series.argmax())
        rows.append(dict(site=site, day=day, **peaks,
                         error_ppb=peaks["model_peak_ppb"]-peaks["observed_peak_ppb"],
                         error_h=peaks["model_peak_hour_utc"]-peaks["observed_peak_hour_utc"]))
    return pd.DataFrame(rows)


def risk_summary(delta):
    delta = np.asarray(delta, dtype=float)
    if not np.isfinite(delta).all() or delta.ndim != 1 or not len(delta):
        raise ValueError("Invalid error changes")
    return dict(lower=int((delta < 0).sum()), equal=int((delta == 0).sum()), higher=int((delta > 0).sum()),
                mean=float(delta.mean()), p50=float(np.median(delta)), p95=float(np.quantile(delta, .95)),
                largest_loss=float(delta.max()), largest_gain=float(-delta.min()))


def risk_in_replay(path, frozen):
    if aqs.digest(path) != REPLAY:
        raise ValueError("Changed pre-existing 01 UTC holdout")
    pairs = pd.read_csv(path)
    if (len(pairs) != len(frozen) or set(pairs.site) != set(frozen.site)
            or not pd.to_datetime(pairs.start_utc, utc=True).eq(HOURS[1]).all()
            or not np.array_equal(pairs.original_ppb, pairs.default_ppb)):
        raise ValueError("Changed preceding experiment cohort")
    results = []
    for k in ("fixed", "full", "trial", "default"):
        delta = ((pairs[k+"_ppb"] - pairs.observed_ppb).abs()
                 - (pairs.original_ppb - pairs.observed_ppb).abs())
        cells = pairs.assign(change=delta).groupby(prior.CELLS).change.agg(["min", "max", "size"])
        conflict = (cells["min"] < 0) & (cells["max"] > 0)
        loss = tuple(pairs.loc[delta.idxmax(), prior.CELLS]) if delta.max() > 0 else None
        gain = tuple(pairs.loc[delta.idxmin(), prior.CELLS]) if delta.min() < 0 else None
        results.append(dict(arm=k, **risk_summary(delta),
                            multi_site_cells=int((cells["size"] > 1).sum()),
                            opposing_cells=int(conflict.sum()),
                            extreme_gain_and_loss_in_same_cell=(loss is not None and loss == gain)))
    return pd.DataFrame(results)


def summarize(pairs, peaks):
    results = []
    for label in ("all_36km", "common_36km", "common_12km"):
        if label not in set(pairs.scope):
            continue
        arm, daily = pairs.loc[pairs.scope == label], peaks.loc[peaks.scope == label]
        for day in ("2016-06-10", "2016-06-11", "both"):
            series = arm if day == "both" else arm.loc[arm.day == day]
            high = daily if day == "both" else daily.loc[daily.day == day]
            m = aqs.metrics(series)
            m["station_hours"] = m.pop("sites")
            results.append(dict(scope=label, day=day, stations=series.site.nunique(), station_days=len(high),
                                **m, peak_mae_ppb=high.error_ppb.abs().mean(), peak_bias_ppb=high.error_ppb.mean(),
                                peak_time_mae_h=high.error_h.abs().mean(), peak_time_bias_h=high.error_h.mean()))
    return pd.DataFrame(results)


def contrasts(pairs, peaks):
    results = []
    for label, data, keys, error in (("hourly_ppb", pairs, KEYS, "delta_ppb"),
                                      ("peak_ppb", peaks, ["site", "day"], "error_ppb"),
                                      ("peak_time_h", peaks, ["site", "day"], "error_h")):
        joined = data.loc[data.scope != "all_36km"].pivot(index=keys, columns="scope", values=error).abs()
        results.append(dict(metric=label, **risk_summary(joined.common_12km - joined.common_36km)))
    return pd.DataFrame(results)


def plot(pairs, peaks, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained")
    names = dict(common_36km="Master 36 km", common_12km="Nest 12 km")
    colors = ["#2f5e83", "#b4541f"]
    if "common_36km" not in set(pairs.scope):
        names = dict(all_36km="Master 36 km")
    selected = pairs.loc[pairs.scope == next(iter(names))]
    axes[0].plot(range(48), selected.groupby("start_utc").observed_ppb.mean(), color="#262f30",
                 label="AQS observations", lw=2.2)
    for k, (scope, label) in enumerate(names.items()):
        table = pairs.loc[pairs.scope == scope]
        values = table.groupby("start_utc").model_ppb.mean()
        axes[0].plot(range(48), values, color=colors[k], label=label, lw=2.1, ls=["-", "--"][k])
        errors = peaks.loc[peaks.scope == scope].error_ppb.abs().sort_values().values
        axes[1].step(errors, np.arange(1, len(errors)+1)/len(errors), where="post",
                     color=colors[k], label=label, lw=2.1, ls=["-", "--"][k])
    axes[0].margins(y=.2)
    axes[0].axvline(24, color="#777777", lw=1, ls=":")
    axes[0].set_xticks(range(0, 48, 6), [f"Jun {t.day} {t.hour:02}:00" for t in HOURS[::6]])
    axes[0].set_ylabel("Site mean O₃ (ppb)")
    axes[0].set_title("Hourly ozone at the same stations (UTC)", loc="left")
    axes[1].set_xlabel("Absolute error in the daily maximum hourly concentration (ppb)")
    axes[1].set_ylabel("Share of station-days")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_title("Daily peak errors", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.legend(frameon=False, fontsize=9, ncols=3)
        ax.grid(alpha=.17)
    fig.suptitle("CAMx 7.40   •   Two-day official reference output", x=.035, ha="left",
                 fontsize=16, color="#183449", weight="bold")
    fig.supxlabel(f"10–11 June 2016   •   {selected.site.nunique()} complete sites   •   One episode"
                  "   •   Official reference only, no local correction.", fontsize=10)
    fig.savefig(target, dpi=240)
    plt.close(fig)


def run(root, previous, output):
    if hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PLAN_SHA:
        raise ValueError("Changed 48-hour assessment plan")
    frozen = prior.held_metadata(root / "public740/runs/master05")
    grids, files, geometry, checks = reference(root, frozen)
    replay = risk_in_replay(previous / "result/pairs.csv", frozen)
    raw = extract_archive(root / "checks/hourly_44201_2016.zip", frozen)
    observed, sites, counts = cohort(raw, frozen)
    common = set(sites.site) & set(grids[2].site) if 2 in grids else set()
    tables = []
    for scope, grid in (("all_36km", 1), ("common_36km", 1), ("common_12km", 2)):
        if not common and scope != "all_36km":
            continue
        subset = observed if scope == "all_36km" else observed.loc[observed.site.isin(common)]
        tables.append(match(subset, grids[grid]).assign(scope=scope))
    pairs = pd.concat(tables, ignore_index=True)
    peaks = pd.concat([daily_peaks(table).assign(scope=table.scope.iloc[0]) for table in tables], ignore_index=True)
    summary = summarize(pairs, peaks)
    tables = dict(pairs48=pairs, peaks48=peaks, reference48_metrics=summary,
                  restart_losses=replay)
    if common:
        tables["reference48_changes"] = contrasts(pairs, peaks)
    output.mkdir(parents=True)
    products = {}
    for key, frame in tables.items():
        path = output / (key + ".csv")
        frame.to_csv(path, index=False, lineterminator="\n")
        products[path.name] = aqs.digest(path)
    report = dict(plan_sha256=PLAN_SHA, prior_pairs_sha256=REPLAY, held_metadata_sha256=prior.EVAL,
                  source_sha256=aqs.ARCHIVE_SHA256, coverage=counts, common=len(common) if common else None, grid_checks=checks,
                  grids=geometry, files=files, products=products, local_solver_runs=0, new_episodes=0)
    prior.native.save(output / "reference48.json", report)
    plot(pairs, peaks, output / "reference48.png")
    print(summary.to_string(index=False))
    print(replay.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "previous", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root, args.previous, args.output)
