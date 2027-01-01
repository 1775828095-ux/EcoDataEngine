"""Replay published 2019 comparisons from paired data without SWAT+ or retraining."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from swat17_extend import OLD, FOLLOW, roster
from swat8_review import shared
from swat_arms import ARMS
from swat_results import YEAR_DAYS, metrics

EPS = 1e-9
BATCHES = {"calendar": OLD.parent / "calendar/2019", "swat3": FOLLOW / "swat3",
           "swat4": FOLLOW / "swat4/2019"}


def read(path):
    return pd.read_csv(path, dtype={k: str for k in ("huc", "site", "huc8", "station_id", "zone")})


def write(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def verdict(delta):
    return "tie" if abs(delta) < EPS else "better" if delta < 0 else "worse"


def omit_week(obs, simulated, control):
    """Exclude one full calendar week at a time; never fill USGS gaps or rescore a policy."""
    good = np.isfinite(obs)
    if (len(obs) != 365 or good.sum() < 120 or not np.isfinite([simulated, control]).all()
            or np.isinf(obs).any()):
        raise ValueError("Expected aligned full-year flows and at least 120 eligible dates")
    window = np.ones(7)
    keep = good.sum() - np.convolve(good, window, mode="valid")
    def errors(values):
        sq = np.where(good, (obs - values) ** 2, 0.)
        return np.sqrt(np.maximum(0., sq.sum() - np.convolve(sq, window, mode="valid")) / keep)
    diffs = errors(simulated) - errors(control)
    return dict(lowest=diffs.min(), highest=diffs.max(), worst_start=str(YEAR_DAYS[diffs.argmax()].date()),
                worse_windows=int((diffs >= EPS).sum()))


def check_days(pairs, scores, station, count):
    if (not pd.DatetimeIndex(pairs.date).equals(YEAR_DAYS) or not pairs.site.eq(station).all()
            or not pairs.eligible.isin([0, 1]).all() or not pairs.observed.notna().equals(pairs.eligible.eq(1))
            or pairs.eligible.sum() != count or not np.isfinite(pairs[list(ARMS)]).all().all()
            or pairs[list(ARMS)].lt(0).any().any() or set(scores.index) != set(ARMS)
            or not scores.index.is_unique or not scores.site.eq(station).all()):
        raise ValueError("Not the same frozen station, year, mask or comparisons")
    valid = pairs[pairs.eligible.eq(1)].set_index("date")
    for key in ARMS:
        stored = scores.loc[key]
        for name, value in metrics(valid.observed, valid[key]).items():
            if not (value == stored[name] if isinstance(value, str)
                    else np.isclose(value, stored[name], atol=1e-8, rtol=0)):
                raise ValueError(f"Paired data differ from archive: {station} {key} {name}")


def compare(h, batch, site, results, pairs):
    actual = results.loc["delivered"]
    for control in ARMS[:-1]:
        base = results.loc[control]
        change = actual.rmse - base.rmse
        stress = omit_week(pairs.observed.to_numpy(), pairs.delivered.to_numpy(), pairs[control].to_numpy())
        yield dict(huc=h, batch=batch, site=site, control=control, n=actual.n,
                   delta_rmse=change, result=verdict(change), delta_nse=actual.nse - base.nse,
                   delta_kge=actual.kge - base.kge, delta_abs_pbias_pp=abs(actual.pbias) - abs(base.pbias),
                   delta_abs_peak=abs(actual.peak_error_m3s) - abs(base.peak_error_m3s),
                   delta_abs_lag=abs(actual.peak_lag_days) - abs(base.peak_lag_days), **stress)


def report(folder):
    all_sources = dict(BATCHES, swat17=folder)
    daily = pd.concat([read(p / "daily.csv") for p in (FOLLOW / "swat8review", folder)], ignore_index=True)
    daily["date"] = pd.to_datetime(daily.date)
    network = pd.concat([read(p / "rain_network.csv") for p in (FOLLOW / "swat8review", folder)], ignore_index=True)
    overlap = shared(network)
    double = set(overlap.left_huc) | set(overlap.right_huc)
    prev, changes, exposure, arms = set(), [], [], []
    enrolled = set()
    for batch, source in all_sources.items():
        cases = read((OLD if batch == "calendar" else source) / "cases.csv")
        registered = {r["huc"]: r["site"] for r in roster()}
        if batch == "swat17" and dict(zip(cases.huc8, cases.station_id)) != registered:
            raise ValueError("Different 15-basin enrollment")
        scores = read(source / "scores.csv")
        proxy = read(source / "upstream_proxy.csv").set_index("huc", verify_integrity=True)
        zones = read(source / ("zone_audit.csv" if batch == "calendar" else "weather_review.csv"))
        if (not cases.huc8.is_unique or set(cases.huc8) & enrolled or not cases.station_id.is_unique
                or set(cases.station_id) & prev or not cases.year.eq(2019).all()
                or not cases.external_recalls.eq(0).all()
                or any(set(cases.huc8) != set(group) for group in (scores.huc, proxy.index, zones.huc))
                or zones.duplicated(["huc", "zone"]).any()):
            raise ValueError("Missing cases, external inflow, wrong dates or duplicate station")
        enrolled.update(cases.huc8)
        prev.update(cases.station_id)
        for case in cases.itertuples():
            h = case.huc8
            result = scores[scores.huc.eq(h)].set_index("arm", verify_integrity=True)
            days = daily[daily.huc.eq(h)]
            check_days(days, result, case.station_id, case.eligible_days)
            changes.extend(compare(h, batch, case.station_id, result, days))
            delivered = result.loc["delivered"]
            upstream = network[network.huc.eq(h)]
            local = zones[zones.huc.eq(h)]
            if (len(local) * 365 != delivered.checked_rain_days or not upstream.zone.is_unique
                    or upstream.changed.sum() != delivered.upstream_changes
                    or local.changed_days.sum() != delivered.changed_rain_days
                    or set(upstream.zone) != set(local[local.connected.eq(1)].zone)
                    or len(upstream) != proxy.loc[h, "linked"]):
                raise ValueError("Inconsistent upstream network or changed-day counts")
            support = proxy.loc[h]
            if local[local.connected.eq(1)].proxy_n.sum() != support.zone_days:
                raise ValueError("Different proxy support for the same gauge")
            baseline = result.loc["single"]
            for key in ARMS:
                r = result.loc[key]
                if (r.checked_rain_days != len(local) * 365 or not 0 <= r.max_rain_error_mm <= .00051
                        or r.changed_flow_days != days[key].ne(days.single).sum()):
                    raise ValueError("Inconsistent model readback or flow response")
                arms.append(dict(huc=h, site=case.station_id, batch=batch, arm=key, n=r.n, run=r.run,
                                 changed=r.changed_rain_days, upstream=r.upstream_changes,
                                 rain_n=support.zone_days, rain_rmse=support["proxy_rmse_" + key],
                                 delta_rain_rmse=support["proxy_rmse_" + key] - support.proxy_rmse_single,
                                 response_days=int((days.eligible.eq(1) & days[key].ne(days.single)).sum()),
                                 flow_rmse=r.rmse, delta_flow_rmse=r.rmse - baseline.rmse,
                                 result=verdict(r.rmse - baseline.rmse), nse=r.nse, kge=r.kge, pbias=r.pbias,
                                 peak_error=r.peak_error_m3s, lag=r.peak_lag_days,
                                 delta_abs_peak=abs(r.peak_error_m3s) - abs(baseline.peak_error_m3s)))
            wet_delta = support.proxy_rmse_delivered - support.proxy_rmse_single
            exposure.append(dict(huc=h, site=case.station_id, batch=batch, n=case.eligible_days,
                                 shared_stations=h in double, zones=len(local), accepted=local.accepted.sum(),
                                 upstream_zones=len(upstream), changed=delivered.changed_rain_days,
                                 upstream=delivered.upstream_changes, upstream_direct=upstream.direct.sum(),
                                 response_days=int((days.eligible.eq(1) & days.delivered.ne(days.single)).sum()),
                                 reference_days=support.zone_days, delta_rain_rmse=wet_delta,
                                 delta_flow_rmse=delivered.rmse - result.loc["single", "rmse"],
                                 delta_peak_abs=abs(delivered.peak_error_m3s) - abs(result.loc["single", "peak_error_m3s"])))
    if len(enrolled) != 50 or set(daily.huc) != enrolled or set(network.huc) != enrolled:
        raise ValueError("Not exactly 50 distinct basins")
    diff = pd.DataFrame(changes)
    joint = []
    for label, subset in [("all", diff), ("additional", diff[diff.batch.eq("swat17")])]:
        for control, group in subset.groupby("control", sort=False):
            row = dict(sample=label, control=control, basins=len(group), days=group.n.sum(),
                       mean_delta_rmse=group.delta_rmse.mean(), median_delta_rmse=group.delta_rmse.median(),
                       median_delta_abs_peak=group.delta_abs_peak.median(),
                       better_all_week_omissions=int((group.result.eq("better") & group.highest.lt(-EPS)).sum()))
            for status in ("better", "tie", "worse"):
                values = group[group.result.eq(status)].delta_rmse
                row[status] = len(values)
                row[status + "_mean_delta_rmse"] = values.mean()
            joint.append(row)
    for name, frame in (("comparisons", diff), ("arms", pd.DataFrame(arms)),
                        ("exposure", pd.DataFrame(exposure)),
                        ("summary", pd.DataFrame(joint)), ("shared", overlap)):
        write(frame, folder / (name + ".csv"))
    return daily, diff


def plot(folder, daily, comparisons):
    """Show both reference arms and the largest changes against raw inputs."""
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.lines import Line2D
    import matplotlib.dates as mdates

    fonts = {f.name for f in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in fonts), None)
    if not family:
        raise ValueError("Install a Chinese font for the downstream comparison figure")
    ink, blue, rust, soft = "#162E46", "#087773", "#BB4C2F", "#DDDFE6"
    mpl.rcParams.update({"font.family": ["DejaVu Sans", family], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink, "text.color": ink})
    deltas = comparisons.pivot(index="huc", columns="control", values="delta_rmse")
    deltas = deltas.sort_values(["single", "fixed"])
    added = set(comparisons[comparisons.batch.eq("swat17")].huc)
    fig = plt.figure(figsize=(15, 10.8))
    fig.text(.037, .95, "SWAT+    2019 年河段日流量对照", fontsize=20, weight="bold")
    fig.text(.037, .913, f"{len(deltas)} 个不同流域，{daily.eligible.sum():,} 个合格站日。每个流域按同一批日期比较，保留未改变输入的案例。", fontsize=11)
    fig.text(.037, .855, "交付方案与两种对照的 RMSE 差值", fontsize=13, weight="bold")
    fig.text(.037, .819, "负值表示误差降低。两列横轴尺度不同。带底色的是本次新增流域。", fontsize=9.5)
    for i, (key, title) in enumerate([("single", "交付减单源"), ("fixed", "交付减固定各半")]):
        ax = fig.add_axes([.095 + i * .198, .093, .172, .672])
        ax.set_title(title + "（m³/s）", fontsize=10, pad=11, color=ink)
        ax.axvline(0, color="#8C9FAD", lw=.8)
        for j, (h, r) in enumerate(deltas.iterrows()):
            v = r[key]
            if h in added:
                ax.axhspan(j - .48, j + .48, color="#EAF2F7", zorder=-1)
            color = {"better": blue, "worse": rust, "tie": "#8E99A5"}[verdict(v)]
            ax.hlines(j, 0, v, color=color, lw=1.3)
            ax.scatter(v, j, color=color, s=14, zorder=2)
        ax.set_yticks(range(len(deltas)), deltas.index if not i else [], fontsize=7.6)
        ax.set_ylim(len(deltas) - .5, -.5)
        ax.tick_params(length=0)
        ax.grid(axis="x", color=soft, lw=.4)
    fig.text(.522, .855, "与单源相比，改善和退化幅度最大的流域", fontsize=13, weight="bold")
    styles = [("single", "单源", "#9D4F22", 1.3, "-"), ("fixed", "固定各半", "#B1A084", 1., ":"),
              ("uniform", "统一", "#7462A9", .85, "--"), ("candidate", "复核前", "#729BB0", .9, "-."),
              ("delivered", "交付", blue, 1.4, "-"), ("observed", "实测", ink, 1.15, "-")]
    handles = [Line2D([0], [0], color=c, lw=1.6, ls=ls, label=label) for _, label, c, _, ls in styles]
    fig.legend(handles=handles, ncol=6, frameon=False, bbox_to_anchor=(.512, .843),
               loc="upper left", fontsize=9.3, handlelength=1.8, columnspacing=1.25)
    for pos, h in enumerate((deltas.index[0], deltas.index[-1])):
        data = daily[daily.huc.eq(h)]
        ax = fig.add_axes([.553, .48 - .363 * pos, .407, .245])
        for key, _, c, lw, ls in styles:
            ax.plot(data.date, data[key], color=c, lw=lw, ls=ls)
        ax.grid(axis="y", color=soft, lw=.65)
        ax.set_xlim(YEAR_DAYS[0], YEAR_DAYS[-1])
        ax.set_ylim(bottom=0)
        ax.set_ylabel("日均流量（m³/s）")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m 月"))
        ax.tick_params(length=0)
        ax.set_title(f"HUC8 {h}   /   USGS {data.site.iloc[0]}   /   ΔRMSE {deltas.loc[h, 'single']:+.5f} m³/s",
                     loc="left", fontsize=10.8, pad=12, color=ink)
    fig.text(.52, .04, "实测空白为未通过流量质量核验的日期。相同或接近的模拟曲线可能重叠。", fontsize=9.5)
    fig.savefig(folder / "flow.png", dpi=215, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    plot(args.folder, *report(args.folder))
