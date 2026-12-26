"""Describe timing and duration of the locked 11-hour ozone holdout. No tuning or runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import camx_window as previous
else:
    import camx_window as previous

DOC = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
WINDOW = DOC / "window"
PLAN = DOC / "camx3/plan.md"
PINS = {
    "plan.md": "217e4cd3128b9a9a81e80e39d963594332595ccc6735f2596c13df716c08c669",
    "pairs.csv": "ec126ea96c3c2a81232fc7b720777a6f6d983bb4d6bfdec718c0b56bbef0d117",
    "coverage.csv": "bedbd2a6c0ac05e4002ed98d98f6962f48d16b2d1c9a356a648eb86673dab713",
    "metrics.csv": "b236543243e7e50991c4a28683741499447ec8cd4b0f51d89c2f7b8e6a35e165",
    "peaks.csv": "e3bdab36114c354f07a6a3a7dc1420136dbdcf33f38f97d65d7e7a37059c72cb",
    "hourly.csv": "30db5273ee84ea62bc03bf8f2692d1bef8172348c1701f19765a1794f191ef00",
    "verification.json": "d1c5a397f8bb18c6e22d6f9e9decd3a3f4eee377584a08596aaa572fa6d154ff",
}
HOURS = tuple(range(2, 13))
BANDS = ((2, 6), (6, 10), (10, 13))
ARMS = ("original", "fixed", "full", "trial", "default")
COMPARISONS = (("fixed", "original"),) + tuple(
    (arm, ref) for arm in ("full", "trial", "default") for ref in ("original", "fixed"))
TOL = 1e-10


def verify_files():
    for name, expected in PINS.items():
        path = PLAN if name == "plan.md" else WINDOW / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source: {name}")
    return json.loads((WINDOW / "verification.json").read_bytes())


def check_panel(pairs, coverage):
    loc = ["site", "latitude", "longitude", "datum", "row_0", "col_0"]
    if (len(coverage) != 237 or not coverage.site.is_unique or len(pairs) != 1782
            or not coverage.eligible_hours.between(0, 11).all()
            or any(previous.aqs.role(r, c) != "evaluation" for r, c in zip(coverage.row_0, coverage.col_0))):
        raise ValueError("Unexpected evaluation cohort")
    expected = coverage.loc[coverage.eligible_hours.eq(11), loc]
    if (len(expected) != 162 or len(pairs.merge(expected, on=loc, validate="m:1")) != len(pairs)
            or pairs.duplicated(["site", "hour_utc"]).any() or set(pairs.hour_utc) != set(HOURS)):
        raise ValueError("Incomplete, displaced or duplicated held station hours")
    if (pairs.groupby(["row_0", "col_0", "hour_utc"])[[a + "_ppb" for a in ARMS]]
            .nunique().gt(1).any().any()):
        raise ValueError("Conflicting predictions for the same cell")
    values = pairs[[name + "_ppb" for name in (*ARMS, "observed")]].to_numpy()
    if not np.isfinite(values).all() or not pairs.default_ppb.equals(pairs.original_ppb):
        raise ValueError("Invalid concentrations or different fallback")


def load_panel():
    proof = verify_files()
    if (proof["complete"] != 162 or proof["frozen"] != 237 or proof["default_uses"] != "original"
            or tuple(proof["runs"]) != ARMS[:4] or proof["date_utc"] != "2016-06-10"
            or any(v["exit_code"] or not v["first_hour_identical"] for v in proof["runs"].values())):
        raise ValueError("Invalid prior native run verification")
    coverage = pd.read_csv(WINDOW / "coverage.csv")
    pairs = pd.read_csv(WINDOW / "pairs.csv")
    check_panel(pairs, coverage)
    for stem, actual in zip(("metrics", "peaks", "hourly"), previous.summarize(pairs), strict=True):
        pd.testing.assert_frame_equal(pd.read_csv(WINDOW / f"{stem}.csv"), actual,
                                      check_exact=False, atol=TOL, rtol=0)
    return pairs.sort_values(["site", "hour_utc"]).reset_index(drop=True)


def describe_peaks(data):
    """Input rows in ascending UTC order. argmax returns the first tied maximum."""
    index = data.argmax(axis=1)
    level = data.max(axis=1)
    return level, np.asarray(HOURS)[index], (data == level[:, None]).sum(axis=1)


def outcome(change):
    return np.select([change < -TOL, change > TOL], ["improved", "worse"], default="tied")


def counts(label, change):
    status = outcome(change)
    return {label + "_" + k: int((status == k).sum()) for k in ("improved", "tied", "worse")}


def rms(error, axis=None):
    return np.sqrt(np.mean(np.square(error), axis=axis))


def analyze(panel):
    """Use only paired rows already checked against the frozen primary report."""
    panel = panel.sort_values(["site", "hour_utc"])
    if panel.empty or any(tuple(h) != HOURS for _, h in panel.groupby("site").hour_utc):
        raise ValueError("Unbalanced panel")
    coords = panel.drop_duplicates("site")[["site", "row_0", "col_0"]]
    sites = coords.site.to_numpy()
    values = {k: panel[k + "_ppb"].to_numpy().reshape(len(sites), len(HOURS))
              for k in (*ARMS, "observed")}
    peaks = {k: describe_peaks(v) for k, v in values.items()}
    obs, when, ties = peaks["observed"]
    edge = np.isin(when, [HOURS[0], HOURS[-1]])
    details, timing, segments, scores = [], [], [], []
    for arm, ref in COMPARISONS:
        a, ah, _ = peaks[arm]
        b, bh, _ = peaks[ref]
        da = abs(a - obs) - abs(b - obs)
        dt = abs(ah - when) - abs(bh - when)
        loss = dt > 0
        joint = (da < -TOL) & loss
        key = dict(arm=arm, reference=ref)
        row = pd.DataFrame(dict(site=sites, row_0=coords.row_0.to_numpy(), col_0=coords.col_0.to_numpy(),
                                **key, observed_hour=when, observed_peak_count=ties,
                                observed_edge=edge, arm_hour=ah, reference_hour=bh,
                                arm_lag_h=ah-when, reference_lag_h=bh-when,
                                observed_peak_ppb=obs, arm_peak_ppb=a, reference_peak_ppb=b,
                                peak_abs_error_delta_ppb=da, peak_time_abs_error_delta_h=dt,
                                peak_change=outcome(da), timing_change=outcome(dt),
                                better_peak_worse_timing=joint))
        timing.append(dict(**key, sites=len(sites), **counts("peak", da), **counts("timing", dt),
                           delta_peak_mae_ppb=da.mean(), delta_timing_mae_h=dt.mean(),
                           timing_cost_h=int(dt[loss].sum()), timing_gain_h=int(-dt[dt < 0].sum()),
                           better_peak_worse_timing=int(joint.sum()),
                           worse_timing_at_edge=int((loss & edge).sum()),
                           worse_timing_with_ties=int((loss & (ties > 1)).sum()),
                           worse_timing_at_unique_interior=int((loss & ~edge & (ties == 1)).sum())))
        for start, end in BANDS:
            sl = slice(start - HOURS[0], end - HOURS[0])
            arm_err = (values[arm] - values["observed"])[:, sl]
            ref_err = (values[ref] - values["observed"])[:, sl]
            change = rms(arm_err, 1) - rms(ref_err, 1)
            row[f"rmse_delta_{start:02d}_{end:02d}_ppb"] = change
            segments.append(dict(**key, start_utc=start, end_utc=end, sites=len(sites),
                                 station_hours=arm_err.size, delta_rmse_ppb=rms(arm_err)-rms(ref_err),
                                 **counts("site", change)))
        details.append(row)
    for start, end in BANDS:
        for arm in ARMS:
            err = (values[arm] - values["observed"])[:, start-2:end-2]
            scores.append(dict(start_utc=start, end_utc=end, arm=arm, sites=len(sites),
                               station_hours=err.size, rmse_ppb=rms(err), mae_ppb=abs(err).mean(),
                               bias_ppb=err.mean()))
    context = dict(plan_sha256=PINS["plan.md"], sources={k: v for k, v in PINS.items() if k != "plan.md"},
                   independent_episodes_added=0, new_native_runs=0, unique_sites=len(sites),
                   paired_station_hours=len(panel), grid_cells=len(panel.groupby(["row_0", "col_0"])),
                   first_hour_peaks=int((when == 2).sum()), last_hour_peaks=int((when == 12).sum()),
                   repeated_peaks=int((ties > 1).sum()), repeated_at_edge=int((edge & (ties > 1)).sum()),
                   unique_interior_peaks=int((~edge & (ties == 1)).sum()))
    return dict(stations=pd.concat(details, ignore_index=True), peaks=pd.DataFrame(timing),
                bands=pd.DataFrame(scores), contrasts=pd.DataFrame(segments)), context


def plot(tables, out):
    import matplotlib.pyplot as plt

    trial = tables["stations"]
    trial = trial[(trial.arm == "trial") & (trial.reference == "original")]
    changed = trial[trial.timing_change != "tied"].sort_values(
        ["peak_time_abs_error_delta_h", "site"], ascending=[False, True])
    navy, teal, red, grey = "#173654", "#087F78", "#BF4B30", "#4E6477"
    with plt.rc_context({"svg.hashsalt": "camx-window-v3", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.18]})
        fig.subplots_adjust(left=.085, right=.955, bottom=.205, top=.72, wspace=.55)
        fig.text(.035, .90, "Ozone   /   One 11-hour holdout", size=19, weight="bold", color=navy)
        fig.text(.035, .84, "2016-06-10 UTC     •     162 stations on 127 cells     •     Trial correction, never adopted",
                 size=11, color=grey)
        ax, bx = axes
        for axis, title in zip(axes, ("A    Concentration RMSE change", "B    Peak timing change vs original")):
            axis.set_title(title, loc="left", fontsize=12, color=navy, weight="bold", pad=15)
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0, pad=6, colors=grey)
            axis.set_axisbelow(True)
        ax.axhline(0, color=navy, lw=.85)
        ax.grid(axis="y", color="#d6e0e6", lw=.7)
        x = np.arange(3)
        for ref, dx, color, label in [("original", -.18, navy, "vs original"), ("fixed", .18, teal, "vs fixed")]:
            frame = tables["contrasts"]
            values = frame[(frame.arm == "trial") & (frame.reference == ref)].delta_rmse_ppb
            bars = ax.bar(x+dx, values, .34, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=navy)
        ax.set_ylim(-.465, .012)
        ax.set_ylabel("Trial minus reference (ppb)", color=grey)
        ax.set_xticks(x, labels=["02–06", "06–10", "10–13"])
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        y = np.arange(len(changed))
        delta = changed.peak_time_abs_error_delta_h.to_numpy()
        bx.axvline(0, color=navy, lw=.85)
        bx.grid(axis="x", color="#d6e0e6", lw=.7)
        bars = bx.barh(y, delta, .57, color=np.where(delta > 0, red, teal))
        bx.bar_label(bars, fmt="%+d", padding=4, fontsize=9, color=navy)
        bx.set_yticks(y, labels=changed.site)
        bx.invert_yaxis()
        bx.set_xticks([-8, -4, 0, 4, 8, 12])
        bx.set_xlim(-9, 12)
        bx.set_xlabel("Change in absolute timing error (hours)", color=grey, labelpad=8)
        fig.text(.035, .044, "Negative values indicate smaller errors. Panel B omits 152 ties. "
                 "The three +10 h stations share a single 36 km grid cell.", size=10, color=grey)
        fig.savefig(out, dpi=150, metadata={"Software": "CAMx holdout audit"})
        plt.close(fig)


def main(out):
    tables, context = analyze(load_panel())
    out.mkdir(parents=True, exist_ok=False)
    for stem, table in tables.items():
        table.to_csv(out / f"{stem}.csv", index=False, lineterminator="\n")
    previous.native.save(out / "evidence.json", context)
    plot(tables, out / "diagnostics.png")
    print(tables["peaks"].to_string(index=False))
    print(tables["contrasts"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
