"""Aggregate one new W23 process separately from the three paired diagnostic reruns."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np

if __package__:
    from . import wrf_trial as trial, wrf_cycle as cycle
else:
    import wrf_trial as trial, wrf_cycle as cycle

report, archive = trial.report, trial.archive
DAYS = (*cycle.REVIEW_DAYS, *cycle.FOLLOWUP_DAYS)
UNITS = ("K", "C", "m_s")
QUALITY = ("passed", "additional_good", "blank")


def delta(value, control):
    if value in (None, "") or control in (None, ""):
        return ""
    return format(Decimal(str(value)) - Decimal(str(control)), ".5f")


def counts(rows, unit):
    values = [Decimal(row["delta_"+unit]) for row in rows if row["delta_"+unit] != ""]
    return dict(scored=len(values), missing=len(rows)-len(values),
                improved=sum(v < 0 for v in values), unchanged=values.count(0),
                worse=sum(v > 0 for v in values),
                mean_delta=format(sum(values)/len(values), ".7f") if values else "")


def check_case(folder, day):
    record = report.read_json(folder/"trial.json")
    if (record["cycle"] != day or record["default"] != "original_GFS" or record["adopted"]
            or record["role"] != ("new_weather_process" if day in (*cycle.FOLLOWUP_DAYS, *cycle.EXTRA_DAYS, *cycle.EXPANSION_DAYS) else "paired_diagnostic")
            or record["decision_sha256"] != trial.reviewed.LOCK_SHA256
            or record["protocol_sha256"] != archive.sha(trial.PROTOCOL)
            or record["gfs_fraction"] != .75 or [g["mode"] for g in record["guests"]] != ["single", "review", "trial"]
            or any(g["guest_exit"] != 0 for g in record["guests"])):
        raise ValueError("wrong case or decision")
    if day in cycle.EXTRA_DAYS:
        expected = report.read_json(trial.reviewed.DOC/"trial_extra_inputs.json")
        if (record["extra_protocol_sha256"] != expected["protocol_sha256"]
                or record["origin"] != expected["cases"][day]["origin"]
                or [dict(g, records_checked=171) for g in record["GFS"]] != expected["cases"][day]["GFS"]):
            raise ValueError("unexpected extra process or forcing")
    required = {"update.json", "update_pairs.csv", "update_metrics.csv"}
    if record["buoy_count"]:
        required.add("sst_pairs.csv")
    if required != set(record["sha256"]) or any(
            archive.sha(folder/name) != value for name, value in record["sha256"].items()):
        raise ValueError("changed metrics or evidence")
    evidence = report.read_json(folder/"update.json")
    if (evidence["issues"] or evidence["scope"] != "unadopted_trial_diagnostic"
            or evidence["reviewed_fusion"] or list(evidence["cases"]) != list(trial.ARMS)):
        raise ValueError("unresolved physical checks")
    record["cases"] = {}
    for arm, data in evidence["cases"].items():
        keys = ("effective", "wrfbdy_changes", "wrflowinp_changes", "real_changes",
                "wrflowinp_residual_K", "vs_single")
        info = {k: data[k] for k in keys}
        info["real_wrf_exits"] = data["exits"][-2:]
        info["sst_transfer_max_K"] = {k: v["sst_max_abs_K"] for k, v in data["sst_transfer"].items()}
        info["sha256"] = {k: v for k, v in data["sha256"].items() if k.startswith(
            ("wrf", "met_em", "namelist", "exits", "real"))}
        record["cases"][arm] = info
    return record


def scores_for_day(folder, day, record):
    metrics = report.read_rows(folder/"update_metrics.csv")
    pairs = report.read_rows(folder/"update_pairs.csv")
    buoys = report.read_rows(folder/"sst_pairs.csv") if record["buoy_count"] else []
    if (len(buoys) != record["buoy_count"] or len({v["station"] for v in buoys}) != len(buoys)
            or any(row["cycle"] != day for row in buoys)):
        raise ValueError("invalid buoy sample")
    prefix = cycle.cycle_label(day)+"_update_"
    expected = {(prefix+arm, qc) for arm in trial.ARMS for qc in QUALITY}
    if (len(metrics) != len(expected) or {(r["case"], r["qc"]) for r in metrics} != expected
            or any((r["case"], r["qc"]) not in expected for r in pairs)):
        raise ValueError("unexpected quality strata or cases")
    ref = [p for p in pairs if p["case"] == prefix+"single"]
    output, observations = [], []
    for arm in trial.ARMS:
        label = prefix+arm
        these = [r for r in pairs if r["case"] == label]
        trial.reviewed.retro.same_pairs(ref, these)
        report.check(metrics, pairs, label)
        attributes = dict(cycle=day, role=record["role"], arm=arm)
        observations.extend(dict(**attributes, **r) for r in these)
        errors = [float(v[arm+"_K"])-float(v["observed_K"]) for v in buoys]
        for row in metrics:
            if row["case"] != label:
                continue
            # Include the one buoy RMSE once per arm, not once per GHCNh quality group.
            use = row["qc"] == "passed"
            output.append(dict(**attributes, **row, buoys=len(errors) if use else "",
                               rmse_K=round(float(np.sqrt(np.mean(np.square(errors)))), 5) if errors and use else ""))
    if day in cycle.REVIEW_DAYS:
        prior = [p for p in report.read_rows(trial.reviewed.DOC/"platform_pairs.csv") if p["cycle"] == day]
        original = [{k: v for k, v in p.items() if k != "role"} for p in observations if p["arm"] != "trial"]
        if prior != original:
            raise ValueError("original station records changed")
    return output, observations, buoys


def differences(scores, days=DAYS):
    lookup = {(r["cycle"], r["arm"]): r for r in scores if r["qc"] == "passed"}
    rows, summary = [], []
    for day in days:
        for arm in ("platform", "trial"):
            r = lookup[day, arm]
            for ref in ("single", "fixed"):
                diff = {"delta_"+unit: delta(r["rmse_"+unit], lookup[day, ref]["rmse_"+unit])
                        for unit in UNITS}
                rows.append(dict(cycle=day, role=r["role"], arm=arm, reference=ref, **diff))
    for key in dict.fromkeys((r["role"], r["arm"], r["reference"]) for r in rows):
        role, arm, ref = key
        group = [r for r in rows if (r["role"], r["arm"], r["reference"]) == key]
        for unit in UNITS:
            summary.append(dict(role=role, arm=arm, reference=ref, metric="rmse_"+unit, **counts(group, unit)))
    return rows, summary


def summarize(root, destination, extra=False):
    scores, observations, buoys, cases = [], [], [], []
    proof = {}
    days = cycle.EXTRA_DAYS if extra else DAYS
    for day in days:
        folder = root/day/"trial/metrics"
        info = check_case(folder, day)
        numbers, pairs, water = scores_for_day(folder, day, info)
        scores.extend(numbers)
        observations.extend(pairs)
        buoys.extend(water)
        proof[day] = info
        cases.append(dict(cycle=day, role=info["role"], status="COMPLETE", new_process=int(day not in cycle.REVIEW_DAYS),
                          new_real_wrf_pairs=info["new_solver_runs"], adopted=False, default=info["default"],
                          oisst_last_modified=info["origin"]["server_last_modified"]))
    failed = "20230601" if extra else "20230817"
    pin = report.read_json(trial.reviewed.DOC/"trial_extra_origins.json" if extra else trial.ORIGINS)[failed]
    cutoff = datetime.strptime(failed, "%Y%m%d").replace(tzinfo=timezone.utc)
    if (datetime.fromisoformat(pin["server_last_modified"]) < cutoff
            or archive.sha(root/"sst"/pin["source"].split("/")[-1]) != pin["sha256"]):
        raise ValueError("unexpected rejected OISST version")
    cases.append(dict(cycle=failed, role="new_weather_process", status="FAILED_OISST_VINTAGE",
                      new_process=0, new_real_wrf_pairs=0, adopted="", default="",
                      oisst_last_modified=pin["server_last_modified"]))
    rows, summary = differences(scores, days)
    prefix = "trial_extra_" if extra else "trial_"
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in (("cases", cases), ("metrics", scores), ("pairs", observations), ("sst_pairs", buoys),
                       ("deltas", rows), ("summary", summary)):
        if data:
            archive.write_rows(destination/(prefix+name+".csv"), data)
    if extra:
        # Keep the original three archived replays separate from the three newly sampled events.
        first = report.read_rows(trial.reviewed.DOC/"trial_metrics.csv")
        if differences(first)[0] != report.read_rows(trial.reviewed.DOC/"trial_deltas.csv"):
            raise ValueError("changed first-batch controls")
        _, combined = differences(first+scores, (*DAYS, *days))
        archive.write_rows(destination/"trial_combined_summary.csv", combined)
    trial.reviewed.save(destination/(prefix+"runs.json"), proof)
    plot(rows, destination/(prefix+"rmse.svg"), days)
    field_day = days[0] if extra else "20230517"
    plot_fields(root, field_day, observations, proof[field_day], destination/(prefix+"fields.svg"))

def plot_fields(root, day, rows, proof, path):
    """Show the native +3 h field and signed station errors on shared scales."""
    import tarfile
    from netCDF4 import Dataset
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    panels = ("platform", "fixed", "trial")
    titles = ("Default = GFS", "Fixed 50:50", "Trial 75:25")
    fields, pairs = {}, {}
    stamp = datetime.strptime(day, "%Y%m%d")
    name = f"wrfout_d01_{stamp:%Y-%m-%d}_00:00:00"
    for arm in panels:
        archive_path = root/day/("trial" if arm == "trial" else "review")/"model/run.tar"
        with tarfile.open(archive_path) as tar:
            blob = tar.extractfile(arm+"/"+name).read()
        if trial.reviewed.retro.digest(blob) != proof["cases"][arm]["sha256"][name]:
            raise ValueError("changed forecast field")
        with Dataset("wrf", memory=blob) as ds:
            land = archive.numeric(ds["LANDMASK"], 1)
            fields[arm] = dict(C=archive.numeric(ds["T2"], 1)-273.15, m_s=np.hypot(
                archive.numeric(ds["U10"], 1), archive.numeric(ds["V10"], 1)))
        pairs[arm] = [r for r in rows if r["cycle"] == day and r["arm"] == arm and r["qc"] == "passed"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.subplots_adjust(top=.83, bottom=.055, left=.06, right=.818, hspace=.24, wspace=.1)
    fig.text(.05, .926, f"W23_{day[4:]}    /    Coastal station errors", fontsize=18, weight="bold", color="#17334a")
    fig.text(.05, .879, f"{stamp:%Y-%m-%d}   03 UTC    ·    +3 h WRF fields at 30 km. "
             "Circles show forecast minus observation at the matched cells.", color="#44576b")
    background = LinearSegmentedColormap.from_list("field", ["#f5f7fa", "#879ba9", "#203c54"])
    errors = LinearSegmentedColormap.from_list("error", ["#0c42c5", "#ffffed", "#c52409"])
    for i, (unit, label) in enumerate((("C", "2 m air temperature (°C)"), ("m_s", "10 m wind speed (m/s)"))):
        values = np.stack([f[unit] for f in fields.values()])
        residuals = {k: [float(r["wrf_"+unit])-float(r["obs_"+unit]) for r in v] for k, v in pairs.items()}
        limit = max(1, int(np.ceil(np.max(np.abs(list(residuals.values()))))))
        for j, arm in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(values[j], origin="lower", cmap=background, interpolation="nearest",
                           vmin=values.min(), vmax=values.max())
            ax.contour(land, levels=[.5], colors="#162c38", linewidths=.6)
            x, y = [[int(r[key]) for r in pairs[arm]] for key in ("col", "row")]
            pts = ax.scatter(x, y, s=68, c=residuals[arm], cmap=errors, edgecolor="white",
                             linewidths=1, vmin=-limit, vmax=limit, zorder=4, clip_on=False)
            if i == 0:
                ax.set_title(titles[j], fontweight="bold", color="#18374a", pad=10)
            if j == 0:
                ax.set_ylabel(label, color="#18374a", labelpad=12)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            rmse = np.sqrt(np.mean(np.square(residuals[arm])))
            ax.text(.96, .06, f"RMSE   {rmse:.5f}", ha="right", va="center", fontsize=9,
                    color="#17334a", transform=ax.transAxes, bbox=dict(fc="white", ec="none", pad=4))
        bbox = axes[i, -1].get_position()
        for k, (obj, title) in enumerate(((im, "Field"), (pts, "Error"))):
            cb_ax = fig.add_axes([.842+k*.078, bbox.y0+.014, .013, bbox.height-.035])
            fig.colorbar(obj, cax=cb_ax)
            cb_ax.set_title(title, fontsize=9, pad=8)
            cb_ax.tick_params(labelsize=8, length=2)
    save_svg(fig, path)

def save_svg(fig, path):
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.hashsalt": "W23-trial-diagnostic", "svg.fonttype": "none"}):
        fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf8").splitlines())+"\n",
                    encoding="utf8", newline="\n")


def plot(rows, path, days=DAYS):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 3, figsize=(12.4, max(6.7, 3 + len(days)*.85)))
    fig.subplots_adjust(left=.134, bottom=.13, top=.75, right=.96, hspace=.64, wspace=.26)
    fig.text(.04, .918, "WRF    /    Coastal forecast error changes", fontsize=18, color="#17334a", weight="bold")
    note = "The last row in each panel is the new process." if days == DAYS else "Two additional seasonal processes."
    if days != DAYS and days != cycle.EXTRA_DAYS:
        note = f"Third cohort, {len(days)} verified cycles."
    fig.text(.04, .861, "RMSE difference from each control. Negative values indicate improvement. "+note,
             fontsize=10, color="#475769")
    y = np.arange(len(days), dtype=float)
    if days == DAYS:
        y[-1] += .45
    for r, ref in enumerate(("single", "fixed")):
        for c, (unit, title) in enumerate(zip(UNITS, ("Initial SST  ·  K", "+3 h air temperature  ·  °C",
                                                     "+3 h wind speed  ·  m/s"))):
            ax = axes[r, c]
            ax.axvline(0, color="#83919b", linewidth=.9)
            if days == DAYS:
                ax.axhline(2.72, color="#bdcbd2", linewidth=.8, linestyle="--")
            ax.set_title(title+"   /   vs "+("GFS" if ref == "single" else "50:50"),
                         fontsize=10, weight="bold", color="#233f52", loc="left", pad=8)
            for arm, offset, color, label, marker in (
                    ("platform", -.12, "#11695f", "Actual default (GFS fallback)", "o"),
                    ("trial", .12, "#ad531f", "Unadopted candidate (75% GFS, 25% OISST)", "D")):
                values = [float(row["delta_"+unit] or "nan") for row in rows
                          if row["reference"] == ref and row["arm"] == arm]
                ax.hlines(y+offset, 0, values, color=color, alpha=.5, lw=1.6)
                ax.scatter(values, y+offset, color=color, label=label, s=30, marker=marker, zorder=3)
            ax.set_yticks(y, labels=[f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days] if c == 0 else [])
            ax.set_ylim(y[-1]+.43, -.48)
            ax.margins(x=.10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(axis="both", length=0, pad=6, labelsize=9, colors="#334c62")
            ax.set_axisbelow(True)
            ax.xaxis.grid(color="#e6ecef", linewidth=.7)
            ax.spines[:].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", frameon=False, fontsize=10)
    save_svg(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extra", action="store_true")
    options = parser.parse_args()
    summarize(options.root, options.destination, options.extra)
