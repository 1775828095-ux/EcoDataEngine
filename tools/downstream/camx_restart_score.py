"""Verify CAMx 7.40 01 UTC restart experiments before extracting 01–02 UTC AQS labels."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr

if __package__:
    from . import camx_restart_review as study, camx_restart_native as native
else:
    import camx_restart_review as study, camx_restart_native as native

aqs, digest = study.aqs, native.digest
BEGIN = aqs.START + aqs.HOUR
CHEM = "CB6r5 + PM (CF3,SOAP3_COMPLX,EQSAM)"


def read_hour(path, sites, continuous, *, extended=False):
    with xr.open_dataset(path, decode_times=False) as ds:
        start, count = (0, 2) if continuous else (1, 12 if extended else 1)
        expected = dict(GDNAM="CAMx v7.40", FILEDESC="AVERAGE", CAMx_NAME="AVERAGE",
                        CHEMISTRY=CHEM, ITZON=0, GRID_ID=1, SDATE=2016162, STIME=start*10000,
                        TSTEP=10000, NSTEPS=count)
        if (any(ds.attrs.get(key) != value for key, value in expected.items())
                or ds.O3.dims != ("TSTEP", "LAY", "ROW", "COL")
                or ds.O3.shape != (count, 1, 91, 158) or ds.O3.attrs["units"].strip() != "ppmv"
                or ds.O3.attrs.get("cell_methods", "time: mean") != "time: mean"):
            raise ValueError("Not a CAMx 7.40 surface average in ppmv")
        for offset, flag in enumerate(("TFLAG", "ETFLAG")):
            values = ds[flag]
            if (values.dims != ("TSTEP", "VAR", "DATE-TIME") or not values.sizes["VAR"]
                    or values.shape[-1] != 2 or any(not np.all(row == [2016162, 10000*(n+start+offset)])
                                                   for n, row in enumerate(values.values))):
                raise ValueError("Wrong O3 averaging interval")
        mapped, grid = aqs.grid_cells(ds, sites)
        if not mapped[study.CELLS].equals(sites[study.CELLS]):
            raise ValueError("Displaced evaluation grid")
        ozone = ds.O3.values[:, 0].astype(float) * 1000
        if not np.isfinite(ozone).all() or ozone.min() < 0 or ozone.max() > 1e9:
            raise ValueError("Invalid CAMx hourly ozone")
        return ozone, grid


def locked_review(work):
    path = work / "review/decision.json"
    if digest(path) != native.DECISION_SHA:
        raise ValueError("Changed pre-evaluation review")
    decision = json.loads(path.read_bytes())
    for name, arm in decision["arms"].items():
        if digest(work / "review" / (name + ".inst")) != arm["sha256"]:
            raise ValueError("Changed reviewed restart " + name)
        if arm["sha256"] != decision["arms"][arm["solve_as"]]["sha256"]:
            raise ValueError("Nonidentical arms share a solver output")
    if decision["plan_sha256"] != native.PLAN_SHA:
        raise ValueError("Changed experiment protocol")
    return decision


def verify_arm(folder, arm, decision, sites, receipt, *, extended=False):
    record = json.loads((folder / "run.json").read_bytes())
    continuous = arm == "continuous"
    if (record["arm"] != arm or not record["completed"] or record["exit_code"] != 0
            or record["plan_sha256"] != native.PLAN_SHA or record["exe_sha256"] != receipt["sha256"]
            or record["previous_run_sha256"] != native.RECEIPT_SHA
            or digest(folder / native.DAY / "CAMx.in") != record["control_sha256"]
            or digest(folder / native.DAY / "stdout.log") != record["stdout_sha256"]):
        raise ValueError("Missing or changed native execution " + arm)
    if extended and (continuous or record.get("window_sha256") != native.WINDOW_SHA
                     or record.get("end_utc") != 13):
        raise ValueError("Wrong extended window")
    expected = {key: item["sha256"] for key, item in receipt["days"][0]["inputs"].items()}
    if not continuous:
        expected.pop("Initial_Conditions")
        initial = decision["arms"][arm]
        expected["Master_Grid_Restart"] = initial["sha256"]
        if (digest(folder / "input.inst") != initial["sha256"]
                or record["restart_sha256"] != initial["sha256"]
                or record["restart_mol"] != initial["mass_mol"]):
            raise ValueError("Unverified native restart")
    if {k: i["sha256"] for k, i in record["inputs"].items()} != expected:
        raise ValueError("Changed CAMx inputs")
    prefix = folder / "outputs" / native.PREFIX
    paths = {key: Path(str(prefix) + key) for key in ("out", "mass", "inst", "avrg.grd01.nc")}
    if {key: digest(path) for key, path in paths.items()} != record["files"]:
        raise ValueError("Changed CAMx native output")
    log = paths["out"].read_text(encoding="ascii", errors="replace")
    if ("END SIMULATION" not in log or "16/06/10 02:00:00" not in log or
            (not continuous and "Master grid Restart file" not in log)):
        raise ValueError("Missing native completion evidence")
    budgets = [line.split() for line in paths["mass"].read_text(encoding="ascii").splitlines()
               if line.split()[:3] == ["O3", "1", "16/06/10"]]
    if extended:
        if "16/06/10 13:00:00" not in log or [r[3] for r in budgets] != [f"{i:02d}:00:00" for i in range(2, 14)]:
            raise ValueError("Incomplete hourly ozone mass ledger")
    budget, = [r for r in budgets if r[3] == "02:00:00"]
    if not continuous and f"{record['restart_mol']:.4E}" != budget[4]:
        raise ValueError("Native starting mass differs from the submitted field")
    data, grid = read_hour(paths["avrg.grd01.nc"], sites, continuous, extended=extended)
    info = {k: record[k] for k in ("exit_code", "started_utc", "finished_utc", "files", "stdout_sha256",
                                  "control_sha256", "min_free_ram_and_commit_mib")}
    info.update(receipt_sha256=digest(folder / "run.json"), initial_native_mol=budget[4],
                final_native_mol=budgets[-1][5], min_ppb=float(data[-1].min()), max_ppb=float(data[-1].max()))
    return data, grid, info


def contrast(arm, baseline):
    diff = arm - baseline
    return dict(changed_cells=int(np.count_nonzero(diff)), max_abs_ppb=float(np.abs(diff).max()),
                grid_rmse_ppb=float(np.sqrt(np.mean(diff**2))))


def validate(root, work):
    run, receipt = native.source(root)
    decision = locked_review(work)
    sites = study.held_metadata(run)
    fields, evidence = {}, {}
    original_grid = json.loads((run / "predefined/scope.json").read_bytes())["grid"]
    for name in (*native.ARMS, "continuous"):
        arm = name if name == "continuous" else decision["arms"][name]["solve_as"]
        if arm in fields:
            fields[name] = fields[arm]
            continue
        data, grid, evidence[arm] = verify_arm(work / arm, arm, decision, sites, receipt)
        if original_grid != grid:
            raise ValueError("Changed native grid")
        fields[arm] = data[-1]
        evidence[arm]["vs_original"] = contrast(data[-1], fields["original"])
        if arm == "continuous":
            prior = run / "outputs" / (native.PREFIX + "avrg.grd01.nc")
            if digest(prior) != receipt["days"][0]["ozone"][0]["sha256"]:
                raise ValueError("Changed first hour")
            first = native.public.read_ozone(prior, 10, 1, 1)[0, 0]
            evidence[arm]["first_hour_vs_master05"] = contrast(data[0], first)
    if len({evidence[a]["control_sha256"] for a in evidence if a != "continuous"}) != 1:
        raise ValueError("Unequal restart controls")
    report = dict(plan_sha256=native.PLAN_SHA, decision_sha256=native.DECISION_SHA,
                  archive_sha256=aqs.ARCHIVE_SHA256, frozen_sites=len(sites),
                  review_default=decision["default"], executable_sha256=receipt["sha256"],
                  independent_episodes_added=0, scope="2016-06-10 01-02 UTC restart sensitivity",
                  runs=evidence, inputs=decision["arms"], groups=decision["groups"])
    return fields, sites, report


def evaluation(archive, frozen):
    """Stream only the frozen station identities in the next GMT hour."""
    if digest(archive) != aqs.ARCHIVE_SHA256:
        raise ValueError("Wrong EPA 2016 ozone archive")
    with ZipFile(archive) as z:
        if z.namelist() != [aqs.CSV]:
            raise ValueError("Wrong archive contents")
        with z.open(aqs.CSV) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="latin1", newline=""))
            columns = next(reader)
            date, time, state, county, site = [columns.index(k) for k in
                ("Date GMT", "Time GMT", "State Code", "County Code", "Site Num")]
            keep = set(frozen.site)
            raw = [r for r in reader if r[date] == "2016-06-10" and r[time] == "01:00" and
                   "-".join([r[state], r[county], r[site]]) in keep]
    clean = aqs.clean(pd.DataFrame(raw, columns=columns), BEGIN)
    match = frozen.merge(clean, how="inner", validate="1:1", on=["site", "datum", "latitude", "longitude"])
    if match.empty or any(aqs.role(r, c) != "evaluation" for r, c in zip(match.row_0, match.col_0)):
        raise ValueError("Wrong evaluation cohort")
    return match.assign(start_utc=BEGIN, end_utc=BEGIN + aqs.HOUR, model_layer=1)


def score(fields, pairs):
    results = []
    for arm in native.ARMS:
        model = fields[arm][pairs.row_0, pairs.col_0]
        pairs[arm + "_ppb"] = model
        pairs[arm + "_error_ppb"] = model - pairs.observed_ppb
        errors = pairs[arm + "_error_ppb"]
        if not np.isfinite(errors).all():
            raise ValueError("Incomplete matched cohort")
        changes = errors.abs() - pairs.original_error_ppb.abs()
        results.append(dict(arm=arm, **aqs.metrics(pairs.assign(model_ppb=model, delta_ppb=errors)),
                            lower_abs_error_sites=int((changes < 0).sum()),
                            equal_abs_error_sites=int((changes == 0).sum()),
                            higher_abs_error_sites=int((changes > 0).sum())))
    metrics = pd.DataFrame(results)
    for arm in ("original", "fixed"):
        metrics["rmse_minus_" + arm + "_ppb"] = metrics.rmse_ppb - metrics.loc[metrics.arm == arm, "rmse_ppb"].item()
    return metrics


def plot(pairs, metrics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.ticker import MaxNLocator
    colors = ["#2d4b69", "#12877d", "#c07224", "#8d5398", "#2d4b69"]
    names = ["Original", "Fixed 50%", "Full O₃", "Trial 75%", "Default"]
    fig = plt.figure(figsize=(12, 7.1), layout="constrained")
    fig.suptitle("CAMx 7.40   •   Surface ozone at held-out AQS sites", x=.025,
                 ha="left", fontsize=17, color="#183449", weight="bold")
    axes = fig.subplots(2, 3, gridspec_kw=dict(width_ratios=[1, 1, .92]))
    limit = max(abs(pairs[k + "_error_ppb"]).max() for k in native.ARMS)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    maps = axes[:, :2].ravel()
    for arm, label, ax in zip(native.ARMS[:4], names, maps):
        pic = ax.scatter(pairs.longitude, pairs.latitude, c=pairs[arm + "_error_ppb"],
                         cmap="RdBu_r", norm=norm, s=17, edgecolors="#364855", linewidths=.28)
        ax.set_title(label, loc="left", color="#183449", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
        ax.set_aspect(1.25)
        ax.set_ylabel("Latitude (°N)")
        ax.set_xlabel("Longitude (°E)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.colorbar(pic, ax=maps.tolist(), orientation="horizontal", shrink=.79, pad=.025,
                 label="CAMx minus AQS (ppb)")
    ax = axes[0, 2]
    bars = ax.barh(names, metrics.rmse_ppb, color=colors, height=.57)
    ax.set_xlim(0, metrics.rmse_ppb.max()*1.30)
    ax.invert_yaxis()
    ax.bar_label(bars, padding=4, fmt="%.2f")
    ax.set_title("Site RMSE (ppb)", loc="left", color="#183449", weight="bold")
    ax = axes[1, 2]
    for arm, label, color in zip(native.ARMS[:4], names, colors):
        values = np.sort(pairs[arm + "_error_ppb"].abs())
        ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", label=label, color=color)
    ax.set_title("Absolute error (ppb)", loc="left", color="#183449", weight="bold")
    ax.set_ylabel("Share of sites")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.18)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.supxlabel(f"10 June 2016  •  01–02 UTC  •  {len(pairs)} matched sites  •  36 km master grid"
                  "  •  Default retained the original restart. Trial is exploratory.", fontsize=10)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_response(root, work, fields, path):
    """The same two concentration scales show background and signed changes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    original = native.native_state(root, work / "original/input.inst")[2]
    full = native.native_state(root, work / "full/input.inst")[2]
    arrays = [[original, fields["original"]], [full - original, fields["full"] - fields["original"]]]
    # Derive the interior cell edges directly from the locked master geometry.
    x0, y0, dx, dy, nx, ny = study.audit.GRID[3:9]
    extent = np.array([x0+dx, x0+(nx-1)*dx, y0+dy, y0+(ny-1)*dy])/1000.
    fig, ax = plt.subplots(2, 2, figsize=(11.4, 7.6), layout="constrained", sharex=True, sharey=True)
    fig.suptitle("CAMx 7.40   •   Ozone response to a full surface correction", fontsize=16,
                 weight="bold", color="#183449", ha="left", x=.025)
    for i, pair in enumerate(arrays):
        limit = max(float(np.abs(values[1:-1, 1:-1]).max()) for values in pair)
        norm = Normalize(vmin=-limit if i else 0., vmax=limit)
        for j, values in enumerate(pair):
            layer = ax[i, j]
            pic = layer.imshow(values[1:-1, 1:-1], origin="lower", extent=extent, norm=norm,
                               interpolation="nearest", cmap="RdBu_r" if i else "viridis")
            layer.set_title([["Original at 01 UTC", "Original mean over 01–02 UTC"],
                             ["Full minus original at 01 UTC", "Full minus original mean over 01–02 UTC"]][i][j],
                            loc="left", fontsize=11, color="#183449", weight="bold")
            layer.tick_params(labelsize=8)
            if i:
                layer.set_xlabel("Lambert x (km)")
            if not j:
                layer.set_ylabel("Lambert y (km)")
        fig.colorbar(pic, ax=ax[i, :].tolist(), shrink=.82, pad=.015, label="Δ O₃ (ppb)" if i else "O₃ (ppb)")
    fig.supxlabel("10 June 2016  •  36 km master grid, inner cells only  •  First model layer"
                  "  •  Full correction is a research control.", fontsize=10)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main(root, work, output):
    fields, frozen, report = validate(root, work)
    pairs = evaluation(root / "checks/hourly_44201_2016.zip", frozen)
    metrics = score(fields, pairs)
    output.mkdir(parents=True)
    pairs.to_csv(output / "pairs.csv", index=False, lineterminator="\n")
    metrics.to_csv(output / "restart_metrics.csv", index=False, lineterminator="\n", float_format="%.8f")
    report.update(scored_sites=len(pairs), unavailable_or_changed=len(frozen)-len(pairs),
                  pairs_sha256=digest(output / "pairs.csv"), metrics_sha256=digest(output / "restart_metrics.csv"))
    native.save(output / "restart_runs.json", report)
    print(metrics.to_string(index=False))
    plot(pairs, metrics, output / "restart_errors.png")
    plot_response(root, work, fields, output / "restart_response.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    main(args.root, args.work, args.output)
