"""Post-run diagnostics only. Keep the two flow years and the frozen transfer distinct."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_calendar_report import check_pairs
from swat_impact import exposure
from swat_native import digest
from swat_results import metrics
from swat_weather import BASINS, region_for

EPS = 1e-9


def load_table(path):
    return pd.read_csv(path, dtype={"huc":str, "zone":str, "site":str})


def direction(delta):
    if pd.isna(delta):
        return "no_reference"
    return "tie" if abs(delta) < EPS else "better" if delta < 0 else "worse"


def daily_diagnosis(valid, scores):
    """Use only the common approved dates. Split the annual SSE exactly at observed P90."""
    if (list(scores.index) != list(ARMS) or not valid.eligible.eq(1).all()
            or not scores.n.eq(len(valid)).all()):
        raise ValueError("Incomplete comparison or unpaired days")
    for arm in ARMS:
        for key, value in metrics(valid.observed, valid[arm]).items():
            expected = scores.loc[arm, key]
            if isinstance(value, str):
                if expected != value:
                    raise ValueError("Inconsistent peak date")
            elif not np.isclose(value, expected, atol=1e-9, rtol=1e-9):
                raise ValueError("Inconsistent flow metric")
    cutoff = valid.observed.quantile(.90)
    high = valid.observed.ge(cutoff)
    errors = valid[list(ARMS)].sub(valid.observed, axis=0).pow(2)
    change = errors.delivered - errors.single
    np.testing.assert_allclose(change.sum(), len(valid)*(scores.rmse.delivered**2 - scores.rmse.single**2),
                               atol=1e-7, rtol=1e-9)
    days = valid.delivered.ne(valid.single)
    return dict(eligible=len(valid), eligible_changed=int(days.sum()), high_days=int(high.sum()),
                observed_p90_m3s=cutoff, delta_high_sse=change[high].sum(),
                delta_other_sse=change[~high].sum(),
                max_loss_date=str(change.idxmax().date()) if change.max() > 0 else None,
                max_loss_sse=max(0., change.max()),
                max_gain_date=str(change.idxmin().date()) if change.min() < 0 else None,
                max_gain_sse=min(0., change.min()),
                candidate_vs_single=direction(scores.rmse.candidate - scores.rmse.single),
                delivered_vs_single=direction(scores.rmse.delivered - scores.rmse.single),
                delivered_vs_candidate=direction(scores.rmse.delivered - scores.rmse.candidate),
                delivered_vs_fixed=direction(scores.rmse.delivered - scores.rmse.fixed))


def upstream_delta(work, huc, zones, dates):
    """Mean across all connected HUC12s. A spatial proxy, not an area-weighted basin depth."""
    folder = work/"swat"/huc
    policy = folder/"policy"
    lock = json.loads((folder/"flow-input.json").read_bytes())
    if lock["policy"] != digest(policy/"decisions.json"):
        raise ValueError("Changed rainfall lock")
    decisions = json.loads((policy/"decisions.json").read_bytes())
    linked = zones[zones.connected.eq(1)]
    if linked.empty or set(decisions) != set(zones.zone):
        raise ValueError("Missing upstream network")
    total = pd.Series(0., index=dates)
    for row in linked.itertuples():
        path = policy/(row.zone+".csv")
        if decisions[row.zone]["sha256"] != digest(path):
            raise ValueError("Changed rainfall file")
        rain = pd.read_csv(path, index_col="date", parse_dates=["date"])
        delta = rain.delivered - rain.single
        if (not rain.index.equals(dates) or not np.isfinite(delta).all()
                or delta.ne(0).sum() != row.changed_days):
            raise ValueError("Upstream precipitation mismatch")
        total += delta
    return total / len(linked)


def peak_diagnosis(valid, rain_delta):
    """Keep series maxima separate from the model response on the observed peak date."""
    observed = valid.observed.idxmax()
    truth = valid.at[observed, "observed"]
    result = dict(observed_peak_date=observed.date(), observed_peak_m3s=truth)
    centers = {"observed":observed}
    for arm in ("single","delivered"):
        day = valid[arm].idxmax()
        centers[arm] = day
        result[arm+"_peak_date"] = day.date()
        result[arm+"_lag_days"] = (day-observed).days
        result[arm+"_peak_error_m3s"] = valid.at[day,arm] - truth
        result[arm+"_observed_day_error_m3s"] = valid.at[observed,arm] - truth
    for key in ("peak_error_m3s","observed_day_error_m3s","lag_days"):
        result["delta_abs_"+key] = abs(result["delivered_"+key])-abs(result["single_"+key])
    for label, day in centers.items():
        for period, offset, size in (("prior3",-3,3), ("day",0,1), ("next3",1,3)):
            dates = pd.date_range(day + pd.Timedelta(days=offset), periods=size)
            # A truncated window may not stand in for zero precipitation change.
            result[f"delta_rain_{label}_{period}_mm"] = rain_delta.reindex(dates).sum(min_count=size)
    return result


def flow_diagnoses(work, output, year, zones, *, enrolled=30):
    table = load_table(output/"scores.csv")
    linked = load_table(output/"rain_vs_flow.csv")
    cases = load_table(output/"cases.csv")
    ready = cases[cases.status.eq("verified")]
    if (cases.huc.duplicated().any() or cases.site.duplicated().any() or len(cases) != enrolled
            or not cases.year.eq(year).all() or not cases.status.isin(["verified","no_verified_gauge_series"]).all()
            or set(table.huc) != set(ready.huc) or set(linked.huc) != set(ready.huc)
            or linked.huc.duplicated().any()):
        raise ValueError("Incomplete or duplicated basin ledger")
    rows, peaks = [], []
    for row in ready.itertuples():
        scores = table.loc[table.huc.eq(row.huc)].set_index("arm")
        link = linked.loc[linked.huc.eq(row.huc)].iloc[0]
        if not scores.site.eq(row.site).all() or link.site != row.site:
            raise ValueError("Gauge binding changed")
        raw = work/"usgs"/f"{row.site}.{year}.csv"
        meta = json.loads(raw.with_suffix(".reach.json").read_bytes())
        if meta["huc8"] != row.huc or meta["station_id"] != row.site or digest(raw) != meta["sha256"][raw.name]:
            raise ValueError("Changed reference")
        pairs = pd.read_csv(work/"swat"/row.huc/"pairs.csv", index_col="date", parse_dates=["date"])
        valid = check_pairs(pairs, raw, row.site, year)
        detail = daily_diagnosis(valid, scores)
        area = zones[zones.huc.eq(row.huc)]
        status = exposure(area, int(pairs.delivered.ne(pairs.single).sum()))
        if (status["upstream"] != link.upstream_changes or status["changed_flow_days"] != link.changed_flow_days
                or detail["delivered_vs_single"] != link.result or detail["eligible"] != row.paired_days):
            raise ValueError("Changed flow or exposure")
        rows.append(dict(huc=row.huc, site=row.site, longitude=meta["gauge_lon"], latitude=meta["gauge_lat"],
                         exposure=status["exposure"], **detail))
        rainfall = upstream_delta(work, row.huc, area, pairs.index)
        peak = peak_diagnosis(valid, rainfall)
        np.testing.assert_allclose([peak["delta_abs_peak_error_m3s"], peak["delta_abs_lag_days"]],
                                   [link.delta_abs_peak, link.delta_abs_lag], atol=1e-9, rtol=0.)
        peaks.append(dict(huc=row.huc, site=row.site, result=link.result,
                          upstream_zones=int(area.connected.sum()), **peak))
    return pd.DataFrame(rows), pd.DataFrame(peaks)


def check_frozen(source, target, audit_digest):
    if (source["application_year"] != 2019 or target["application_year"] != 2020
            or target["refitted"] is not False or target["frozen_policy_sha256"] != audit_digest
            or any(source[key] != target[key] for key in ("reference","donors_km","source_sha256","accepted"))
            or target["reference"] in target["donors_km"]):
        raise ValueError("Transfer is not the frozen 2019 policy")


def rainy_days(path, plan, row, dates, reference):
    if digest(path) != plan["sha256"] or plan["accepted"] != bool(row.accepted):
        raise ValueError("Changed policy or weather file")
    rain = pd.read_csv(path, index_col="date", parse_dates=["date"])
    if (not rain.index.equals(dates) or list(rain) != list(ARMS)
            or not np.isfinite(rain.to_numpy()).all() or (rain < 0).any().any()):
        raise ValueError("Incomplete weather calendar")
    changed = rain.single.ne(rain.delivered)
    if changed.sum() != row.changed_days or (not row.accepted and changed.any()):
        raise ValueError("Unmatched weather change")
    if not row.accepted:
        return {}
    observed = reference.reindex(columns=[plan["reference"]]).iloc[:,0]
    if observed.count() != row.proxy_n:
        raise ValueError("Reference availability changed")
    errors = rain.sub(observed,axis=0).pow(2).mean().pow(.5)
    np.testing.assert_allclose(errors, [getattr(row, "proxy_rmse_"+k) for k in ARMS],
                               atol=1e-8, rtol=1e-8, equal_nan=True)
    scored = int((changed & observed.notna()).sum())
    delta = errors.delivered-errors.single if scored or not changed.any() else np.nan
    return dict(changed=int(changed.sum()), scored_changes=scored, reference_days=int(observed.count()),
                delta_rmse_mm=delta, result=direction(delta))


def transfer(archive, run, before, after):
    """Check all locked zone identities, then rescore accepted zones from GHCN."""
    keys = ["huc","zone"]
    if (len(before) != 1161 or before.zone.duplicated().any() or after.zone.duplicated().any()
            or set(before.zone) != set(after.zone) or before.huc.nunique() != 30):
        raise ValueError("Incomplete transfer panel")
    paired = after.set_index(keys)
    rows = []
    dates = {year:pd.date_range(f"{year}-01-01", f"{year}-12-31") for year in (2019,2020)}
    regions = before.huc.map(lambda h: region_for(h) if h in BASINS else "expand")
    for region, panel in before.groupby(regions):
        reference, hashes = {}, {}
        for year, path in [(2019, archive/(region+".parquet")), (2020, run/"inputs"/(region+"_2020.parquet"))]:
            hashes[year] = digest(path)
            obs = pd.read_parquet(path, columns=["station_id","time_utc","precipitation"], use_threads=False)
            obs["date"] = pd.to_datetime(obs.time_utc)
            obs = obs.loc[obs.date.dt.year.eq(year)]
            reference[year] = obs.pivot(index="date", columns="station_id", values="precipitation").reindex(dates[year])
        for huc, group in panel.groupby("huc"):
            folders = {2019:run/"replay/swat"/huc/"policy", 2020:run/"holdout/swat"/huc/"policy"}
            plans = {k:json.loads((v/"decisions.json").read_bytes()) for k,v in folders.items()}
            if any(set(p) != set(group.zone) for p in plans.values()):
                raise ValueError("Changed basin network")
            for row in group.itertuples():
                later = paired.loc[(huc, row.zone)]
                if later.connected != row.connected or later.verdict != row.verdict:
                    raise ValueError("Changed reach or policy verdict")
                check_frozen(plans[2019][row.zone], plans[2020][row.zone],
                             digest(folders[2019]/row.zone/"audit.json"))
                record = dict(huc=huc, zone=row.zone, connected=row.connected, verdict=row.verdict)
                for year, source in [(2019,row), (2020,later)]:
                    plan = plans[year][row.zone]
                    if plan["gauge_sha256"] != hashes[year]:
                        raise ValueError("GHCN input changed")
                    stats = rainy_days(folders[year]/(row.zone+".csv"), plan, source, dates[year], reference[year])
                    record.update({f"{k}_{year}":v for k,v in stats.items()})
                if row.accepted:
                    rows.append(record)
    return pd.DataFrame(rows).sort_values(keys)


def compare_archive(current, zones):
    """2019 paired replay against the original 23-zone delivery, not the intervening 35-zone run."""
    from swat_replay_flow import REFERENCE

    def selected(data, arm):
        rows = data.loc[data.arm.eq(arm)].set_index(["huc","site"]).sort_index()
        if len(rows) != 30 or rows.index.get_level_values("huc").nunique() != 30:
            raise ValueError("Incomplete 2019 comparison")
        return rows

    evidence = load_table(REFERENCE/"evidence.csv")
    receipts = load_table(current/"receipts.csv")
    prior = selected(evidence, "delivered")
    after = selected(receipts, "delivered")
    locked = ["channel","comid","engine_sha256","observations_sha256","exit"]
    pd.testing.assert_frame_equal(prior[locked], after[locked])
    base = selected(evidence, "single")
    pd.testing.assert_frame_equal(base[locked+["flow_sha256","LSU_sha256"]],
                                  selected(receipts, "single")[locked+["flow_sha256","LSU_sha256"]])
    old_scores = selected(load_table(REFERENCE/"metrics.csv"), "delivered")
    new_scores = selected(load_table(current/"scores.csv"), "delivered")
    fixed = ["n","observed_peak_day"]
    pd.testing.assert_frame_equal(old_scores[fixed], new_scores[fixed])
    if not prior.index.equals(old_scores.index) or not after.exit.eq(0).all():
        raise ValueError("Unmatched historical outputs")
    affected = zones.loc[zones.connected.eq(1)].groupby("huc").changed_vs_archive.sum()
    out = pd.DataFrame(index=prior.index)
    out["upstream_edited_zone_days"] = out.index.get_level_values("huc").map(affected)
    out["same_daily_output"] = prior.flow_sha256.eq(after.flow_sha256)
    if (out.upstream_edited_zone_days.isna().any()
            or (~out.same_daily_output & out.upstream_edited_zone_days.eq(0)).any()):
        raise ValueError("Unexplained upstream change")
    for key in ["rmse","peak_error_m3s","peak_lag_days"]:
        delta = new_scores[key].abs() - old_scores[key].abs()
        if delta[out.same_daily_output].abs().gt(1e-8).any():
            raise ValueError("Metrics changed for identical discharge")
        out["delta_abs_"+key] = delta.mask(out.same_daily_output, 0.)
    out = out.rename(columns={"delta_abs_rmse":"delta_rmse"})
    out["result"] = out.delta_rmse.map(direction)
    return out.reset_index()


def plot_transfer(frozen, path):
    """One plotted value per accepted zone and application year. Missing values stay separate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (first, second) = plt.subplots(1,2, figsize=(11,12), sharey=True, layout="constrained")
    y = np.arange(len(frozen))
    order = frozen.sort_values(["delta_rmse_mm_2019","zone"])
    for ax, year in [(first,2019), (second,2020)]:
        x = order[f"delta_rmse_mm_{year}"]
        ax.axvline(0,color="#536d7a",lw=.8)
        ax.grid(axis="x",color="#e6eaed",lw=.8)
        good = x.notna()
        colors = np.where(x[good].lt(0),"#00846b",np.where(x[good].gt(0),"#bd532c","#526375"))
        ax.hlines(y[good],0,x[good],color=colors,lw=1.2)
        ax.scatter(x[good],y[good],s=18,c=colors,zorder=3)
        for row in y[~good]:
            ax.text(-.25,row,"No reference",va="center",ha="center",color="#68747d",fontsize=8)
        ax.set_title("2019    /    Replay" if year==2019 else "2020    /    Frozen transfer",loc="left")
        ax.set_xlim(-.56,.15)
        ax.set_xlabel("Precipitation RMSE change (mm)")
        ax.set_yticks(y,order.zone,fontsize=8)
        ax.spines[["top","right","left"]].set_visible(False)
    first.set_ylim(len(frozen)-.2, -.8)
    fig.suptitle("SWAT+    /    Delivered minus single-source rainfall    ·    Negative values indicate improvement")
    fig.savefig(path,dpi=190)
    plt.close(fig)


def main(archive, run, output):
    tables = {year:load_table(run/"audit"/str(year)/"zone_audit.csv") for year in (2014,2019,2020)}
    frozen = transfer(archive, run, tables[2019], tables[2020])
    print(pd.crosstab(frozen.result_2019, frozen.result_2020))
    for year, folder in [(2014,"independent"), (2019,"replay")]:
        base = output/str(year)
        results, peaks = flow_diagnoses(run/folder, base, year, tables[year])
        print(year, pd.crosstab(results.candidate_vs_single, results.delivered_vs_single))
        results.to_csv(base/"diagnostics.csv", index=False, float_format="%.12g", lineterminator="\n")
        peaks.to_csv(base/"peaks.csv", index=False, float_format="%.12g", lineterminator="\n")
    (output/"2020").mkdir(exist_ok=True)
    frozen.to_csv(output/"2020/transfer.csv", index=False, float_format="%.12g", lineterminator="\n")
    plot_transfer(frozen, output/"2020/transfer.png")
    comparison = compare_archive(output/"2019", tables[2019])
    comparison.to_csv(output/"2019/vs_archive.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","run","output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
