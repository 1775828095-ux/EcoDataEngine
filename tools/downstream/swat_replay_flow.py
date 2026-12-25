"""Re-run only revised SWAT+ deliveries using the frozen weather plans and original basins."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from swat_arms import run
from swat_expand import targets
from swat_native import digest
from swat_results import audit_weather, flow, metrics, read_run, upstream, YEAR_DAYS
from swat_weather import BASINS

REFERENCE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/swat/expanded"


def changed_zones(original, updated, huc):
    old = original/"swat"/huc/"policy"
    new = updated/"swat"/huc/"policy"
    before, after = [json.loads((p/"decisions.json").read_bytes()) for p in (old, new)]
    if not before or set(before) != set(after):
        raise ValueError("Different meteorological network")
    changed = set()
    for z, plan in after.items():
        if not z.isdigit() or not z.startswith(huc):
            raise ValueError("Invalid weather zone")
        first, second = old/(z+".csv"), new/(z+".csv")
        if digest(first) != before[z]["sha256"] or digest(second) != plan["sha256"]:
            raise ValueError("Weather files changed")
        if before[z]["sha256"] == plan["sha256"]:
            continue
        a,b = (pd.read_csv(p, parse_dates=["date"], index_col="date") for p in (first, second))
        if not a.index.equals(YEAR_DAYS) or not a.drop(columns="delivered").equals(b.drop(columns="delivered")):
            raise ValueError("Control or calendar changed")
        if not a.delivered.equals(b.delivered):
            changed.add(z)
    return changed


def verify_flow(data, work, huc, site, comid, channel):
    original, baseline = read_run(data/"swat"/huc, huc, "single")
    where = work/"swat"/huc
    root, actual = read_run(where, huc, "delivered")
    if actual["archive_sha256"] != baseline["archive_sha256"]:
        raise ValueError("Model archive changed")
    plan = json.loads((where/"policy/decisions.json").read_bytes())
    stats = audit_weather(where, root, "delivered", plan, upstream(original, channel))
    raw = data/"usgs"/(site+".2019.csv")
    meta = json.loads(raw.with_suffix(".reach.json").read_bytes())
    if (meta["station_id"], int(meta["comid"]), meta["channel"], meta["huc8"]) != (site, comid, channel, huc):
        raise ValueError("Gauge binding changed")
    if meta["sha256"][raw.name] != digest(raw) or meta["external_recalls"]:
        raise ValueError("Changed reference or upstream conditions")
    obs = pd.read_csv(raw, dtype={"station_id":str}, parse_dates=["date"], index_col="date")
    valid = obs.eligible.eq(1)
    if (not obs.index.equals(YEAR_DAYS) or not obs.eligible.isin([0,1]).all()
            or not obs.station_id.eq(site).all() or not obs.unit.eq("m3/s").all()
            or not obs.loc[valid,"approval_status"].eq("Approved").all() or obs.loc[valid,"qualifier"].notna().any()):
        raise ValueError("Invalid reference")
    prior = pd.read_csv(data/"swat"/huc/"pairs.csv", parse_dates=["date"], index_col="date")
    base = flow(original, comid, channel, meta["name"])
    trial = flow(root, comid, channel, meta["name"])
    np.testing.assert_array_equal(trial.loc[:"2018"], base.loc[:"2018"])
    if not prior.index.equals(YEAR_DAYS) or not prior.eligible.equals(obs.eligible):
        raise ValueError("Invalid paired calendar")
    np.testing.assert_allclose(prior.single, base.loc["2019"], atol=1.e-9, rtol=0)
    np.testing.assert_allclose(prior.observed, obs.flow_m3s.where(valid), atol=1.e-9, rtol=0)
    prior["revised"] = trial.loc["2019"]
    out = []
    paired = prior.loc[valid]
    upper = paired.observed.ge(paired.observed.quantile(.9))
    peak_day = paired.observed.idxmax()
    for arm in ("single", "delivered", "revised"):
        score = metrics(paired.observed, paired[arm])
        residual = paired[arm]-paired.observed
        out.append(dict(huc=huc, site=site, arm=arm, **score, high_days=int(upper.sum()),
                        high_rmse_m3s=np.sqrt((residual[upper]**2).mean()),
                        other_rmse_m3s=np.sqrt((residual[~upper]**2).mean()),
                        observed_peak_day_flow_m3s=paired.loc[peak_day,arm],
                        observed_peak_day_abs_error_m3s=abs(residual[peak_day])))
    pd.DataFrame(out).to_csv(where/"flow.csv",index=False)
    (where/"audit.json").write_text(json.dumps(dict(**stats, discharge_sha256=digest(raw),
        exit=actual["exit"], flow_sha256=digest(where/"flow.csv"), log_sha256=digest(where/"delivered.log"),
        policy_sha256=digest(where/"policy/decisions.json"), used_for_selection=False),indent=2),encoding="utf8")
    return {r["arm"]:(r["rmse"],r["peak_error_m3s"],r["peak_lag_days"]) for r in out}


def replay(data, updated, work, huc):
    cases = pd.read_csv(REFERENCE/"cases.csv",dtype={"huc8":str,"station_id":str}).set_index("huc8")
    row = cases.loc[huc]
    binding = (row.station_id, int(row.comid), int(row.channel))
    changed = changed_zones(data, updated, huc)
    if not changed:
        raise ValueError("No changed inputs to simulate")
    prior = data/"swat"/huc
    target = work/"swat"/huc
    print("Changed zones", huc, sorted(changed), flush=True)
    if not (target/"delivered.json").exists():
        (work/"basins").mkdir(parents=True,exist_ok=True)
        target.mkdir(parents=True,exist_ok=False)
        archive = huc+".zip"
        shutil.copyfile(data/"basins"/archive,work/"basins"/archive)
        if digest(work/"basins"/archive) != json.loads((prior/"single.json").read_bytes())["archive_sha256"]:
            raise ValueError("Archive mismatch")
        shutil.copyfile(prior/"single.json",target/"single.json")
        source = updated/"swat"/huc/"policy"
        frozen = target/"policy"
        frozen.mkdir()
        for p in [source/"decisions.json",*source.glob("*.csv")]:
            shutil.copyfile(p, frozen/p.name)
        run(work,huc,"delivered",binding=binding,extra_outputs=() if huc in BASINS else targets(data,huc),timeout=7200)
    if digest(target/"policy/decisions.json") != digest(updated/"swat"/huc/"policy/decisions.json"):
        raise ValueError("Delivery policy changed after solve")
    print(huc, verify_flow(data,work,huc,*binding), flush=True)



def compare_replays(work, summary, updated):
    """Report only affected gauges. Require a native solve for each upstream change."""
    zones = pd.read_csv(summary/"zone_audit.csv", dtype={"huc":str,"zone":str})
    proxy = pd.read_csv(summary/"upstream_proxy.csv",dtype={"huc":str}).set_index("huc")
    old = pd.read_csv(REFERENCE/"weather_review.csv",dtype={"huc":str,"zone":str})
    check = old[["huc","zone","connected"]].merge(
        zones, on=["huc","zone","connected"], how="outer", indicator=True,validate="1:1")
    if not check._merge.eq("both").all() or not check.changed_vs_previous.between(0,365).all():
        raise ValueError("Mismatch in affected zones")
    frozen = pd.read_csv(REFERENCE/"metrics.csv",dtype={"huc":str,"site":str})
    gauges = zones.loc[zones.connected.eq(1) & zones.changed_vs_previous.gt(0)]
    rows = []
    for huc,group in gauges.groupby("huc"):
        path = work/"swat"/huc
        verified = json.loads((path/"audit.json").read_bytes())
        if (verified["exit"] != 0 or verified["used_for_selection"]
                or verified["policy_sha256"] != digest(path/"policy/decisions.json")
                or verified["policy_sha256"] != digest(updated/"swat"/huc/"policy/decisions.json")
                or verified["log_sha256"] != digest(path/"delivered.log")
                or verified["flow_sha256"] != digest(path/"flow.csv")
                or verified["upstream_changes"] != zones.loc[zones.huc.eq(huc) & zones.connected.eq(1),"changed_days"].sum()):
            raise ValueError("Inconsistent validation evidence")
        results = pd.read_csv(path/"flow.csv",dtype={"huc":str,"site":str}).set_index("arm",verify_integrity=True)
        truth = frozen.loc[frozen.huc.eq(huc)].set_index("arm")
        if (set(results.index) != {"single","delivered","revised"}
                or not results.site.eq(truth.site["single"]).all() or not results.huc.eq(huc).all()
                or not results.n.eq(truth.n["single"]).all()):
            raise ValueError("Unmatched revised run")
        p = proxy.loc[huc]
        # Unchanged upstream zones with references cannot stand in for a changed
        # zone missing observations. Expose both denominators.
        missing = int((~group.proxy_n.gt(0)).sum())
        entry = dict(huc=huc,site=results.site["single"],upstream_zones_changed=len(group),
                     unscored_changed_zones=missing, changed_zone_proxy_n=int(group.proxy_n.sum()),
                     eligible_days=results.n["single"],rain_proxy_n=p.zone_days,
                     delta_rain_vs_single_mm=(p.proxy_rmse_delivered-p.proxy_rmse_single
                                              if missing < len(group) else np.nan))
        entry.update(observed_peak_day=results.observed_peak_day["single"],
                     revised_peak_day=results.peak_day["revised"],
                     previous_peak_error=results.peak_error_m3s["delivered"],
                     revised_peak_error=results.peak_error_m3s["revised"],
                     high_days=results.high_days["revised"],
                     delta_high_rmse=results.high_rmse_m3s["revised"]-results.high_rmse_m3s["delivered"],
                     delta_other_rmse=results.other_rmse_m3s["revised"]-results.other_rmse_m3s["delivered"],
                     delta_abs_err_on_observed_peak_day=(results.observed_peak_day_abs_error_m3s["revised"]
                                                         - results.observed_peak_day_abs_error_m3s["delivered"]))
        for key in ("single","delivered"):
            for metric in ("rmse","peak_error_m3s","peak_lag_days"):
                np.testing.assert_allclose(results.loc[key,metric],truth.loc[key,metric],atol=1.e-8,rtol=0)
            suffix = "previous" if key=="delivered" else key
            entry["delta_rmse_vs_"+suffix] = results.rmse["revised"]-results.rmse[key]
            entry["delta_abs_peak_vs_"+suffix] = abs(results.peak_error_m3s["revised"])-abs(results.peak_error_m3s[key])
            entry["delta_abs_lag_vs_"+suffix] = abs(results.peak_lag_days["revised"])-abs(results.peak_lag_days[key])
        entry["joint_gain_vs_single"] = (not missing and entry["delta_rain_vs_single_mm"] < 0 and entry["delta_rmse_vs_single"] < -1e-9
                                          and entry["delta_abs_peak_vs_single"] <= 1e-9 and entry["delta_abs_lag_vs_single"] <= 0)
        rows.append(entry)
    result = pd.DataFrame(rows)
    if not result.empty:
        result.to_csv(work/"paired_native.csv",index=False,float_format="%.9f",lineterminator="\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data","updated","work"):
        cli.add_argument(key, type=Path)
    cli.add_argument("huc", nargs="?")
    cli.add_argument("--summary",type=Path)
    args = cli.parse_args()
    if args.summary is not None:
        if args.huc:
            cli.error("Select either a single HUC8 or the summary")
        print(compare_replays(args.work,args.summary,args.updated).to_string(index=False))
    elif args.huc:
        replay(args.data,args.updated,args.work,args.huc)
    else:
        cli.error("Specify a HUC8 or --summary")
