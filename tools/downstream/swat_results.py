"""Audit daily weather actually used by SWAT+ and score the predeclared USGS reach."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_native import digest, rows
from swat_weather import BASINS, COHORTS

YEAR_DAYS = pd.date_range("2019-01-01", "2019-12-31")
RUN_DAYS = pd.date_range("2016-01-01", "2019-12-31")


def metrics(obs, sim):
    if not obs.index.equals(sim.index) or obs.index.has_duplicates or not obs.index.is_monotonic_increasing:
        raise ValueError("Flows must share a single ordered daily index")
    y, p = obs.to_numpy(float), sim.to_numpy(float)
    if (len(y) < 2 or not np.isfinite([y,p]).all() or min(y.min(), p.min()) < 0
            or min(y.std(), p.std()) <= 0):
        raise ValueError("Invalid or constant paired flows")
    rmse = np.mean((y-p)**2)**.5
    bias = p.mean()/y.mean()
    corr = np.corrcoef(y,p)[0,1]
    kge = 1 - np.linalg.norm([corr-1, p.std()/y.std()-1, bias-1])
    return dict(n=len(y), nse=1-(rmse/y.std())**2, kge=kge, pbias=100*(bias-1),
                rmse=rmse, observed_peak_m3s=y.max(), observed_peak_day=str(obs.idxmax().date()),
                peak_m3s=p.max(), peak_day=str(sim.idxmax().date()),
                peak_error_m3s=p.max()-y.max(), peak_lag_days=(sim.idxmax()-obs.idxmax()).days)


def upstream(root, channel):
    """HUC12 support of reaches connected to this gauge, not a delineation of HRUs."""
    parents = defaultdict(set)
    zones = {}
    for filename, typ in (("chandeg.con","sdc"), ("outlet.con","out"), ("reservoir.con","res")):
        for r in rows(root/filename)[2:]:
            node = (typ,int(r[0]))
            zones[node] = r[8]
            for i in range(13,13+4*int(r[12]),4):
                if float(r[i+3]) > 0:
                    parents[(r[i],int(r[i+1]))].add(node)
    seen, todo = set(), [("sdc",channel)]
    while todo:
        current = todo.pop()
        if current not in seen:
            todo.extend(parents[current])
            seen.add(current)
    return {zones[node] for node in seen}


def discharge_path(root, comid, channel):
    """Only accept the official fish_ alias on the declared matching reach."""
    name = f"comid_{comid}.out"
    if (root/name).is_file():
        return root/name
    alias = "fish_" + name
    entries = rows(root/"object.prt")[2:]
    assigned = [r[1:4] for r in entries if r[4] == alias]
    if assigned != [["sdc", str(channel), "tot"]] or not (root/alias).is_file():
        raise ValueError("Missing or ambiguous discharge output")
    return root/alias


def flow(root, comid, channel, name, *, year=2019):
    """OBJECT.PRT uses daily volumes. Verify against the monthly channel rate in m³/s."""
    run_days = RUN_DAYS if year == 2019 else pd.date_range(f"{year-3}-01-01", f"{year}-12-31")
    table = discharge_path(root, comid, channel)
    daily = rows(table)
    if daily[0][:7] != ["jday", "mon", "day", "yr", "name", "type", "flo"]:
        raise ValueError("Unexpected OBJECT.PRT header")
    values = []
    for d, r in zip(run_days, daily[1:], strict=True):
        if ([int(t) for t in r[:4]] != [d.timetuple().tm_yday,d.month,d.day,d.year] or
                r[4:6] != ["chandeg",name]):
            raise ValueError("Wrong day or channel")
        values.append(float(r[6])/86400.)
    daily_flow = pd.Series(values, index=run_days)
    if not np.isfinite(daily_flow).all() or daily_flow.min() < 0:
        raise ValueError("Invalid daily discharge")
    monthly = {}
    with (root/"channel_sd_mon.txt").open(encoding="ascii") as f:
        if "Rev 2024.61.0" not in next(f):
            raise ValueError("Unexpected engine revision")
        columns, units = next(f), next(f)
        j = columns.split().index("flo_out")
        pos = columns.index("flo_out")
        if units[pos-2:pos+10].strip() != "m^3/s":
            raise ValueError("Missing monthly rate units")
        for line in f:
            if not line.strip():
                continue
            r = line.split()
            if int(r[4]) != channel:
                continue
            when = (int(r[3]), int(r[1]))
            if when in monthly or r[6] != name:
                raise ValueError("Repeated or wrong channel")
            monthly[when] = float(r[j])
    means = daily_flow.groupby([run_days.year,run_days.month]).mean()
    if set(monthly) != set(means.index):
        raise ValueError("Monthly rate coverage")
    # Four significant digits in channel_sd_mon.txt.
    np.testing.assert_allclose([monthly[k] for k in means.index], means.to_numpy(), rtol=.00051, atol=1e-8)
    return daily_flow


def read_rain(root):
    # Independent LSU output written by the solver, not a reread of the modified PCP.
    values = {}
    with (root/"lsunit_wb_day.txt").open(encoding="ascii") as f:
        next(f)
        if next(f).split()[7] != "precip" or next(f).split()[0] != "mm":
            raise ValueError("Unexpected precipitation header")
        for line in f:
            if not line.strip():
                continue
            r = line.split(None,8)
            key = (r[6].removeprefix("sub_"), int(r[3]), int(r[0]))
            if key in values:
                raise ValueError("Duplicate LSU day")
            values[key] = float(r[7])
    return values


def audit_weather(where, root, arm, plans, connected, *, year=2019):
    run_days = RUN_DAYS if year == 2019 else pd.date_range(f"{year-3}-01-01", f"{year}-12-31")
    year_days = run_days[run_days.year == year]
    used = read_rain(root)
    errors, changes, physical, exact = [], 0, 0, 0
    for zone, plan in plans.items():
        source = where/"policy"/(zone+".csv")
        if digest(source) != plan["sha256"]:
            raise ValueError("Unfrozen weather plan")
        plan_table = pd.read_csv(source, parse_dates=["date"]).set_index("date")
        if not plan_table.index.equals(year_days):
            raise ValueError("Incomplete weather plan")
        expected = plan_table[arm].to_numpy()
        base = plan_table.single.to_numpy()
        if arm == "delivered" and not plan["accepted"] and not np.array_equal(expected,base):
            raise ValueError("Rejected delivery")
        for d, val in enumerate(expected,1):
            observed = used[(zone,year,d)]
            errors.append(abs(observed-val))
            if val != base[d-1]:
                changes += 1
                physical += int(zone in connected)
                exact += int(observed != base[d-1])
    if len(used) != len(plans)*len(run_days) or not np.isfinite(errors).all() or max(errors) > .00051:
        raise ValueError(f"Model-side precipitation mismatch in {root}: max {max(errors)} mm")
    if exact != changes:
        raise ValueError("A planned precipitation change did not reach the model")
    return dict(checked_rain_days=len(errors), changed_rain_days=changes, upstream_changes=physical,
                max_rain_error_mm=max(errors))


def read_run(where, huc, arm, *, year=2019):
    manifest = json.loads((where/(arm+".json")).read_text(encoding="utf8"))
    key = manifest.get("reused",arm)
    actual = json.loads((where/(key+".json")).read_text(encoding="utf8"))
    root = where/key
    if (not manifest["success"] or manifest["arm"] != arm or manifest["huc"] != huc
            or not actual["success"] or actual["exit"] != 0 or actual["inputs"] != manifest["inputs"]
            or actual["time_sim"] != ["0",str(year-3),"0",str(year),"0"]):
        raise ValueError("Missing successful matched solve")
    for filename, expected in {**actual["inputs"], **actual["outputs"]}.items():
        if digest(root/filename) != expected:
            raise ValueError(f"Changed model file {filename}")
    return root, actual


def gauge_observations(raw, site, year_days):
    """Use the same immutable USGS days for solving and for the published comparison."""
    obs = pd.read_csv(raw,dtype={"station_id":str},parse_dates=["date"]).set_index("date")
    if (not obs.index.equals(year_days) or not obs.station_id.eq(site).all() or not obs.unit.eq("m3/s").all()
            or not obs.eligible.isin([0,1]).all()):
        raise ValueError("Wrong USGS gauge, dates or units")
    ok = obs.eligible.eq(1)
    if not (obs.loc[ok,"approval_status"].eq("Approved").all() and obs.loc[ok,"qualifier"].isna().all()):
        raise ValueError("Unapproved or qualified flow")
    if ok.sum() < 2 or not np.isfinite(obs.loc[ok,"flow_m3s"]).all():
        raise ValueError("Insufficient or invalid eligible discharge")
    return obs


def score_basin(work, huc, binding=None, *, year=2019, verified_controls=None,
                verify_pairs=False):
    year_days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    site, comid, channel = BASINS[huc] if binding is None else binding
    where = work/"swat"/huc
    plan = json.loads((where/"policy/decisions.json").read_text(encoding="utf8"))
    meta = json.loads((work/"usgs"/(site+f".{year}.reach.json")).read_text(encoding="utf8"))
    raw = work/"usgs"/(site+f".{year}.csv")
    if ((meta["station_id"],int(meta["comid"]),meta["channel"],meta["huc8"]) != (site,comid,channel,huc)
            or meta["sha256"][raw.name] != digest(raw) or meta["external_recalls"]):
        raise ValueError("Unverified reference or upstream conditions")
    obs = gauge_observations(raw, site, year_days)
    ok = obs.eligible.eq(1)
    pairs = pd.DataFrame(dict(eligible=ok.astype(int), observed=obs.flow_m3s.where(ok)))
    results, records, flows = [], [], {}
    def location(arm):
        return (verified_controls or {}).get(arm, where)
    source, common = read_run(location("single"),huc,"single",year=year)
    connected = upstream(source, channel)
    for arm in ARMS:
        root, run = read_run(location(arm),huc,arm,year=year)
        if run["archive_sha256"] != meta["sha256"][huc+".zip"]:
            raise ValueError("Archive mismatch")
        changed = {k for k in common["inputs"] if common["inputs"][k] != run["inputs"][k]}
        if set(common["inputs"]) != set(run["inputs"]) or not changed <= {k+".pcp" for k in plan}:
            raise ValueError("Changes outside precipitation inputs")
        rain = audit_weather(where, root, arm, plan, connected, year=year)
        series = flow(root,comid,channel,meta["name"], year=year)
        flows[arm] = series
        np.testing.assert_array_equal(series.loc[:str(year-1)], flows["single"].loc[:str(year-1)])
        pairs[arm] = series.loc[str(year)]
        scores = metrics(pairs.observed[ok],pairs.loc[ok,arm])
        results.append(dict(huc=huc, site=site, arm=arm, **scores, **rain,
                            changed_flow_days=int((pairs.single != pairs[arm]).sum()), run=root.name))
        records.append(dict(huc=huc,site=site,channel=channel,comid=comid,arm=arm,run=root.name,
                            engine_sha256=run["inputs"][run["command"][0]],exit=run["exit"],
                            input_files=len(run["inputs"]),changed_pcp_files=len(changed),
                            flow_sha256=digest(discharge_path(root, comid, channel)), LSU_sha256=digest(root/"lsunit_wb_day.txt"),
                            log_sha256=digest(root.with_suffix(".log")),observations_sha256=digest(raw)))
    if verify_pairs:
        saved = pd.read_csv(where/"pairs.csv", index_col="date", parse_dates=["date"])
        pd.testing.assert_frame_equal(pairs, saved, check_freq=False, atol=1e-12, rtol=1e-12)
    else:
        pairs.to_csv(where/"pairs.csv",index_label="date")
    return results, records


def summarize(work, out, region='mo', *, cohort=None):
    out.mkdir(parents=True, exist_ok=True)
    stats, runs = [], []
    cases = COHORTS[region] if cohort is None else cohort
    for huc, binding in cases.items():
        s, r = score_basin(work, huc, binding)
        stats.extend(s)
        runs.extend(r)
    df = pd.DataFrame(stats)
    df.to_csv(out/"metrics.csv",index=False,float_format="%.9f",lineterminator="\n")
    pd.DataFrame(runs).to_csv(out/"evidence.csv",index=False,lineterminator="\n")
    print(df[["huc","arm","n","rmse","nse","changed_rain_days","upstream_changes","changed_flow_days"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=COHORTS, default="mo")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    summarize(a.work,a.out,a.region)
