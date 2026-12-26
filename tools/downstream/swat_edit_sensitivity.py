"""Audit the influence of single dates on frozen SWAT+ precipitation comparisons only."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/swat/calendar"
ARMS = ["single","fixed","uniform","candidate","delivered"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def diagnostics(daily, reference):
    if (list(daily.columns)!=ARMS or not daily.index.is_unique or not reference.index.is_unique
            or not np.isfinite(daily.to_numpy()).all() or (daily<0).any().any()):
        raise ValueError("Unusable daily inputs")
    ref = reference.reindex(daily.index).dropna()
    if not np.isfinite(ref).all() or (ref<0).any():
        raise ValueError("Invalid gauge reading")
    changed = daily.single != daily.delivered
    diffs = daily.loc[ref.index].sub(ref, axis=0).pow(2)
    mask = changed.loc[ref.index]
    effects = diffs.delivered - diffs.single
    result = dict(reference_days=len(ref), changed=int(changed.sum()), scored_changes=int(mask.sum()),
                  improved_days=int((effects<0).sum()), worse_days=int((effects>0).sum()),
                  delta_sse=float(effects.sum()) if len(ref) else None)
    for arm in ARMS:
        result[arm+"_mm"] = np.sqrt(diffs[arm].mean())
        result[arm+"_edit_mm"] = np.sqrt(diffs[arm][mask].mean())
    if mask.any():
        edits = effects[mask]
        result.update(best_date=str(edits.idxmin().date()), worst_date=str(edits.idxmax().date()),
                      best_delta_sse=float(edits.min()), worst_delta_sse=float(edits.max()))
        if len(ref)>1:
            def omit(date):
                reduced = np.sqrt(diffs.drop(index=date).mean())
                return float(reduced.delivered-reduced.single)
            result.update(without_best=omit(edits.idxmin()), without_worst=omit(edits.idxmax()))
    return result


@lru_cache(maxsize=6)
def gauges(path):
    raw = pd.read_parquet(path,columns=["station_id","time_utc","precipitation"])
    raw["date"] = pd.to_datetime(raw.time_utc)
    return sha(path), raw.pivot(index="date",columns="station_id",values="precipitation")


def cohort(data, archive):
    from swat_weather import BASINS, region_for
    prior = pd.read_csv(BASE/"2020/transfer.csv", dtype={"huc":str,"zone":str})
    receipts = pd.read_csv(BASE/"2019/receipts.csv", dtype={"huc":str})
    if len(prior)!=45 or not prior.zone.is_unique:
        raise ValueError("Changed list of approved zones")
    records = []
    for row in prior.itertuples():
        huc, zone = row.huc, row.zone
        region = region_for(huc) if huc in BASINS else "expand"
        original = archive/"replay/swat"/huc/"policy"
        fingerprint = set(receipts[receipts.huc==huc].policy_sha256)
        if fingerprint!={sha(original/"decisions.json")}:
            raise ValueError("Different frozen policy")
        plan = json.loads((original/"decisions.json").read_bytes())[zone]
        if plan["verdict"]!=row.verdict or plan["reference"] in plan["donors_km"]:
            raise ValueError("Changed verdict or reference in donors")
        for year in (2019,2020):
            path = original if year==2019 else archive/"holdout/swat"/huc/"policy"
            source = data/(region+".parquet") if year==2019 else archive/"inputs"/(region+"_2020.parquet")
            checksum, observed = gauges(source)
            entry = json.loads((path/"decisions.json").read_bytes())[zone]
            if (entry["application_year"]!=year or not entry["accepted"]
                    or entry["gauge_sha256"]!=checksum or entry["sha256"]!=sha(path/(zone+".csv"))
                    or any(entry[k]!=plan[k] for k in ("source_sha256","donors_km","reference"))):
                raise ValueError("No matching decision for "+zone)
            if year==2020 and (entry["refitted"] is not False or
                               entry["frozen_policy_sha256"]!=sha(original/zone/"audit.json")):
                raise ValueError("Not a frozen replay")
            daily = pd.read_csv(path/(zone+".csv"),parse_dates=["date"]).set_index("date")
            if not daily.index.equals(pd.date_range(f"{year}-01-01",f"{year}-12-31")):
                raise ValueError("Incomplete calendar")
            ref = observed.reindex(columns=[plan["reference"]]).iloc[:,0]
            details = diagnostics(daily,ref)
            for key in ("reference_days","changed","scored_changes"):
                if details[key]!=getattr(row,key+"_"+str(year)):
                    raise ValueError("Different coverage for "+zone)
            delta = (details["delivered_mm"]-details["single_mm"]
                     if details["scored_changes"] or not details["changed"] else np.nan)
            np.testing.assert_allclose(delta,
                                       getattr(row,"delta_rmse_mm_"+str(year)),atol=1e-9,equal_nan=True)
            records.append(dict(year=year,huc=huc,zone=zone,connected=row.connected,delta_rmse_mm=delta,
                                verdict=row.verdict,reference=plan["reference"],**details))
    return pd.DataFrame(records)


def summary(df):
    rows = []
    for year,part in df.groupby("year"):
        for tag,group in [("all_approved",part),*part.groupby("verdict")]:
            valid=group[group.delta_rmse_mm.notna()]
            win=valid.delta_rmse_mm <= -1e-9
            loss=valid.delta_rmse_mm >= 1e-9
            rows.append(dict(year=year,group=tag,zones=len(group),gauges=group.reference.nunique(),
                         covered=len(valid),edits=group.changed.sum(),scored_edits=group.scored_changes.sum(),
                         improved=win.sum(),worse=loss.sum(),
                         improvement_lost_without_best=(win & (valid.without_best>-1e-9)).sum(),
                         worsening_lost_without_worst=(loss & (valid.without_worst<1e-9)).sum(),
                         lower_than_fixed=(valid.delivered_mm-valid.fixed_mm<=-1e-9).sum(),
                         lower_than_uniform=(valid.delivered_mm-valid.uniform_mm<=-1e-9).sum()))
    return pd.DataFrame(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","archive","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    details=cohort(args.data,args.archive)
    stats=summary(details)
    args.output.mkdir(parents=True)
    details.to_csv(args.output/"edit_zones.csv",index=False,lineterminator="\n")
    stats.to_csv(args.output/"edit_impact.csv",index=False,lineterminator="\n")
    print(stats.to_string(index=False))
