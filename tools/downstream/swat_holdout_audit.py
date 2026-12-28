"""Audit the SWAT+ daily cohorts, including a 2020 no-refit replay of the 2019 policies."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
from ecodata.algorithms.group_optimization import materialize
from ecodata.algorithms.paired_station_search import correction_coefficients
from ecodata.algorithms.rain_regimes import auxiliary_deltas
from ecodata.desktop import paired_regimes as paired

from swat_daily_audit import describe
from swat_diagnostics import upstream_proxy, BASE, RATIO
from swat_native import digest
from ecodata.desktop.sampling_risk import BAYESIAN_CHECKPOINT
from swat_policy import support, background, local_inputs
from swat_replay_daily import PANEL
from swat_weather import BASINS, region_for

ARMS = ("single","fixed","uniform","candidate","delivered")


def frozen_arms(frame, good, report, decision, year):
    """Use only the already-fitted parameters and immutable training-day ratio."""
    dates = pd.DatetimeIndex(frame.grid_time)
    if frame.loc[dates.year >= year, "observed"].notna().any():
        raise ValueError("Application labels leaked to the frozen weather policy")
    fit = frame[(dates.year == year-4) & frame.observed.notna()]
    if len(fit) != decision["proxy_train_days"] or len(fit) < 60:
        raise ValueError("Training support changed")
    bg = frame.background.to_numpy()
    other = frame.idw.to_numpy()
    features = paired.observable_features(frame,dates,bg,"precipitation","mm")
    predictions = {BASE:bg, "idw":other, RATIO:bg*correction_coefficients(fit)[1]}
    deltas = {BASE:np.zeros(len(bg)), "idw":other-bg, RATIO:np.zeros(len(bg))}
    if report.get("rain_regime_state"):
        state = report["rain_regime_state"]
        paired.extend_rain_predictions(state, features, predictions)
        deltas.update(auxiliary_deltas(state, bg, other))
    recipes = report["group_optimization"]["recipes"]
    materialize(predictions, recipes, recipes)
    materialize(deltas, recipes, recipes)
    candidate, _ = apply_frozen_policy(report.get("before_freeze_review", report["frozen_tree"]),
                                       features, predictions)
    uniform = predictions[report["global_best_candidate"]]
    delivered, aux = bg.copy(), np.zeros(len(bg))
    if decision["accepted"]:
        if (not report["delivery_review"]["recommended"] or report.get("trial_artifact")
            or report["batch_review"]["status"] != "checked"):
            raise ValueError("Unconfirmed policy promoted")
        delivered, keys = paired.apply_delivery_policy(report, features, predictions, dates)
        aux = np.array([deltas[k][i] for i,k in enumerate(keys)])
    result = pd.DataFrame(dict(single=bg,fixed=.5*(bg+other),uniform=uniform,candidate=candidate,
                               delivered=delivered),index=dates)
    result.loc[~good,:] = bg[~good,None]
    if not np.isfinite(result.to_numpy()).all() or (result.to_numpy()<0).any():
        raise ValueError("Invalid frozen output")
    aux[~good] = 0
    written = result.round(2)
    direct = good & (written.delivered != written.single) & (written.delivered != np.round(delivered-aux,2))
    return written, pd.Series(direct,index=dates), result.delivered


def bind_transfer(frame, available, weather, data, decision, *, year=2020):
    """Keep donor identities and distances. Never expose future reference to the model."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    lat, lon, bg = background(weather,days)
    if lat != decision["lat"] or lon != decision["lon"]:
        raise ValueError("Weather station moved")
    donors = decision["donors_km"]
    if decision["reference"] in donors or len(donors) < 3:
        raise ValueError("Invalid locked donor network")
    vals = data.reindex(index=days,columns=list(donors)).to_numpy(float)
    weights = np.where(np.isfinite(vals), 1/np.square(np.maximum(list(donors.values()),1.)), 0.)
    enough = (weights > 0).sum(axis=1) >= 2
    idw = np.divide((np.nan_to_num(vals)*weights).sum(axis=1),weights.sum(axis=1),out=bg.copy(),where=enough)
    future = pd.DataFrame(dict(grid_time=days,observed=np.nan,station=weather.stem,
                               latitude=lat,longitude=lon,background=bg,idw=idw))
    return pd.concat([frame,future],ignore_index=True), np.r_[available,enough]


def proxy(table, actual, ref, direct):
    g = ref.reindex(table.index).dropna()
    errors = table.loc[g.index].sub(g,axis=0)
    rmse = (errors.pow(2).mean()**.5).to_dict()
    raw = float(np.sqrt(((actual.loc[g.index]-g)**2).mean()))
    return dict(proxy_n=len(g),changed_days=int((table.delivered!=table.single).sum()),
                aux_amount_days=int(direct.sum()),raw_rmse=raw,rounding_delta=rmse["delivered"]-raw,
                **{"proxy_rmse_"+key:val for key,val in rmse.items()})


def select_weather(source,project,huc,dates):
    return support(source,projects=None if huc in BASINS else project,dates=dates)


def validate(data, prior, root, year):
    transfer = year == 2019
    manifest = json.loads((root/"inputs/manifest.json").read_bytes())["outputs"]
    panel = pd.read_csv(PANEL,dtype={"huc":str,"zone":str})
    if len(panel)!=1161 or panel.huc.nunique()!=30 or panel.zone.nunique()!=len(panel):
        raise ValueError("Unexpected study cohort")
    dates = pd.date_range(f"{year-4}-01-01",f"{year}-12-31")
    work = root/("replay" if transfer else "independent")
    summaries = {year:[]}
    if transfer:
        summaries[2020]=[]
    for huc, group in panel.groupby("huc"):
        project = data/"swat"/huc/("original" if huc in BASINS else "single")
        policy = work/"swat"/huc/"policy"
        decisions = json.loads((policy/"decisions.json").read_bytes())
        if set(decisions) != set(group.zone):
            raise ValueError("Incomplete zone set "+huc)
        region = region_for(huc) if huc in BASINS else "expand"
        source = data/(region+".parquet") if transfer else root/"inputs"/(region+"_2014.parquet")
        expected = digest(source)
        if not transfer and manifest[source.name]["sha256"] != expected:
            raise ValueError("Independent archive changed")
        gauges, loc = select_weather(source,project,huc,dates)
        if transfer:
            final = root/"holdout/swat"/huc/"policy"
            final.mkdir(exist_ok=True,parents=True)
            future_meta = {}
            next_source = root/"inputs"/(region+"_2020.parquet")
            next_digest = digest(next_source)
            if manifest[next_source.name]["sha256"] != next_digest:
                raise ValueError("Transfer archive changed")
            hold_days = pd.date_range("2020-01-01","2020-12-31")
            future,_ = select_weather(next_source,project,huc,hold_days)
        for rec in group.itertuples():
            zone = rec.zone
            path = policy/(zone+".csv")
            item = decisions[zone]
            weather = project/(zone+".pcp")
            if (digest(path)!=item["sha256"] or digest(weather)!=item["source_sha256"]
                    or item["gauge_sha256"]!=expected or item["application_year"]!=year):
                raise ValueError("Digest changed "+zone)
            table = pd.read_csv(path,parse_dates=["date"]).set_index("date")
            if not table.index.equals(pd.date_range(f"{year}-01-01",f"{year}-12-31")):
                raise ValueError("Misaligned year")
            audit_file = policy/zone/"audit.json"
            report = json.loads(audit_file.read_bytes())
            if (report["verdict"]!=item["verdict"]
                    or report.get("delivery_review",{}).get("confirmation_used_for_search")
                    or report.get("daily_delivery",{}).get("confirmation_labels_used_for_selection")):
                raise ValueError("Decision or isolation mismatch")
            review = report.get("batch_review",{})
            info = dict(huc=huc,zone=zone,connected=rec.connected,verdict=item["verdict"],
                        accepted=int(item["accepted"]),trial=int(item["trial"]),
                        allocated=bool(report.get("rain_allocation")),census=review.get("census"),
                        changed_dates=sum(r["exchanged_dates"] for r in report.get(
                            "rain_allocation",{}).get("exchanges",[])),
                        review_dates=review.get("population"), inspected=review.get("inspected"),
                        audit_reason=review.get("reason"),**describe(report))
            if review and review["population"] <= 4 * BAYESIAN_CHECKPOINT and not review["census"]:
                raise ValueError("Incomplete bounded date panel "+zone)
            if transfer:
                before = prior/"full/swat"/huc/"policy"
                old = json.loads((before/zone/"audit.json").read_bytes())
                previous = pd.read_csv(before/path.name,parse_dates=["date"]).set_index("date")
                if old.get("confirmation_fingerprint") != report.get("confirmation_fingerprint"):
                    raise ValueError("Sealed dates changed")
                if not info["allocated"] and old.get("batch_review",{}).get("census",True):
                    if not table.equals(previous):
                        raise ValueError("A previously complete unchanged decision has drifted "+zone)
                if not info["allocated"] and (old.get("delivery_policy")!=report.get("delivery_policy")
                     or not previous.drop(columns="delivered").equals(table.drop(columns="delivered"))):
                    raise ValueError("Unexpected prescore change "+zone)
                original = pd.read_csv(data/"swat"/huc/"policy"/path.name,parse_dates=["date"]).set_index("date")
                info.update(old_verdict=old["verdict"],old_primary=describe(old)["primary"],
                            old_census=old.get("batch_review",{}).get("census"),
                            old_reason=old.get("batch_review",{}).get("reason"),
                            old_inspected=old.get("batch_review",{}).get("inspected"),
                            old_accepted=int(old.get("delivery_review",{}).get("recommended",False)),
                            changed_vs_previous=int((table.delivered!=previous.delivered).sum()),
                            changed_vs_archive=int((table.delivered!=original.delivered).sum()),
                            **{"changed_"+arm:int((table[arm]!=previous[arm]).sum()) for arm in ARMS})
            if item["verdict"]=="UNSUPPORTED":
                if not table.eq(table.single,axis=0).all().all() or item["accepted"]:
                    raise ValueError("Unsupported weather modified")
                stats = proxy(table,table.single,pd.Series(dtype=float),np.zeros(len(table)))
                if transfer:
                    _,_,bg = background(weather,hold_days)
                    held = pd.DataFrame({key:bg for key in ARMS},index=hold_days)
                    later = proxy(held,held.single,pd.Series(dtype=float),np.zeros(len(held)))
            else:
                frame, available, locked = local_inputs(weather,gauges,loc,dates=dates)
                if any(item[key]!=value for key,value in locked.items()):
                    raise ValueError("Changed reference or donors "+zone)
                if transfer:
                    frame, available = bind_transfer(frame,available,weather,future,item)
                output, direct, raw = frozen_arms(frame,available,report,item,year)
                if not output.loc[str(year)].equals(table):
                    raise ValueError("Frozen five-arm replay mismatch "+zone)
                if item["accepted"]:
                    with xr.open_dataset(policy/zone/"regime_product.nc") as ds:
                        recorded = ds.precipitation.to_series().loc[str(year)]
                    good = available[frame.grid_time.dt.year.to_numpy()==year]
                    np.testing.assert_allclose(raw.loc[str(year)].to_numpy()[good],
                                               recorded.to_numpy()[good],atol=1e-9,rtol=0)
                stats = proxy(table,raw,gauges[item["reference"]],direct.loc[str(year)])
                if transfer:
                    held = output.loc["2020"]
                    reference = future.reindex(columns=[item["reference"]]).iloc[:,0]
                    later = proxy(held,raw,reference,direct.loc["2020"])
            summaries[year].append(dict(**info,**stats))
            if transfer:
                destination = final/(zone+".csv")
                held.to_csv(destination,index_label="date",float_format="%.2f")
                future_meta[zone] = dict(frozen_policy_sha256=digest(audit_file),
                    source_sha256=item["source_sha256"],gauge_sha256=next_digest,
                    application_year=2020,refitted=False,sha256=digest(destination),
                    reference=item["reference"],donors_km=item["donors_km"],accepted=item["accepted"],
                    changed={key:int((held[key]!=held.single).sum()) for key in ARMS})
                summaries[2020].append(dict(**{k:v for k,v in info.items() if not k.startswith(("old_","changed_"))},**later))
        if transfer:
            (final/"decisions.json").write_text(json.dumps(future_meta),encoding="utf8")
        print(year,huc,len(group),"verified",flush=True)
    for label,records in summaries.items():
        rows = pd.DataFrame(records)
        out = root/"audit"/str(label)
        out.mkdir(parents=True,exist_ok=True)
        rows.to_csv(out/"zone_audit.csv",index=False,float_format="%.10g")
        upstream_proxy(rows).to_csv(out/"upstream_proxy.csv",index=False,float_format="%.10g")
        selected = rows[rows.accepted.eq(1)]
        report = dict(year=label,basins=rows.huc.nunique(),zones=len(rows),approved=len(selected),
                      direct=int(selected.aux_amount_days.gt(0).sum()),changed=int(selected.changed_days.sum()),
                      rejected_by_stage=dict(Counter(rows.primary)),rebalanced=int(rows.allocated.sum()),
                      accepted_gain=int((selected.proxy_rmse_delivered<selected.proxy_rmse_single).sum()),
                      accepted_loss=int((selected.proxy_rmse_delivered>selected.proxy_rmse_single).sum()),
                      accepted_missing=int(selected.proxy_n.eq(0).sum()),refitted=label!=2020)
        if label == 2019:
            before = rows.old_accepted.eq(1)
            approved = rows.accepted.eq(1)
            partial = rows.old_census.eq(False)
            report.update(previous=int(before.sum()), retained=int((approved & before).sum()),
                          gained=int((approved & ~before).sum()), lost=int((~approved & before).sum()),
                          old_partial=int(partial.sum()),
                          expanded_with_same_plan=int((partial & ~rows.allocated & rows.census.eq(True)).sum()),
                          changes_by_arm={arm:int(rows["changed_"+arm].sum()) for arm in ARMS})
            for name, subset in [("rebalanced",rows.allocated),("partial",partial),
                                  ("daily", rows.old_verdict.eq("DAILY_NO_ELIGIBLE_POLICY")),
                                  ("rejected",rows.old_verdict.eq("GROUP_AUDIT_FAILED")),
                                  ("delivery_changes", rows.changed_delivered.gt(0))]:
                rows[subset].to_csv(out/(name+".csv"),index=False,float_format="%.10g")
            rows.groupby(["old_verdict","allocated","verdict","primary"],dropna=False).size().reset_index(
                name="zones").to_csv(out/"transitions.csv",index=False)
        (out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("data","prior","root"):
        p.add_argument(arg,type=Path)
    p.add_argument("year",type=int,choices=[2014,2019])
    validate(**vars(p.parse_args()))
