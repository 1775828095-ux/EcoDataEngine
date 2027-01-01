"""Reconcile every historical and replayed SWAT+ zone, including unsupported areas."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd

from swat_diagnostics import contribution, upstream_proxy
from swat_replay_daily import PANEL
from swat_weather import BASINS, region_for
from swat_native import digest


def verify_precision(folder, table, gauges, decision, reference):
    """Audit the deployed mask before rounding and the exact 0.01 mm forcing."""
    import xarray as xr
    donors = gauges[list(decision["donors_km"])].reindex(table.index)
    valid = donors.notna().sum(axis=1).ge(2)
    if int(valid.sum()) != decision["supported_days"]:
        raise ValueError("Changed donor coverage")
    with xr.open_dataset(folder/"regime_product.nc") as ds:
        raw = ds.precipitation.sel(time=table.index).to_series()
    raw = raw.where(valid, table.single)
    if not raw.round(2).equals(table.delivered):
        raise ValueError("Weather delivery differs from verified NetCDF policy "+folder.name)
    return float(np.sqrt(((raw.loc[reference.index]-reference)**2).mean()))


def describe(audit):
    """Keep all rejection reasons, plus one exclusive primary reason per zone."""
    daily = audit.get("daily_delivery", {})
    reasons = [row.get("reason", "eligible") for row in daily.get("candidates", [])]
    veto = [row["group"] for row in daily.get("candidates", []) if row.get("reason") == "regional_veto"]
    uniform = audit.get("development_uniform_review", {}).get("candidates", [])
    risk = audit.get("batch_review", {}).get("risk", {})
    verdict = audit["verdict"]
    review = audit.get("delivery_review", {})
    if verdict == "DAILY_NO_ELIGIBLE_POLICY":
        primary = next((key for key in ("regional_veto", "risk_or_occurrence",
                       "gain_not_verified", "boundary_jump", "collapsed") if key in reasons), "no_plan_reached_screen")
    elif verdict == "UNSUPPORTED":
        primary = audit["reason"]
    else:
        primary = review.get("status", verdict)
    reasons = dict(primary=primary,
                   quarter_vetoes=len(daily.get("stratum_vetoes", [])),
                   candidate_count=len(uniform),
                   tree_reason=(audit.get("frozen_tree") or {}).get("reason"), screen_counts=json.dumps(Counter(reasons), sort_keys=True),
                   rejected_regions="|".join(veto),
                   uniform_counts=json.dumps(Counter(item["reason"] for item in uniform), sort_keys=True),
                   tree_prune="|".join(row["reason"] for row in audit.get("pruned_log", [])),
                   local_recovery="|".join(row["reason"] for row in daily.get("local_recovery", [])),
                   rule=daily.get("selected", None) and daily["selected"]["kind"],
                   peak_ok=risk.get("peak_ok"), tail_ok=risk.get("tail_ok"),
                   gain_supported=risk.get("gain_supported"), severe=risk.get("material_severe_blocks"))
    for part in ("selection", "confirmation"):
        for check in ("stable_gain", "aggregate_gain", "objective_change"):
            reasons[part+"_"+check] = review.get(part, {}).get(check)
    return reasons


def load(folder, zone):
    return json.loads((folder/zone/"audit.json").read_text(encoding="utf8"))


def compare(data, replay, out, *, partial=False):
    panel = pd.read_csv(PANEL, dtype={"huc": str, "zone": str})
    if len(panel) != 1161 or panel.zone.nunique() != len(panel) or panel.huc.nunique() != 30:
        raise ValueError("Historical cohort changed")
    rows, gauges = [], {}
    for huc, group in panel.groupby("huc"):
        original = data/"swat"/huc/"policy"
        current = replay/"swat"/huc/"policy"
        if partial and not (current/"decisions.json").exists():
            continue
        decisions = json.loads((current/"decisions.json").read_text(encoding="utf8"))
        if set(decisions) != set(group.zone):
            raise ValueError("Missing or duplicate weather decision for "+huc)
        region = region_for(huc) if huc in BASINS else "expand"
        if region not in gauges:
            source = data/(region+".parquet")
            records = pd.read_parquet(source, columns=["time_utc", "station_id", "precipitation"])
            ref = records.pivot(index="time_utc", columns="station_id", values="precipitation")
            ref.index = pd.to_datetime(ref.index)
            gauges[region] = (ref, digest(source))
        ref, expected = gauges[region]
        for r in group.itertuples(index=False):
            old, new = load(original, r.zone), load(current, r.zone)
            decision = decisions[r.zone]
            if old["verdict"] != r.verdict or new["verdict"] != decision["verdict"]:
                raise ValueError("Verdict mismatch "+r.zone)
            if (new.get("delivery_review", {}).get("confirmation_used_for_search")
                or new.get("daily_delivery", {}).get("confirmation_labels_used_for_selection")
                or old.get("confirmation_fingerprint") != new.get("confirmation_fingerprint")):
                raise ValueError("Changed or exposed confirmation support "+r.zone)
            path = current/(r.zone+".csv")
            if digest(path) != decision["sha256"] or decision["gauge_sha256"] != expected:
                raise ValueError("Changed input or output "+r.zone)
            table = pd.read_csv(path, parse_dates=["date"]).set_index("date")
            before = pd.read_csv(original/path.name, parse_dates=["date"]).set_index("date")
            if not before.index.equals(pd.date_range("2019-01-01", "2019-12-31")):
                raise ValueError("Incorrect evaluation calendar")
            allocated = bool(new.get("rain_allocation"))
            immutable = ["single","fixed"] if allocated else ["single","fixed","uniform","candidate"]
            if not table[immutable].equals(before[immutable]):
                raise ValueError("Comparator changed "+r.zone)
            partial_review = old.get("batch_review",{}).get("census") is False
            if (r.verdict != "DAILY_NO_ELIGIBLE_POLICY" and not allocated and not partial_review
                    and not before.delivered.equals(table.delivered)):
                raise ValueError("An existing decision was changed "+r.zone)
            if decision["accepted"]:
                direct, _ = contribution(current/r.zone, new, table, gauges=ref, decision=decision)
            else:
                if not table.single.equals(table.delivered):
                    raise ValueError("Unconfirmed output escaped "+r.zone)
                direct = 0
            g = (ref[decision["reference"]].reindex(table.index).dropna() if decision["reference"]
                 else pd.Series(dtype=float, index=table.index[:0]))
            rmse = (table.loc[g.index].sub(g, axis=0)**2).mean()**.5
            if len(g) != r.proxy_n or (len(g) and not np.isclose(rmse["single"], r.proxy_rmse_single, atol=1e-6)):
                raise ValueError("Proxy support changed "+r.zone)
            raw_rmse = (verify_precision(current/r.zone, table, ref, decision, g)
                        if decision["accepted"] else rmse["single"])
            rows.append(dict(huc=huc, zone=r.zone, connected=r.connected,
                             raw_proxy_rmse_delivered=raw_rmse,
                             rounding_delta=rmse["delivered"]-raw_rmse,
                             rmse_change_pct=(100*(rmse["delivered"]/rmse["single"]-1)
                                              if rmse["single"] > 0 else np.nan),
                             proxy_delta=rmse["delivered"]-rmse["single"],
                             old_verdict=r.verdict, verdict=new["verdict"],
                             old_accepted=r.accepted, accepted=int(decision["accepted"]),
                             trial=int(decision["trial"]), changed_days=decision["changed"]["delivered"],
                             changed_vs_previous=int((table.delivered != before.delivered).sum()),
                             aux_amount_days=direct, proxy_n=len(g), previous_rmse=r.proxy_rmse_delivered,
                             **{"proxy_rmse_"+k:v for k,v in rmse.items()},
                             **{"old_"+k:v for k,v in describe(old).items()}, **describe(new)))
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No completed cohort")
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out/"zone_audit.csv", index=False, float_format="%.8g")
    upstream_proxy(df).to_csv(out/"upstream_proxy.csv", index=False, float_format="%.8g")
    rejected = df[df.old_verdict == "DAILY_NO_ELIGIBLE_POLICY"]
    rejected.to_csv(out/"daily_exclusions.csv", index=False, float_format="%.8g")
    counts = df.groupby(["old_primary", "primary"], dropna=False).size().reset_index(name="zones")
    counts.to_csv(out/"decision_changes.csv",index=False)
    added = df[df.accepted > df.old_accepted]
    added.to_csv(out/"newly_accepted.csv", index=False, float_format="%.10g")
    eligible = df[(df.connected == 1) & (df.changed_vs_previous > 0)]
    summary = dict(mode="partial" if partial else "complete", zones=len(df), basins=df.huc.nunique(),
                   original=dict(Counter(df.old_primary)), updated=dict(Counter(df.primary)),
                   original_unqualified=len(rejected),
                   newly_screened=int((rejected.verdict!="DAILY_NO_ELIGIBLE_POLICY").sum()),
                   old_accepted=int(df.old_accepted.sum()), accepted=int(df.accepted.sum()),
                   added=len(added), retained=int((df.old_accepted & df.accepted).sum()),
                   direct_zones=int((df.aux_amount_days>0).sum()),
                   new_direct_zones=int((added.aux_amount_days>0).sum()),
                   new_proxy_gain=int((added.proxy_rmse_delivered < added.proxy_rmse_single).sum()),
                   new_proxy_loss=int((added.proxy_rmse_delivered > added.proxy_rmse_single).sum()),
                   new_rounding_flips=int(((added.proxy_rmse_delivered < added.proxy_rmse_single)
                                       != (added.raw_proxy_rmse_delivered < added.proxy_rmse_single)).sum()),
                   old_screen_reasons=dict(Counter(rejected.old_primary)),
                   recovered_outcomes=dict(Counter(rejected.primary)),
                   affected_upstream=sorted(eligible.huc.unique().tolist()),
                   affected_upstream_zones=len(eligible),
                   scope="Same 2019 weather replay. No discharge labels in search. Not independent external validation.")
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--partial", action="store_true")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
