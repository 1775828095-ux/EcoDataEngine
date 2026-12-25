"""Trace approved weather routes and report proxy errors separately from USGS outcomes."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms import rain_regimes
from ecodata.algorithms.rain_delivery import assign_policy

from swat_native import digest
from swat_results import upstream, YEAR_DAYS
from swat_weather import COHORTS
from swat_arms import ARMS

BASE = "original_background"
RATIO = "bias.prior_series_ratio"


def contribution(folder, report, table, *, gauges=None, decision=None):
    """Reapply all frozen rules, then remove only the auxiliary amount contribution."""
    from ecodata.algorithms.group_optimization import materialize
    from ecodata.desktop.paired_regimes import observable_features
    from swat_weather import DATES

    def values(name):
        with xr.open_dataset(folder/name) as ds:
            return ds.precipitation.sel(time=DATES).values.copy()
    primary, secondary = values("application_input.nc"), values("idw.nc")
    selected = DATES.year == 2019
    a, b = primary[selected], secondary[selected]
    np.testing.assert_array_equal(table.single.to_numpy(), a)
    state = report["rain_regime_state"]
    features, options = rain_regimes.apply(state, a, b)
    exported = values("regime_product.nc")[selected]
    # Rebuild temporal change columns with the preceding December in scope.
    rows = pd.DataFrame(index=DATES)
    if decision:
        rows["latitude"], rows["longitude"] = decision["lat"], decision["lon"]
    x = observable_features(rows, DATES, primary, "precipitation", "mm").loc[selected].reset_index(drop=True)
    for key, vals in features.items():
        x[key] = vals
    recipes = report["group_optimization"]["recipes"]
    ratio_prediction = exported
    if gauges is not None and decision is not None:
        # Use only paired training days, matching swat_policy.local_inputs.
        donors = list(decision["donors_km"])
        panel = gauges[[decision["reference"], *donors]].reindex(DATES)
        ref = panel[decision["reference"]]
        fit = (DATES.year == 2015) & ref.notna() & (panel[donors].notna().sum(axis=1) >= 2)
        train_sum = primary[fit].sum()
        if train_sum > 0:
            ratio_prediction = a * (ref[fit].to_numpy(dtype=float).sum()/train_sum)
    elif any(RATIO in spec["parents"] for spec in recipes.values()):
        raise ValueError("Training inputs required for a blend with a fitted ratio")
    predictions = {BASE:a, "idw":b, RATIO:ratio_prediction, **options}
    materialize(predictions, recipes, recipes)
    proposed, keys = assign_policy(report["delivery_policy"], x, predictions, YEAR_DAYS.quarter)
    np.testing.assert_allclose(proposed, exported, atol=1.e-9, rtol=0)
    deltas = {BASE:np.zeros(len(a)), RATIO:np.zeros(len(a)), "idw":b-a,
              **rain_regimes.auxiliary_deltas(state, a, b)}
    materialize(deltas, recipes, recipes)
    delta = np.array([deltas[key][j] for j,key in enumerate(keys)])
    written = table.delivered.to_numpy()
    changed = written != a
    if not np.array_equal(written[changed], np.round(exported[changed], 2)):
        raise ValueError("Changed days not from approved artifact")
    direct = changed & (written != np.round(exported-delta, 2))
    return int(direct.sum()), dict(Counter(map(str,keys)))


def upstream_proxy(rows):
    """Pool squared errors per zone-day, without claiming independent gauges."""
    columns = ["proxy_rmse_" + arm for arm in ARMS]
    result = []
    for huc, group in rows.groupby("huc"):
        linked = group.loc[group.connected.eq(1)]
        usable = linked.loc[linked.proxy_n.gt(0)]
        errors = usable[columns].to_numpy(float)
        if not np.isfinite(errors).all() or np.any(errors < 0):
            raise ValueError("Invalid proxy metric on supported dates")
        pooled = np.sqrt(np.average(errors**2, weights=usable.proxy_n, axis=0)) if len(usable) else (
            np.full(len(columns), np.nan))
        result.append(dict(huc=huc, linked=len(linked), with_reference=len(usable),
                           zone_days=int(usable.proxy_n.sum()), **dict(zip(columns, pooled, strict=True))))
    return pd.DataFrame(result)


def diagnostics(work, out, region='mo', *, cohort=None):
    out.mkdir(parents=True,exist_ok=True)
    source = work/(region+".parquet")
    source_hash = digest(source)
    rain = pd.read_parquet(source)
    ref = rain.pivot(index="time_utc",columns="station_id",values="precipitation")
    ref.index = pd.to_datetime(ref.index)
    decisions, cases = [], []
    bindings = COHORTS[region] if cohort is None else cohort
    for huc,(site,comid,channel) in bindings.items():
        root = work/"swat"/huc
        zone_set = upstream(root/"single",channel)
        meta = json.loads((work/"usgs"/(site+".2019.reach.json")).read_text())
        plan = json.loads((root/"policy/decisions.json").read_text())
        for zone,decision in plan.items():
            folder = root/"policy"/zone
            csv = folder.with_suffix(".csv")
            if digest(csv) != decision["sha256"]:
                raise ValueError("Changed weather plan")
            table = pd.read_csv(csv, parse_dates=["date"]).set_index("date")
            if not table.index.equals(YEAR_DAYS):
                raise ValueError("Unexpected year")
            audit = json.loads((folder/"audit.json").read_text(encoding="utf8"))
            if audit.get("delivery_review",{}).get("confirmation_used_for_search"):
                raise ValueError("Confirmation reused")
            direct, algorithm = (contribution(folder,audit,table,gauges=ref,decision=decision) if decision["accepted"]
                                 else (0, {BASE:len(table)}))
            if decision.get("gauge_sha256", source_hash) != source_hash:
                raise ValueError("Gauge archive differs from frozen decisions")
            if decision["verdict"] == "UNSUPPORTED":
                if (decision["accepted"] or decision["trial"] or decision["reference"] is not None
                        or not table[list(ARMS)].eq(table.single, axis=0).all().all()):
                    raise ValueError("Unsupported area changed or has manufactured evidence")
                pair = pd.Series(dtype=float, index=YEAR_DAYS[:0])
            else:
                pair = ref[decision["reference"]].reindex(YEAR_DAYS).dropna()
            errors = table.loc[pair.index,list(ARMS)].sub(pair,axis=0)
            rmse = (errors.pow(2).mean()**.5).to_dict()
            info = audit.get("daily_delivery", {})
            vetoes = Counter(c.get("reason") or "eligible" for c in info.get("candidates",[]))
            decisions.append(dict(huc=huc,zone=zone,connected=int(zone in zone_set),
                                  verdict=decision["verdict"],stage=decision["stage"] or "not_reached",
                                  accepted=int(decision["accepted"]),trial=int(decision["trial"]),
                                  training=decision["proxy_train_days"],confirmation=decision["proxy_confirmation_days"],
                                  algorithms=json.dumps(algorithm,sort_keys=True),
                                  uniform=decision["uniform_key"],policy_checks=json.dumps(vetoes,sort_keys=True),
                                  strata_vetoed=len(info.get("stratum_vetoes",[])),
                                  changed_days=decision["changed"]["delivered"],aux_amount_days=direct,
                                  proxy_n=len(pair),proxy_km=decision["reference_distance_km"],
                                  **{"proxy_rmse_"+name: value for name,value in rmse.items()}))
        cases.append({k:meta[k] for k in (
            "huc8","station_id","year","channel","comid","station_huc12","project_huc12",
            "area_difference_pct","gauge_to_flowline_m","external_recalls","eligible_days")})
    df = pd.DataFrame(decisions)
    upstream_proxy(df).to_csv(out/"upstream_proxy.csv", index=False, float_format="%.6f", lineterminator="\n")
    df.to_csv(out/"weather_review.csv",index=False,float_format="%.6f",lineterminator="\n")
    pd.DataFrame(cases).to_csv(out/"cases.csv",index=False,float_format="%.6f",lineterminator="\n")
    print(df.loc[df.accepted.eq(1),["zone","connected","changed_days","aux_amount_days",
          "proxy_n","proxy_rmse_single","proxy_rmse_delivered"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=COHORTS, default="mo")
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    diagnostics(args.work,args.out,args.region)
