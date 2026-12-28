"""Transfer frozen rules to previously unseen gauges, years and regions."""
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy
from ecodata.algorithms.group_optimization import materialize
from ecodata.desktop import paired_regimes
from ecodata.desktop.recommendations import recommend_regime_plan


def population(work, year, zone):
    return pd.concat([pd.read_csv(p, parse_dates=["grid_time"])
                      for p in sorted(work.glob(f"{year}-{zone}-*.csv"))], ignore_index=True)


def design(frame):
    dates = pd.DatetimeIndex(frame.grid_time)
    a = frame.background.to_numpy()
    b = frame.idw.to_numpy()
    features = paired_regimes.observable_features
    args = (frame, dates, a)
    obs = features(*args,"precipitation","mm") if "variable" in inspect.signature(features).parameters else features(*args)
    # Only observable station properties and source values, no held targets.
    return obs, dict(base=a,idw=b,mean=(a+b)*.5)


def assess(work, zone):
    data = population(work,2021,zone)
    clock = pd.DatetimeIndex(data.grid_time)
    features, preds = design(data)
    report = recommend_regime_plan(features,preds,data.observed.to_numpy(),
        clock.strftime("%Y-%m-%d").to_numpy(), task_id="paired_fusion", variable="precipitation",
        confirmation_mask=clock.month>=10, fixed_strata=np.asarray(clock.quarter),
        refine_groups=True,review_unit="mm",baseline_id="base")
    scores = []
    for other in (zone,(zone+1)%4):
        test = population(work,2024,other)
        x, values = design(test)
        recipes = report["group_optimization"]["recipes"]
        materialize(values,recipes,recipes)
        candidate, _ = apply_frozen_policy(report["frozen_tree"],x,values)
        for season in (1,2,3,4):
            m = test.grid_time.dt.quarter == season
            actual = test.observed.to_numpy()[m]
            base = np.abs(values["base"][m]-actual)
            ref = np.sqrt(np.mean(base**2))
            row = dict(source=zone, target=other, quarter=season, count=int(m.sum()), baseline=float(ref))
            for name, y in (("uniform",values[report["global_best_candidate"]]), ("grouped",candidate)):
                loss = np.abs(y[m]-actual)
                row[name] = dict(rmse=float(np.sqrt(np.mean(loss**2))),
                                 severe=int((loss-base > .20*np.maximum(base,ref)).sum()))
            scores.append(row)
    return dict(source=zone, method=report["rule_origin"], verdict=report["verdict"],
                discovery_rows=report["discovery_fit_rows"], global_best=report["global_best_candidate"],
                leaves=report["active_candidates_on_confirmation"], scores=scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--work",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--tree-only",action="store_true")
    args=cli.parse_args()
    if args.tree_only:
        from ecodata.desktop import paired_risk
        paired_risk.propose = lambda *a, **kw: None
    results = [assess(args.work,zone) for zone in range(4)]
    print([(x["method"],x["verdict"],x["leaves"]) for x in results])
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
