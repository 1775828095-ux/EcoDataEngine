"""Two expanding-window checks of one candidate on fit rows only.
Rebuild the 104-target panel from the same archives as pm25_replay8.
The local check never selects a station policy or uses observations beyond
the first 60 development dates. It is separate from the delivery replay.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.group_optimization import materialize
from ecodata.desktop.paired_risk import PEAK_LIMIT


from pm25_replay6 import panel


def predictions(frame, n):
    train, probe = frame.iloc[:n], frame.iloc[n:n + 15]
    x, donor, truth = (train[k].to_numpy(float) for k in ("background", "idw", "observed"))
    days = train.grid_time.to_numpy()
    state = pm.fit(x, truth, days, policy="stable")
    params = pm.fit_repair_sources(x, truth, float(np.mean(truth-x)))
    state.update(parents=["idw"], verified_idw_source="idw", repair_sources=params,
                 local_specialists=True)
    limit = pm.training_guard(x, truth, days, PEAK_LIMIT)["quiet_date_limit"]
    bg, live, observed = (probe[k].to_numpy(float) for k in ("background", "idw", "observed"))
    values = {pm.BASE: bg, "idw": live}
    pm.extend(state, values)
    results = dict(start=n, observed=observed, high=observed >= np.quantile(truth, .9),
                   background=bg)
    key = "pm25.spatial_consensus"
    for arm, fit in (("original", None), ("directional", (x, donor, truth, days))):
        recipes = pm.specialist_recipes(state, training=fit)
        materialize(values, recipes, [key])
        results[arm] = np.clip(values[key], bg-limit, bg+limit)
    if not np.all((results["directional"] == results["original"]) | (results["directional"] == bg)):
        raise AssertionError("Unbounded change")
    from ecodata.algorithms.pm25_direction import fit as fit_direction
    model = fit_direction(x, donor, truth, days, retain_folds=True)
    spec = dict(operation="pm25.quiet_limit", parents=[pm.BASE, key, "idw"],
                direction=model, training_consensus=True, limit=limit, share=pm.CORRECTION_SHARE)
    materialize(values, {"stable_move": spec}, ["stable_move"])
    results["stable_move"] = values["stable_move"]
    return pd.DataFrame(results)


def collect(prior, extra, historical):
    seen = set()
    for _, frames, _ in panel(prior, extra, historical):
        for frame in frames:
            site = frame.attrs["sites"][0][0]
            frame = frame.iloc[:60]
            if (site in seen or len(frame) != 60 or frame.grid_time.nunique() != 60
                    or not frame.grid_time.is_monotonic_increasing):
                raise ValueError("Unexpected station or training window")
            seen.add(site)
            for end in (30, 45):
                yield predictions(frame, end).assign(site=site)


def report(data):
    for label, table in (("both", data), ("30:45", data[data.start == 30]), ("45:60", data[data.start == 45])):
        error = abs(table.observed - table.background)
        for arm in ("background", "original", "directional", "stable_move"):
            other = abs(table.observed - table[arm])
            win, loss = other < error, other > error
            yield dict(window=label, arm=arm, sites=table.site.nunique(), n=len(table),
                       rmse=np.mean(other**2)**.5, better=int(win.sum()), worse=int(loss.sum()),
                       high_better=int((win & table.high).sum()), high_worse=int((loss & table.high).sum()),
                       other_better=int((win & ~table.high).sum()), other_worse=int((loss & ~table.high).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "extra", "historical", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = pd.concat(collect(args.prior, args.extra, args.historical), ignore_index=True)
    if len(data) != 3120:
        raise ValueError("Incomplete training checks")
    result = pd.DataFrame(report(data))
    result.to_csv(args.dest, mode="x", index=False, lineterminator="\n")
    print(result.to_string(index=False))
