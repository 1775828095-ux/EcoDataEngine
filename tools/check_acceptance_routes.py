"""Replay the identical frozen daily estimates through two existing acceptance routes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_air_holdout import prepare
from ecodata.desktop import recipe_trials as rt
from ecodata.desktop.paired_risk import RULE
from ecodata.desktop.sampling_risk import BAYESIAN_RULE


def review(base, candidate, truth, variable, unit):
    def trial(i):
        return i, *rt.score(candidate[i:i+1], base[i:i+1], truth[i:i+1],
                            "daily_holdout", retained=base[i:i+1],
                            request=dict(variable=variable, unit=unit))

    def audit(key, scope=None, *, compare=False):
        result = rt.audit(len(base), key, trial, seed=13, scope=scope, paired=compare)["acceptance_sampling"]
        return dict(rule=result["acceptance_rule"], status=result["status"],
                    inspected=result["inspected"], failed=result["failed"],
                    posterior=result["posterior_probability"],
                    diagnostic=bool(result.get("posterior_diagnostic_only")),
                    risk=result.get("risk", {}), pooled=result.get("pooled_rmse", {}))

    # The control deliberately calls the legacy unpaired protocol. Production
    # grid, table, UTC-day and station adapters now declare their paired objective.
    generic = audit("legacy_control")
    paired = audit("independent_date", compare=True)
    for key in ("withheld_time_and_spatial_block", "withheld_utc_day", "withheld_station"):
        assert audit(key, compare=True) == paired
    assert generic["rule"] == BAYESIAN_RULE and paired["rule"] == RULE
    assert paired["diagnostic"] and not generic["diagnostic"]
    census = audit("legacy_control", dict(mode="census", previous=[],
                    development_new=[], seed=13, population=len(base)))
    return dict(generic=generic, census=census, paired=paired)


def cohort(frames, variable, unit):
    counts = Counter()
    failures, common, early = Counter(), Counter(), Counter()
    n = 0
    for frame in frames:
        last = frame.iloc[-60:]
        assert len(last) == 60 and last.grid_time.nunique() == 60
        outcome = review(last.background.to_numpy(), last.idw.to_numpy(), last.observed.to_numpy(),
                         variable, unit)
        a, b, c = outcome["generic"], outcome["paired"], outcome["census"]
        assert c["inspected"] == b["inspected"] == 60
        assert c["failed"] == b["failed"] and c["posterior"] == b["posterior"]
        common[c["status"] + "_to_" + b["status"]] += 1
        early[str(a["inspected"])] += 1
        counts[a["status"] + "_to_" + b["status"]] += 1
        if b["status"] == "failed":
            for flag in ("gain_supported", "tail_ok", "peak_ok"):
                failures[flag] += int(not b["risk"][flag])
        n += len(last)
    return dict(days=n, generic_to_paired=counts, generic_inspected=early,
                census_to_paired=common, failed_checks_nonexclusive=failures)


def main(quarters, source):
    controls = {}
    for name, c in (("modest_losses", [.5]*16 + [1.02]*4),
                    ("severe_spike", [.5]*19 + [1.4])):
        controls[name] = review(np.array([2.]*16 + [1.]*4), np.array(c), np.zeros(20),
                                "precipitation", "mm")
    assert controls["modest_losses"]["paired"]["status"] == "checked"
    assert controls["modest_losses"]["generic"]["status"] == "failed"
    assert controls["severe_spike"]["paired"]["status"] == "failed"
    ids = json.loads((quarters / "cases.json").read_text())
    rain = [pd.read_csv(quarters / (key + ".csv")) for key in ids]
    air, _ = prepare(source)
    return dict(controls=controls, matched_paired_routes=["independent_date", "withheld_time_and_spatial_block",
                                                         "withheld_utc_day", "withheld_station"],
                rain=cohort(rain, "precipitation", "mm"),
                pm10=cohort(air, "PM10", "ug/m3"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--quarters", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = main(args.quarters, args.source)
    print(result["rain"], result["pm10"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
