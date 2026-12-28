"""Separate reviewed precipitation from downstream exposure on a frozen paired calendar."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from swat_arms import ARMS
from swat_weather import COHORTS
from swat_results import YEAR_DAYS


def exposure(rows, changed_flow_days):
    """Count changed zone-days separately from the number of affected discharge days."""
    if rows.empty or rows.zone.duplicated().any():
        raise ValueError("One record per precipitation zone required")
    cols = ["changed_days", "aux_amount_days"]
    if (not rows[["accepted", "connected"]].isin([0, 1]).all().all()
            or not rows[cols].isin(range(366)).all().all()
            or (rows.aux_amount_days > rows.changed_days).any()
            or (rows.changed_days[rows.accepted.eq(0)] > 0).any()):
        raise ValueError("Inconsistent precipitation review")
    linked = rows.loc[rows.connected.eq(1)]
    written = int(rows.changed_days.sum())
    upstream = int(linked.changed_days.sum())
    direct = int(linked.aux_amount_days.sum())
    if not written:
        label = "unchanged"
    elif not upstream:
        label = "outside_gauge_network"
    elif direct:
        label = "upstream_auxiliary_amount"
    else:
        label = "upstream_without_direct_amount"
    if not upstream and changed_flow_days:
        raise ValueError("Flow changed without an identified upstream input. Check routing.")
    return dict(exposure=label, zones=len(rows), approved=int(rows.accepted.sum()),
                unsupported=int(rows.verdict.eq("UNSUPPORTED").sum()), written=written,
                upstream=upstream, upstream_auxiliary=direct, changed_flow_days=changed_flow_days)


def monthly(pairs):
    if not pairs.index.equals(YEAR_DAYS) or not pairs.eligible.isin([0, 1]).all():
        raise ValueError("Need the complete 2019 eligibility calendar")
    if (not pairs.observed.notna().equals(pairs.eligible.eq(1))
            or not np.isfinite(pairs[list(ARMS)].to_numpy()).all()):
        raise ValueError("Pairs differ from eligible observations or contain missing outputs")
    out = []
    for month, group in pairs.groupby(pairs.index.month):
        paired = group.loc[group.eligible.eq(1)]
        errors = paired[list(ARMS)].sub(paired.observed, axis=0)
        changes = paired.delivered.ne(paired.single)
        if paired.empty:
            direction = "no_observations"
        else:
            diff = (errors.delivered.pow(2).mean()**.5 - errors.single.pow(2).mean()**.5)
            direction = "tie" if abs(diff) < 1.e-9 else "better" if diff < 0 else "worse"
        delta = errors.delivered.pow(2) - errors.single.pow(2)
        out.append(dict(month=month, calendar_days=len(group), eligible=len(paired),
                        sse_change=delta.sum(min_count=1),
                        eligible_flow_changes=int(changes.sum()), comparison=direction,
                        **{"rmse_"+arm: errors[arm].pow(2).mean()**.5 for arm in ARMS}))
    return pd.DataFrame(out)


def review(work, out, cohort):
    dtypes = dict(huc=str, site=str, zone=str)
    scores = pd.read_csv(out/"metrics.csv", dtype=dtypes)
    zones = pd.read_csv(out/"weather_review.csv", dtype=dtypes)
    summaries, detailed = [], []
    if set(scores.huc) != set(cohort) or set(zones.huc) != set(cohort):
        raise ValueError("Wrong pilot cohort")
    for huc, (site, _, _) in cohort.items():
        table = scores[scores.huc.eq(huc)].set_index("arm")
        if (set(table.index) != set(ARMS) or table.index.has_duplicates or not table.site.eq(site).all()):
            raise ValueError("Missing or duplicate run")
        pairs = pd.read_csv(work/"swat"/huc/"pairs.csv", parse_dates=["date"]).set_index("date")
        by_month = monthly(pairs)
        count = int(by_month.eligible.sum())
        if not count or not table.n.eq(count).all():
            raise ValueError("Different observations across controls")
        ok = by_month.eligible.gt(0)
        for arm in ARMS:
            rmse = np.average(by_month.loc[ok, "rmse_"+arm]**2, weights=by_month.loc[ok,"eligible"])**.5
            np.testing.assert_allclose(rmse, table.loc[arm, "rmse"], atol=1e-8, rtol=0)
        delivered = table.loc["delivered"]
        status = exposure(zones[zones.huc.eq(huc)], int((pairs.delivered != pairs.single).sum()))
        if (status["written"] != delivered.changed_rain_days or status["upstream"] != delivered.upstream_changes
                or status["changed_flow_days"] != delivered.changed_flow_days):
            raise ValueError("Mismatch between the model readback and the delivery records")
        totals = by_month.comparison.value_counts()
        summaries.append(dict(huc=huc, site=site, **status, eligible=count,
                              eligible_flow_changes=int(by_month.eligible_flow_changes.sum()),
                              **{"months_"+key:int(totals.get(key,0)) for key in
                                 ("better","tie","worse","no_observations")}))
        detailed.append(by_month.assign(huc=huc, site=site))
    pd.DataFrame(summaries).to_csv(out/"exposure.csv", index=False, lineterminator="\n")
    pd.concat(detailed).to_csv(out/"months.csv", index=False, float_format="%.9f", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--region", choices=COHORTS, default="mo")
    args = parser.parse_args()
    review(args.work, args.out, COHORTS[args.region])
