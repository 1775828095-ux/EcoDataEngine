"""Audit released PM2.5 station products against background, separately by routing decision."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_candidate_delta import load
from pm25_temporal_audit import DYNAMIC, EPS, EXPECTED


def attribution(root):
    for panel, size in EXPECTED.items():
        days = load(root, panel)
        stages = pd.read_csv(root / panel / "stages.csv", dtype={"aqs": str})
        keys = ["aqs", "year", "site"]
        if (len(stages) != size or len(days) != 60 * size
                or stages.aqs.duplicated().any() or set(days.aqs) != set(stages.aqs)):
            raise ValueError(f"{panel}: incomplete station roster")
        data = days.merge(stages[keys + ["grouping_started", "verdict", "delivery"]],
                          on=keys, how="left", validate="many_to_one")
        if (any(data[k].dtype != bool for k in ("high", "product", "grouping_started"))
                or not np.isfinite(data[["observed", "background", "delivered", "allowance"]]).all().all()
                or not data["product"].eq(data.delivery == "RECOMMENDED_WITHIN_OBSERVED_WINDOWS").all()
                or not data.loc[~data["product"], "delivered"].equals(data.loc[~data["product"], "background"])):
            raise ValueError(f"{panel}: inconsistent delivery")
        for aqs, subset in data[data["product"]].groupby("aqs"):
            row = subset.iloc[0]
            if len(subset) != 60 or row.verdict not in (DYNAMIC, "UNIFORM_VALIDATED"):
                raise ValueError(f"{panel}: unexpected product for {aqs}")
            error = (subset.delivered - subset.observed).abs()
            original = (subset.background - subset.observed).abs()
            delta = error - original
            lost = delta > EPS
            opposed = (subset.delivered - subset.background) * (subset.background - subset.observed) > 0
            record = dict(panel=panel, aqs=aqs, year=row.year, grouping_started=row.grouping_started,
                          verdict=row.verdict, days=len(subset), severe=int((delta > subset.allowance).sum()),
                          delta_sse=float((error**2 - original**2).sum()))
            for label, band in (("high", subset.high), ("ordinary", ~subset.high)):
                record[label + "_days"] = int(band.sum())
                record[label + "_improved"] = int((band & (delta < -EPS)).sum())
                record[label + "_worse"] = int((band & lost).sum())
                record[label + "_wrong_direction"] = int((band & lost & opposed).sum())
            yield record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pd.DataFrame(attribution(args.results)).to_csv(args.output, mode="x", index=False, lineterminator="\n")
