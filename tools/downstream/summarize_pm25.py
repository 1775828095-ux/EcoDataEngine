"""Summarise matched PM2.5 controls. Usage: python summarize_pm25.py mechanism28.csv [--check team28.csv].

Post-hoc diagnostics only. All confirmation columns in one row use the same
dates after removing diagnostic dates. The bounded control applies the
frozen PM2.5 adjustment to the *same* uniform predictor without regrouping.
Its two additive SSE contrasts describe an ordered ablation, not causal effects.
The following 60 days are reported separately and never select a model.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def read_rows(filename):
    result = {}
    with filename.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["aqs"], row["year"]
            if key in result or int(row["confirm_days"]) <= 0:
                raise ValueError(f"Duplicate station-year or invalid date count: {key}")
            result[key] = row
    if not result:
        raise ValueError(f"No rows in {filename}")
    return result


def summarize(rows):
    n = sum(int(row["confirm_days"]) for row in rows)
    names = ("background", "uniform", "fixed", "diagnostic_robust_uniform", "dynamic")
    sse = {k: math.fsum(int(r["confirm_days"]) * float(r[k + "_rmse"]) ** 2 for r in rows)
           for k in names}
    capped = sse["diagnostic_robust_uniform"]
    raw_norm = math.fsum(float(r["norm_raw"]) for r in rows)
    bounded_norm = math.fsum(float(r["norm_robust"]) for r in rows)

    def worse(a, b):
        return sum(float(r[a + "_rmse"]) > float(r[b + "_rmse"]) for r in rows)

    return {
        "stations": len(rows),
        "confirmation_days": n,
        "pooled_confirmation_rmse": {k: round(math.sqrt(v / n), 6) for k, v in sse.items()},
        "confirmation_sse_differences": {
            "bounded_minus_raw_uniform": round(capped - sse["uniform"], 6),
            "dynamic_minus_bounded_uniform": round(sse["dynamic"] - capped, 6),
            "dynamic_minus_raw_uniform": round(sse["dynamic"] - sse["uniform"], 6),
        },
        "rms_correction_ratio": round(math.sqrt(bounded_norm / raw_norm), 6) if raw_norm else None,
        "higher_rmse_counts": {
            "bounded_vs_raw_uniform": worse("diagnostic_robust_uniform", "uniform"),
            "dynamic_vs_bounded_uniform": worse("dynamic", "diagnostic_robust_uniform"),
            "dynamic_vs_raw_uniform": worse("dynamic", "uniform"),
            "dynamic_vs_fixed": worse("dynamic", "fixed"),
            "dynamic_vs_background": worse("dynamic", "background"),
        },
        "uses_background_route": sum("original_background" in r["active_ids"].split("|") for r in rows),
        "future60": {
            "station_days": 60 * len(rows),
            "pooled_rmse": {k: round(math.sqrt(math.fsum(float(r[f"future60_{k}_rmse"]) ** 2
                                                        for r in rows) / len(rows)), 6)
                            for k in ("background", "delivered")},
            "stations_improved": worse("future60_background", "future60_delivered"),
            **{k: sum(int(r[k]) for r in rows)
               for k in ("changed_days", "wins", "high_losses", "ordinary_losses", "severe_losses")},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mechanism", type=Path)
    parser.add_argument("--check", type=Path, help="Optional matched table without ablation columns")
    args = parser.parse_args()
    data = read_rows(args.mechanism)
    if args.check:
        reference = read_rows(args.check)
        if reference.keys() != data.keys():
            raise ValueError("The station-year sets differ")
        for key, row in reference.items():
            if any(data[key].get(k) != v for k, v in row.items()):
                raise ValueError(f"Unmatched row: {key}")
    rows = list(data.values())
    result = {"all": summarize(rows)}
    for verdict in sorted({r["three_way"] for r in rows}):
        result[verdict] = summarize([r for r in rows if r["three_way"] == verdict])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
