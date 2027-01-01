"""Join the nine stable offline replays to the PM24 benchmark, keeping default outputs separate from trials."""
import argparse
import csv
import math
from pathlib import Path


BASE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm24"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def write(path, data):
    with path.open("x", encoding="utf8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def join(prior, runs):
    by_key = {}
    for row in runs:
        key = row["key"]
        if key in by_key:
            raise ValueError(f"Duplicate window {key}")
        for field in ("product", "trial", "verified_day"):
            row[field] = {"True": 1, "False": 0, "1": 1, "0": 0}[row[field]]
        if row["trial"] and row["product"]:
            raise ValueError(f"Ambiguous delivery {key}")
        if not row["verified_day"] and (row["product"] or int(row["graph_attempts"])):
            raise ValueError(f"Missing daily verification {key}")
        by_key[key] = row
    if set(by_key) != {v["key"] for v in prior} or len(by_key) != len(prior):
        raise ValueError("Must supply each benchmark window exactly once")
    for old in prior:
        row = by_key[old["key"]]
        if (row["confirm"] != old["confirm"] or not math.isclose(
                float(row["background_sse"]), float(old["background_sse"]), rel_tol=1e-12, abs_tol=1e-9)):
            raise ValueError(f"Different evaluation data {row['key']}")
        yield dict(**{k: old[k] for k in ("panel", "year", "aqs", "cohort28", "route")},
                   **{"before_" + k: old[k] for k in ("product", "verdict", "three_way", "sse",
                                                       "wins", "high", "ordinary", "severe")},
                   changed=int(row["output"] != old["output"]), **row)


def summarize(data):
    def total(name):
        return sum(int(r[name]) for r in data)

    def count(name):
        return sum(int(r[name]) > 0 for r in data)

    def rmse(field):
        return round(math.sqrt(math.fsum(float(r[field]) for r in data) / len(data) / 60), 6)

    def dynamic(prefix):
        return sum(int(r[prefix + "product"]) and r[prefix + "verdict"] == "DYNAMIC_VALIDATED" for r in data)

    return dict(windows=len(data), stations=len({r["aqs"] for r in data}), days=60 * len(data),
                verified=total("verified_day"), triggered=sum(r["route"] == "local_degradation" for r in data),
                tried=count("graph_attempts"), trial_groups=total("trial_groups"), attempts=total("graph_attempts"),
                scored=total("scored"), eligible=total("eligible"), chosen=count("local_graphs"),
                confirmed=count("confirmed_graphs"), delivered=count("delivered_graphs"),
                retained=total("retained_groups"), trials=total("trial"), changed=total("changed"),
                before_products=total("before_product"), products=total("product"),
                before_dynamic=dynamic("before_"), dynamic=dynamic(""), background=rmse("background_sse"),
                before_rmse=rmse("before_sse"), rmse=rmse("sse"),
                **{p+k: total(p+k) for k in ("wins", "high", "ordinary", "severe") for p in ("before_", "")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=BASE / "delivery.csv",
                        help="Reference delivery.csv for the same station windows and holdouts")
    parser.add_argument("panels", nargs="+", type=Path)
    args = parser.parse_args()
    prior = list(rows(args.reference))
    data = list(join(prior, (r for path in args.panels for r in rows(path))))
    groups = {r["panel"]: [] for r in rows(BASE / "summary.csv") if r["version"] == "after"}
    for row in data:
        groups[row["panel"]].append(row)
        groups["all9"].append(row)
        if row["cohort28"] == "1":
            groups["subset28"].append(row)
    # Fix the cohort before looking at current results. Windows that no
    # longer select a local graph must stay in this comparison.
    selected = {r["key"] for r in prior if int(r.get("local_graphs", 0)) > 0}
    if selected:
        groups["prior_local"] = [r for r in data if r["key"] in selected]
    summary = [dict(panel=k, **summarize(v)) for k, v in groups.items() if v]
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "delivery.csv", data)
    write(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
