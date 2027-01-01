"""Validate paired runs and publish only aggregate, identifier-free results."""
import argparse
from collections import Counter
import json
from pathlib import Path

from summarize_environment_review import pooled, transfer


def summarize(rows):
    result = dict(targets=len(rows), ranking_rows=sum(r["rows"] for r in rows),
                  available=sum(r["available"] for r in rows),
                  repairs=sum(r["repair"] for r in rows),
                  products=sum(r["product"] for r in rows),
                  trials=sum(bool(r.get("trial")) for r in rows),
                  trial_block_deltas=[r["confirmation_rmse_changes"] for r in rows if r.get("trial")])
    for key in ("origin", "frozen", "verdict"):
        result[key] = Counter(r[key] for r in rows)
    if all(r["panel"] is not None for r in rows):
        result.update(initial_splits=sum(r["initial_split"] for r in rows),
                      uniform_vetoes=sum(r["uniform_risk"] for r in rows),
                      local_vetoes=sum(r["local_vetoes"] for r in rows),
                      panel=Counter(r["panel"] for r in rows),
                      decisions=Counter(r["repair_decision"] or "not_triggered" for r in rows))
    for key in ("uniform", "before", "candidate", "baseline", "delivered", "future"):
        result[key] = pooled(rows, key)
    return result


def transitions(old, new):
    groups = {}
    for a, b in zip(old, new, strict=True):
        assert a["case"] == b["case"]
        key = a["frozen"] + " -> " + b["frozen"]
        counts = groups.setdefault(key, dict(targets=0, severe_old=0, severe_new=0))
        counts["targets"] += 1
        counts["severe_old"] += a["candidate"]["severe"]
        counts["severe_new"] += b["candidate"]["severe"]
    return groups


def collect(path):
    def read(name):
        return json.loads((path / (name + ".json")).read_text(encoding="utf8"))

    results = {"controls": read("controls"), "deployment": read("learned-grid")}
    for cohort in ("gauges", "independent"):
        runs = {}
        reference = read("main-" + cohort + "-auto-production")
        ids = [r["case"] for r in reference]
        assert len(set(ids)) == len(ids) == 48
        for version in ("main", "pr15", "final"):
            for mode in ("auto", "tree"):
                panels = ["production"]
                if (cohort, version, mode) == ("independent", "final", "auto"):
                    panels += ["random", "balanced", "full"]
                for panel in panels:
                    rows = read(f"{version}-{cohort}-{mode}-{panel}")
                    assert ids == [r["case"] for r in rows]
                    for row, ref in zip(rows, reference, strict=True):
                        assert row["baseline"] == ref["baseline"] and row["baseline"]["n"] == 60
                        assert row["mode"] == mode and row["delivered"]["n"] == 60
                        if mode == "tree":
                            assert row["origin"] == "local_observable_tree"
                        if row.get("trial"):
                            assert not row["product"] and row["final_gate"] == "TRIAL_AVAILABLE"
                        assert row["future"] == row["candidate" if row["product"] else "baseline"]
                    key = f"{version}_{mode}" if panel == "production" else panel
                    runs[key] = summarize(rows)
        for start, end in (("main", "pr15"), ("pr15", "final")):
            runs[f"{start}_to_{end}"] = transitions(read(f"{start}-{cohort}-auto-production"),
                                                   read(f"{end}-{cohort}-auto-production"))
        results[cohort] = runs
    for mode in ("auto", "tree"):
        cross = read("transfer-final-" + mode)
        assert len(cross) == 4
        results["transfer_" + mode] = dict(origins=Counter(r["method"] for r in cross),
                                           decisions=Counter(r["verdict"] for r in cross),
                                           same=transfer(cross, True), other=transfer(cross, False))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(collect(args.directory), indent=2, allow_nan=False) + "\n",
                           encoding="utf8", newline="\n")
