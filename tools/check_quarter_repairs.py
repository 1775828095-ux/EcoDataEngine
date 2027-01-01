"""Hold late dates out once per station. Switch only the optimizer's local repair actions."""
import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

from ecodata.algorithms import group_optimization as go
from ecodata.desktop import paired_risk
from replay_environment_review import evaluate
from summarize_environment_review import pooled


ARMS = {"neither": (False, False), "replacement": (True, False),
        "rollback": (False, True), "combined": (True, True)}


def run(work, mode, arm):
    ids = json.loads((work / "cases.json").read_text())
    assert len(ids) == len(set(ids)) == 48
    substitute, rollback = ARMS[arm]
    # The combined arm always calls the public entry point. Controls can only
    # disable a local action; pruning, the final safety veto and release remain.
    implementation = go.optimize if arm == "combined" else partial(
        go._optimize, substitute=substitute, allow_rollback=rollback)
    proposer = paired_risk.propose if mode == "auto" else lambda *a, **kw: None
    actions = Counter()

    def observed(*args, **kwargs):
        tree, details = implementation(*args, **kwargs)
        for entry in details["groups"]:
            if "replaces" in entry:
                actions[entry["reason"]] += 1
        return tree, details

    with patch.object(go, "optimize", observed), patch.object(paired_risk, "propose", proposer):
        cases = [evaluate(case, work, mode) for case in ids]
    assert all(r["candidate"]["n"] == r["delivered"]["n"] == 60 for r in cases)
    if mode == "tree":
        assert all(r["origin"] == "local_observable_tree" for r in cases)
    result = dict(origins=Counter(r["origin"] for r in cases), actions=actions,
                  verdicts=Counter(r["verdict"] for r in cases),
                  repaired=sum(r["repair"] for r in cases), trials=sum(r["trial"] for r in cases),
                  products=sum(r["product"] for r in cases))
    for q in ("Q1", "Q2", "Q3", "Q4", ""):
        subset = [r for r in cases if q in r["case"]]
        assert len(subset) == (12 if q else 48)
        result[q or "all"] = {k: pooled(subset, k) for k in
                              ("uniform", "before", "candidate", "baseline", "delivered", "future")}
    return result


def main(work, mode, output):
    result = {arm: run(work, mode, arm) for arm in ARMS}
    reference = result["combined"]["all"]
    for arm, row in result.items():
        for metric in ("uniform", "baseline"):
            assert row["all"][metric] == reference[metric]
        print(mode, arm, row["all"]["candidate"], row["actions"], row["products"], flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--mode", choices=["tree", "auto"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.work, args.mode, args.output)
