"""2x2 pilot sampling and extra risk checks on the same held-out stations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.environment_features import anchors
from replay_environment_review import evaluate
from summarize_environment_review import pooled


def station(args):
    source, case = args
    original = dr.development_panel
    records = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        copyfile(source / (case + ".csv"), folder / (case + ".csv"))
        for method in ("random", "balanced"):
            samples = []
            for check in (False, True):
                design = {}

                def panel(mask, blocks, budget, seed, features, *, paired=False):
                    assert paired and not design
                    ix = np.flatnonzero(mask)
                    n = 4 * budget.min_leaf_samples
                    assert n == 24 and len(ix) >= n
                    if method == "random":
                        sample = np.random.default_rng(seed).choice(ix, size=n, replace=False)
                    else:
                        queue, _, _, _ = original(mask, blocks, budget, seed, features, paired=False)
                        sample = queue[:n]
                    profile = sample
                    if check:
                        probe = np.asarray(anchors(features, ix, 8), dtype=int)
                        profile = np.union1d(sample, probe)
                    assert len(np.unique(sample)) == n and mask[profile].all()
                    samples.append(sample.copy())
                    design.update(seed=int(seed), extra=len(profile)-n)
                    return sample, sample, profile, method

                with patch.object(dr, "development_panel", panel):
                    result = evaluate(case, folder, "auto")
                assert result["rows"] == 24 and result["future"] == result[
                    "candidate" if result["product"] else "baseline"]
                assert result["candidate"]["n"] == result["delivered"]["n"] == 60
                records[method + ("_on" if check else "_off")] = dict(result, **design)
            np.testing.assert_array_equal(*samples)
    assert len({r["seed"] for r in records.values()}) == 1
    assert all(r["baseline"] == records["random_off"]["baseline"] for r in records.values())
    return records


def summary(rows):
    result = dict(targets=len(rows), ranking_rows=sum(r["rows"] for r in rows),
                  extra_risk_rows=sum(r["extra"] for r in rows),
                  repairs=sum(r["repair"] for r in rows), products=sum(r["product"] for r in rows),
                  trials=sum(bool(r["trial"]) for r in rows),
                  origins=Counter(r["origin"] for r in rows),
                  verdicts=Counter(r["verdict"] for r in rows))
    for field in ("before", "candidate", "baseline", "delivered", "future"):
        result[field] = pooled(rows, field)
    return result


def run(source, reference, workers):
    cases = json.loads((source / "cases.json").read_text())
    assert len(cases) == len(set(cases)) == 48
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(station, [(source, c) for c in cases]))
    seeds = {r["random_off"]["seed"] for r in results}
    assert len(seeds) == 1
    report = dict(version="6dbb6b5", seed=seeds.pop(), independent_targets=len(cases),
                  arms={name: summary([r[name] for r in results]) for name in results[0]})
    previous = json.loads(reference.read_text(encoding="utf8"))["independent"]
    for name, key in (("random_off", "random"), ("balanced_on", "balanced")):
        for field, value in report["arms"][name].items():
            if field == "extra_risk_rows":
                continue
            label = {"origins": "origin", "verdicts": "verdict"}.get(field, field)
            assert previous[key][label] == value, (name, field, value, previous[key][label])
    report["reproduced_previous_arms"] = ["random_off", "balanced_on"]
    comparisons = {}
    for a, b in (("random_off", "random_on"), ("balanced_off", "balanced_on"),
                 ("random_off", "balanced_off"), ("random_on", "balanced_on")):
        change = np.array([x[b]["candidate"]["rmse"] - x[a]["candidate"]["rmse"] for x in results])
        comparisons[a + "_to_" + b] = dict(
            better=int((change < -1e-9).sum()), worse=int((change > 1e-9).sum()),
            tied=int((np.abs(change) <= 1e-9).sum()))
    report["candidate_rmse_paired_stations"] = comparisons
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--reference", type=Path, default=Path("docs/validation/environment_review/followup.json"))
    args = cli.parse_args()
    data = run(args.work, args.reference, args.workers)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(data)
