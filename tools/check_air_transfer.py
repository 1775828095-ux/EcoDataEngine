"""Predeclared cross-year and site-disjoint AirData evaluation. No online calls."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from check_air_holdout import prepare, evaluate
from check_quarter_repairs import ARMS
from ecodata.algorithms import dynamic_regime_selection as dr, group_optimization as go
from ecodata.desktop import paired_risk, paired_regimes
from summarize_environment_review import pooled


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def versions(baseline):
    expected = {
        "dynamic_regime_selection": "e1c0f213f68ecfbb5b36e304453cfa4c622a1b099262f0da0e2202599f42320c",
        "paired_regimes": "b0ffed0217ff6d47004b4f37c58c7fe5f0828624d3f229a508c92fa4cb6971af",
        "group_optimization": "9eaa0211891892305502d2d1c67e31ac0446d4c550284ff7bb4bdf0afa69ca93",
    }
    actual = {Path(m.__file__).stem: digest(Path(m.__file__)) for m in (dr, paired_regimes, go)}
    if (expected == actual) != baseline:
        raise RuntimeError("Use the original e8c8695 src directory only for --baseline")
    return actual


def cohorts(previous, current, intermediate=None):
    old, new = [], []
    prepare(previous, identities=old)
    prior = {}
    assert len(old) == 48
    if intermediate is not None:
        second = []
        prepare(intermediate, year=2024, exclude=old, identities=second)
        if len(second) != 48:
            raise ValueError("The previous 2024 station panel has changed")
        old.extend(second)
        prior = dict(intermediate_sha256=digest(intermediate), excluded_2024=len(second))
    year = 2024 if intermediate is None else 2025
    frames, metadata = prepare(current, year=year, exclude=old, identities=new)
    for i in (0, 1):
        keys = {entry[i] for entry in new}
        assert len(keys) == len(new) and keys.isdisjoint(entry[i] for entry in old)
    assert len(new) == 3 * len(frames)
    return frames, dict(metadata, **prior, excluded_2023=48, previous_sha256=digest(previous),
                        source_sha256=digest(current), identity_overlap=0, coordinate_overlap=0)


def _check_tree_control(row):
    """Only change how a partition is proposed, never force a split on a direct review."""
    if row.get("grouping_started") is False:
        if (row.get("partition") != "station_uniform"
                or row["origin"] not in {"uniform_first", "no_uniform_gain", "insufficient_support"}
                or row.get("routing_reason") != row["origin"] or row["verdict"] == "DYNAMIC_VALIDATED"):
            raise ValueError("Direct station review mislabeled as a decision tree")
    elif (row["origin"] != "local_observable_tree"
          or row.get("partition", "sklearn_honest_tree") != "sklearn_honest_tree"):
        raise ValueError("Non-tree proposal in decision-tree control")


def evaluate_arm(frames, mode, arm, *, trace=None, site_table=None, replay_trace=None):
    actions, sample_sizes = Counter(), []
    substitute, rollback = ARMS.get(arm, (True, True))
    implementation = go.optimize if substitute and rollback else partial(
        go._optimize, substitute=substitute, allow_rollback=rollback)
    production_panel = dr.development_panel

    def observe(*args, **kwargs):
        tree, log = implementation(*args, **kwargs)
        for item in log["groups"]:
            if "replaces" in item:
                actions[item["reason"]] += 1
        return tree, log

    def panel(mask, blocks, budget, seed, features, *, paired=False):
        assert paired
        if arm not in ("balanced", "random"):
            result = production_panel(mask, blocks, budget, seed, features, paired=True)
            sample_sizes.append(len(result[1]))
            return result
        indices = np.flatnonzero(mask)
        count = min(24, len(indices))
        if arm == "balanced":
            queue, *_ = production_panel(mask, blocks, budget, seed, features, paired=False)
            sample = queue[:count]
        else:
            sample = np.random.default_rng(seed).choice(indices, size=count, replace=False)
        assert len(np.unique(sample)) == count and mask[sample].all()
        sample_sizes.append(count)
        return sample, sample, sample, arm

    with ExitStack() as patches:
        patches.enter_context(patch.object(go, "optimize", observe))
        patches.enter_context(patch.object(dr, "development_panel", panel))
        if mode == "tree":
            patches.enter_context(patch.object(paired_risk, "propose", lambda *a, **kw: None))
            # The explicit tree control must bypass both optional proposal paths.
            from ecodata.algorithms import pm25_local
            patches.enter_context(patch.object(pm25_local, "propose_split", lambda *a, **kw: None))
        rows = [evaluate(frame, difference=arm == "contrast", trace=trace, site_table=site_table,
                         replay_trace=replay_trace) for frame in frames]
    if mode == "tree":
        for row in rows:
            _check_tree_control(row)
    assert len(sample_sizes) == len(rows)
    for r, n in zip(rows, sample_sizes):
        r["pilot"] = n
        assert r["candidate"]["n"] == r["confirmation"]["n"] == 60
        assert r["default_rule"] == r["candidate" if r["product"] else "base"]
    summary = dict(origins=Counter(r["origin"] for r in rows), actions=actions,
                   decisions=Counter(r["verdict"] for r in rows), pilot=sum(sample_sizes),
                   first_splits=Counter(r["initial_feature"] or "leaf" for r in rows),
                   fit=sum(r["fit_rows"] for r in rows), repairs=sum(r["repaired"] for r in rows),
                   trial_files=sum(r["trial"] for r in rows), products=sum(r["product"] for r in rows))
    for key in ("base", "idw", "uniform", "candidate", "confirmation", "default_rule"):
        # Do not silently shrink the comparison cohort when a frozen graph
        # fails the nonnegative check on the independent future block.
        summary[key] = None if key == "uniform" and any(r[key] is None for r in rows) else pooled(rows, key)
    return summary, rows


def run(previous, current, output, baseline, intermediate=None):
    hashes = versions(baseline)
    frames, manifest = cohorts(previous, current, intermediate)
    output.mkdir(exist_ok=True, parents=True)
    print(manifest, flush=True)
    variants = ["original"] if baseline else [*ARMS, "random", "balanced", "contrast"]
    report = {"manifest": manifest, "code_sha256": hashes, "runs": {}}
    details = []
    for arm in variants:
        for mode in ("auto", "tree"):
            summary, rows = evaluate_arm(frames, mode, arm)
            report["runs"][mode + "_" + arm] = summary
            for i, row in enumerate(rows):
                details.append(dict(station=i + 1, mode=mode, arm=arm, **row))
            print(mode, arm, summary["candidate"], summary["products"], flush=True)
    label = "baseline" if baseline else "transfer"
    pd.json_normalize(details, sep="_").to_csv(output / f"air_{label}.csv", index=False)
    (output / f"air_{label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                       allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--intermediate", type=Path, help="Also exclude the 2024 panel and evaluate 2025")
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Use with original src on PYTHONPATH")
    run(**vars(parser.parse_args()))
