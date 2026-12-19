"""Fixed-candidate review. Only the paired score has a sequential guarantee.

Adapted from ConfSeq betting_mart and Quantile Risk Control integrate_quantiles.
See risk_licenses.txt. Tail and peak checks describe inspected units only.
"""
import math
from random import Random
from secrets import randbits

import numpy as np

from .sampling_risk import BAYESIAN_CHECKPOINT, posterior_below_five_percent

RULE = "paired_gain_tail_v1"
ALPHA = .05
TAIL = .10
PEAK_LIMIT = .20  # experimental operating point, not an instrument tolerance


def capital(x, population):
    """One-sided finite-population bet against mean(x) <= 1/2, x in [0,1]."""
    prior = np.r_[0., np.cumsum(x[:-1])]
    remaining = (population / 2 - prior) / (population - np.arange(len(x)))
    if (remaining < 0).any():
        return math.inf
    # Under the composite null the conditional mean is at most remaining.
    mu = np.minimum(1., remaining)
    stake = np.minimum(1.6, .9 / np.maximum(mu, 1.e-15))
    return float(np.prod(1 + stake * (x - mu)))


def cvar(values, mass=TAIL):
    """Integral over the empirical upper tail with fractional boundary mass."""
    sorted_loss = np.sort(values)
    edges = np.linspace(0., 1., len(values) + 1)
    weights = np.diff(np.maximum(edges, 1. - mass))
    return float(weights @ sorted_loss / mass)


def diagnose(scores):
    """Local search hint only. Never fit or change a recipe on sealed outcomes."""
    if len(scores) < 6 or any("baseline_median" not in s for s in scores):
        return None
    b = np.array([s["baseline"]["RMSE"] for s in scores])
    c = np.array([s["candidate"]["RMSE"] for s in scores])
    features = {"baseline_value": np.array([s["baseline_median"] for s in scores])}
    parts = [s["unit"].split("/") for s in scores]
    if all(len(p) >= 3 for p in parts):
        features["region"] = np.array(["/".join(p[-2:]) for p in parts])
    hint = find_slice(features, np.maximum(c - b, 0.), 2)
    if hint:
        return dict(action="local_search", axis=hint["feature"], support=hint["support"],
                    method="sliceline", band=hint["band"])


def find_slice(features, excess, minimum):
    """Mine a supported one-feature tail for a binary, deployable split."""
    if len(excess) < 2 * minimum or np.count_nonzero(excess > 0) < 2:
        return None
    from sliceline.slicefinder import Slicefinder
    columns, tests = [], []
    for name, values in features.items():
        x = np.asarray(values)
        if name == "region" and x.dtype.kind in "USO":
            _, codes = np.unique(x, return_inverse=True)
            if 1 < len(np.unique(codes)) <= len(x) // minimum:
                columns.append(codes)
                tests.append((name, None))
        elif x.dtype.kind in "iuf" and np.isfinite(x).all():
            for cut in np.unique(np.quantile(x, [1/3, 2/3])):
                left = x <= cut
                if minimum <= left.sum() <= len(x) - minimum:
                    columns.append(left.astype(int))
                    tests.append((name, float(cut)))
    if not tests:
        return None
    design = np.column_stack(columns)
    finder = Slicefinder(verbose=False, max_l=1, k=3, min_sup=minimum, alpha=.85)
    finder.fit(design, np.asarray(excess, dtype=float))
    for row in finder.top_slices_:
        j = next(i for i, value in enumerate(row) if value is not None)
        feature, cut = tests[j]
        mask = design[:, j] == row[j]
        if (mask.sum() >= minimum and (~mask).sum() >= minimum and
                (excess[mask] > 0).sum() >= 2 and excess[mask].mean() > excess[~mask].mean()):
            return dict(feature=feature, threshold=cut, support=int(mask.sum()),
                        band=int(not bool(row[j])) if cut is not None else "region")
    return None


def propose(features, predictions, truth, blocks, baseline, minimum, min_blocks):
    """On discovery rows only, propose a split if the best algorithms differ."""
    losses = {k:np.square(np.asarray(v, dtype=float) - truth) for k,v in predictions.items()}
    best = min(losses, key=lambda k:losses[k].mean())
    if best == baseline:
        return None
    hint = find_slice(features, np.maximum(losses[best]-losses[baseline], 0.), minimum)
    if not hint or hint["threshold"] is None:
        return None
    left = np.asarray(features[hint["feature"]]) <= hint["threshold"]
    if min(len(np.unique(blocks[m])) for m in (left, ~left)) < min_blocks:
        return None
    pair = [min(losses, key=lambda k:losses[k][m].mean()) for m in (left, ~left)]
    if pair[0] == pair[1]:
        return None
    return dict(node_id="slice", condition=dict(feature=hint["feature"], op="<=", threshold=hint["threshold"]),
                left=dict(node_id="low",candidate_id=pair[0]), right=dict(node_id="high",candidate_id=pair[1]))


def assess(scores, population):
    b = np.array([s["baseline"]["RMSE"] for s in scores])
    c = np.array([s["candidate"]["RMSE"] for s in scores])
    counts = np.array([s["count"] for s in scores])
    tol = np.array([s["numerical_rmse_tolerance"] for s in scores])
    ref = float(np.sqrt(np.average(b*b, weights=counts)))
    effective = np.where(np.abs(b-c) <= tol, b, c)
    x = np.divide(b, b+effective, out=np.full(len(b), .5), where=b+effective>0)
    evidence = capital(x, population)
    census = len(b) == population
    supported = bool(x.mean() >= .5) if census else evidence >= 1/ALPHA
    peak = np.maximum(effective-b,0.) / np.maximum(np.maximum(b,ref),np.finfo(float).tiny)
    # A good average can be driven by just one unusually successful unit.
    # Require the rest of the panel to cover the upper tail of paired harm.
    benefit = 2*x - 1
    stable = float((benefit.sum() - benefit.max())/(len(b)-1)) if len(b)>1 else float(benefit[0])
    excess_tail = cvar(peak)
    tail_base, tail_candidate = cvar(b), cvar(effective)
    return dict(mean_paired_gain=float(2*x.mean()-1), gain_supported=supported,
                evidence_cap=float(min(evidence,1/ALPHA)), alpha=ALPHA, tail_mass=TAIL,
                baseline_cvar=tail_base, candidate_cvar=tail_candidate,
                stable_gain=stable, excess_cvar=excess_tail,
                tail_ok=bool(tail_candidate<=tail_base+np.max(tol) and excess_tail<=stable+1e-12),
                peak_limit=PEAK_LIMIT, peak_excess=float(peak.max()), peak_ok=bool(peak.max()<=PEAK_LIMIT))


def review(population, unit, check, scores, seed):
    """Random order without replacement. Never accept a missing or unscored pair."""
    seed = randbits(64) if seed is None else seed
    limits = sorted({min(population, BAYESIAN_CHECKPOINT*m) for m in (1,2,4)})
    order = Random(seed).sample(range(population), limits[-1])
    failures, unknown = [], []
    status, reason, risk = "pending", "", {}
    for n, i in enumerate(order,1):
        before = len(scores)
        failure = check(i)
        if failure:
            if failure["unscored"]:
                unknown.append(failure)
                reason = "缺少配对参考，无法完成复核。"
                break
            failures.append(failure)
            if failure["rule"] != "recipe_score_below_single_source":
                status, reason = "failed", "留出单元存在缺失输出或不可用结果。"
                break
        if (len(scores) != before + 1 or not scores[-1].get("count")
                or scores[-1].get("metric_weights") != {"RMSE": 1.}
                or "numerical_rmse_tolerance" not in scores[-1]):
            # Explicit composite objectives use the original multi-metric protocol.
            return None
        if n not in limits:
            continue
        risk = assess(scores, population)
        # Do not trade away observed losses when the tail contains less than
        # two complete review units. More records within a unit do not help.
        risk["tail_supported"] = n * TAIL >= 2
        if failures and not risk["tail_supported"]:
            status, reason = "failed", "已发现局部超限，尾部不足两个完整单元，保留基准。"
            break
        if not risk["peak_ok"]:
            status, reason = "failed", "已检单元存在严重局部退化。"
            break
        if risk["gain_supported"] and risk["tail_ok"]:
            status = "checked"
            break
        if n == population:
            status = "failed"
            reason = "高误差单元或局部损失未通过尾部风险检查。" if not risk["tail_ok"] else "成对比较未显示整批收益。"
        else:
            reason = "抽检尚不足以确认收益及尾部表现，保留原方案。"
    # Old posterior is retained for audit comparability only, never for this decision.
    p = None if unknown else posterior_below_five_percent(population,n,len(failures))
    return dict(status=status, acceptance_rule=RULE, unit=unit, population=population,
                inspected_indices=order[:n], inspected=n, scored=n-len(unknown), sample_size=limits[-1],
                unscored=len(unknown), unscored_units=unknown, failed=len(failures), failures=failures,
                remaining_after_review=population-n, sampling_seed=seed, census=n==population,
                posterior_probability=p, posterior_diagnostic_only=True, risk=risk, reason=reason if status!="checked" else "",
                allowed_failures=None)
