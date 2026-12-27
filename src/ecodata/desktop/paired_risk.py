"""Fixed-candidate review. Only the paired score has a sequential guarantee.

Adapted from ConfSeq betting_mart and Quantile Risk Control integrate_quantiles.
See risk_licenses.txt. Tail and peak checks describe inspected units only.
"""
import math
from random import Random
from secrets import randbits

import numpy as np

from .sampling_risk import (BAYESIAN_CHECKPOINT, evaluate_revision_sample,
                            posterior_below_five_percent, sample_other_units)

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
    b, c = _losses(scores)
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
    # When the source wins overall, look for *opportunity* rather than
    # subtracting the source's error from itself. Pointwise winners can
    # only propose a cut. A single deployable specialist must support it.
    source_wins = best == baseline
    if source_wins:
        if len(losses) < 2:
            return None
        minimum_loss = losses[baseline].copy()
        for values in losses.values():
            np.minimum(minimum_loss, values, out=minimum_loss)
        excess = losses[baseline] - minimum_loss
    else:
        excess = np.maximum(losses[best]-losses[baseline], 0.)
    hint = find_slice(features, excess, minimum)
    if not hint or hint["threshold"] is None:
        return None
    left = np.asarray(features[hint["feature"]]) <= hint["threshold"]
    if min(len(np.unique(blocks[m])) for m in (left, ~left)) < min_blocks:
        return None
    pair = [min(losses, key=lambda k:losses[k][m].mean()) for m in (left, ~left)]
    if pair[0] == pair[1]:
        return None
    if source_wins:
        # Reject one-off gains before displacing the existing tree proposer.
        # Use only discovery blocks. No validation or final scores enter here.
        for mask, key in zip((left, ~left), pair):
            if key == baseline:
                continue
            units = np.unique(blocks[mask])
            if len(units) < 2:
                return None
            for part in np.array_split(units, 2):
                panel = mask & np.isin(blocks, part)
                if not losses[key][panel].mean() < losses[baseline][panel].mean():
                    return None
    return dict(node_id="slice", condition=dict(feature=hint["feature"], op="<=", threshold=hint["threshold"]),
                left=dict(node_id="low",candidate_id=pair[0]), right=dict(node_id="high",candidate_id=pair[1]))


def _losses(scores):
    if scores[0].get("metric_weights", {"RMSE": 1.}) != {"RMSE": 1.}:
        return np.array([s["baseline_loss"] for s in scores]), np.array([s["candidate_loss"] for s in scores])
    return np.array([s["baseline"]["RMSE"] for s in scores]), np.array([s["candidate"]["RMSE"] for s in scores])


def assess(scores, population):
    weighted = scores[0].get("metric_weights", {"RMSE": 1.}) != {"RMSE": 1.}
    b, c = _losses(scores)
    counts = np.array([s["count"] for s in scores])
    tol = np.array([s["numeric_loss_tolerance" if weighted else "numerical_rmse_tolerance"] for s in scores])
    ref = float(np.sqrt(np.average(b*b, weights=counts)))
    rain = not weighted and all(s.get("rain_date_review") for s in scores)
    census = len(b) == population
    margin = np.maximum(tol, [s["sampling_absolute_tolerance"] for s in scores]) if rain else tol
    effective = np.where(np.abs(b-c) <= margin, b, c)
    if rain and census:
        # This scale is only known after a census. Never use a sample-dependent
        # denominator for the sequential bet on an incomplete panel.
        denom = np.maximum(b + effective, ref)
        x = .5 + .5*np.divide(b-effective, denom, out=np.zeros(len(b)), where=denom>0)
        evidence = None
    else:
        x = np.divide(b, b+effective, out=np.full(len(b), .5), where=b+effective>0)
        evidence = capital(x, population)
    supported = bool(x.mean() >= .5) if census else evidence >= 1/ALPHA
    scale = np.maximum(b, ref)
    # A loss against a perfect baseline is an automatic veto. Keep reports JSON-safe.
    with np.errstate(over="ignore"):
        peak = np.divide(np.maximum(effective-b, 0.), scale, out=np.zeros(len(b)), where=scale>0)
    peak[(scale == 0) & (effective > b)] = np.inf
    unbounded = bool(np.isinf(peak).any())
    # A good average can be driven by just one unusually successful unit.
    # Require the rest of the panel to cover the upper tail of paired harm.
    benefit = 2*x - 1
    stable = float((benefit.sum() - benefit.max())/(len(b)-1)) if len(b)>1 else float(benefit[0])
    excess_tail = None if unbounded else cvar(peak)
    tail_base, tail_candidate = cvar(b), cvar(effective)
    result = dict(metric="weighted_loss" if weighted else "RMSE", peak_unbounded=unbounded,
                mean_paired_gain=float(2*x.mean()-1), gain_supported=supported,
                evidence_cap=None if evidence is None else float(min(evidence,1/ALPHA)), alpha=ALPHA, tail_mass=TAIL,
                baseline_cvar=tail_base, candidate_cvar=tail_candidate,
                stable_gain=stable, excess_cvar=excess_tail,
                tail_ok=bool(not unbounded and tail_candidate<=tail_base+np.max(tol) and excess_tail<=stable+1e-12),
                peak_limit=PEAK_LIMIT, peak_excess=None if unbounded else float(peak.max()),
                peak_ok=bool(peak.max()<=PEAK_LIMIT))
    if rain:
        from ecodata.algorithms.rain_risk import peak_review, stable_error_gain
        peaks = peak_review(b, c, counts, [s["unit"] for s in scores], PEAK_LIMIT, margin, census=census)
        # Tail errors in mm, stability in mm². A unit margin cannot hide pooled
        # harm or turn a single windfall into evidence for a whole station.
        tail = cvar(c)
        gain = stable_error_gain(b, c, counts)
        rounding = float(np.max(tol))
        result.update(**peaks, policy="rain_daily_v1", practical_ties=int(
                          np.count_nonzero((np.abs(b-c)>tol) & (np.abs(b-c)<=margin))),
                      candidate_cvar=tail, stable_mse_gain=gain,
                      tail_ok=bool(not unbounded and tail <= tail_base + rounding
                                   and gain >= -rounding * (2*ref + rounding)))
    return result


def valid_pair(row):
    """Require the two frozen losses and their numerical (not practical) margins."""
    try:
        values = (row["baseline"]["RMSE"], row["candidate"]["RMSE"], row["numerical_rmse_tolerance"],
                  row["baseline_loss"], row["candidate_loss"], row["numeric_loss_tolerance"], row["loss_tolerance"])
        return (bool(row["metric_weights"]) and row["count"] > 0 and
                all(math.isfinite(v) and v >= 0 for v in values))
    except (KeyError, TypeError, ValueError):
        return False


def _decision(rows, population, failures, *, tuned=False):
    """An exposed cohort can veto a recipe but cannot supply independent evidence."""
    risk = assess(rows, population)
    if tuned:
        risk.update(confirmation=False, gain_supported=None, evidence_cap=None)
    risk["tail_supported"] = len(rows) * TAIL >= 2
    if failures and not risk["tail_supported"]:
        return "failed", "已发现局部超限，尾部不足两个完整单元，保留基准。", risk
    if not risk["peak_ok"]:
        if risk.get("policy") == "rain_daily_v1":
            if risk["hard_blocks"]:
                reason = "降水误差出现超出硬上限的单日退化。"
            elif risk["consecutive_severe"]:
                reason = "降水误差连续多日严重退化。"
            elif not tuned and len(rows) < population and risk["dates_verified"]:
                return "pending", "尚未核对完整日期，无法确认超限是否孤立。", risk
            elif not risk["dates_verified"]:
                reason = "无法核对降水日期，不能按孤立退化放行。"
            else:
                reason = "严重退化的降水日数超过孤立退化上限。"
            return "failed", reason, risk
        return "failed", "已检单元存在严重局部退化。", risk
    gain = risk["mean_paired_gain"] >= 0 if tuned else risk["gain_supported"]
    if gain and risk["tail_ok"]:
        return "checked", "", risk
    if not tuned and len(rows) < population:
        return "pending", "抽检尚不足以确认收益及尾部表现，保留原方案。", risk
    reason = "高误差单元或局部损失未通过尾部风险检查。" if not risk["tail_ok"] else "成对比较未显示整批收益。"
    if risk.get("policy") == "rain_daily_v1" and not risk["tail_ok"]:
        reason = ("降水高误差日期的平均误差增加。" if risk["candidate_cvar"] > risk["baseline_cvar"]
                  else "剔除收益最大的一天后，降水均方误差增加。")
    return "failed", reason, risk


def _panels(rows, population, failed, label="", *, tuned=False):
    # One row per channel per unit. Never let better gap filling mask worse fusion.
    channels = {}
    for row in rows:
        channels.setdefault(row.get("assessment", "overall"), []).append(row)
    for name, items in channels.items():
        key = f"{label} {name}".strip()
        local = failed if len(channels) == 1 else any(
            r["candidate_loss"] > r["baseline_loss"] + r["loss_tolerance"] for r in items)
        status, reason, risk = _decision(items, population, local, tuned=tuned)
        yield key, status, reason, dict(risk, panel=key)


def _combine(results):
    results = list(results)
    if not results:
        return dict(status="pending", reason="没有可用的独立复核单元。", risk={})
    severity = {"checked": 0, "pending": 1, "failed": 2}
    key, status, reason, risk = max(results, key=lambda r: (severity[r[1]], r[3]["gain_supported"] is not None))
    if len(results) == 1:
        return dict(status=status, reason=reason, risk=risk)
    return dict(status=status, reason=f"{key}：{reason}" if reason else "", risk=risk,
                panel_risks={key: r for key, _, _, r in results})


def _revision(population, unit, check, scores, scope):
    """Complete the original draw, without stopping on a posterior crossing."""
    report = evaluate_revision_sample(population, unit, check, scope, fixed_quota=True)
    report.update(acceptance_rule=RULE, posterior_diagnostic_only=True, risk={},
                  sampling_seed=scope.get("seed"), remaining_after_review=population-report["inspected"])
    for field in ("posterior_target", "rejectable_share", "best_possible_probability"):
        report.pop(field, None)
    if any(f["rule"] != "recipe_score_below_single_source" for f in report["failures"]):
        report.update(status="failed", reason="留出单元存在缺失输出或不可用结果。")
    elif report["unscored"]:
        report.update(status="pending", reason="缺少配对参考，无法完成复核。")
    else:
        exposed = set(scope["previous"]) | set(scope["development_new"])
        results = []
        for tuned, label, size in ((True, "已调组", len(exposed)), (False, "未调组", population-len(exposed))):
            rows = [r for r in scores if r["review_cohort"] == label]
            if rows:
                failures = any(r["candidate_loss"] > r["baseline_loss"] + r["loss_tolerance"] for r in rows)
                results.extend(_panels(rows, size, failures, label, tuned=tuned))
        report.update(_combine(results))
        if report["status"] == "checked" and not any(r["review_cohort"] == "未调组" for r in scores):
            report.update(status="pending", reason="全部单元已参与调参，本批复跑不能替代独立确认。")
    return report


def review(population, unit, check, scores, seed, *, excluded=(), scope=None, composite=False):
    """Random order without replacement. Only an explicitly paired adapter opts into weighted loss."""
    if scope:
        return _revision(population, unit, check, scores, scope)
    seed = randbits(64) if seed is None else seed
    available = population - len(excluded)
    limits = sorted({min(available, BAYESIAN_CHECKPOINT*m) for m in (1, 2, 4)})
    order = sample_other_units(population, excluded, limits[-1], Random(seed))
    failures, unknown = [], []
    decision = dict(status="pending", reason="", risk={})
    for n, i in enumerate(order, 1):
        failure = check(i)
        if failure:
            if failure["unscored"]:
                unknown.append(failure)
                decision = dict(status="pending", reason="缺少配对参考，无法完成复核。", risk={})
                break
            failures.append(failure)
            if failure["rule"] != "recipe_score_below_single_source":
                decision = dict(status="failed", reason="留出单元存在缺失输出或不可用结果。", risk={})
                break
        if n == 1 and not composite and scores[0]["metric_weights"] != {"RMSE": 1.}:
            return None  # Compatibility for callers without a declared paired objective.
        if n in limits:
            # A date's rainfall peak is measured against the full-panel RMSE.
            # When the frozen budget already covers the complete sealed panel,
            # do not lock in success or failure on a changing interim scale.
            # Invalid outputs and unscored dates still stop immediately above.
            if (unit == "independent_date" and not excluded and n < available == limits[-1]
                    and len(scores) == n and all(s.get("rain_date_review")
                    and s.get("metric_weights") == {"RMSE": 1.} for s in scores)):
                continue
            decision = _combine(_panels(scores, available, failures))
            if decision["status"] != "pending":
                break
    probability = None if unknown else posterior_below_five_percent(available, n, len(failures))
    return dict(**decision, acceptance_rule=RULE, unit=unit, population=population,
                available_population=available, excluded_count=len(excluded), excluded_indices=sorted(excluded),
                inspected_indices=order[:n], inspected=n, scored=n-len(unknown), sample_size=limits[-1],
                unscored=len(unknown), unscored_units=unknown, failed=len(failures), failures=failures,
                remaining_after_review=available-n, sampling_seed=seed, census=n==available,
                posterior_probability=probability, posterior_diagnostic_only=True, allowed_failures=None)


def station_net_review(audit, *, pooled=False):
    """Allow compensated, non-severe losses on a complete particulate date panel only."""
    report = audit["acceptance_sampling"]
    risk = report.get("risk", {})
    rows = audit["sampled_scores"]
    pooled = pooled and len(rows) >= 20
    if (audit["status"] != "failed" or not report.get("census") or report.get("unscored")
            or report.get("acceptance_rule") != RULE or report.get("panel_risks")
            or len(rows) != report["population"] or len(rows) < 2
            or len({row["unit"] for row in rows}) != len(rows)
            or (report["failures"] and not risk.get("tail_supported"))
            or report.get("pooled_error_increased") or not risk.get("peak_ok")
            or (not pooled and (not risk.get("gain_supported") or risk.get("tail_ok") is not False))
            or any(f["rule"] != "recipe_score_below_single_source" for f in report["failures"])):
        return audit
    # Keep the daily peak limit. Charge every loss
    # against squared-error savings, then remove the largest winning date.
    from ecodata.algorithms.rain_risk import stable_error_gain
    b = np.array([row["baseline"]["RMSE"] for row in rows])
    c = np.array([row["candidate"]["RMSE"] for row in rows])
    counts = np.array([row["count"] for row in rows])
    gain = stable_error_gain(b, c, counts)
    scale = np.sqrt(np.average(b*b, weights=counts))
    peak = bool(np.any(c-b > PEAK_LIMIT * np.maximum(scale, b)))
    risk.update(stable_mse_gain=gain, severe_rmse=peak,
                tail_rmse_change=float(cvar(c)-cvar(b)))
    if not np.isfinite(gain) or peak or gain <= 0:
        return audit
    if pooled:
        if np.average(c-b, weights=counts) >= 0:
            return audit
        loss = [r["candidate_loss"] - r["baseline_loss"] for r in rows]
        if not np.isfinite(loss).all() or np.average(loss, weights=counts) >= 0:
            return audit
        risk["pooled_gain"] = True
    elif cvar(c) > cvar(b) or risk["candidate_cvar"] > risk["baseline_cvar"]:
        return audit
    report.update(status="checked", acceptance_rule="pm25_net_gain_v1", feedback=dict(action="accept"),
                  original_reason=report.get("reason"), reason="")
    audit.update(status="checked", basis="pm25_net_gain_v1", reason="")
    return audit
