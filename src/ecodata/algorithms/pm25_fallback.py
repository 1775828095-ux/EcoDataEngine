"""One discovery-only alternative for a collapsed paired PM2.5 policy."""

from functools import lru_cache

import numpy as np

from .group_optimization import _local_risk
from .pm25_local import BASE, CORRECTION_SHARE, PREFIX, RATIO, discovery_cuts, limit_shift, station_gain


def _quiet_cap(bg, truth, days, train, peak, ceiling):
    """Use the quieter of the fit and discovery seven-date limits."""
    _, ids = np.unique(days[train], return_inverse=True)
    daily = np.bincount(ids, weights=np.abs(bg[train] - truth[train])) / np.bincount(ids)
    if len(daily) < 7:
        return 0.
    quiet = np.lib.stride_tricks.sliding_window_view(daily, 7).mean(axis=1).min()
    return min(float(ceiling), float(peak * quiet))


def _period_balance(values, base, truth, days):
    """Discovery ranking in daily RMSE units. Independent checks still follow.

    A handful of very large improvements may hide frequent wrong moves.
    Discount a winner by the average of its worst decile of daily increases
    and remove the best date. Each date has equal weight within its period.
    """
    _, idx, counts = np.unique(days, return_inverse=True, return_counts=True)
    def errors(v):
        return np.sqrt(np.bincount(idx, weights=(v - truth)**2) / counts)
    gain = errors(base) - errors(values)
    if len(gain) < 2:
        return -np.inf
    tail = np.sort(np.maximum(0., -gain))[-int(np.ceil(len(gain) / 10)):]
    return float((gain.sum() - gain.max()) / (len(gain) - 1) - tail.mean())


def _regional_pairs(candidates, sides, train, truth):
    """Enumerate genuine alternatives, never manufacture a split by using
    a runner-up dominated on both sides by one of the proposed methods.
    """
    for i, left in enumerate(candidates[0]):
        for j, right in enumerate(candidates[1]):
            if left[1] == right[1]:
                continue
            first, second = left[2], right[2]
            if any(np.array_equal(first[side & train], second[side & train]) for side in sides):
                continue
            if i or j:
                # Only retry for a genuinely complementary pair. Retaining
                # background on an unsupported side is a safety decision.
                if any(own[1] != BASE and np.mean((own[2][m] - truth[m])**2) >=
                       np.mean((other[2][m] - truth[m])**2)
                       for own, other, m in ((left, right, sides[0] & train),
                                             (right, left, sides[1] & train))):
                    continue
            yield left, right, bool(i or j)


def _daily_harm(values, background, truth, days):
    """Count each discovery date once, even for multiple rows on a date."""
    _, ids, counts = np.unique(days, return_inverse=True, return_counts=True)

    def loss(candidate):
        return np.sqrt(np.bincount(ids, weights=(candidate - truth)**2) / counts)

    excess = np.maximum(0., loss(values) - loss(background))
    size = max(1, int(np.ceil(.1 * len(excess))))
    return int(np.count_nonzero(excess)), float(np.sort(excess)[-size:].mean())


def _choose_contrast(reference, challenger, bg, truth, days, train, log):
    """Compare pre-veto proposals without letting one search truncate the other."""
    def describe(row):
        (_, gain), feature, _, regions, methods, vectors, _, _ = row
        pred = np.where(regions[0][train], vectors[0][train], vectors[1][train])
        harm, tail = _daily_harm(pred, bg[train], truth[train], days[train])
        return dict(feature=feature, methods=list(methods), stable_gain=gain,
                    worse_dates=harm, tail=tail)

    if reference is None:
        log["choice"] = "alternate_only" if challenger is not None else "none"
        return challenger
    log["choice"] = "stable_reference"
    if challenger is None:
        return reference
    prior, other = describe(reference), describe(challenger)
    log.update(reference=prior, challenger=other)
    # Require a strict improvement on at least one axis and none worse.
    def quality(row):
        return row["stable_gain"], -row["worse_dates"], -row["tail"]

    a, b = quality(prior), quality(other)
    if a != b and all(y >= x for x, y in zip(a, b)):
        log["choice"] = "noninferior_alternate"
        return challenger
    return reference


def contrast_rescue(features, predictions, calibration, truth, days, train, probes, valid, diagnostic,
                    budget, margin, wins, peak, audit, boundary_limit, log, *, retained=None):
    """Rank by discovery alone. Validation and diagnostic dates only have veto power."""
    from .dynamic_regime_selection import RegimeCondition, RegimeNode, audit_boundary_jumps

    phases = (train, probes, valid, diagnostic)
    if np.any(np.sum(phases, axis=0) > 1):
        raise ValueError("Overlapping station rescue panels")
    if budget.max_depth < 1 or not all(m.any() for m in (train, valid, diagnostic)):
        return None
    bg = np.asarray(predictions[BASE], float)
    live = np.asarray(calibration["series"], float)
    if live.shape != bg.shape or not np.isfinite(live).all():
        raise ValueError("Invalid live contrast")
    delta = live - bg
    features = features.assign(pm25_source_delta=delta, pm25_source_gap=np.abs(delta))
    sources = (calibration["live"], RATIO, "station.bias.holdout", "source_affine")
    keys = [PREFIX + k for k in sources if PREFIX + k in predictions]
    if "pm25.spatial_consensus" in predictions:
        keys.append("pm25.spatial_consensus")
    cap = _quiet_cap(bg, truth, days, train, peak, calibration["limit"])
    if not np.isfinite(cap) or cap <= 0:
        log.update(result="no_safe_shift")
        return None
    # When a separately verified pair is available, rank the actual
    # bounded outputs. Compare plain and sign-supported moves on discovery
    # alone. Preserve the original two-input path for older callers.
    paired = calibration.get("paired_training") and calibration.get("direction_fit") is not None
    model = None
    if paired:
        from .pm25_direction import fit
        model = fit(bg[train], live[train], truth[train], days[train],
                    training=calibration["direction_fit"])
    options = []
    for key in keys:
        values = np.asarray(predictions[key][:], float)
        spec = dict(operation="pm25.quiet_limit", parents=[BASE, key], limit=cap)
        bounded = limit_shift(bg, values, spec) if paired else values
        options.append((key, bounded, spec))
        if model is not None:
            # Only veto a move. A zero share keeps the original hard ceiling.
            guarded = dict(spec, parents=[BASE, key, calibration["live"]], share=0., direction=model)
            candidate = limit_shift(bg, values, guarded, live)
            if not np.array_equal(candidate[train], bounded[train]):
                options.append((key, candidate, guarded))
    # This is an additional, training-only option. Offer it to unsupported
    # leaves only. A working first choice cannot be displaced by a third fit.
    source = "pm25.spatial_consensus"
    has_reserve = bool(paired and source in keys and np.unique(calibration["direction_fit"][3]).size >= 30)

    @lru_cache(maxsize=1)
    def reserve():
        # Only compute the extra coefficients when a region has no regular
        # choice. The frame never grows with the number of attempted cuts.
        stable = fit(*calibration["direction_fit"], retain_folds=True)
        spec = dict(operation="pm25.quiet_limit", parents=[BASE, source, calibration["live"]],
                    limit=cap, share=CORRECTION_SHARE, direction=stable, training_consensus=True)
        return spec, limit_shift(bg, np.asarray(predictions[source][:], float), spec, live)

    log.update(training_option=has_reserve, limit=cap, keys=keys, cuts=0,
               supported=0, qualified=0, result="no_discovery_gain",
               discovery_dates=int(np.unique(days[train]).size), bounded_ranking=bool(paired),
               direction_variants=len(options)-len(keys))

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples
                and np.unique(days[mask]).size >= budget.min_independent_units)

    def passes(values, mask):
        args = values[mask], bg[mask], truth[mask], days[mask]
        return (station_gain(*args, margin, wins, {})
                and _local_risk(*args, peak)["safe"])

    def ranked_side(region, *, adaptive=True, retry_training=False):
        sample = train & region
        halves = np.array_split(np.unique(days[sample]), 2)
        periods = [sample & np.isin(days, part) for part in halves]
        scores = []

        def rank(candidates):
            for key, values, spec in candidates:
                if not passes(values, sample):
                    continue
                gain = (bg[sample] - truth[sample])**2 - (values[sample] - truth[sample])**2
                # An isolated pollution episode cannot pay for damage in
                # another period. Rank by the weaker half, using whole dates.
                stable = min(gain[np.isin(days[sample], part)].sum() for part in halves)
                if stable > 0:
                    balance = 0.
                    if paired:
                        balance = min(_period_balance(values[m], bg[m], truth[m], days[m])
                                      for m in periods)
                    scores.append((float(stable), key, values, spec, balance))

        rank(options)
        if paired and adaptive and not scores:
            # A quiet population can tolerate less movement than the station
            # as a whole. Only tighten the ceiling, and freeze it before
            # evaluating this leaf on any validation or diagnostic dates.
            local = _quiet_cap(bg, truth, days, sample, peak, cap)
            if 0. < local < cap:
                log["local_limit_retries"] = log.get("local_limit_retries", 0) + 1
                adjusted = []
                for key, _, spec in options:
                    recipe = dict(spec, limit=local)
                    values = limit_shift(bg, np.asarray(predictions[key][:], float), recipe,
                                         live if "direction" in recipe else None)
                    adjusted.append((key, values, recipe))
                rank(adjusted)
        if has_reserve and retry_training and not scores:
            limit = _quiet_cap(bg, truth, days, sample, peak, cap)
            if limit > 0.:
                spec, values = reserve()
                if limit < cap:
                    spec = dict(spec, limit=limit)
                    values = limit_shift(bg, np.asarray(predictions[source][:], float), spec, live)
                rank([(source, values, spec)])
                log["training_attempts"] = log.get("training_attempts", 0) + 1
                if scores:
                    log["training_eligible"] = log.get("training_eligible", 0) + 1
        scores.sort(key=lambda row: row[0], reverse=True)
        return scores or [(0., BASE, bg, None, 0.)]

    def best_side(region):
        return max(ranked_side(region, retry_training=True), key=lambda row: (row[4] >= 0., row[0]))[:4]

    if retained is not None:
        if model is None:
            log["result"] = "no_paired_direction"
            return None
        return _complete_partial(retained, features, predictions, bg, days, phases,
                                 supported, passes, best_side, audit, boundary_limit, log)

    reference = challenger = None
    exposed = train | probes | valid | diagnostic

    def search(*, adaptive, extra, include_primary=True, retry_training=False):
        nonlocal reference, challenger
        for feature, cut, left in discovery_cuts(features, train, exposed=exposed, extra=extra):
            log["cuts"] += 1
            regions = left, ~left
            if not all(supported(mask & side) for side in regions for mask in (train, valid, diagnostic)):
                continue
            log["supported"] += 1
            candidates = [ranked_side(r, adaptive=adaptive, retry_training=retry_training) for r in regions]
            # Retain a separate first-choice search by weaker-half gain.
            # An early runner-up must not preempt its extended feature pass.
            primary = [pool[:1] for pool in candidates]
            ranked = [sorted(pool, key=lambda v: v[4] >= 0., reverse=True)
                      for pool in candidates] if paired else primary
            qualified = False
            for original, pools in ((True, primary), (False, ranked)):
                if (original and not include_primary) or (not original and not paired):
                    continue
                for low, high, retry in _regional_pairs(pools, regions, train, truth):
                    a, ka, first, sa, lower = low
                    b, kb, second, sb, upper = high
                    rank = (min(lower, upper) >= 0., a + b)
                    if not original and qualified and challenger is not None and rank <= challenger[0]:
                        continue
                    if not passes(np.where(left, first, second), train):
                        continue
                    qualified = True
                    offer = rank, feature, float(cut), regions, (ka, kb), (first, second), (sa, sb), retry
                    if original:
                        if reference is None or rank[1] > reference[0][1]:
                            reference = offer
                    elif challenger is None or rank > challenger[0]:
                        challenger = offer
                    if not retry and rank[0]:
                        break
            log["qualified"] += int(qualified)

    search(adaptive=False, extra=False)
    if paired and (reference is None or challenger is None):
        # Both searches can use the same extra cuts before any independent
        # review. Never retry on a validation or diagnostic failure.
        first_count = log["cuts"]
        expand = reference is None
        search(adaptive=True, extra=False, include_primary=expand)
        search(adaptive=True, extra=True, include_primary=expand)
        log["retry_cuts"] = log["cuts"] - first_count
    if reference is None and challenger is None and has_reserve:
        for extra in (False, True):
            search(adaptive=True, extra=extra, include_primary=False, retry_training=True)
    best = _choose_contrast(reference, challenger, bg, truth, days, train, log)
    if best is None:
        return None

    rank, feature, cut, regions, methods, vectors, specs, retry = best
    log.update(alternate_pair=retry, balanced_periods=bool(rank[0]))
    log.update(feature=feature, threshold=cut, proposed=list(methods), vetoes={})
    log["leaf_limits"] = [spec["limit"] if spec else None for spec in specs]
    selected = list(methods)
    if not paired:
        vectors = [limit_shift(bg, vector, {"limit": cap}) for vector in vectors]
    log["training_leaves"] = [i for i, spec in enumerate(specs) if spec and spec.get("training_consensus")]
    log["direction_leaves"] = [i for i, spec in enumerate(specs) if spec and "direction" in spec]
    checks = [("discovery", train)]
    if probes.any():
        # Probe records can only veto a successful capped leaf. They must
        # never compensate for a failure on its original discovery dates.
        checks.append(("discovery_with_probes", train | probes))
    checks.extend([("validation", valid), ("diagnostic", diagnostic)])
    for n, (side, key) in enumerate(zip(regions, methods)):
        if key == BASE:
            continue
        values = vectors[n]
        for label, mask in checks:
            subset = side & mask
            if (not passes(values, subset) or
                    (label == "diagnostic" and audit(values, subset)["status"] != "checked")):
                log["vetoes"][str(n)] = label
                selected[n] = BASE
                break
    log.update(selected=list(selected), result="leaf_veto")
    if selected[0] == selected[1]:
        return None
    left, right = (bg if key == BASE else v for key, v in zip(selected, vectors))
    if any(np.array_equal(left[side & train], right[side & train]) for side in regions):
        log["result"] = "identical_after_limit"
        return None
    result = np.where(regions[0], left, right)
    labels = np.where(regions[0], "contrast_L", "contrast_R")
    for label, mask in (("discovery", train), ("validation", valid), ("diagnostic", diagnostic)):
        boundary = audit_boundary_jumps(features, result, labels, bg, mask,
                                        max_boundary_jump_ratio=boundary_limit)
        if (not passes(result, mask) or boundary["excessive"] or
                (label == "diagnostic" and audit(result, mask)["status"] != "checked")):
            log["result"] = label + "_veto"
            return None
    recipes = {}
    for i, parent in enumerate(selected):
        if parent != BASE:
            key = "pm25_rescue/" + parent
            recipes[key] = specs[i]
            selected[i] = key
    children = [RegimeNode(node_id="contrast_" + side, candidate_id=key, reason="contrast_rescue")
                for side, key in zip(("L", "R"), selected)]
    tree = RegimeNode(node_id="contrast", reason="contrast_rescue", left=children[0], right=children[1],
                      condition=RegimeCondition(feature=feature, op="<=", threshold=cut))
    changes = [dict(leaf=i, group=node.node_id, selected=node.candidate_id, original=BASE)
               for i, node in enumerate(children) if node.candidate_id != BASE]
    log["result"] = "frozen"
    return tree, features, changes, recipes


def _complete_partial(retained, features, predictions, bg, days, phases, supported,
                      passes, best_side, audit, boundary_limit, log):
    """Challenge only previously inactive regions, leaving approved leaves intact."""
    from .dynamic_regime_selection import _discovery_leaves, _policy_predictions, audit_boundary_jumps

    train, probes, valid, diagnostic = phases
    exposed = train | probes | valid | diagnostic
    previous, _, _ = _policy_predictions(retained, features, predictions, exposed)
    # Each background region can have its own gap, even when a sibling
    # changes values in every period. Never use the confirmation window
    # or treat an occasional zero correction in a retained method as a gap.
    periods = np.array_split(np.unique(days[train]), 3)
    inactive = sum(not np.any((previous != bg) & train & np.isin(days, part))
                   for part in periods if part.size)
    inactive_rows = train & (previous == bg)
    log.update(inactive_periods=inactive, inactive_rows=int(inactive_rows.sum()),
               candidates=[], result="no_missing_period")
    if not inactive_rows.any():
        return None
    tree = retained.model_copy(deep=True)
    bank = dict(predictions)
    changes, recipes = [], {}
    log["result"] = "no_supported_substitute"
    for i, (leaf, region) in enumerate(_discovery_leaves(tree, features, exposed)):
        if leaf.candidate_id != BASE or not (region & inactive_rows).any():
            continue
        if not all(supported(region & m) for m in (train, valid, diagnostic)):
            continue
        _, parent, values, spec = best_side(region)
        if parent == BASE or not ((values != bg) & inactive_rows & region).any():
            continue
        detail = dict(leaf=i, parent=parent, training_consensus=bool(spec.get("training_consensus")))
        log["candidates"].append(detail)
        # No runner-up after a veto. Do not credit extra probes as
        # replacement evidence for the original discovery sample.
        for phase, mask in (("development", train | probes),
                            ("validation", valid), ("diagnostic", diagnostic)):
            side = mask & region
            if not passes(values, side) or (phase == "diagnostic" and audit(values, side)["status"] != "checked"):
                detail["veto"] = phase
                break
        else:
            key = f"pm25_partial/{i}/{parent}"
            if key in bank:
                raise ValueError("Duplicate PM2.5 partial recipe")
            bank[key], recipes[key] = values, spec
            leaf.candidate_id, leaf.reason = key, "bounded_regional_substitute"
            changes.append(dict(leaf=i, group=leaf.node_id, selected=key, original=BASE))
    if not changes:
        return None
    output, _, labels = _policy_predictions(tree, features, bank, exposed)
    for phase, mask in (("development", train), ("validation", valid), ("diagnostic", diagnostic)):
        # Both regions must change the actual numbers relative to every
        # single method, including when a limited move becomes zero.
        active = {leaf.candidate_id for leaf, area in _discovery_leaves(tree, features, mask) if area.any()}
        if any(np.array_equal(output[mask], bank[key][mask]) for key in active):
            log["result"] = "uniform_equivalent"
            return None
        boundary = audit_boundary_jumps(features, output, labels, bg, mask,
                                        max_boundary_jump_ratio=boundary_limit)
        if (not passes(output, mask) or boundary["excessive"]
                or (phase == "diagnostic" and audit(output, mask)["status"] != "checked")):
            log["result"] = phase + "_veto"
            return None
    log["result"] = "frozen"
    return tree, features, changes, recipes
