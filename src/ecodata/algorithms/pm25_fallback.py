"""One discovery-only alternative for a collapsed paired PM2.5 policy."""

import numpy as np

from .group_optimization import _local_risk
from .pm25_local import BASE, PREFIX, RATIO, discovery_cuts, limit_shift, station_gain


def _quiet_cap(bg, truth, days, train, peak, ceiling):
    """Use the quieter of the fit and discovery seven-date limits."""
    _, ids = np.unique(days[train], return_inverse=True)
    daily = np.bincount(ids, weights=np.abs(bg[train] - truth[train])) / np.bincount(ids)
    if len(daily) < 7:
        return 0.
    quiet = np.lib.stride_tricks.sliding_window_view(daily, 7).mean(axis=1).min()
    return min(float(ceiling), float(peak * quiet))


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
    log.update(limit=cap, keys=keys, cuts=0, supported=0, qualified=0, result="no_discovery_gain",
               discovery_dates=int(np.unique(days[train]).size), bounded_ranking=bool(paired),
               direction_variants=len(options)-len(keys))

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples
                and np.unique(days[mask]).size >= budget.min_independent_units)

    def passes(values, mask):
        args = values[mask], bg[mask], truth[mask], days[mask]
        return (station_gain(*args, margin, wins, {})
                and _local_risk(*args, peak)["safe"])

    def best_side(region, *, adaptive=True):
        sample = train & region
        halves = np.array_split(np.unique(days[sample]), 2)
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
                    scores.append((float(stable), key, values, spec))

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
        return max(scores, key=lambda row: row[0], default=(0., BASE, bg, None))

    if retained is not None:
        if model is None:
            log["result"] = "no_paired_direction"
            return None
        return _complete_partial(retained, features, predictions, bg, days, phases,
                                 supported, passes, best_side, audit, boundary_limit, log)

    best = None
    exposed = train | probes | valid | diagnostic

    def search(*, adaptive, extra):
        nonlocal best
        for feature, cut, left in discovery_cuts(features, train, exposed=exposed, extra=extra):
            log["cuts"] += 1
            regions = left, ~left
            if not all(supported(mask & side) for side in regions for mask in (train, valid, diagnostic)):
                continue
            log["supported"] += 1
            (a, ka, first, sa), (b, kb, second, sb) = (best_side(r, adaptive=adaptive) for r in regions)
            # Retain a background side when it has no safe correction.
            # Two labels for identical corrections do not constitute a split.
            if ka == kb:
                continue
            if not all(np.any(first[side & train] != second[side & train]) for side in regions):
                continue
            if not passes(np.where(left, first, second), train):
                continue
            log["qualified"] += 1
            if best is None or a + b > best[0]:
                best = a + b, feature, float(cut), regions, (ka, kb), (first, second), (sa, sb)

    search(adaptive=False, extra=False)
    if best is None and paired:
        # No challenger yet. Retry before (never after) an independent veto.
        first_count = log["cuts"]
        search(adaptive=True, extra=False)
        search(adaptive=True, extra=True)
        log["retry_cuts"] = log["cuts"] - first_count
    if best is None:
        return None

    _, feature, cut, regions, methods, vectors, specs = best
    log.update(feature=feature, threshold=cut, proposed=list(methods), vetoes={})
    log["leaf_limits"] = [spec["limit"] if spec else None for spec in specs]
    selected = list(methods)
    if not paired:
        vectors = [limit_shift(bg, vector, {"limit": cap}) for vector in vectors]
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
    # A period with no adjustment motivates a local retry. Never predict
    # coverage by inspecting the later confirmation window.
    dates = np.unique(days[train])
    periods = np.array_split(dates, 3)
    inactive = [chunk for chunk in periods
                if not np.any((previous != bg) & train & np.isin(days, chunk))]
    log.update(inactive_periods=len(inactive), candidates=[], result="no_missing_period")
    if not inactive:
        return None
    inactive_rows = train & np.isin(days, np.concatenate(inactive))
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
        detail = dict(leaf=i, parent=parent)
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
