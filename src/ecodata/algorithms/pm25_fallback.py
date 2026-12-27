"""One discovery-only alternative for a collapsed paired PM2.5 policy."""

import numpy as np

from .group_optimization import _local_risk
from .pm25_local import BASE, PREFIX, RATIO, limit_shift, station_gain


def _quiet_cap(bg, truth, days, train, peak, ceiling):
    """Use the quieter of the fit and discovery seven-date limits."""
    _, ids = np.unique(days[train], return_inverse=True)
    daily = np.bincount(ids, weights=np.abs(bg[train] - truth[train])) / np.bincount(ids)
    if len(daily) < 7:
        return 0.
    quiet = np.lib.stride_tricks.sliding_window_view(daily, 7).mean(axis=1).min()
    return min(float(ceiling), float(peak * quiet))


def contrast_rescue(features, predictions, calibration, truth, days, train, probes, valid, diagnostic,
                    budget, margin, wins, peak, audit, boundary_limit, log):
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
    # Rank the original robust methods before clipping. A shared saturation
    # level can erase distinctions between methods on discovery dates.
    options = {key: np.asarray(predictions[key][:], float) for key in keys}
    log.update(limit=cap, keys=keys, cuts=0, supported=0, qualified=0, result="no_discovery_gain")

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples
                and np.unique(days[mask]).size >= budget.min_independent_units)

    def passes(values, mask):
        args = values[mask], bg[mask], truth[mask], days[mask]
        return (station_gain(*args, margin, wins, {})
                and _local_risk(*args, peak)["safe"])

    def best_side(region):
        sample = train & region
        halves = np.array_split(np.unique(days[sample]), 2)
        scores = []
        for key, values in options.items():
            if not passes(values, sample):
                continue
            gain = (bg[sample] - truth[sample])**2 - (values[sample] - truth[sample])**2
            # An isolated pollution episode cannot pay for damage in
            # another period. Rank by the weaker half, using whole dates.
            stable = min(gain[np.isin(days[sample], part)].sum() for part in halves)
            if stable > 0:
                scores.append((float(stable), key))
        gain, key = max(scores, key=lambda row: row[0], default=(0., BASE))
        return gain, key, options.get(key, bg)

    best = None
    for feature in ("pm25_source_delta", "pm25_source_gap", "background", "temporal_change"):
        if feature not in features:
            continue
        x = features[feature].to_numpy(dtype=float)
        if not np.isfinite(x[train | probes | valid | diagnostic]).all():
            continue
        cuts = set(np.quantile(x[train], [.25, .5, .75]))
        if feature == "pm25_source_delta":
            cuts.add(0.)
        for cut in sorted(cuts):
            log["cuts"] += 1
            left = x <= cut
            regions = left, ~left
            if not all(supported(mask & side) for side in regions for mask in (train, valid, diagnostic)):
                continue
            log["supported"] += 1
            (a, ka, first), (b, kb, second) = map(best_side, regions)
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
                best = a + b, feature, float(cut), regions, (ka, kb), (first, second)
    if best is None:
        return None

    _, feature, cut, regions, methods, vectors = best
    log.update(feature=feature, threshold=cut, proposed=list(methods), vetoes={})
    selected = list(methods)
    vectors = [limit_shift(bg, vector, {"limit": cap}) for vector in vectors]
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
    if np.array_equal(left[train], right[train]):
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
            recipes[key] = dict(operation="pm25.quiet_limit", parents=[BASE, parent], limit=cap)
            selected[i] = key
    children = [RegimeNode(node_id="contrast_" + side, candidate_id=key, reason="contrast_rescue")
                for side, key in zip(("L", "R"), selected)]
    tree = RegimeNode(node_id="contrast", reason="contrast_rescue", left=children[0], right=children[1],
                      condition=RegimeCondition(feature=feature, op="<=", threshold=cut))
    changes = [dict(leaf=i, group=node.node_id, selected=node.candidate_id, original=BASE)
               for i, node in enumerate(children) if node.candidate_id != BASE]
    log["result"] = "frozen"
    return tree, features, changes, recipes
