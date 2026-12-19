"""Bounded per-leaf search on paired, already evaluated predictions."""
import numpy as np

from .spatial_fusion_task import blend_fields

MAX_ROUNDS = 3


def grid_features(positions, shape, stamp, affine):
    """Compute the same pixel centre and calendar fields for any aligned subwindow."""
    import pandas as pd
    y,x = np.unravel_index(positions,shape)
    clock = pd.Timestamp(stamp)
    return dict(latitude=affine.f+(y+.5)*affine.e,longitude=affine.c+(x+.5)*affine.a,
                month=np.full(len(x),clock.month),hour=np.full(len(x),clock.hour))


class Blend:
    """Lazy prediction vector. Validation and sealed frames stay on demand."""
    def __init__(self, left, right, share):
        self.left, self.right, self.share = left, right, share
        self.shape = left.shape

    def __getitem__(self, index):
        return blend_fields(self.left[index], self.right[index], self.share)


def materialize(values, recipes, needed):
    for key in needed:
        if key in recipes:
            recipe = recipes[key]
            a, b = recipe["parents"]
            values[key] = blend_fields(values[a], values[b], recipe["weight"])


def _local_risk(candidate, baseline, truth, blocks, limit):
    """Screen a leaf against the original source, using the same peak scale as review."""
    _, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids)
    def errors(values):
        squares = np.square(np.asarray(values, float) - truth)
        return np.sqrt(squares.mean()), np.sqrt(np.bincount(ids, weights=squares) / counts)
    ref, b = errors(baseline)
    overall, c = errors(candidate)
    # Use the same block scale as the original peak guard. Count a whole
    # block once, irrespective of how many pixels or records it contains.
    violations = int(np.count_nonzero(c - b > limit * np.maximum(ref, b)))
    return dict(safe=bool(np.isfinite(overall) and overall <= ref and not violations),
                severe_blocks=violations, rmse=float(overall), baseline_rmse=float(ref))


def _local_safe(candidate, baseline, truth, blocks, limit):
    return _local_risk(candidate, baseline, truth, blocks, limit)["safe"]


def optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin, win_fraction,
             *, peak_limit=None):
    """Production always uses the complete repair, followed by the release checks."""
    return _optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget,
                     margin, win_fraction, peak_limit=peak_limit, substitute=True, allow_rollback=True)


def _optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin,
              win_fraction, *, peak_limit, substitute, allow_rollback):
    """Private switches isolate repair actions in offline comparisons only."""
    from .dynamic_regime_selection import evaluate_condition, _best_candidate_on_mask, _policy_predictions
    original = list(preds)
    global_id, _ = _best_candidate_on_mask(preds, truth, discovery, original, baseline_id=base)
    recipes, trials = {}, []
    repair = False
    at_risk = set()

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples and
                np.unique(blocks[mask]).size >= budget.min_independent_units)

    def improves(candidate, previous, mask, log):
        ref = truth[mask]
        old_sq = (previous-ref)**2
        new_sq = (candidate-ref)**2
        _, ids = np.unique(blocks[mask],return_inverse=True)
        wins = np.mean(np.bincount(ids,weights=new_sq)<=np.bincount(ids,weights=old_sq))
        old, new = float(np.sqrt(old_sq.mean())),float(np.sqrt(new_sq.mean()))
        log.update(validation_rmse=new, comparator_rmse=old, block_win_fraction=float(wins))
        return bool(np.isfinite(new) and new < old*(1-margin) and wins >= win_fraction)

    def visit(node, train, val):
        if node.condition is not None:
            left = evaluate_condition(features,node.condition)
            return node.model_copy(update=dict(
                left=visit(node.left, train & left, val & left),
                right=visit(node.right, train & ~left, val & ~left)))
        entry = dict(group=node.node_id, discovery=int(train.sum()), validation=int(val.sum()),
                     fallback=global_id, rounds=[], initial=node.candidate_id)

        def choose(key, reason):
            entry.update(selected=key, reason=reason)
            return node.model_copy(update=dict(candidate_id=key, reason=reason))

        def safe(key, mask):
            return (key == base or not repair or
                    _local_safe(preds[key][mask], preds[base][mask], truth[mask], blocks[mask], peak_limit))

        def keep_global(reason):
            return choose(global_id, reason)

        def no_substitute(reason):
            if allow_rollback:
                entry.update(fallback=base, rollback=reason)
                return choose(base, "local_baseline_fallback")
            entry.update(selected=node.candidate_id, reason="retained_for_ablation")
            return node

        if repair:
            previous = prior[len(trials)]
            if len(trials) not in at_risk:
                trials.append(previous)
                return node
            entry["replaces"] = previous["selected"]
        trials.append(entry)
        if repair and not substitute:
            return no_substitute("substitution_disabled_for_ablation")
        if not supported(train) or not supported(val):
            if repair:
                return no_substitute("insufficient_group_support")
            return keep_global("insufficient_group_support")
        # Substitute the best complete graph for this group before fitting a blend.
        best, scores = _best_candidate_on_mask(preds,truth,train,original,baseline_id=base)
        entry["graph_rmse"] = {k:s["RMSE"] for k,s in scores.items()}
        # Rank replacements on discovery only. An unsafe graph may still
        # contribute to a blend if the resulting prediction passes the guard.
        if not safe(best, train) or best == entry.get("replaces"):
            entry["screened_out"] = best
            ranked = sorted(original, key=lambda k: scores[k]["RMSE"])
            # A discovery winner can first fail in validation. Do not simply
            # re-submit it, or use validation scores to rank the alternatives.
            best = next(k for k in ranked if k != entry["replaces"] and safe(k, train))
            entry["alternative"] = best
        incumbent = scores[best]["RMSE"]
        loss = scores[global_id]["RMSE"]
        entry["failures"] = int(np.count_nonzero(
            np.abs(preds[global_id][train]-truth[train]) > np.abs(preds[base][train]-truth[train])+1e-6))
        # In a repair, prefer graphs that compensate the anchor's errors.
        # Every already evaluated graph can enter; fit at most MAX_ROUNDS
        # weights, and do not retry a rejected leaf blend unchanged.
        if ("screened_out" in entry or incumbent >= loss*(1-margin)) and incumbent > 0:
            anchor = best
            a = np.asarray(preds[anchor][train],float)
            others = sorted((k for k in original if k!=anchor),key=lambda k:scores[k]["RMSE"])
            if repair:
                previous_recipe = recipes.get(entry["replaces"])
                if previous_recipe:
                    others = [k for k in others if {k,anchor} != set(previous_recipe["parents"])]
                residual = a - truth[train]
                def potential(k):
                    shift = np.asarray(preds[k][train], float) - a
                    norm = float(shift @ shift)
                    if norm <= 0 or not np.isfinite(norm):
                        return 0.
                    reduction = -float(shift @ residual)
                    # Only interior mixtures can improve on both endpoints.
                    return reduction**2 / norm if 0 < reduction < norm else 0.
                others.sort(key=potential, reverse=True)
                entry["blend_candidates"] = others[:MAX_ROUNDS]
            for other in others[:MAX_ROUNDS]:
                b = np.asarray(preds[other][train],float)
                diff = a-b
                norm = float(diff@diff)
                if norm <= 0 or not np.isfinite(norm):
                    continue
                w = float((truth[train]-b)@diff/norm)
                if not 0 < w < 1:
                    continue
                err = float(np.sqrt(np.mean((blend_fields(a,b,w)-truth[train])**2)))
                spec = dict(operation="spatial.blend",parents=[anchor,other],weight=w)
                entry["rounds"].append(dict(**spec,rmse=err))
                if err < incumbent*(1-margin):
                    if repair and not _local_safe(
                            blend_fields(a,b,w), preds[base][train], truth[train], blocks[train], peak_limit):
                        entry["rounds"][-1]["rejected"] = "local_peak_or_rmse_failed"
                        continue
                    prefix = "local_repair" if repair else "leaf_blend"
                    best = f"{prefix}_{len(trials)}_{len(entry['rounds'])}"
                    if best in preds:
                        raise ValueError("Duplicate local graph identifier")
                    incumbent = err
                    recipes[best] = spec
                    preds[best] = Blend(preds[anchor],preds[other],w)
        # Validation can veto this frozen choice, never rank another graph.
        if repair:
            # Test only the frozen, development-ranked substitute. Compare it
            # with the original input, not a graph known to fail the peak guard.
            if best != base and safe(best, val) and improves(
                    preds[best][val], preds[base][val], val, entry):
                return choose(best, "verified_safe_substitute")
            return no_substitute("unverified_substitute")
        if best==global_id or incumbent >= loss*(1-margin):
            return keep_global("no_local_gain")
        if not improves(preds[best][val], preds[global_id][val], val, entry):
            return keep_global("local_validation_failed")
        return choose(best,"local_gain_verified")

    chosen = visit(tree,discovery,validation)
    comparison = {}
    # Screen both paths (tree and SliceLine) before sealed confirmation.
    # A large stable neighbour must not hide a supported leaf's regression.
    if peak_limit is not None:
        from .dynamic_regime_selection import _discovery_leaves
        output, _, _ = _policy_predictions(chosen, features, preds, validation)
        aggregate_risk = not _local_safe(output[validation], preds[base][validation],
                                         truth[validation], blocks[validation], peak_limit)
        risks = []
        validation_peak_groups = 0
        # Preserve traversal positions as distinct identities even for two
        # supplied leaves with the same display name.
        for index, (leaf, scope) in enumerate(_discovery_leaves(chosen, features, discovery | validation)):
            if leaf.candidate_id == base:
                continue
            train, val = discovery & scope, validation & scope
            reasons, evidence = [], {}
            if not supported(train) or not supported(val):
                if aggregate_risk:
                    reasons.append("insufficient_support")
            else:
                for phase, mask in (("development", train), ("validation", val)):
                    evidence[phase] = _local_risk(preds[leaf.candidate_id][mask], preds[base][mask],
                                                  truth[mask], blocks[mask], peak_limit)
                    if not evidence[phase]["safe"]:
                        reasons.append(phase)
                validation_peak_groups += int(evidence["validation"]["severe_blocks"] > 0)
            if reasons:
                at_risk.add(index)
                risks.append(dict(group=leaf.node_id, triggers=reasons, evidence=evidence))
        comparison.update(aggregate_risk=aggregate_risk, risk_groups=risks,
                          validation_peak_groups=validation_peak_groups)
        repair = bool(at_risk) and (substitute or allow_rollback)
        if repair:
            prior, trials = trials, []
            repaired = visit(chosen, discovery, validation)
            revised, _, _ = _policy_predictions(repaired, features, preds, validation)
            # A risky policy may have a better *average* than its replacement.
            # Require the same validation margin and block wins against the
            # original source for a safety override, plus non-inferior blocks
            # versus the risky policy. All independent delivery gates still run.
            candidate = revised[validation]
            baseline = preds[base][validation]
            better = improves(candidate, output[validation], validation, comparison)
            reference = {}
            baseline_gain = improves(candidate, baseline, validation, reference)
            risk = _local_risk(candidate, baseline, truth[validation], blocks[validation], peak_limit)
            safety = (validation_peak_groups > 0 and baseline_gain and
                      comparison["block_win_fraction"] >= win_fraction)
            repair = bool(risk["safe"] and (better or safety))
            comparison.update(baseline_comparison=reference, revised_risk=risk,
                              decision=("improved" if better else "safety_first") if repair else "rejected")
            if repair:
                chosen = repaired
            else:
                comparison["veto"] = "aggregate_risk" if not risk["safe"] else "insufficient_validation_gain"
                comparison["attempted_groups"] = [trials[i] for i in sorted(at_risk)]
                trials = prior
    selected = {entry["selected"] for entry in trials}
    recipes = {k:v for k,v in recipes.items() if k in selected}
    return chosen, dict(groups=trials,recipes=recipes,global_candidate=global_id,
                        maximum_rounds=MAX_ROUNDS, local_repair=repair, repair_comparison=comparison)
