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


def _local_safe(candidate, baseline, truth, blocks, limit):
    """Screen a leaf against the original source, using the same peak scale as review."""
    _, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids)
    def errors(values):
        squares = np.square(np.asarray(values, float) - truth)
        return np.sqrt(squares.mean()), np.sqrt(np.bincount(ids, weights=squares) / counts)
    ref, b = errors(baseline)
    overall, c = errors(candidate)
    return bool(overall <= ref and np.all(c - b <= limit * np.maximum(ref, b)))


def optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin, win_fraction,
             *, peak_limit=None):
    """Use discovery only to optimize. Veto each frozen choice once on other blocks."""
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

        def rollback(reason):
            if repair and (reason == "insufficient_group_support" or
                    not safe(global_id, train) or not safe(global_id, val)):
                entry.update(fallback=base, rollback=reason)
                return choose(base, "local_baseline_fallback")
            return choose(global_id, reason)

        if repair:
            previous = prior[len(trials)]
            if node.node_id not in at_risk:
                trials.append(previous)
                return node
            entry["replaces"] = previous["selected"]
        trials.append(entry)
        if not supported(train) or not supported(val):
            return rollback("insufficient_group_support")
        # Substitute the best complete graph for this group before fitting a blend.
        best, scores = _best_candidate_on_mask(preds,truth,train,original,baseline_id=base)
        entry["graph_rmse"] = {k:s["RMSE"] for k,s in scores.items()}
        # Rank replacements on discovery only. An unsafe graph may still
        # contribute to a blend if the resulting prediction passes the guard.
        if not safe(best, train):
            entry["screened_out"] = best
            ranked = sorted(original, key=lambda k: scores[k]["RMSE"])
            best = next(k for k in ranked if safe(k, train))
            entry["alternative"] = best
        incumbent = scores[best]["RMSE"]
        loss = scores[global_id]["RMSE"]
        entry["failures"] = int(np.count_nonzero(
            np.abs(preds[global_id][train]-truth[train]) > np.abs(preds[base][train]-truth[train])+1e-6))
        # Keep successful groups. For the others fit convex combinations of the
        # strongest graph with up to three alternative graph outputs.
        if ("screened_out" in entry or incumbent >= loss*(1-margin)) and incumbent > 0:
            anchor = best
            a = np.asarray(preds[anchor][train],float)
            others = sorted((k for k in original if k!=anchor),key=lambda k:scores[k]["RMSE"])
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
        if (repair and "screened_out" in entry and best != base
                and incumbent >= loss*(1-margin) and not safe(global_id, train)):
            # A stable alternative can trail an unsafe winner on average.
            # Freeze one discovery choice; validation only vetoes this choice.
            if best != entry["replaces"] and safe(best, val) and improves(
                    preds[best][val], preds[entry["replaces"]][val], val, entry):
                return choose(best, "verified_safe_substitute")
            return rollback("unverified_substitute")
        if best==global_id or incumbent >= loss*(1-margin):
            return rollback("no_local_gain")
        if not improves(preds[best][val], preds[global_id][val], val, entry):
            return rollback("local_validation_failed")
        if not safe(best, val):
            return rollback("local_peak_or_rmse_failed")
        if repair and best == base:
            return choose(base,"local_baseline_fallback")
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
        for leaf, scope in _discovery_leaves(chosen, features, discovery | validation):
            if leaf.candidate_id == base:
                continue
            train, val = discovery & scope, validation & scope
            reasons = []
            if not supported(train) or not supported(val):
                if aggregate_risk:
                    reasons.append("insufficient_support")
            else:
                for phase, mask in (("development", train), ("validation", val)):
                    if not _local_safe(preds[leaf.candidate_id][mask], preds[base][mask],
                                       truth[mask], blocks[mask], peak_limit):
                        reasons.append(phase)
            if reasons:
                at_risk.add(leaf.node_id)
                risks.append(dict(group=leaf.node_id, triggers=reasons))
        comparison.update(aggregate_risk=aggregate_risk, risk_groups=risks)
        repair = bool(at_risk)
        if repair:
            prior, trials = trials, []
            repaired = visit(chosen, discovery, validation)
            revised, _, _ = _policy_predictions(repaired, features, preds, validation)
            # Compare to the original mapping, not just to a weak baseline.
            # Only one mapping proceeds to pruning and sealed confirmation.
            repair = improves(revised[validation], output[validation], validation, comparison)
            # Never exchange a local improvement for a new severe regression.
            if repair and not aggregate_risk and not _local_safe(
                    revised[validation], preds[base][validation], truth[validation],
                    blocks[validation], peak_limit):
                repair = False
                comparison["veto"] = "new_aggregate_risk"
            if repair:
                chosen = repaired
            else:
                trials = prior
    selected = {entry["selected"] for entry in trials}
    recipes = {k:v for k,v in recipes.items() if k in selected}
    return chosen, dict(groups=trials,recipes=recipes,global_candidate=global_id,
                        maximum_rounds=MAX_ROUNDS, local_repair=repair, repair_comparison=comparison)
