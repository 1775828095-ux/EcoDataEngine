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


def optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin, win_fraction, *, graph_trials=None):
    """Use discovery only to optimize. Veto each frozen choice once on other blocks."""
    from .dynamic_regime_selection import evaluate_condition, _best_candidate_on_mask
    original = list(preds)
    global_id, _ = _best_candidate_on_mask(preds, truth, discovery, original, baseline_id=base)
    recipes, trials = {}, []

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples and
                np.unique(blocks[mask]).size >= budget.min_independent_units)

    def visit(node, train, val):
        if node.condition is not None:
            left = evaluate_condition(features,node.condition)
            return node.model_copy(update=dict(
                left=visit(node.left, train & left, val & left),
                right=visit(node.right, train & ~left, val & ~left)))
        entry = dict(group=node.node_id, discovery=int(train.sum()), validation=int(val.sum()),
                     fallback=global_id, rounds=[], initial=node.candidate_id)
        trials.append(entry)

        def choose(key, reason):
            entry.update(selected=key, reason=reason)
            return node.model_copy(update=dict(candidate_id=key, reason=reason))

        if not supported(train) or not supported(val):
            return choose(global_id, "insufficient_group_support")
        # Substitute the best complete graph for this group before fitting a blend.
        best, scores = _best_candidate_on_mask(preds,truth,train,original,baseline_id=base)
        entry["graph_rmse"] = {k:s["RMSE"] for k,s in scores.items()}
        incumbent = scores[best]["RMSE"]
        loss = scores[global_id]["RMSE"]
        candidate, control, obs = preds[global_id][train], preds[base][train], truth[train]
        compare = getattr(graph_trials,"regression_mask",None)
        bad = (compare(candidate,control,obs) if compare else
               np.abs(candidate-obs) > np.abs(control-obs)+1e-6)
        entry["failures"] = int(np.count_nonzero(bad))
        focus = getattr(graph_trials,"focus_mask",None)
        # Leave a reliably beneficial complement unchanged. A narrower
        # subgroup that also regresses is still eligible for repair.
        if (focus is not None and not np.any(train & focus) and not bad.any()
                and loss < scores[base]["RMSE"]*(1-margin) and best==global_id):
            entry["protected"] = True
            return choose(global_id,"retained_supported_control_gain")
        # New graphs see only development losses. Never select an alternative
        # after observing this group's validation score.
        if graph_trials is not None and incumbent >= loss*(1-margin) and incumbent > 0:
            extra = graph_trials(entry,features,train,truth,original,budget)
            preds.update(extra)
            if extra:
                best,scores = _best_candidate_on_mask(preds,truth,train,original+list(extra),baseline_id=base)
                incumbent = scores[best]["RMSE"]
        # Keep successful groups. For the others fit convex combinations of the
        # strongest graph with up to three alternative graph outputs.
        if incumbent >= loss*(1-margin) and incumbent > 0:
            anchor = best
            a = np.asarray(preds[anchor][train],float)
            others = sorted((k for k in scores if k!=anchor),key=lambda k:scores[k]["RMSE"])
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
                    best = f"leaf_blend_{len(trials)}_{len(entry['rounds'])}"
                    if best in preds:
                        raise ValueError("Duplicate local graph identifier")
                    incumbent = err
                    recipes[best] = spec
                    preds[best] = Blend(preds[anchor],preds[other],w)
        if best==global_id or incumbent >= loss*(1-margin):
            return choose(global_id,"no_local_gain")
        ref = truth[val]
        previous = (preds[global_id][val]-ref)**2
        try:
            candidate = (preds[best][val]-ref)**2
        except (ValueError,KeyError,RuntimeError,OSError) as exc:
            entry["validation_error"] = str(exc)[:200]
            return choose(global_id,"invalid_validation_output")
        _, ids = np.unique(blocks[val],return_inverse=True)
        wins = np.mean(np.bincount(ids,weights=candidate)<=np.bincount(ids,weights=previous))
        old, new = float(np.sqrt(previous.mean())),float(np.sqrt(candidate.mean()))
        entry.update(validation_rmse=new, comparator_rmse=old, block_win_fraction=float(wins))
        if not np.isfinite(new) or new >= old*(1-margin) or wins < win_fraction:
            return choose(global_id,"local_validation_failed")
        return choose(best,"local_gain_verified")

    chosen = visit(tree,discovery,validation)
    selected = {entry["selected"] for entry in trials}
    recipes = {k:v for k,v in recipes.items() if k in selected}
    return chosen, dict(groups=trials,recipes=recipes,global_candidate=global_id,
                        maximum_rounds=MAX_ROUNDS)
