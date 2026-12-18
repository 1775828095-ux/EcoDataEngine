"""Spatial development only. The caller owns the untouched confirmation and output contract."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from ecodata.algorithms.dynamic_regime_selection import (
    RegimeNode, assign_tree_candidates, build_observable_pair_frame, resolve_scale_budget,
    propose_honest_sklearn_tree, prune_honest_tree, _best_candidate_on_mask, _policy_predictions,
    audit_boundary_jumps,
)
from ecodata.algorithms.group_optimization import optimize
from ecodata.algorithms.spatial_fusion_task import blend_fields
from . import recipe_trials

BLOCK = 65536


def spatial_blocks(x, y):
    """Fixed equal-width tiles, also for polygon centroids. No synthetic clock."""
    def axis(values):
        values = np.asarray(values, float).ravel()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite cell centre")
        span = np.ptp(values)
        if not span:
            return np.zeros(values.size, dtype=int)
        return np.minimum(7, ((values-values.min())*8/span).astype(int))
    return 8*axis(y)+axis(x)


def _calendar(a, times):
    """Use the actual coordinate, never a frame number relative to a chunk."""
    if times is None:
        return {}
    import pandas as pd
    if a.ndim!=3 or np.asarray(times).dtype.kind!="M":
        raise ValueError("Temporal routing requires decoded time/lat/lon coordinates")
    stamps = pd.DatetimeIndex(times)
    if len(stamps)!=len(a) or stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError("Missing, duplicate or inconsistent routing timestamps")
    return dict(month=stamps.month.to_numpy(),hour=stamps.hour.to_numpy(),
                day_of_year=stamps.dayofyear.to_numpy())


def _features(a, b, x, y, index, calendar):
    extra = dict(easting=x.flat[index], northing=y.flat[index])
    if calendar:
        frames = index // (a.shape[-2]*a.shape[-1])
        extra.update({name:values[frames] for name,values in calendar.items()})
    return build_observable_pair_frame(a.flat[index], b.flat[index], extra=extra)


def fit(a, b, x, y, truth, selected, fields, *, base, incumbent, trials=None, seed=20261205, times=None):
    """Learn on disjoint development tiles. Never pass held labels to the proposer."""
    arrays = (a, b, x, y, truth, *fields.values())
    if any(v.shape != selected.shape for v in arrays) or selected.dtype != bool:
        raise ValueError("Spatial routing needs matching source and sample geometry")
    valid = selected & np.isfinite(a) & np.isfinite(b) & np.isfinite(truth)
    positions = np.flatnonzero(valid)
    blocks = spatial_blocks(x,y)[positions]
    report = dict(status="INSUFFICIENT_SUPPORT", development_cells=len(positions),
                  tiles=len(np.unique(blocks)), seed=seed)
    if report["tiles"] < 6 or len(positions)<32:
        return report
    # Nested bounded panel, stratified by position. No replacement or unseen labels.
    rng = np.random.default_rng(seed)
    if len(positions)>8192:
        sample = np.concatenate([rng.permutation(np.flatnonzero(blocks==tile))[:128]
                                 for tile in np.unique(blocks)])
        blocks, positions = blocks[sample], positions[sample]
    calendar = _calendar(a,times)
    report["calendar_features"] = list(calendar)
    features = _features(a,b,x,y,positions,calendar)
    labels = truth.flat[positions]
    preds = {k:v.flat[positions] for k,v in fields.items() if np.isfinite(v.flat[positions]).all()}
    if base not in preds or incumbent not in preds or len(preds)<2:
        return dict(report,status="INCOMPLETE_COMPARISON")
    train, check = next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=seed).split(features,groups=blocks))
    discovery = np.zeros(len(positions),bool)
    discovery[train] = True
    validation = ~discovery
    budget = resolve_scale_budget(len(labels),blocks)
    report.update(discovery_tiles=np.unique(blocks[train]).tolist(),
                  validation_tiles=np.unique(blocks[check]).tolist(), sample_size=len(labels))
    runner = trials(positions) if trials else None
    if runner:
        from .group_graph_trials import development_feedback
        report["feedback"] = development_feedback(features,preds,labels,base,train,budget,runner)
    winner,_ = _best_candidate_on_mask(preds,labels,discovery,list(preds),baseline_id=base)
    # A consistently superior uniform donor should not be perturbed just
    # because a small interpolation weight can fit its residual noise.
    if (runner is None or base=="single") and len(preds)==2 and winner==incumbent and base!=incumbent:
        change = np.abs(preds[winner][train]-labels[train])-np.abs(preds[base][train]-labels[train])
        if np.all(change <= 0) and np.any(change < 0):
            return dict(report,status="KEEP_UNIFORM",reason="uniform_dominates_control")
    tree = propose_honest_sklearn_tree(features,preds,labels,discovery,baseline_id=winner,
                                       budget=budget,seed=seed)
    feedback = report.get("feedback", {})
    if feedback.get("action")=="local_search":
        tree = RegimeNode(node_id="local",candidate_id=winner,condition=feedback["condition"],
            left=RegimeNode(node_id="left",candidate_id=winner),
            right=RegimeNode(node_id="right",candidate_id=winner))
    tree, local = optimize(tree,features,preds,labels,blocks,discovery,validation,
                           base,budget,.01,.5,graph_trials=runner)
    tree, pruned = prune_honest_tree(tree,features,preds,labels,blocks,validation,budget=budget)
    output, ids, leaves = _policy_predictions(tree,features,preds,validation)
    boundary = audit_boundary_jumps(features,output,leaves,preds[incumbent],validation)
    def rmse(v):
        return float(np.sqrt(np.mean((v[validation]-labels[validation])**2)))
    score = rmse(output)
    target = min(rmse(preds[base]),rmse(preds[incumbent]))
    report.update(group_optimization=local,pruned=pruned,boundary=boundary,
                  validation_rmse=score,comparison_rmse=target)
    if boundary["excessive"] or not np.isfinite(score) or score >= .99*target:
        return dict(report,status="KEEP_UNIFORM")
    return dict(report,status="FROZEN",tree=tree.model_dump(),branches=sorted(set(ids[validation])))


def deploy(policy, a, b, x, y, default, resolve, *, chunk=BLOCK, times=None):
    """Resolve approved branches by name. Use the same per-cell routing on every chunk."""
    if policy.get("status") != "FROZEN" or chunk < 1:
        raise ValueError("No frozen spatial policy or invalid chunk size")
    if any(v.shape != default.shape for v in (a,b,x,y)):
        raise ValueError("Spatial fields are not on one grid")
    calendar = _calendar(a,times)
    if list(calendar)!=policy.get("calendar_features",[]):
        raise ValueError("Deployment is missing the frozen calendar or has an incompatible time axis")
    out = np.array(default,dtype=float,copy=True)
    tree = RegimeNode(**policy["tree"])
    recipes = policy["group_optimization"]["recipes"]
    counts = {}
    def branch(key, ix):
        if key in recipes:
            spec = recipes[key]
            left,right = spec["parents"]
            return blend_fields(branch(left,ix),branch(right,ix),spec["weight"])
        return resolve(key,ix)
    for start in range(0,out.size,chunk):
        ix = np.arange(start,min(start+chunk,out.size))
        ix = ix[np.isfinite(a.flat[ix]) & np.isfinite(b.flat[ix])]
        if not len(ix):
            continue
        ids,_ = assign_tree_candidates(tree,_features(a,b,x,y,ix,calendar))
        for key in set(ids):
            loc = ix[ids==key]
            values = np.asarray(branch(key,loc))
            if values.shape!=loc.shape or not np.isfinite(values).all():
                raise ValueError("Invalid frozen spatial branch")
            out.flat[loc] = values
            counts[key] = counts.get(key,0)+len(loc)
    counts["outside_support"] = out.size-sum(counts.values())
    return out, counts


def confirm(policy, x, y, truth, held, output, baseline, variable, unit):
    """One sealed applicability audit. A failure cannot trigger another fit."""
    if not held.any() or not np.isfinite(truth[held]).all():
        policy["audit"] = dict(status="pending", reason="missing sealed references")
        return False
    pos = np.flatnonzero(held)
    blocks = spatial_blocks(x,y)[pos]
    tiles = np.unique(blocks)
    def check(i):
        ix = pos[blocks==tiles[i]]
        ref = baseline.flat[ix]
        return str(tiles[i]), *recipe_trials.score(output.flat[ix],ref,truth.flat[ix],
            "sealed_spatial_review",retained=ref,request=dict(variable=variable,unit=unit))
    result = recipe_trials.audit(len(tiles),"spatial_tile",check,seed=policy["seed"])
    policy["audit"] = result["acceptance_sampling"]
    return result["status"]=="checked"
