"""Honest dynamic regime partitioning and 3-way sealed confirmation benchmark.

Implements the joint DeepSeek + open-source regime selection design:
1. Observable-only predicates: split conditions may reference only
   deployment-time observable features, never errors, residuals, targets, or
   withheld reference labels.
2. Scale-aware budgets with strict block independence: statistical support and
   pruning count independent spatial/temporal units (blocks), not raw pixel
   counts, separating discovery, honest validation (Athey & Imbens, 2016), and
   sealed confirmation splits.
3. Three-way sealed confirmation comparison under equal budgets:
   ``global_best`` vs ``fixed_stratum`` vs pruned ``dynamic_regime``, plus
   boundary discontinuity auditing and exposed-holdout guard.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
import re
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor

from .group_racing import sample_group


VERSION = "dynamic_regime_selection_v1_honest_tree"

FORBIDDEN_FEATURE_NAMES = frozenset({
    "observation",
    "observations",
    "obs",
    "truth",
    "true_value",
    "y_true",
    "target",
    "reference",
    "ref",
    "error",
    "abs_error",
    "squared_error",
    "residual",
    "residuals",
    "rmse",
    "mae",
    "bias",
    "loss",
    "holdout",
    "confirmation",
})

_FORBIDDEN_TOKEN_RE = re.compile(
    r"(^|_)(obs|observation|observations|truth|target|reference|error|residual|residuals|rmse|mae|bias|loss|holdout|confirmation)($|_)",
    re.IGNORECASE,
)

SUPPORTED_OPS = ("<=", "<", ">=", ">", "in", "not_in")

SCALE_TIERS: dict[str, dict[str, Any]] = {
    "small": {
        "scale_tier": "small",
        "trial_budget": 4,
        "min_independent_units": 2,
        "min_leaf_samples": 6,
        "max_depth": 2,
    },
    "medium": {
        "scale_tier": "medium",
        "trial_budget": 8,
        "min_independent_units": 3,
        "min_leaf_samples": 24,
        "max_depth": 3,
    },
    "large": {
        "scale_tier": "large",
        "trial_budget": 16,
        "min_independent_units": 4,
        "min_leaf_samples": 96,
        "max_depth": 3,
    },
}


class UnobservableConditionError(ValueError):
    """Raised when a partition rule references non-deployment targets or errors."""


class RegimeCondition(BaseModel):
    """Deployment-time computable predicate on one observable feature."""

    model_config = ConfigDict(extra="forbid")

    feature: str
    op: Literal["<=", "<", ">=", ">", "in", "not_in"]
    threshold: float | list[str | int | float]


class RegimeNode(BaseModel):
    """Recursive binary partition node or leaf policy assignment."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    condition: RegimeCondition | None = None
    left: "RegimeNode | None" = None
    right: "RegimeNode | None" = None
    candidate_id: str | None = None
    reason: str = ""


RegimeNode.model_rebuild()


class SplitBudget(BaseModel):
    """Scale-aware sampling/trial budget gated strictly by independent units."""

    model_config = ConfigDict(extra="forbid")

    scale_tier: Literal["small", "medium", "large"]
    total_records: int
    unique_independent_units: int
    trial_budget: int
    min_independent_units: int
    min_leaf_samples: int
    max_depth: int


def resolve_scale_budget(
    total_records: int,
    block_ids: Sequence[Any] | np.ndarray,
    *,
    scale_tier: str | None = None,
) -> SplitBudget:
    """Choose trial budgets by data volume while gating inference by independent blocks."""
    n = int(total_records)
    if scale_tier is None:
        if n < 500:
            tier = "small"
        elif n < 50_000:
            tier = "medium"
        else:
            tier = "large"
    else:
        if scale_tier not in SCALE_TIERS:
            raise ValueError(f"Unknown data scale tier: {scale_tier}")
        tier = scale_tier
    cfg = SCALE_TIERS[tier]
    unique_blocks = int(len(np.unique(np.asarray(block_ids, dtype=object))))
    return SplitBudget(
        scale_tier=tier,
        total_records=n,
        unique_independent_units=unique_blocks,
        trial_budget=cfg["trial_budget"],
        min_independent_units=cfg["min_independent_units"],
        min_leaf_samples=cfg["min_leaf_samples"],
        max_depth=cfg["max_depth"],
    )


def validate_observable_feature(
    feature: str,
    observable_features: Sequence[str] | None = None,
) -> None:
    """Enforce Rule 1: reject target, error, residual, or non-declared features."""
    if not isinstance(feature, str) or not feature.strip():
        raise UnobservableConditionError("Partition condition requires a non-empty feature name")
    lowered = feature.strip().casefold()
    if lowered in FORBIDDEN_FEATURE_NAMES or _FORBIDDEN_TOKEN_RE.search(lowered):
        raise UnobservableConditionError(
            f"Forbidden unobservable condition feature '{feature}': cannot split on truth, observation, error, or holdout"
        )
    if observable_features is not None and feature not in observable_features:
        raise UnobservableConditionError(
            f"Feature '{feature}' is not in declared deployment-observable features {list(observable_features)}"
        )


def validate_regime_tree(
    node: RegimeNode,
    *,
    observable_features: Sequence[str] | None = None,
    candidate_ids: Sequence[str] | None = None,
    max_depth: int = 4,
    _depth: int = 0,
) -> RegimeNode:
    """Validate structure, depth, candidate whitelist, and deployment observability."""
    if _depth > max_depth:
        raise ValueError(f"Regime tree depth {_depth} exceeds budget max_depth={max_depth}")
    if node.condition is None:
        if node.left is not None or node.right is not None:
            raise ValueError(f"Leaf node '{node.node_id}' cannot have children")
        if node.candidate_id is not None and candidate_ids is not None and node.candidate_id not in candidate_ids:
            raise ValueError(f"Unknown candidate '{node.candidate_id}' at leaf '{node.node_id}'")
        return node
    if node.left is None or node.right is None:
        raise ValueError(f"Split node '{node.node_id}' must provide both 'left' and 'right' children")
    validate_observable_feature(node.condition.feature, observable_features)
    op = node.condition.op
    thresh = node.condition.threshold
    if op in {"<=", "<", ">=", ">"}:
        if isinstance(thresh, (bool, list)) or not math.isfinite(float(thresh)):
            raise ValueError(f"Numeric threshold required for op '{op}' on feature '{node.condition.feature}'")
    elif not isinstance(thresh, list) or not thresh:
        raise ValueError(f"Non-empty value list required for op '{op}' on feature '{node.condition.feature}'")
    validate_regime_tree(
        node.left,
        observable_features=observable_features,
        candidate_ids=candidate_ids,
        max_depth=max_depth,
        _depth=_depth + 1,
    )
    validate_regime_tree(
        node.right,
        observable_features=observable_features,
        candidate_ids=candidate_ids,
        max_depth=max_depth,
        _depth=_depth + 1,
    )
    return node


def rules_to_tree(
    rules: Sequence[dict[str, Any]],
    *,
    default_candidate: str | None = None,
    observable_features: Sequence[str] | None = None,
    candidate_ids: Sequence[str] | None = None,
    max_depth: int = 4,
) -> RegimeNode:
    """Convert ordered flat regime rules into a right-leaning decision tree."""
    if not rules:
        return RegimeNode(node_id="root", candidate_id=default_candidate, reason="global_default")
    if len(rules) > max_depth:
        rules = list(rules[:max_depth])

    def build(idx: int) -> RegimeNode:
        if idx >= len(rules):
            return RegimeNode(
                node_id=f"leaf_default_{idx}",
                candidate_id=default_candidate,
                reason="fallback_regime",
            )
        rule = rules[idx]
        when = rule.get("when") or rule
        cond = RegimeCondition(
            feature=str(when["feature"]),
            op=when["op"],
            threshold=when["threshold"],
        )
        left = RegimeNode(
            node_id=f"leaf_{rule.get('name', idx)}",
            candidate_id=rule.get("candidate_id") or rule.get("candidate") or default_candidate,
            reason=str(rule.get("reason", ""))[:300],
        )
        return RegimeNode(
            node_id=f"split_{idx}",
            condition=cond,
            left=left,
            right=build(idx + 1),
            candidate_id=default_candidate,
            reason=str(rule.get("reason", ""))[:300],
        )

    return validate_regime_tree(
        build(0),
        observable_features=observable_features,
        candidate_ids=candidate_ids,
        max_depth=max_depth,
    )


def evaluate_condition(X_obs: pd.DataFrame, cond: RegimeCondition) -> np.ndarray:
    """Evaluate one observable predicate row-wise without touching targets."""
    values = X_obs[cond.feature]
    if cond.op == "<=":
        return (values.to_numpy(dtype=float) <= float(cond.threshold))
    if cond.op == "<":
        return (values.to_numpy(dtype=float) < float(cond.threshold))
    if cond.op == ">=":
        return (values.to_numpy(dtype=float) >= float(cond.threshold))
    if cond.op == ">":
        return (values.to_numpy(dtype=float) > float(cond.threshold))
    if cond.op == "in":
        return values.isin(list(cond.threshold)).to_numpy(dtype=bool)
    if cond.op == "not_in":
        return (~values.isin(list(cond.threshold))).to_numpy(dtype=bool)
    raise ValueError(f"Unsupported operator: {cond.op}")


def assign_tree_candidates(
    tree: RegimeNode,
    X_obs: pd.DataFrame,
    *,
    mask: np.ndarray | None = None,
    use_leaf_paths: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidates and display labels or unique routes for continuity checks."""
    n = len(X_obs)
    active = np.ones(n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    cands = np.empty(n, dtype=object)
    leaves = np.empty(n, dtype=object)

    def walk(node: RegimeNode, sub_mask: np.ndarray, path: str) -> None:
        if not np.any(sub_mask):
            return
        if node.condition is None:
            cands[sub_mask] = node.candidate_id
            leaves[sub_mask] = path if use_leaf_paths else node.node_id
            return
        go_left = evaluate_condition(X_obs, node.condition)
        walk(node.left, sub_mask & go_left, path + "L")
        walk(node.right, sub_mask & (~go_left), path + "R")

    walk(tree, active, "root")
    return cands, leaves


def split_honest_blocks(
    block_ids: Sequence[Any] | np.ndarray,
    *,
    discovery_fraction: float = 0.4,
    validation_fraction: float = 0.3,
    confirmation_fraction: float = 0.3,
    seed: int = 20261205,
    confirmation_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Disjoint 3-way split strictly by independent block_ids (Athey & Imbens, 2016)."""
    blocks = np.asarray(block_ids, dtype=object)
    n = len(blocks)
    if n == 0:
        raise ValueError("Cannot split empty dataset")
    if confirmation_mask is not None:
        confirm = np.asarray(confirmation_mask, dtype=bool)
        if confirm.shape != (n,):
            raise ValueError("confirmation_mask shape mismatch")
        if not np.any(confirm) or np.all(confirm):
            raise ValueError("Both non-confirmation and confirmation partitions must be non-empty")
        train_blocks = set(blocks[~confirm].tolist())
        conf_blocks = set(blocks[confirm].tolist())
        if train_blocks & conf_blocks:
            raise ValueError("Independent blocks overlap between training and confirmation splits")
        non_confirm_idx = np.flatnonzero(~confirm)
        rel_val = validation_fraction / max(1e-9, discovery_fraction + validation_fraction)
        gss = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=int(seed))
        disc_rel, val_rel = next(gss.split(non_confirm_idx, groups=blocks[non_confirm_idx]))
        disc_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        disc_mask[non_confirm_idx[disc_rel]] = True
        val_mask[non_confirm_idx[val_rel]] = True
        conf_mask = confirm
    else:
        unique_blocks = np.unique(blocks)
        if len(unique_blocks) < 3:
            raise ValueError(
                f"Honest 3-way split requires at least 3 independent blocks; found {len(unique_blocks)}"
            )
        all_idx = np.arange(n)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=float(confirmation_fraction), random_state=int(seed))
        train_idx, conf_idx = next(gss1.split(all_idx, groups=blocks))
        rel_val = validation_fraction / max(1e-9, discovery_fraction + validation_fraction)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=float(rel_val), random_state=int(seed) + 1)
        disc_rel, val_rel = next(gss2.split(train_idx, groups=blocks[train_idx]))
        disc_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        conf_mask = np.zeros(n, dtype=bool)
        disc_mask[train_idx[disc_rel]] = True
        val_mask[train_idx[val_rel]] = True
        conf_mask[conf_idx] = True

    for a, b, name in (
        (disc_mask, val_mask, "discovery/honest_validation"),
        (disc_mask, conf_mask, "discovery/confirmation"),
        (val_mask, conf_mask, "honest_validation/confirmation"),
    ):
        overlap = set(blocks[a].tolist()) & set(blocks[b].tolist())
        if overlap:
            raise ValueError(f"Independent blocks leaked across {name}: {sorted(overlap)[:5]}")

    conf_indices = np.flatnonzero(conf_mask).tolist()
    conf_blocks = sorted(set(str(x) for x in blocks[conf_mask].tolist()))
    conf_fingerprint = sha256(
        json.dumps({"blocks": conf_blocks, "indices": conf_indices}, sort_keys=True).encode()
    ).hexdigest()
    return {
        "discovery": disc_mask,
        "honest_validation": val_mask,
        "confirmation": conf_mask,
        "block_counts": {
            "discovery": int(len(np.unique(blocks[disc_mask]))),
            "honest_validation": int(len(np.unique(blocks[val_mask]))),
            "confirmation": int(len(conf_blocks)),
        },
        "confirmation_fingerprint": conf_fingerprint,
    }


def _metrics_from_errors(pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    sub_p = np.asarray(pred[mask], dtype=float)
    sub_y = np.asarray(y_true[mask], dtype=float)
    valid = np.isfinite(sub_p) & np.isfinite(sub_y)
    if not np.any(valid):
        return {"count": 0, "RMSE": float("inf"), "MAE": float("inf"), "Bias": float("nan")}
    diff = sub_p[valid] - sub_y[valid]
    return {
        "count": int(valid.sum()),
        "RMSE": float(np.sqrt(np.mean(diff ** 2))),
        "MAE": float(np.mean(np.abs(diff))),
        "Bias": float(np.mean(diff)),
    }


def _best_candidate_on_mask(
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    mask: np.ndarray,
    candidate_order: Sequence[str],
    *,
    baseline_id: str | None = None,
    tie_tolerance: float = 1e-6,
) -> tuple[str, dict[str, dict[str, Any]]]:
    scores = {cid: _metrics_from_errors(predictions[cid], y_true, mask) for cid in candidate_order}
    best_id = min(candidate_order, key=lambda cid: (scores[cid]["RMSE"], candidate_order.index(cid)))
    if baseline_id is not None and baseline_id in scores:
        if scores[baseline_id]["RMSE"] - scores[best_id]["RMSE"] <= tie_tolerance:
            best_id = baseline_id
    return best_id, scores


def propose_honest_sklearn_tree(
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    discovery_mask: np.ndarray,
    *,
    observable_features: Sequence[str] | None = None,
    baseline_id: str | None = None,
    budget: SplitBudget,
    seed: int = 20261205,
) -> RegimeNode:
    """Fit a shallow scikit-learn DecisionTreeRegressor on discovery gain only.

    Each output is a candidate's paired advantage against the baseline.
    Taking the best loss first hides switches between two equally good
    specialists. Bounded contrasts are used only for proposing partitions.
    Candidate ranking and all acceptance checks keep the original losses.
    Extracted splits are pure deployment-observable predicates.
    """
    cols = list(observable_features) if observable_features is not None else list(X_obs.columns)
    for col in cols:
        validate_observable_feature(col, cols)
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(X_obs[c])]
    candidate_order = list(predictions.keys())
    base = baseline_id or candidate_order[0]
    if not numeric_cols or len(candidate_order) < 2:
        return RegimeNode(node_id="sk_root", candidate_id=base, reason="sklearn_single_regime")

    idx = np.flatnonzero(discovery_mask)
    x_disc = X_obs.iloc[idx][numeric_cols].to_numpy(dtype=float)
    y_disc = np.asarray(y_true[idx], dtype=float)
    base_err = (np.asarray(predictions[base][idx], dtype=float) - y_disc) ** 2
    alt_errs = np.stack(
        [(np.asarray(predictions[cid][idx], dtype=float) - y_disc) ** 2 for cid in candidate_order if cid != base],
        axis=1,
    )
    scale = base_err[:, None] + alt_errs
    gain = np.divide(base_err[:, None] - alt_errs, scale,
                     out=np.zeros_like(alt_errs), where=scale > 0)
    finite = np.all(np.isfinite(gain) & np.isfinite(scale), axis=1) & np.all(np.isfinite(x_disc), axis=1)
    if finite.sum() < max(4, budget.min_leaf_samples * 2):
        best, _ = _best_candidate_on_mask(predictions, y_true, discovery_mask, candidate_order, baseline_id=base)
        return RegimeNode(node_id="sk_root", candidate_id=best, reason="sklearn_insufficient_discovery_points")

    regressor = DecisionTreeRegressor(
        max_depth=budget.max_depth,
        min_samples_leaf=max(2, budget.min_leaf_samples),
        random_state=int(seed),
    )
    regressor.fit(x_disc[finite], gain[finite])
    tree_ = regressor.tree_

    def to_node(node_idx: int, sub_mask: np.ndarray) -> RegimeNode:
        parent_best, _ = _best_candidate_on_mask(predictions, y_true, sub_mask, candidate_order, baseline_id=base)
        feat_idx = int(tree_.feature[node_idx])
        if feat_idx < 0 or tree_.children_left[node_idx] == tree_.children_right[node_idx]:
            return RegimeNode(
                node_id=f"sk_leaf_{node_idx}",
                candidate_id=parent_best,
                reason="sklearn_discovery_leaf_winner",
            )
        feat_name = numeric_cols[feat_idx]
        thresh = float(tree_.threshold[node_idx])
        go_left = X_obs[feat_name].to_numpy(dtype=float) <= thresh
        return RegimeNode(
            node_id=f"sk_split_{node_idx}",
            condition=RegimeCondition(feature=feat_name, op="<=", threshold=thresh),
            left=to_node(int(tree_.children_left[node_idx]), sub_mask & go_left),
            right=to_node(int(tree_.children_right[node_idx]), sub_mask & (~go_left)),
            candidate_id=parent_best,
            reason=f"sklearn_gain_split({feat_name}<={thresh:.4g})",
        )

    return validate_regime_tree(
        to_node(0, discovery_mask),
        observable_features=cols,
        candidate_ids=candidate_order,
        max_depth=budget.max_depth,
    )


def fit_discovery_leaf_candidates(
    tree: RegimeNode,
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    discovery_mask: np.ndarray,
    candidate_order: Sequence[str],
    *,
    baseline_id: str | None = None,
    respect_explicit_leaves: bool = False,
) -> RegimeNode:
    """Assign each node/leaf's candidate strictly using discovery samples."""
    base = baseline_id or candidate_order[0]

    def fit(node: RegimeNode, mask: np.ndarray) -> RegimeNode:
        parent_best, _ = _best_candidate_on_mask(predictions, y_true, mask, candidate_order, baseline_id=base)
        if node.condition is None:
            chosen = node.candidate_id if (respect_explicit_leaves and node.candidate_id in predictions) else parent_best
            return RegimeNode(node_id=node.node_id, candidate_id=chosen, reason=node.reason)
        go_left = evaluate_condition(X_obs, node.condition)
        return RegimeNode(
            node_id=node.node_id,
            condition=node.condition,
            left=fit(node.left, mask & go_left),
            right=fit(node.right, mask & (~go_left)),
            candidate_id=parent_best,
            reason=node.reason,
        )

    return fit(tree, discovery_mask)


def audit_boundary_jumps(
    X_obs: pd.DataFrame,
    policy_preds: np.ndarray,
    leaf_labels: np.ndarray,
    baseline_preds: np.ndarray,
    mask: np.ndarray,
    *,
    max_boundary_jump_ratio: float = 2.0,
) -> dict[str, Any]:
    """Check whether regime switching introduces sharp boundary discontinuities."""
    idx = np.flatnonzero(mask)
    if len(idx) < 4 or len(set(leaf_labels[idx].tolist())) < 2:
        return {
            "status": "NO_BOUNDARY",
            "straddling_pairs": 0,
            "policy_jump_p95": 0.0,
            "baseline_jump_p95": 0.0,
            "jump_ratio": 1.0,
            "excessive": False,
        }
    num_cols = [c for c in X_obs.columns if pd.api.types.is_numeric_dtype(X_obs[c])]
    if not num_cols:
        return {
            "status": "NO_NUMERIC_COORDINATES",
            "straddling_pairs": 0,
            "policy_jump_p95": 0.0,
            "baseline_jump_p95": 0.0,
            "jump_ratio": 1.0,
            "excessive": False,
        }
    coords = X_obs.iloc[idx][num_cols].to_numpy(dtype=float)
    finite = np.all(np.isfinite(coords), axis=1) & np.isfinite(policy_preds[idx]) & np.isfinite(baseline_preds[idx])
    if finite.sum() < 4:
        return {
            "status": "INSUFFICIENT_FINITE",
            "straddling_pairs": 0,
            "policy_jump_p95": 0.0,
            "baseline_jump_p95": 0.0,
            "jump_ratio": 1.0,
            "excessive": False,
        }
    sub_idx = idx[finite]
    coords = coords[finite]
    std = np.std(coords, axis=0)
    std[std == 0] = 1.0
    norm_coords = (coords - np.mean(coords, axis=0)) / std
    k = min(4, len(sub_idx))
    nn = NearestNeighbors(n_neighbors=k).fit(norm_coords)
    _, nbrs = nn.kneighbors(norm_coords)
    pol_jumps, base_jumps = [], []
    sub_leaves = leaf_labels[sub_idx]
    for pos in range(len(sub_idx)):
        for npos in nbrs[pos, 1:]:
            if sub_leaves[pos] != sub_leaves[npos]:
                pol_jumps.append(abs(float(policy_preds[sub_idx[pos]] - policy_preds[sub_idx[npos]])))
                base_jumps.append(abs(float(baseline_preds[sub_idx[pos]] - baseline_preds[sub_idx[npos]])))
    if not pol_jumps:
        return {
            "status": "NO_CROSS_BOUNDARY_NEIGHBORS",
            "straddling_pairs": 0,
            "policy_jump_p95": 0.0,
            "baseline_jump_p95": 0.0,
            "jump_ratio": 1.0,
            "excessive": False,
        }
    pol_p95 = float(np.percentile(pol_jumps, 95))
    base_p95 = float(np.percentile(base_jumps, 95))
    scale = max(1e-6, base_p95, float(np.std(baseline_preds[sub_idx])) * 0.25)
    ratio = pol_p95 / scale
    excessive = bool(pol_p95 > scale * max_boundary_jump_ratio)
    return {
        "status": "EXCESSIVE_JUMP" if excessive else "SMOOTH",
        "straddling_pairs": int(len(pol_jumps)),
        "policy_jump_p95": pol_p95,
        "baseline_jump_p95": base_p95,
        "jump_ratio": float(ratio),
        "excessive": excessive,
    }


def _policy_predictions(
    tree: RegimeNode,
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Different branches can have the same user-supplied display name.
    cands, leaves = assign_tree_candidates(tree, X_obs, mask=mask, use_leaf_paths=True)
    out = np.full(len(X_obs), np.nan, dtype=float)
    for cid in set(cands[mask]):
        if cid is not None and cid in predictions:
            use = mask & (cands==cid)
            out[use] = predictions[cid][use]
    return out, cands, leaves


def prune_honest_tree(
    tree: RegimeNode,
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    block_ids: Sequence[Any] | np.ndarray,
    validation_mask: np.ndarray,
    *,
    budget: SplitBudget,
    min_relative_gain: float = 0.01,
    min_block_win_fraction: float = 0.5,
    max_boundary_jump_ratio: float = 2.0,
    prune_on_boundary_jump: bool = True,
    rollback_base: str | None = None,
    protect_station_groups: bool = False,
    rain_local_search=None,
    discovery_mask: np.ndarray | None = None,
    discovery_probes: np.ndarray | None = None,
    local_peak_limit: float | None = None,
    original_partition: RegimeNode | None = None,
) -> tuple[RegimeNode, list[dict[str, Any]]]:
    """Bottom-up Athey & Imbens (2016) honest pruning on disjoint validation blocks."""
    blocks = np.asarray(block_ids, dtype=object)
    pruned_log: list[dict[str, Any]] = []
    discovery = np.zeros_like(validation_mask) if discovery_mask is None else discovery_mask
    probes = np.zeros_like(validation_mask) if discovery_probes is None else discovery_probes & ~discovery
    if ((discovery | probes) & validation_mask).any():
        raise ValueError("Discovery and validation rows must be disjoint when pruning")

    def has_rollback(node):
        if node.condition is None:
            return node.reason == "local_baseline_fallback"
        return has_rollback(node.left) or has_rollback(node.right)

    def has_repair(node):
        if node.condition is None:
            return node.reason in {"local_baseline_fallback", "verified_safe_substitute", "pooled_station_review"}
        return has_repair(node.left) or has_repair(node.right)

    def distinct_leaf_candidates(node: RegimeNode) -> set[str | None]:
        if node.condition is None:
            return {node.candidate_id}
        return distinct_leaf_candidates(node.left) | distinct_leaf_candidates(node.right)

    def safe_substitute(original, children, scope, detail):
        """Extension to another region needs evidence there, before confirmation."""
        from .group_optimization import _improves, _local_risk
        from .uniform_routing import PEAK_LIMIT

        keys = sorted({leaf.candidate_id for child in children
                       for leaf, _ in _discovery_leaves(child, X_obs, scope)
                       if leaf.reason == "verified_safe_substitute"
                       and leaf.candidate_id != rollback_base and leaf.candidate_id in predictions})
        if not keys:
            return None
        limit = PEAK_LIMIT if local_peak_limit is None else local_peak_limit
        baseline = predictions[rollback_base]
        fit, check = scope & discovery, scope & validation_mask
        # Without a development panel, use a fixed deterministic priority.
        # This only proposes a leaf; the final root review is still mandatory.
        key = keys[0]
        if discovery_mask is not None:
            key, _ = _best_candidate_on_mask(predictions, y_true, fit, keys)
        detail["candidate"] = key
        values = predictions[key]
        # Verify the *original* regions, not just the surviving leaves after
        # merges. A safe average may conceal an unsafe change in a quiet region.
        panels = [("validation", check)]
        if discovery_mask is not None:
            panels.insert(0, ("development", fit))
        for name, panel in panels:
            for leaf, region in _discovery_leaves(original, X_obs, panel):
                if (region.sum() < budget.min_leaf_samples
                        or np.unique(blocks[region]).size < budget.min_independent_units):
                    detail.update(veto="insufficient_support", phase=name, region=leaf.node_id)
                    return None
                risk = _local_risk(values[region], baseline[region], y_true[region], blocks[region],
                                   limit, rain_local_search=rain_local_search)
                if not risk["safe"]:
                    detail.update(veto="regional_risk", phase=name, region=leaf.node_id)
                    return None
            if discovery_mask is not None:
                gain = {}
                if not _improves(values[panel], baseline[panel], y_true[panel], blocks[panel],
                                 min_relative_gain, min_block_win_fraction, gain):
                    detail.update(veto="insufficient_gain", phase=name)
                    return None
            elif _metrics_from_errors(values, y_true, panel)["RMSE"] >= _metrics_from_errors(
                    baseline, y_true, panel)["RMSE"]:
                detail.update(veto="no_net_gain", phase=name)
                return None
        # Probes may veto, but cannot supply missing support or change ranking.
        if (scope & probes).any():
            for leaf, region in _discovery_leaves(original, X_obs, fit | (scope & probes)):
                if region.any() and not _local_risk(values[region], baseline[region], y_true[region],
                                                   blocks[region], limit, rain_local_search=rain_local_search)["safe"]:
                    detail.update(veto="probe_risk", region=leaf.node_id)
                    return None
        return key

    def prune_node(node: RegimeNode, partition: RegimeNode, scope: np.ndarray) -> RegimeNode:
        if node.condition is None:
            return node
        mask = scope & validation_mask
        go_left = evaluate_condition(X_obs, node.condition)
        left_pruned = prune_node(node.left, partition.left, scope & go_left)
        right_pruned = prune_node(node.right, partition.right, scope & (~go_left))

        parent_id = node.candidate_id or next(iter(distinct_leaf_candidates(left_pruned)))
        repaired = rollback_base is not None and (has_repair(left_pruned) or has_repair(right_pruned))
        if repaired:
            parent_id = rollback_base
        if parent_id not in predictions:
            parent_id = next(iter(predictions))

        def collapse(why: str, details: dict[str, Any] | None = None) -> RegimeNode:
            pruned_log.append({"node_id": node.node_id, "reason": why, "details": details or {}})
            # Keep a real veto visible at every ancestor. Do not rank a
            # different predictor on validation when the first one fails.
            if repaired:
                if not (has_rollback(left_pruned) or has_rollback(right_pruned)):
                    audit = {}
                    selected = safe_substitute(partition, (left_pruned, right_pruned), scope, audit)
                    if audit:
                        pruned_log[-1]["details"]["substitute_review"] = audit
                    if selected is not None:
                        return RegimeNode(node_id=node.node_id, candidate_id=selected,
                                          reason="verified_safe_substitute")
                return RegimeNode(node_id=node.node_id, candidate_id=rollback_base, reason="local_baseline_fallback")
            return RegimeNode(
                node_id=node.node_id,
                candidate_id=parent_id,
                reason=f"pruned_to_parent({why})",
            )

        left_mask = mask & go_left
        right_mask = mask & (~go_left)
        left_blocks = int(len(np.unique(blocks[left_mask]))) if np.any(left_mask) else 0
        right_blocks = int(len(np.unique(blocks[right_mask]))) if np.any(right_mask) else 0
        left_short = left_blocks < budget.min_independent_units or left_mask.sum() < budget.min_leaf_samples
        right_short = right_blocks < budget.min_independent_units or right_mask.sum() < budget.min_leaf_samples
        if left_short or right_short:
            support = dict(left_blocks=left_blocks, right_blocks=right_blocks,
                           required_blocks=budget.min_independent_units,
                           left_samples=int(left_mask.sum()), right_samples=int(right_mask.sum()))
            # A sparse branch may only reproduce the original input. Its few
            # samples cannot qualify a fitted policy, or disqualify its sibling.
            sparse = left_pruned if left_short else right_pruned
            if ((rain_local_search is None and not protect_station_groups) or rollback_base is None
                    or left_short == right_short
                    or not min(left_blocks, right_blocks) or sparse.condition is not None
                    or sparse.candidate_id != rollback_base):
                return collapse("insufficient_independent_units", support)
            parent_id = rollback_base
            support["unchanged_branch"] = sparse.node_id
            pruned_log.append(dict(node_id=node.node_id, reason="sparse_branch_kept_at_baseline",
                                   details=support))

        left_cands = distinct_leaf_candidates(left_pruned)
        right_cands = distinct_leaf_candidates(right_pruned)
        if len(left_cands | right_cands) <= 1:
            if repaired or rain_local_search is not None or protect_station_groups:
                # Compress identical decisions without restoring a rejected parent.
                # Merging preserves all predictions; its ancestors still need validation.
                winner = next(iter(left_cands | right_cands))
                # A common station decision must survive both tree compression and
                # the later pooled check. A shared correction is still provisional.
                station_choice = protect_station_groups and rollback_base is not None
                reason = ("local_baseline_fallback" if has_rollback(left_pruned) or has_rollback(right_pruned)
                          or (station_choice and winner == rollback_base)
                          else "pooled_station_review" if station_choice
                          else "verified_safe_substitute" if has_repair(left_pruned) or has_repair(right_pruned)
                          else "same_winner_no_split_need")
                pruned_log.append(dict(node_id=node.node_id, reason="same_winner_no_split_need",
                                       details=dict(winner=winner)))
                return RegimeNode(node_id=node.node_id, candidate_id=winner, reason=reason)
            return collapse("same_winner_no_split_need", {"winner": next(iter(left_cands | right_cands))})

        cand_tree = RegimeNode(
            node_id=node.node_id,
            condition=node.condition,
            left=left_pruned,
            right=right_pruned,
            candidate_id=parent_id,
            reason=node.reason,
        )
        split_pred, routed, split_leaves = _policy_predictions(cand_tree, X_obs, predictions, mask)
        parent_pred = predictions[parent_id]
        contrast = mask
        if ((protect_station_groups or rain_local_search is not None)
                and rollback_base is not None):
            changed = mask & (routed != parent_id)
            # A true rollback has no effect on the other dates. When
            # challenging an active uniform correction, only remove
            # unchanged rows if every independent block is still present.
            # Do not discard entire quiet periods to justify a new split.
            if (parent_id == rollback_base or
                    (protect_station_groups and np.unique(blocks[changed]).size == np.unique(blocks[mask]).size)):
                contrast = changed
        if not np.array_equal(contrast, mask):
            if (contrast.sum() < budget.min_leaf_samples
                    or np.unique(blocks[contrast]).size < budget.min_independent_units):
                return collapse("insufficient_independent_units", {"changed_samples": int(contrast.sum())})
        split_m = _metrics_from_errors(split_pred, y_true, contrast)
        parent_m = _metrics_from_errors(parent_pred, y_true, contrast)
        if (rain_local_search is not None or protect_station_groups) and min(
                split_m["count"], parent_m["count"]) != contrast.sum():
            return collapse("incomplete_validation_coverage")
        if not math.isfinite(split_m["RMSE"]) or not math.isfinite(parent_m["RMSE"]):
            return collapse("non_finite_validation_metrics")

        rel_gain = (parent_m["RMSE"] - split_m["RMSE"]) / max(1e-9, parent_m["RMSE"])
        if rel_gain < min_relative_gain:
            return collapse(
                "unrepeatable_honest_gain",
                {"parent_rmse": parent_m["RMSE"], "split_rmse": split_m["RMSE"], "rel_gain": rel_gain},
            )

        # Check block-level repeatability across independent validation blocks.
        if protect_station_groups and not np.array_equal(contrast, mask):
            # The original gain threshold applies to the supported affected
            # region above. Unchanged parent rows cannot undo that gain,
            # but the entire validation panel still needs strict improvement.
            pooled = _metrics_from_errors(split_pred, y_true, mask)
            original = _metrics_from_errors(parent_pred, y_true, mask)
            if min(pooled["count"], original["count"]) != mask.sum():
                return collapse("incomplete_validation_coverage")
            if not (math.isfinite(pooled["RMSE"]) and math.isfinite(original["RMSE"])
                    and pooled["RMSE"] < original["RMSE"]):
                return collapse("unrepeatable_honest_gain", {"scope": "all_validation"})
        block_wins = 0
        evaluated_blocks = 0
        for blk in np.unique(blocks[contrast]):
            bmask = contrast & (blocks == blk)
            if not (np.any(bmask & go_left) and np.any(bmask & (~go_left))):
                # Only count blocks that genuinely support or contrast the parent, or check per-block RMSE change.
                pass
            bm_split = _metrics_from_errors(split_pred, y_true, bmask)
            bm_parent = _metrics_from_errors(parent_pred, y_true, bmask)
            if bm_split["count"] > 0 and bm_parent["count"] > 0:
                evaluated_blocks += 1
                if bm_split["RMSE"] <= bm_parent["RMSE"]:
                    block_wins += 1
        win_frac = block_wins / max(1, evaluated_blocks)
        if evaluated_blocks < budget.min_independent_units or win_frac < min_block_win_fraction:
            return collapse(
                "unrepeatable_across_blocks",
                {"block_wins": block_wins, "evaluated_blocks": evaluated_blocks, "win_frac": win_frac},
            )

        jump_audit = audit_boundary_jumps(
            X_obs,
            split_pred,
            split_leaves,
            parent_pred,
            mask,
            max_boundary_jump_ratio=max_boundary_jump_ratio,
        )
        if prune_on_boundary_jump and jump_audit["excessive"]:
            return collapse("excessive_boundary_jump", jump_audit)

        return cand_tree

    return prune_node(tree, original_partition or tree, validation_mask | discovery | probes), pruned_log


def fit_fixed_stratum_policy(
    strata_labels: Sequence[Any] | np.ndarray,
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
    discovery_mask: np.ndarray,
    validation_mask: np.ndarray,
    block_ids: Sequence[Any] | np.ndarray,
    candidate_order: Sequence[str],
    *,
    budget: SplitBudget,
    baseline_id: str | None = None,
) -> dict[str, Any]:
    """Fixed stratum policy baseline (traditional spatiotemporal stratification)."""
    strata = np.asarray(strata_labels, dtype=object)
    blocks = np.asarray(block_ids, dtype=object)
    base = baseline_id or candidate_order[0]
    global_best, _ = _best_candidate_on_mask(
        predictions, y_true, discovery_mask | validation_mask, candidate_order, baseline_id=base
    )
    mapping: dict[Any, str] = {}
    for s in np.unique(strata):
        smask = discovery_mask & (strata == s)
        vmask = validation_mask & (strata == s)
        val_blocks = int(len(np.unique(blocks[vmask]))) if np.any(vmask) else 0
        if smask.sum() >= budget.min_leaf_samples and val_blocks >= max(1, budget.min_independent_units - 1):
            chosen, _ = _best_candidate_on_mask(predictions, y_true, smask, candidate_order, baseline_id=base)
            # Prune back to global_best if it hurts honest validation inside this stratum.
            c_val = _metrics_from_errors(predictions[chosen], y_true, vmask)
            g_val = _metrics_from_errors(predictions[global_best], y_true, vmask)
            mapping[s] = chosen if c_val["RMSE"] < g_val["RMSE"] else global_best
        else:
            mapping[s] = global_best
    return {"default_candidate": global_best, "stratum_mapping": mapping}


def derive_default_fixed_strata(X_obs: pd.DataFrame, block_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Derive traditional static spatial/temporal strata when not explicitly supplied."""
    if {"longitude", "latitude"} <= set(X_obs.columns) or {"lon", "lat"} <= set(X_obs.columns):
        from ecodata.algorithms.spatial_selection_protocol import spatial_blocks

        lon_col = "longitude" if "longitude" in X_obs.columns else "lon"
        lat_col = "latitude" if "latitude" in X_obs.columns else "lat"
        meta = pd.DataFrame({"longitude": X_obs[lon_col].to_numpy(float), "latitude": X_obs[lat_col].to_numpy(float)})
        if len(meta) >= 6 and np.isfinite(meta.to_numpy(float)).all():
            return np.asarray([f"spatial_stratum_{int(c)}" for c in spatial_blocks(meta)], dtype=object)
    blocks = np.asarray(block_ids, dtype=object)
    uniq = sorted(set(blocks.tolist()), key=str)
    half = max(1, len(uniq) // 2)
    early = set(uniq[:half])
    return np.asarray(["fixed_stratum_0" if b in early else "fixed_stratum_1" for b in blocks], dtype=object)


class ConfirmationLedger:
    """Tracks sealed confirmation usage so adjusted rules always require fresh holdouts."""

    def __init__(self) -> None:
        self._exposed_fingerprints: set[str] = set()

    def assert_unexposed(self, confirmation_fingerprint: str) -> None:
        if confirmation_fingerprint in self._exposed_fingerprints:
            raise ValueError(
                f"Confirmation split {confirmation_fingerprint[:12]} was already exposed for adjustment; "
                "reserve and supply a fresh independent confirmation split."
            )

    def mark_exposed(self, confirmation_fingerprint: str) -> None:
        self._exposed_fingerprints.add(confirmation_fingerprint)


def _cluster_paired_rmse_ci(
    diff_sq_a: np.ndarray,
    diff_sq_b: np.ndarray,
    block_ids: np.ndarray,
    *,
    resamples: int = 999,
    seed: int = 20261125,
) -> dict[str, Any]:
    """Paired cluster bootstrap on block RMSE differences (RMSE(A) - RMSE(B))."""
    finite = np.isfinite(diff_sq_a) & np.isfinite(diff_sq_b)
    if not np.any(finite):
        return {"resamples": 0, "ci95": None, "status": "INSUFFICIENT_FINITE"}
    a = diff_sq_a[finite]
    b = diff_sq_b[finite]
    blks = block_ids[finite]
    uniq = np.unique(blks)
    if len(uniq) < 2:
        return {"resamples": 0, "ci95": None, "status": "INSUFFICIENT_BLOCKS"}
    rng = np.random.default_rng(int(seed))
    idx_by_blk = [np.flatnonzero(blks == blk) for blk in uniq]
    deltas = np.empty(resamples, dtype=float)
    n_blk = len(uniq)
    for r in range(resamples):
        picked = rng.integers(0, n_blk, size=n_blk)
        sel = np.concatenate([idx_by_blk[i] for i in picked])
        deltas[r] = float(np.sqrt(np.mean(a[sel])) - np.sqrt(np.mean(b[sel])))
    return {
        "resamples": int(resamples),
        "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "status": "COMPUTED",
    }


def representative_rows(mask, blocks, budget, seed, *, features=None):
    """Take a repeatable, balanced sample of independent units within one class."""
    rng = np.random.default_rng(seed)
    indices = np.flatnonzero(mask)
    if not len(indices):
        return indices
    units = np.asarray(blocks)[indices]
    # Sort once, then shuffle within each unit and visit units in random order.
    order = np.argsort(units, kind="stable")
    cuts = np.flatnonzero(units[order][1:] != units[order][:-1]) + 1
    from .environment_features import cover_events
    per_unit = {"small": 4, "medium": 8, "large": 16}[budget.scale_tier]
    target = min(len(indices), budget.trial_budget * 2 * per_unit)
    # Algorithm trials are not days. A daily series may have just one
    # observation per independent block. Fill the existing row budget first.
    if len(cuts) + 1 == len(indices):
        bands = np.array_split(order, target)
        selected = indices[[rng.choice(band) for band in bands]]
        rng.shuffle(selected)
        return cover_events(selected, indices, features, blocks)
    groups = [rng.permutation(indices[group]) for group in np.split(order, cuts)]
    if budget.scale_tier == "small":
        rng.shuffle(groups)
    else:
        # Preserve coverage across the ordered block domain. Sample one block
        # from each band; large runs expand the same nested panel in stages.
        bands = np.array_split(np.arange(len(groups)), min(len(groups), budget.trial_budget * 2))
        groups = [groups[int(rng.choice(band))] for band in bands]
    limit = min(len(groups), budget.trial_budget * 2)
    selected = []
    for depth in range(per_unit):
        # Expand independent block coverage first on large inputs.
        for group in groups[:limit]:
            if len(group) > depth:
                selected.append(int(group[depth]))
    if len(selected) < 2 * budget.min_leaf_samples:
        spare = np.setdiff1d(indices, selected, assume_unique=True)
        selected.extend(rng.permutation(spare)[:target-len(selected)])
    return cover_events(np.array(selected, dtype=int), indices, features, blocks)


def development_panel(mask, blocks, budget, seed, features, *, paired=False):
    """Separate rare-event profiling from the population used to estimate loss.

    Paired station predictions are already evaluated. Small development pools
    need no subsampling. For larger single-row blocks take equal-mass strata
    in the observable input distribution, with a nested reserve. Dense grids
    keep the bounded time/space queue and lazy frame execution.
    """
    from .environment_features import anchors

    eligible = np.flatnonzero(mask)
    if paired and len(eligible) < 500:
        return eligible, eligible, eligible, "development_census"
    planned = representative_rows(mask, blocks, budget, seed)
    pilot = discovery_pilot(planned, budget)
    method = "block_balanced"
    if paired and len(planned) and len(np.unique(blocks[eligible])) == len(eligible):
        for name in ("rain_level", "pollutant_level"):
            if name not in features:
                continue
            values = features[name].to_numpy(dtype=float)[eligible]
            if not np.isfinite(values).all() or np.ptp(values) == 0:
                continue
            # Equal-inclusion systematic sample, in rank order. Randomize ties
            # before sorting, then interleave pilot and reserve strata.
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(values))
            ordered = eligible[order[np.argsort(values[order], kind="stable")]]
            positions = ((np.arange(len(planned)) + rng.random()) * len(ordered) / len(planned)).astype(int)
            draw = ordered[positions]
            start = int(rng.integers(2))
            parity = np.arange(len(draw)) % 2 == start
            planned = np.r_[draw[parity], draw[~parity]]
            pilot = discovery_pilot(planned, budget)
            method = "equal_mass_intensity"
            break
    # Additional peaks describe the input and test risk. They never displace
    # ordinary days or receive an extra vote in the RMSE ranking.
    extra = anchors(features, eligible, 8)
    profile = np.unique(np.r_[pilot, np.asarray(extra, dtype=int)])
    return planned, pilot, profile, method


def discovery_pilot(ordered_rows, budget):
    """Use the balanced prefix, retaining support for two potential leaves."""
    count = max(2 * budget.min_leaf_samples, (len(ordered_rows) + 1) // 2)
    return ordered_rows[:count]


def _discovery_leaves(node, features, mask):
    """Include empty proposed leaves so a missing group cannot pass by omission."""
    if node.condition is None:
        yield node, mask
        return
    left = evaluate_condition(features, node.condition)
    yield from _discovery_leaves(node.left, features, mask & left)
    yield from _discovery_leaves(node.right, features, mask & ~left)


def _expand_discovery(tree, features, sample, available, predictions, truth, blocks, budget, seed):
    """Add one disjoint development panel only if a potential split lacks support."""
    for _, subset in _discovery_leaves(tree, features, sample):
        ix = np.flatnonzero(subset)
        if len(ix) >= budget.min_leaf_samples and len(np.unique(blocks[ix])) >= budget.min_independent_units:
            if tree.condition is not None or len(ix) >= 2 * budget.min_leaf_samples:
                continue
        if tree.condition is None:
            losses = np.column_stack([(p[ix] - truth[ix]) ** 2 for p in predictions.values()])
            best = np.partition(losses, 1, axis=1)
            winners = np.argmin(losses, axis=1)[best[:, 0] < best[:, 1]]
            if len(np.unique(winners)) < 2:
                continue
        extra = representative_rows(available & ~sample, blocks, budget, seed + 1)
        expanded = sample.copy()
        expanded[extra[:int(sample.sum())]] = True
        return expanded
    return sample


def refine_proposed_groups(tree, features, predictions, truth, blocks, mask, budget,
                           ask, *, seed, baseline):
    """One bounded visit per discovery leaf. Confirmation never enters feedback."""
    log = []
    remaining = budget.trial_budget
    def leaf_count(node):
        return 1 if node.condition is None else leaf_count(node.left) + leaf_count(node.right)

    def visit(node, active, depth, pending):
        nonlocal remaining
        if node.condition is not None:
            part = evaluate_condition(features, node.condition)
            return node.model_copy(update={
                "left": visit(node.left, active & part, depth + 1, pending + leaf_count(node.right)),
                "right": visit(node.right, active & ~part, depth + 1, pending)})
        if not active.any() or remaining == 0:
            return node
        # This mask is already sampled for the group. Do not inject
        # extreme rows a second time when computing the ranking sent back.
        ix = representative_rows(active, blocks, budget, seed + len(log))
        losses = {cid: (values[ix] - truth[ix]) ** 2
                  for cid, values in predictions.items()}
        matrix = np.column_stack(list(losses.values()))
        # Tied candidates provide no evidence for separating the observations.
        winners = np.argmin(matrix, axis=1)
        distinct = np.partition(matrix, 1, axis=1)[:, 1] > matrix.min(axis=1)
        can_split = (remaining >= pending + 3 and depth < budget.max_depth and len(ix) >= 2 * budget.min_leaf_samples
                     and len(np.unique(winners[distinct])) >= 2)
        evidence = dict(node=node.node_id, depth=depth, samples=len(ix),
                        units=len(np.unique(blocks[ix])), can_split=bool(can_split),
                        feature_summaries=summarize_observable_features(features.iloc[ix]),
                        rmse={cid: float(np.sqrt(loss.mean())) for cid, loss in losses.items()})
        if budget.scale_tier == "large":
            # Nested panels expose changes in the winner as the discovery budget expands.
            panels = [ix[:max(1,len(ix)//4)], ix[:max(1,len(ix)//2)], ix]
        elif budget.scale_tier == "small" and len(np.unique(blocks[ix])) >= 2:
            panels = [ix[blocks[ix] != unit] for unit in np.unique(blocks[ix])]
        else:
            panels = [ix[blocks[ix] == unit] for unit in np.unique(blocks[ix])]
        evidence["sample_checks"] = [
            {"rows": len(panel), "winner": min(predictions, key=lambda key: float(np.mean(
                (predictions[key][panel] - truth[panel])**2)))}
            for panel in panels if len(panel)]
        evidence["winner_profiles"] = {
            cid: summarize_observable_features(features.iloc[ix[distinct & (winners == j)]])
            for j, cid in enumerate(predictions) if np.any(distinct & (winners == j))}
        remaining -= 1
        log.append(evidence)
        try:
            proposed = ask(evidence)
        except (ValueError, OSError, TimeoutError, StopIteration, TypeError, KeyError) as exc:
            evidence["rejected"] = str(exc)
            return node
        choice = proposed.candidate_id or node.candidate_id or baseline
        leaf = node.model_copy(update={"candidate_id": choice})
        evidence["recommended"] = choice
        if not can_split or proposed.condition is None:
            return leaf
        part = evaluate_condition(features, proposed.condition)
        sides = (active & part, active & ~part)
        if any(side.sum() < budget.min_leaf_samples or
               len(np.unique(blocks[side])) < budget.min_independent_units for side in sides):
            evidence["rejected"] = "insufficient independent development support"
            return leaf
        children = [RegimeNode(node_id=node.node_id + suffix,
                               candidate_id=child.candidate_id or choice)
                    for suffix, child in ((".L", proposed.left), (".R", proposed.right))]
        return RegimeNode(node_id=node.node_id, condition=proposed.condition, candidate_id=choice,
                          left=visit(children[0], sides[0], depth+1, pending+1),
                          right=visit(children[1], sides[1], depth+1, pending))
    return visit(tree, mask, 0, 0), log


def _restrict_station_regions(tree, features, blocks, confirmation, base, budget):
    """Require support on each terminal path before looking at any reference labels."""
    result = tree.model_copy(deep=True)
    missing = []
    for index, (leaf, region) in enumerate(_discovery_leaves(result, features, confirmation)):
        if leaf.candidate_id == base:
            continue
        count, units = int(region.sum()), int(np.unique(blocks[region]).size)
        if count < budget.min_leaf_samples or units < budget.min_independent_units:
            missing.append(dict(leaf=index, group=leaf.node_id, candidate=leaf.candidate_id,
                                rows=count, independent_units=units))
            leaf.candidate_id, leaf.reason = base, "unconfirmed_region"
    return (result if missing else tree), missing


def _uniform_region_vetoes(partition, features, values, baseline, truth, blocks, discovery,
                           validation, probes, budget, peak_limit, candidate):
    """A pooled win cannot erase a demonstrated risk in an original region."""
    from .group_optimization import _local_risk

    vetoes = []
    if partition is None or partition.condition is None:
        return vetoes
    for i, (leaf, region) in enumerate(_discovery_leaves(partition, features, discovery | validation | probes)):
        evidence = {}
        for name, panel in (("development", discovery), ("validation", validation)):
            support = region & panel
            if (support.sum() < budget.min_leaf_samples
                    or np.unique(blocks[support]).size < budget.min_independent_units):
                continue
            mask = region & (panel | probes) if name == "development" else support
            evidence[name] = _local_risk(values[mask], baseline[mask], truth[mask], blocks[mask], peak_limit)
        if any(not check["safe"] for check in evidence.values()):
            vetoes.append(dict(leaf=i, group=leaf.node_id, candidate=candidate, evidence=evidence))
    return vetoes


def _guard_frozen_groups(tree, X, preds, truth, blocks, discovery, validation, probes,
                         base, uniform, peak_limit, budget, pruning, *,
                         rain_local_search=None, candidate_order=None, protect_station_groups=False,
                         original_partition=None, pending_station_screen=False):
    """Veto unresolved local harm before opening confirmation, including after pruning."""
    from .group_optimization import _local_risk

    def check(key, scope):
        if key == base:
            return {}
        evidence = {}
        for phase, panel in (("development", discovery | probes), ("validation", validation)):
            mask = panel & scope
            # Supplemental probes can veto a policy but never supply missing fit support.
            support = mask & ~probes
            if (support.sum() < budget.min_leaf_samples or
                    np.unique(blocks[support]).size < budget.min_independent_units):
                evidence[phase] = dict(safe=False, reason="insufficient_support")
            else:
                evidence[phase] = _local_risk(preds[key][mask], preds[base][mask],
                                               truth[mask], blocks[mask], peak_limit,
                                               rain_local_search=rain_local_search)
        return evidence

    def safe(evidence):
        return all(v["safe"] for v in evidence.values())

    all_rows = discovery | probes | validation
    evidence = check(uniform, all_rows)
    fallback = uniform if safe(evidence) else base
    audit = dict(uniform=uniform, uniform_review=evidence, fallback=fallback,
                 extra_risk_rows=int(probes.sum()), local_vetoes=[])

    def visit(node, scope):
        if node.condition is None:
            if node.candidate_id == base:
                return node
            tests = check(node.candidate_id, scope)
            if safe(tests):
                return node
            audit["local_vetoes"].append(dict(group=node.node_id, candidate=node.candidate_id,
                                               evidence=tests))
            return RegimeNode(node_id=node.node_id, candidate_id=base, reason="local_baseline_fallback")
        side = evaluate_condition(X, node.condition)
        return node.model_copy(update=dict(left=visit(node.left, scope & side),
                                           right=visit(node.right, scope & ~side)))

    if tree.condition is not None:
        tree = visit(tree, all_rows)
        if audit["local_vetoes"]:
            # A veto changes the surface. Repeat validation and continuity
            # against the original input, never search on the held labels.
            tree, entries = prune_honest_tree(tree, X, preds, truth, blocks, validation,
                                               budget=budget, rollback_base=base,
                                               rain_local_search=rain_local_search,
                                               protect_station_groups=protect_station_groups,
                                               discovery_mask=discovery, discovery_probes=probes,
                                               local_peak_limit=peak_limit, original_partition=original_partition,
                                               **pruning)
            audit["repruned"] = entries
    if tree.condition is None:
        # Never resurrect a rejected local parent, even if it wins globally.
        protected = tree.reason == "local_baseline_fallback"
        if rain_local_search is not None and not protected:
            from .group_optimization import rain_uniform_candidate
            # A shared substitute has already displaced a risky winner locally.
            # Test it on the pooled panels without reviving the rejected parent.
            choices = ([base, tree.candidate_id] if tree.reason == "verified_safe_substitute"
                       else candidate_order or [base, uniform])
            fallback, review = rain_uniform_candidate(
                preds, choices, truth, blocks, discovery, validation,
                probes, base, budget, peak_limit, rain_local_search,
                pruning.get("min_relative_gain", .01), pruning.get("min_block_win_fraction", .5))
            audit.update(fallback=fallback, uniform_search=review)
        if rain_local_search is None and (tree.reason == "verified_safe_substitute" or
                                          (protect_station_groups and tree.reason == "pooled_station_review")):
            # Identical repaired children were compressed into one predictor.
            # Recheck that predictor on the pooled panels, not the former parent.
            review = check(tree.candidate_id, all_rows)
            audit["substitute_review"] = review
            fallback = tree.candidate_id if safe(review) else base
        selected = base if protected else fallback
        # Pending station corrections still face the same regional check on
        # the exact predictor proposed for delivery, before confirmation.
        if selected != base and rain_local_search is None and not pending_station_screen:
            vetoes = _uniform_region_vetoes(
                original_partition, X, preds[selected], preds[base], truth, blocks, discovery,
                validation, probes, budget, peak_limit, selected)
            if vetoes:
                audit["local_vetoes"].extend(vetoes)
                protected, selected = True, base
        audit["fallback"] = selected
        if rain_local_search is None and selected != base:
            # Only a genuine root can be considered. Its pooled risk checks
            # already passed above. Extra veto probes are not gain evidence.
            from .group_optimization import _improves
            panels = {}
            for name, mask in (("development", discovery), ("validation", validation)):
                detail = {}
                detail["passed"] = _improves(
                    preds[selected][mask], preds[base][mask], truth[mask], blocks[mask],
                    pruning.get("min_relative_gain", .01), pruning.get("min_block_win_fraction", .5), detail)
                panels[name] = detail
            audit["uniform_gain"] = panels
            if all(item["passed"] for item in panels.values()):
                audit["verified_root"] = selected
        audit.update(collapsed_from=tree.candidate_id, selected=selected,
                     reason="local_veto" if protected and audit["local_vetoes"] else
                            "prior_local_fallback" if protected else
                            "uniform_risk" if rain_local_search is not None and selected == base else
                            "uniform_verified" if selected == uniform else
                            "verified_safe_substitute" if selected != base else "uniform_risk")
        tree = RegimeNode(node_id=tree.node_id, candidate_id=selected, reason=audit["reason"])
    return tree, audit


def run_dynamic_regime_workflow(
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    y_true: Sequence[float] | np.ndarray,
    block_ids: Sequence[Any] | np.ndarray,
    *,
    proposed_tree: RegimeNode | None = None,
    proposed_rules: Sequence[dict[str, Any]] | None = None,
    observable_features: Sequence[str] | None = None,
    fixed_strata: Sequence[Any] | np.ndarray | None = None,
    baseline_id: str | None = None,
    scale_tier: str | None = None,
    confirmation_mask: np.ndarray | None = None,
    ledger: ConfirmationLedger | None = None,
    allow_adjustment_reuse: bool = False,
    min_relative_gain: float = 0.01,
    min_block_win_fraction: float = 0.5,
    max_boundary_jump_ratio: float = 2.0,
    prune_on_boundary_jump: bool = True,
    respect_explicit_leaves: bool = False,
    fallback_to_honest_sklearn_on_collapse: bool = False,
    discovery_sample=None,
    discovery_reserve=None,
    adaptive_sampling: bool = False,
    discovery_probes=None,
    independent_groups: bool = False,
    local_peak_limit: float | None = None,
    station_controls=None,
    station_repairs=None,
    station_specialists=None,
    station_calibration=None,
    screened_station_pair=False,
    station_audit=None,
    uniform_only: bool = False,
    automatic_routing=None,
    protect_station_groups: bool = False,
    rain_local_search: dict[str, float] | None = None,
    rain_allocation_state=None,
    graph_trials=None,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Execute the full honest dynamic regime selection & 3-way confirmation benchmark."""
    if not predictions:
        raise ValueError("At least one candidate algorithm prediction array is required")
    if rain_local_search is not None and (
            not independent_groups or respect_explicit_leaves or local_peak_limit is None):
        raise ValueError("Rain search requires independently validated groups and a peak limit")
    n = len(X_obs)
    y_arr = np.asarray(y_true, dtype=float)
    blocks = np.asarray(block_ids, dtype=object)
    if y_arr.shape != (n,) or blocks.shape != (n,):
        raise ValueError("X_obs, y_true, and block_ids must share identical length")
    for cid, pred in predictions.items():
        if np.shape(pred) != (n,):
            raise ValueError(f"Prediction array for '{cid}' must have shape ({n},)")

    obs_cols = list(observable_features) if observable_features is not None else list(X_obs.columns)
    for col in obs_cols:
        validate_observable_feature(col, obs_cols)

    candidate_order = list(predictions.keys())
    base = baseline_id or candidate_order[0]
    budget = resolve_scale_budget(n, blocks, scale_tier=scale_tier)
    splits = split_honest_blocks(blocks, seed=seed, confirmation_mask=confirmation_mask)
    if rain_allocation_state is not None:
        from .rain_regimes import balance_daily_split
        splits = balance_daily_split(rain_allocation_state, X_obs[obs_cols], blocks, splits, budget, seed)
    conf_fp = splits["confirmation_fingerprint"]
    if ledger is not None and not allow_adjustment_reuse:
        ledger.assert_unexposed(conf_fp)

    disc_mask = splits["discovery"]
    probes = np.zeros(n, dtype=bool)
    if discovery_probes is not None:
        idx = np.asarray(discovery_probes, dtype=int)
        if idx.ndim != 1 or (idx < 0).any() or (idx >= n).any() or not disc_mask[idx].all():
            raise ValueError("Risk probes must stay inside discovery blocks")
        probes[idx] = True
    if discovery_sample is not None:
        sampled_mask = np.asarray(discovery_sample, dtype=bool)
        if sampled_mask.shape != disc_mask.shape or not sampled_mask.any() or np.any(sampled_mask & ~disc_mask):
            raise ValueError("Development sample must stay inside discovery blocks")
        disc_mask = sampled_mask
    pool_mask = splits["discovery"]
    if discovery_reserve is not None:
        pool_mask = np.asarray(discovery_reserve, dtype=bool)
        if (pool_mask.shape != disc_mask.shape or np.any(disc_mask & ~pool_mask)
                or np.any(pool_mask & ~splits["discovery"])):
            raise ValueError("Discovery reserve must contain the pilot and stay inside discovery blocks")
    val_mask = splits["honest_validation"]
    conf_mask = splits["confirmation"]
    requested_mask = disc_mask.copy()
    if independent_groups and adaptive_sampling and discovery_sample is not None:
        # Top up before observing any scores. An initial tie or a single
        # winner on an undersized sample is not a decision to stop.
        deficit = 2 * budget.min_leaf_samples - int(disc_mask.sum())
        units = np.unique(blocks[disc_mask])
        if deficit > 0 or len(units) < budget.min_independent_units:
            remaining = pool_mask & ~disc_mask
            extra = representative_rows(remaining, blocks, budget, seed + 1)
            unseen = ~np.isin(blocks[extra], units)
            extra = np.r_[extra[unseen], extra[~unseen]]
            count = max(deficit, budget.min_independent_units - len(units))
            disc_mask = disc_mask.copy()
            disc_mask[extra[:count]] = True

    # Direct engine callers can also ask for automatic refinement without
    # going through the desktop recommender. Do not reinterpret supplied
    # diagnostic trees or explicit rules as automatic searches.
    if (automatic_routing is None and independent_groups and not uniform_only
            and not respect_explicit_leaves and proposed_tree is None and proposed_rules is None):
        from .uniform_routing import PEAK_LIMIT, uniform_first
        automatic_routing = uniform_first(
            X_obs[obs_cols].loc[disc_mask], {k: v[disc_mask] for k, v in predictions.items()},
            y_arr[disc_mask], blocks[disc_mask], base, budget, min_relative_gain,
            min_block_win_fraction, PEAK_LIMIT if local_peak_limit is None else local_peak_limit,
            rain_local_search=rain_local_search)
        if not automatic_routing["launch_groups"]:
            uniform_only = True
            proposed_tree = RegimeNode(node_id="root", candidate_id=automatic_routing["candidate"],
                                       reason=automatic_routing["reason"])
    if automatic_routing is not None and (uniform_only == automatic_routing["launch_groups"]
                                          or respect_explicit_leaves):
        raise ValueError("Automatic routing and partition request disagree")
    if uniform_only and (proposed_tree is None or proposed_tree.condition is not None
                         or proposed_tree.candidate_id not in candidate_order or respect_explicit_leaves
                         or proposed_rules is not None or automatic_routing is None
                         or proposed_tree.candidate_id != automatic_routing["candidate"]):
        raise ValueError("Uniform review requires a single discovery winner")
    # Build/validate dynamic candidate tree using ONLY observable features + discovery split.
    if proposed_tree is not None:
        raw_tree = validate_regime_tree(
            proposed_tree,
            observable_features=obs_cols,
            candidate_ids=candidate_order,
            max_depth=budget.max_depth,
        )
        proposer_origin = (("station_uniform" if station_controls is not None else "uniform_screen")
                           if uniform_only else "explicit_tree")
    elif proposed_rules is not None:
        raw_tree = rules_to_tree(
            proposed_rules,
            default_candidate=base,
            observable_features=obs_cols,
            candidate_ids=candidate_order,
            max_depth=budget.max_depth,
        )
        proposer_origin = "explicit_rules"
    else:
        raw_tree = propose_honest_sklearn_tree(
            X_obs,
            predictions,
            y_arr,
            disc_mask,
            observable_features=obs_cols,
            baseline_id=base,
            budget=budget,
            seed=seed,
        )
        proposer_origin = "sklearn_honest_tree"

    pilot_mask = disc_mask
    sampling = []
    use_sampling = adaptive_sampling and len(predictions) > 1 and discovery_sample is not None
    if use_sampling and (discovery_reserve is not None or raw_tree.condition):
        if all(subset.sum() >= budget.min_leaf_samples and
               len(np.unique(blocks[subset])) >= budget.min_independent_units
               for _, subset in _discovery_leaves(raw_tree, X_obs, pilot_mask)):
            disc_mask = pilot_mask.copy()
            for j, (leaf, pool) in enumerate(_discovery_leaves(raw_tree, X_obs, pool_mask)):
                rows, log = sample_group(predictions, y_arr, blocks, pool, pool & pilot_mask,
                                         budget, seed + j, min_relative_gain)
                disc_mask[rows] = True
                sampling.append(dict(leaf=leaf.node_id, **log))
        elif discovery_reserve is not None:
            # Restore the planned panel before the existing support check.
            disc_mask = pool_mask.copy()
        if np.any(disc_mask & ~pilot_mask) and proposer_origin == "sklearn_honest_tree":
            raw_tree = propose_honest_sklearn_tree(
                X_obs, predictions, y_arr, disc_mask, observable_features=obs_cols,
                baseline_id=base, budget=budget, seed=seed,
            )

    initial_mask = disc_mask
    if use_sampling:
        disc_mask = _expand_discovery(raw_tree, X_obs, initial_mask, splits["discovery"],
                                      predictions, y_arr, blocks, budget, seed)
    added_mask = disc_mask & ~initial_mask
    if added_mask.any() and proposer_origin == "sklearn_honest_tree":
        raw_tree = propose_honest_sklearn_tree(
            X_obs, predictions, y_arr, disc_mask, observable_features=obs_cols,
            baseline_id=base, budget=budget, seed=seed,
        )
    fitted_tree = fit_discovery_leaf_candidates(
        raw_tree,
        X_obs,
        predictions,
        y_arr,
        disc_mask,
        candidate_order,
        baseline_id=base,
        # A locally screened pair has already faced repeatability and peak
        # checks. Pass its leaf IDs to optimize as hints, not forced choices.
        respect_explicit_leaves=(respect_explicit_leaves or uniform_only or
                                 (screened_station_pair and protect_station_groups and
                                  independent_groups and proposed_tree is not None)),
    )
    local = dict(groups=[], recipes={}, local_repair=False, repair_comparison={})
    pooled = []
    uniform_candidate, uniform_review = None, {}
    protect_station_groups = bool(protect_station_groups and independent_groups and
                                  not respect_explicit_leaves and local_peak_limit is not None and
                                  rain_local_search is None and "pollutant_level" in X_obs)
    # Reserve whole development dates for diagnosing a repair, before any
    # pruning, ranking of controls or validation. Keep the entire original
    # confirmation panel sealed, including when no backup is selected.
    station_search = (protect_station_groups and station_audit is not None
                      and station_controls is not None and base == "original_background")
    diagnostic = np.zeros(n, dtype=bool)
    if station_search:
        if station_calibration and station_calibration.get("direction_fit") is not None:
            live = station_calibration.get("live")
            if np.intersect1d(station_calibration["direction_fit"][3], blocks[conf_mask]).size:
                raise ValueError("Station training and confirmation dates overlap")
            if live not in station_controls or not np.array_equal(station_controls[live], station_calibration["series"]):
                raise ValueError("Mismatched station donor and comparator")
        dates = np.unique(blocks[val_mask])
        count = len(dates) // 3
        if count >= max(budget.min_leaf_samples, budget.min_independent_units):
            diagnostic = val_mask & np.isin(blocks, dates[-count:])
            val_mask = val_mask & ~diagnostic
            splits["block_counts"].update(diagnostic=count, honest_validation=len(dates) - count)
    if uniform_only and rain_local_search is not None:
        # Only the discovery winner is eligible. Existing support, occurrence,
        # peak and gain checks still have veto power before the sealed audit.
        from .group_optimization import development_uniform_review
        regions, delivery_partition = [], None
        frozen_keys = list(dict.fromkeys((base, raw_tree.candidate_id)))
        uniform_candidate, uniform_review = development_uniform_review(
            predictions, frozen_keys, y_arr, blocks, disc_mask, val_mask, probes & ~disc_mask,
            regions, base, budget, local_peak_limit, rain_local_search, min_relative_gain,
            min_block_win_fraction)
    if independent_groups and not respect_explicit_leaves and not uniform_only:
        from .group_optimization import optimize
        supplied_predictions = predictions
        predictions = dict(predictions)
        if fitted_tree.condition is None and proposed_tree is not None:
            fitted_tree = propose_honest_sklearn_tree(
                X_obs,predictions,y_arr,disc_mask,observable_features=obs_cols,
                baseline_id=base,budget=budget,seed=seed)
        if station_search and station_calibration and station_calibration["anchors"]:
            from .pm25_local import pool_sparse_siblings
            fitted_tree, pooled = pool_sparse_siblings(
                fitted_tree, X_obs, blocks, disc_mask, val_mask, budget)
        # No fitted offsets are needed to count support. Do not move a
        # split requested by a user, or one with graph trials already bound.
        support_adjustments = []
        if (station_search and station_calibration is not None
                and (graph_trials is None or getattr(graph_trials, "local_only", False))):
            # Leaf-only trials are dispatched below, after support is fixed.
            from .pm25_local import balance_terminal_support
            fitted_tree, support_adjustments = balance_terminal_support(
                fitted_tree, X_obs, blocks, disc_mask, val_mask, budget)
        if pooled or support_adjustments:
            fitted_tree = fit_discovery_leaf_candidates(
                fitted_tree, X_obs, predictions, y_arr, disc_mask, candidate_order, baseline_id=base)
        if rain_local_search is not None:
            # Capture original support before a rollback or prune can merge
            # a problematic region into another. Never rank local trial IDs.
            from .group_optimization import development_uniform_review
            regions = [(leaf.node_id, mask) for leaf, mask in
                       _discovery_leaves(fitted_tree, X_obs, disc_mask | probes | val_mask)]
            # Keep the original observable partition for a local fallback after pruning.
            delivery_partition = fitted_tree
            uniform_candidate, uniform_review = development_uniform_review(
                predictions, candidate_order, y_arr, blocks, disc_mask, val_mask,
                probes & ~disc_mask, regions, base, budget, local_peak_limit, rain_local_search,
                min_relative_gain, min_block_win_fraction)
        if fitted_tree.condition is not None:
            fitted_tree,local = optimize(fitted_tree,X_obs,predictions,y_arr,blocks,
                                        disc_mask,val_mask,base,budget,min_relative_gain,min_block_win_fraction,
                                        peak_limit=local_peak_limit, rain_local_search=rain_local_search,
                                        discovery_probes=probes & ~disc_mask, graph_trials=graph_trials,
                                        protect_station_groups=protect_station_groups,
                                        station_specialists=station_specialists,
                                        station_anchors=(station_calibration or {}).get("anchors") if station_search else None)
            if support_adjustments:
                local["support_adjustments"] = support_adjustments
            for entry in local["groups"]:
                for key in entry.get("trial_keys", ()):
                    supplied_predictions[key] = predictions[key]
    if pooled:
        local["pooled_siblings"] = pooled
    rollback_base = base if local.get("local_repair") or rain_local_search is not None or protect_station_groups else None
    pruned_tree, pruned_log = prune_honest_tree(
        fitted_tree,
        X_obs,
        predictions,
        y_arr,
        blocks,
        val_mask,
        budget=budget,
        min_relative_gain=min_relative_gain,
        min_block_win_fraction=min_block_win_fraction,
        max_boundary_jump_ratio=max_boundary_jump_ratio,
        prune_on_boundary_jump=prune_on_boundary_jump,
        rollback_base=rollback_base,
        protect_station_groups=protect_station_groups,
        rain_local_search=rain_local_search,
        discovery_mask=disc_mask, discovery_probes=probes, local_peak_limit=local_peak_limit,
    )

    # A comparator tree would itself start a second grouping search.
    sklearn_pruned = None
    if not uniform_only:
        sklearn_tree_fitted = propose_honest_sklearn_tree(
            X_obs,
            {key:predictions[key] for key in candidate_order},
            y_arr,
            disc_mask,
            observable_features=obs_cols,
            baseline_id=base,
            budget=budget,
            seed=seed,
        )
        sklearn_pruned, _ = prune_honest_tree(
            sklearn_tree_fitted,
            X_obs,
            predictions,
            y_arr,
            blocks,
            val_mask,
            budget=budget,
            min_relative_gain=min_relative_gain,
            min_block_win_fraction=min_block_win_fraction,
            max_boundary_jump_ratio=max_boundary_jump_ratio,
            prune_on_boundary_jump=prune_on_boundary_jump,
        )

    # 1. Policy: Global Best (frozen on discovery + honest_validation).
    local_uniform, _ = _best_candidate_on_mask(
        predictions, y_arr, disc_mask | val_mask, candidate_order, baseline_id=base
    )
    control_winner = local_uniform
    if uniform_only:
        # Validation may veto the frozen winner, never replace it.
        local_uniform = raw_tree.candidate_id
    # Diagnostics are reserved within the challenger only. The two raw
    # benchmarks retain the original, complete development sample.
    control_validation = val_mask | diagnostic
    controls, control_order, global_best_id = predictions, candidate_order, control_winner
    if station_controls is not None:
        if (not protect_station_groups or base not in station_controls
                or not np.array_equal(station_controls[base], predictions[base])
                or any(np.shape(p) != (n,) or not np.isfinite(p).all() for p in station_controls.values())):
            raise ValueError("Invalid station control panel")
        controls, control_order = station_controls, list(station_controls)
        global_best_id, _ = _best_candidate_on_mask(
            controls, y_arr, disc_mask | control_validation, control_order, baseline_id=base)
    global_conf_pred = controls[global_best_id]

    # 2. Policy: Fixed Spatiotemporal Stratum (frozen on discovery + honest_validation).
    strata = (
        np.asarray(fixed_strata, dtype=object)
        if fixed_strata is not None
        else derive_default_fixed_strata(X_obs, blocks)
    )
    fixed_policy = fit_fixed_stratum_policy(
        strata,
        controls,
        y_arr,
        disc_mask,
        control_validation,
        blocks,
        control_order,
        budget=budget,
        baseline_id=base,
    )
    # 3. Policy: Frozen Pruned Dynamic Regime Policy.
    original_partition = fitted_tree
    if (fallback_to_honest_sklearn_on_collapse and not pooled and not local["groups"]
            and sklearn_pruned is not None and sklearn_pruned.condition is not None):
        # Strict validation-only comparison (never inspect conf_mask for selection).
        use_rescue = pruned_tree.condition is None
        if not use_rescue:
            v_ds, _, _ = _policy_predictions(pruned_tree, X_obs, predictions, val_mask)
            v_sk, _, _ = _policy_predictions(sklearn_pruned, X_obs, predictions, val_mask)
            r_ds = _metrics_from_errors(v_ds, y_arr, val_mask)["RMSE"]
            r_sk = _metrics_from_errors(v_sk, y_arr, val_mask)["RMSE"]
            use_rescue = math.isfinite(r_sk) and (not math.isfinite(r_ds) or r_sk < 0.90 * r_ds)
        if use_rescue:
            pruned_tree = sklearn_pruned
            original_partition = sklearn_tree_fitted
            proposer_origin = f"{proposer_origin}->sklearn_honest_rescue"
    # Check the final partition before opening the confirmation set, including a rescued tree.
    stability = []
    if adaptive_sampling and pruned_tree.condition is not None:
        for leaf, subset in _discovery_leaves(pruned_tree, X_obs, disc_mask):
            supported = (subset.sum() >= budget.min_leaf_samples and
                         len(np.unique(blocks[subset])) >= budget.min_independent_units)
            selected = leaf.candidate_id
            checks = []
            if (subset & added_mask).any():
                for panel in (initial_mask, added_mask):
                    use = subset & panel
                    checks.append(_best_candidate_on_mask(
                        predictions, y_arr, use, candidate_order, baseline_id=base
                    )[0] if use.any() else None)
            if local["groups"]:
                # Each retained leaf must hold its gain on each disjoint panel.
                stable = supported
                for panel, winner in zip((initial_mask,added_mask),checks):
                    use = subset & panel
                    if not winner or _metrics_from_errors(predictions[selected],y_arr,use)["RMSE"] > (
                            _metrics_from_errors(predictions[winner],y_arr,use)["RMSE"]+1e-6):
                        stable = False
            else:
                stable = supported and all(w == selected for w in checks)
            stability.append(dict(leaf=leaf.node_id, rows=int(subset.sum()), winners=checks, stable=bool(stable)))
        if not all(item["stable"] for item in stability):
            # Supplied node labels need not be unique. Match by traversal order.
            checks_by_leaf = iter(stability)
            def fallback(node):
                if node.condition is None:
                    stable = next(checks_by_leaf)["stable"]
                    if stable:
                        return node
                    pruned_log.append(dict(node_id=node.node_id,reason="insufficient_or_unstable_discovery"))
                    if rollback_base is not None:
                        return RegimeNode(node_id=node.node_id,candidate_id=rollback_base,reason="local_baseline_fallback")
                    return RegimeNode(node_id=node.node_id,candidate_id=local_uniform,
                                      reason="insufficient_or_unstable_discovery")
                return node.model_copy(update=dict(left=fallback(node.left),right=fallback(node.right)))
            pruned_tree = fallback(pruned_tree)
            pruned_tree, extra_log = prune_honest_tree(
                pruned_tree,X_obs,predictions,y_arr,blocks,val_mask,budget=budget,
                min_relative_gain=min_relative_gain,min_block_win_fraction=min_block_win_fraction,
                max_boundary_jump_ratio=max_boundary_jump_ratio,prune_on_boundary_jump=prune_on_boundary_jump,
                rollback_base=rollback_base, rain_local_search=rain_local_search,
                protect_station_groups=protect_station_groups,
                discovery_mask=disc_mask, discovery_probes=probes, local_peak_limit=local_peak_limit,
                original_partition=original_partition)
            pruned_log.extend(extra_log)
    freeze_review = {}
    ungated_tree = pruned_tree
    from .pm25_local import SPATIAL_CLIP, recover_station
    # A clipped spatial blend is proposed only when the original PM10
    # root is ineligible. Review the raw root first so its failure can
    # trigger that predeclared repair. The blend must pass again below.
    spatial_recovery = bool(station_search and station_repairs and SPATIAL_CLIP in station_repairs)
    if independent_groups and not respect_explicit_leaves and local_peak_limit is not None:
        pruning = dict(min_relative_gain=min_relative_gain, min_block_win_fraction=min_block_win_fraction,
                       max_boundary_jump_ratio=max_boundary_jump_ratio,
                       prune_on_boundary_jump=prune_on_boundary_jump)
        pruned_tree, freeze_review = _guard_frozen_groups(
            pruned_tree, X_obs, predictions, y_arr, blocks, disc_mask, val_mask,
            probes & ~disc_mask, base, local_uniform, local_peak_limit, budget, pruning,
            rain_local_search=rain_local_search,
            candidate_order=frozen_keys if uniform_only and rain_local_search is not None else candidate_order,
            protect_station_groups=protect_station_groups, original_partition=original_partition,
            pending_station_screen=station_search and not spatial_recovery)
        pruned_log.extend(freeze_review.get("repruned", []))
    # No confirmation observations, including the decision to use a
    # substitute, may affect the frozen configuration.
    if station_search and pruned_tree.condition is not None:
        from .pm25_local import uniform_review as review_station_root
        observed_support = disc_mask | probes | val_mask | diagnostic
        routed, _ = assign_tree_candidates(pruned_tree, X_obs, mask=observed_support)
        keys = set(routed[observed_support])
        if len(keys) == 1 and base not in keys:
            key = next(iter(keys))
            panels = review_station_root(pruned_tree, X_obs, predictions[key], predictions[base],
                                         y_arr, blocks, disc_mask, probes & ~disc_mask, val_mask,
                                         budget, min_relative_gain, min_block_win_fraction, local_peak_limit)
            freeze_review["single_route"] = dict(candidate=key, panels=panels)
            if all(panel["passed"] for panel in panels.values()):
                freeze_review["verified_root"] = key
                pruned_tree = RegimeNode(node_id=pruned_tree.node_id, candidate_id=key,
                                         reason="uniform_revalidated")
    # Prefer a bounded spatial blend to a bare ratio or an unverified tree.
    # The regional tree remains available if no such correction qualifies.
    if (spatial_recovery and freeze_review.get("verified_root") in (None, "pm25.robust/bias.prior_series_ratio")):
        from .group_optimization import Blend
        choices = {**predictions, **station_repairs}
        source, checks = recover_station(
            ungated_tree, X_obs, choices, [*candidate_order, *station_repairs], y_arr, blocks,
            disc_mask, probes & ~disc_mask, val_mask, budget, local_peak_limit,
            margin=min_relative_gain, win_fraction=min_block_win_fraction)
        freeze_review["station_recovery"] = checks
        if source is not None:
            key = "station_recovered_blend"
            if key in choices or key in local["recipes"]:
                raise ValueError("Duplicate station correction")
            predictions[key] = Blend(choices[SPATIAL_CLIP], choices[source], .5)
            local["recipes"][key] = dict(operation="spatial.blend", parents=[SPATIAL_CLIP, source], weight=.5)
            freeze_review["verified_root"] = key
            pruned_tree = RegimeNode(node_id=pruned_tree.node_id, candidate_id=key,
                                     reason="station_recovery")
    repair_report = None
    prepared_quiet = None
    # A recovered spatial blend is still a frozen candidate. Give it the
    # same diagnostic veto and repair path before opening confirmation.
    if (station_search and diagnostic.any()
            and (pruned_tree.condition is not None or freeze_review.get("verified_root"))):
        from .pm25_local import repair_groups, moderate_shift, correction_guard
        alternatives, new_recipes = dict(predictions), {}
        if station_repairs:
            if any(k not in (station_specialists or {}) or alternatives[k] is not station_repairs[k]
                   for k in alternatives.keys() & station_repairs.keys()):
                raise ValueError("Duplicate station repair source")
            alternatives.update(station_repairs)
        visible = np.where(conf_mask, np.nan, y_arr)
        backup, changes = repair_groups(
            pruned_tree, X_obs, alternatives, new_recipes, visible, blocks,
            disc_mask, probes & ~disc_mask, val_mask, diagnostic, candidate_order, budget,
            min_relative_gain, min_block_win_fraction, local_peak_limit, station_audit,
            tuple(station_repairs or ()), allow_split=not uniform_only)
        damped = (moderate_shift(pruned_tree, X_obs, alternatives, visible, blocks,
                                 diagnostic, local_peak_limit)
                  if pruned_tree.condition is not None else None)
        if changes or damped:
            incumbent, keys, _ = _policy_predictions(pruned_tree, X_obs, predictions, diagnostic)
            collapsed = pruned_tree.condition is not None and len(set(keys[diagnostic])) < 2
            primary = station_audit(incumbent, diagnostic)
            severe = any(item["local_risk"]["severe_blocks"] for item in changes)
            activate = bool(changes) and (severe or collapsed or primary["status"] == "failed")
            # A failed search for a substitute is not a veto of a verified
            # spatial blend. Keep it frozen for the normal independent audit
            # unless it breached the local peak limit.
            retain_recovery = (activate and not severe and pruned_tree.reason == "station_recovery"
                               and backup.condition is None and backup.candidate_id == base)
            if retain_recovery:
                activate = False
            if (not activate and damped and primary["status"] == "checked"
                    and not correction_guard(predictions[base][diagnostic], incumbent[diagnostic],
                                             visible[diagnostic], local_peak_limit)["passed"]):
                # Diagnostic comparisons must also be out of sample. Never
                # replace the frozen full-development benchmarks above.
                compare_id, _ = _best_candidate_on_mask(
                    controls, y_arr, disc_mask | val_mask, control_order, baseline_id=base)
                compare_fixed = fit_fixed_stratum_policy(
                    strata, controls, y_arr, disc_mask, val_mask, blocks, control_order,
                    budget=budget, baseline_id=base)
                fixed = np.array([controls[compare_fixed["stratum_mapping"].get(
                    strata[i], compare_fixed["default_candidate"])][i] for i in np.flatnonzero(diagnostic)])
                target = visible[diagnostic]
                loss = np.mean((incumbent[diagnostic] - target) ** 2)
                beats_controls = (not collapsed
                                  and loss < np.mean((controls[compare_id][diagnostic] - target) ** 2)
                                  and loss <= np.mean((fixed - target) ** 2))
                if not beats_controls:
                    backup, new_recipes, changes = damped
                    activate = True
            freeze_review["repair_screen"] = dict(
                activated=activate, severe=severe, collapsed=collapsed, primary_status=primary["status"],
                reason=primary.get("reason"), affected_groups=len(changes))
            if retain_recovery:
                freeze_review["repair_screen"]["retained_for_confirmation"] = pruned_tree.candidate_id
            if (activate and uniform_only and station_calibration
                    and station_calibration.get("paired_training") and station_calibration.get("live")
                    and backup.condition is None and backup.candidate_id == base
                    and freeze_review.get("verified_root") == pruned_tree.candidate_id):
                # Before withdrawing a uniform predictor, check the bounded
                # version of that same predictor. Never retry a runner-up.
                from .pm25_local import bounded_uniform_recovery
                prepared_quiet = bounded_uniform_recovery(
                    pruned_tree, X_obs, predictions, visible, blocks, disc_mask, val_mask,
                    probes & ~disc_mask, diagnostic, station_calibration, budget,
                    local_peak_limit, min_relative_gain, min_block_win_fraction,
                    station_audit, freeze_review["repair_screen"])
                if prepared_quiet is not None:
                    activate = False
                    freeze_review["repair_screen"]["activated"] = False
            if activate:
                repair_report = dict(diagnostic_dates=[str(x) for x in np.unique(blocks[diagnostic])],
                                     original_tree=pruned_tree.model_dump(), changes=changes,
                                     original_fingerprint=conf_fp)
                pruned_tree, predictions = backup, alternatives
                freeze_review.pop("verified_root", None)
                if backup.condition is None and backup.candidate_id != base:
                    freeze_review["verified_root"] = backup.candidate_id
                local["recipes"].update(new_recipes)
    if station_search and station_calibration and diagnostic.any():
        from .pm25_local import guard_quiet_periods
        safe_policy, detail = prepared_quiet or guard_quiet_periods(
            pruned_tree, X_obs, predictions, np.where(conf_mask, np.nan, y_arr), blocks, disc_mask,
            station_calibration, local_peak_limit, min_relative_gain, min_block_win_fraction,
            budget, val_mask, probes & ~disc_mask, uniform_only=uniform_only,
            upstream=local["recipes"])
        freeze_review["quiet_review"] = detail
        if safe_policy:
            prior = pruned_tree
            pruned_tree, recipes, changes = safe_policy
            local["recipes"].update(recipes)
            # Preserve every earlier repair obligation. No split was changed
            # by the limit, so traversal positions still identify the leaves.
            by_leaf = {c["leaf"]: c for c in (repair_report or {}).get("changes", [])}
            by_leaf.update({c["leaf"]: c for c in changes})
            repair_report = dict(diagnostic_dates=[str(x) for x in np.unique(blocks[diagnostic])],
                                 original_tree=prior.model_dump(), changes=list(by_leaf.values()),
                                 original_fingerprint=conf_fp, previous=repair_report)
            if freeze_review.get("verified_root"):
                if pruned_tree.candidate_id == base:
                    freeze_review.pop("verified_root")
                else:
                    freeze_review["verified_root"] = pruned_tree.candidate_id
    if (not uniform_only and station_search and station_calibration and station_calibration.get("live")
            and station_calibration.get("paired_training") and diagnostic.any()
            and independent_groups and not respect_explicit_leaves):
        from .pm25_fallback import contrast_rescue
        # A surviving method must never be replaced by the rescue.
        exposed = disc_mask | probes | val_mask | diagnostic
        survivors = {leaf.candidate_id for leaf, _ in _discovery_leaves(pruned_tree, X_obs, exposed)}
        partial = len(survivors) > 1
        if base in survivors and (not partial or station_calibration.get("direction_fit") is not None):
            pool = {**predictions, **(station_repairs or {}), **(station_specialists or {})}
            log = dict(source=station_calibration["live"])
            freeze_review["partial_extension" if partial else "contrast_rescue"] = log
            proposed = contrast_rescue(
                X_obs, pool, station_calibration, np.where(exposed, y_arr, np.nan),
                blocks, disc_mask, probes & ~disc_mask, val_mask, diagnostic, budget,
                min_relative_gain, min_block_win_fraction, local_peak_limit, station_audit,
                max_boundary_jump_ratio, log, retained=pruned_tree if partial else None)
            if proposed is not None:
                tree, X_obs, changes, recipes = proposed
                from .group_optimization import materialize
                if recipes.keys() & (pool.keys() | local["recipes"].keys()):
                    raise ValueError("Ambiguous regional adjustment")
                for spec in recipes.values():
                    source = spec["parents"][1]
                    supplied_predictions[source] = pool[source]
                    if "direction" in spec:
                        # A bounded IDW proposal is not the raw spatial signal.
                        live = station_calibration["live"]
                        series = station_calibration["series"]
                        if (spec["parents"][2:] != [live] or live in recipes
                                or any(live in bank and not np.array_equal(bank[live], series)
                                       for bank in (pool, supplied_predictions))):
                            raise ValueError("Ambiguous regional spatial input")
                        supplied_predictions[live] = pool[live] = series
                materialize(pool, recipes, recipes)
                local["recipes"].update(recipes)
                if partial:
                    # Leaf positions have not changed. Preserve every earlier
                    # review obligation for the unmodified branches.
                    by_leaf = {c["leaf"]: c for c in (repair_report or {}).get("changes", [])}
                    by_leaf.update({c["leaf"]: c for c in changes})
                    changes = list(by_leaf.values())
                repair_report = dict(diagnostic_dates=[str(x) for x in np.unique(blocks[diagnostic])],
                                     original_tree=pruned_tree.model_dump(), changes=changes,
                                     original_fingerprint=conf_fp, previous=repair_report)
                freeze_review.pop("verified_root", None)
                pruned_tree, predictions = tree, pool
    # Evaluate a single, training-based uniform IDW challenger independently.
    # This is before any confirmation support/labels are used. The original
    # global and fixed predictors are left intact, including the raw IDW.
    if (station_search and diagnostic.any() and station_calibration
            and station_calibration.get("paired_training") and station_calibration.get("live")
            and station_calibration.get("direction_fit") is not None and automatic_routing
            and automatic_routing.get("launch_groups") and not freeze_review.get("verified_root")
            and not freeze_review.get("local_vetoes")):
        from .pm25_direction import DONOR_CONSENSUS, uniform_challenge
        log = freeze_review["donor_screen"] = {}
        exposed = disc_mask | probes | val_mask | diagnostic
        incumbent, _, _ = _policy_predictions(pruned_tree, X_obs, predictions, exposed)
        option = uniform_challenge(
            X_obs, predictions[base], incumbent, np.where(exposed, y_arr, np.nan), blocks,
            disc_mask, probes & ~disc_mask, val_mask, diagnostic, station_calibration,
            budget, min_relative_gain, min_block_win_fraction, local_peak_limit,
            station_audit, original_partition, log)
        if option is not None:
            key = DONOR_CONSENSUS
            values, recipe = option
            if key in predictions or key in controls or key in local["recipes"]:
                raise ValueError("Ambiguous PM2.5 donor consensus")
            predictions = {**predictions, key: values}
            local["recipes"][key] = recipe
            repair_report = dict(diagnostic_dates=[str(x) for x in np.unique(blocks[diagnostic])],
                                 original_tree=pruned_tree.model_dump(), previous=repair_report,
                                 changes=[dict(leaf=0, selected=key, group=pruned_tree.node_id)],
                                 original_fingerprint=conf_fp)
            freeze_review["verified_root"] = key
            pruned_tree = RegimeNode(node_id=pruned_tree.node_id, candidate_id=key,
                                     reason="verified_donor_consensus")
    if station_search and pruned_tree.condition is None and pruned_tree.candidate_id != base:
        key = pruned_tree.candidate_id
        vetoes = _uniform_region_vetoes(
            original_partition, X_obs, predictions[key], predictions[base], y_arr, blocks,
            disc_mask, val_mask, probes & ~disc_mask, budget, local_peak_limit, key)
        freeze_review["regional_screen"] = dict(candidate=key, passed=not vetoes)
        if vetoes:
            freeze_review["local_vetoes"].extend(vetoes)
            freeze_review.pop("verified_root", None)
            freeze_review.update(selected=base, fallback=base, reason="local_veto")
            screen = freeze_review.get("repair_screen", {})
            if "retained_for_confirmation" in screen:
                screen["withdrawn_after_region_check"] = screen.pop("retained_for_confirmation")
            pruned_tree = RegimeNode(node_id=pruned_tree.node_id, candidate_id=base,
                                     reason="local_baseline_fallback")
    # Extra routing variables must not change nearest neighbours in any boundary review.
    boundary_features = X_obs
    # Only a verified daily paired series with no remaining approved option
    # may enter the transfer search. Do not reopen a veto or a holdout.
    if (station_search and diagnostic.any() and station_calibration
            and station_calibration.get("verified_daily") and station_calibration.get("paired_training")
            and station_calibration.get("live") and station_calibration.get("direction_fit") is not None
            and automatic_routing and automatic_routing.get("launch_groups")
            and independent_groups and not uniform_only and not respect_explicit_leaves
            and not freeze_review.get("verified_root") and not freeze_review.get("local_vetoes")
            and all(node.candidate_id == base for node, _ in
                    _discovery_leaves(pruned_tree, X_obs, disc_mask))):
        from .pm25_station_transfer import propose
        log = freeze_review["transfer"] = {}
        exposed = disc_mask | probes | val_mask | diagnostic
        option = propose(X_obs, station_controls, station_calibration, np.where(exposed, y_arr, np.nan),
                         blocks, disc_mask, probes & ~disc_mask, val_mask, diagnostic, budget,
                         min_relative_gain, min_block_win_fraction, local_peak_limit,
                         station_audit, max_boundary_jump_ratio, original_partition, log)
        if option is not None:
            tree, X_obs, changes, recipes, bank = option
            if recipes.keys() & (predictions.keys() | controls.keys() | local["recipes"].keys()):
                raise ValueError("Ambiguous station transfer recipe")
            predictions = {**predictions, **{k: bank[k] for k in recipes}}
            local["recipes"].update(recipes)
            repair_report = dict(diagnostic_dates=[str(x) for x in np.unique(blocks[diagnostic])],
                                 original_tree=pruned_tree.model_dump(), changes=changes,
                                 original_fingerprint=conf_fp, previous=repair_report)
            pruned_tree = tree
            if tree.condition is None:
                freeze_review["verified_root"] = tree.candidate_id
    if station_search:
        freeze_review["diagnostic_dates"] = [str(x) for x in np.unique(blocks[diagnostic])]
    # Use only the predeclared inputs here. Even leaves sharing an algorithm
    # or a display name must have their own confirmation support.
    restricted = []
    if (station_audit is not None and protect_station_groups and pruned_tree.condition is not None
            and independent_groups and not respect_explicit_leaves):
        pruned_tree, restricted = _restrict_station_regions(
            pruned_tree, X_obs, blocks, conf_mask, base, budget)
        if restricted:
            freeze_review["restricted_leaves"] = restricted
            if repair_report:
                withdrawn = {item["leaf"] for item in restricted}
                repair_report["changes"] = [
                    dict(item, selected=base, withdrawal="unconfirmed_region")
                    if item["leaf"] in withdrawn else item for item in repair_report["changes"]]
    # Compare a guarded PM2.5 tree to the actual fallback before opening
    # confirmation. Raw benchmark policies are not deliverable alternatives.
    if ((station_controls is not None or restricted) and protect_station_groups and freeze_review
            and rain_local_search is None and (pruned_tree.condition is not None or repair_report)):
        from .pm25_local import station_gain
        checks = {}
        for phase, mask in (("development", disc_mask), ("validation", val_mask)):
            values, _, leaves = _policy_predictions(pruned_tree, X_obs, predictions, mask)
            detail = {}
            boundary = audit_boundary_jumps(
                boundary_features, values, leaves, predictions[base], mask,
                max_boundary_jump_ratio=max_boundary_jump_ratio)
            detail["passed"] = bool(mask.any() and not boundary["excessive"] and station_gain(
                values[mask], predictions[base][mask], y_arr[mask], blocks[mask],
                min_relative_gain, min_block_win_fraction, detail))
            detail["boundary"] = boundary
            checks[phase] = detail
        freeze_review["station_gain"] = checks
        if (repair_report or restricted) and not all(x["passed"] for x in checks.values()):
            freeze_review.pop("verified_root", None)
            if restricted:
                # The smaller policy was not safe on the original dates.
                # Do not nominate a different candidate with this holdout.
                freeze_review["restriction_failed"] = True
                pruned_tree = RegimeNode(node_id=pruned_tree.node_id, candidate_id=base,
                                         reason="unconfirmed_region")
    # Rain retains the single predictor selected before confirmation.
    frozen_uniform = (pruned_tree.candidate_id if rain_local_search is not None
                      and pruned_tree.condition is None and pruned_tree.candidate_id != base else None)
    daily_delivery = None
    if rain_local_search is not None and independent_groups and fixed_strata is not None and not respect_explicit_leaves:
        from .rain_delivery import freeze_policy
        daily_delivery = freeze_policy(
            X_obs, predictions, np.where(conf_mask, np.nan, y_arr), blocks, disc_mask, val_mask, base, budget,
            pruned_tree, uniform_candidate, regions, candidate_order, strata, rain_local_search,
            local_peak_limit, min_relative_gain, min_block_win_fraction, max_boundary_jump_ratio,
            confirmation=conf_mask, partition=delivery_partition, recipes=local["recipes"],
            probes=probes & ~disc_mask, uniform_only=uniform_only)
    fixed_conf_pred = np.full(n, np.nan, dtype=float)
    for idx in np.flatnonzero(conf_mask):
        cid = fixed_policy["stratum_mapping"].get(strata[idx], fixed_policy["default_candidate"])
        fixed_conf_pred[idx] = controls[cid][idx]
    dyn_conf_pred, dyn_cands, dyn_leaves = _policy_predictions(pruned_tree, X_obs, predictions, conf_mask)

    global_metrics = _metrics_from_errors(global_conf_pred, y_arr, conf_mask)
    fixed_metrics = _metrics_from_errors(fixed_conf_pred, y_arr, conf_mask)
    dynamic_metrics = _metrics_from_errors(dyn_conf_pred, y_arr, conf_mask)
    sklearn_metrics = None
    if sklearn_pruned is not None:
        sk_conf_pred, _, _ = _policy_predictions(sklearn_pruned, X_obs, predictions, conf_mask)
        sklearn_metrics = _metrics_from_errors(sk_conf_pred, y_arr, conf_mask)

    boundary_audit = audit_boundary_jumps(
        boundary_features,
        dyn_conf_pred,
        dyn_leaves,
        global_conf_pred,
        conf_mask,
        max_boundary_jump_ratio=max_boundary_jump_ratio,
    )

    conf_idx = np.flatnonzero(conf_mask)
    bootstrap_vs_global = _cluster_paired_rmse_ci(
        (dyn_conf_pred[conf_idx] - y_arr[conf_idx]) ** 2,
        (global_conf_pred[conf_idx] - y_arr[conf_idx]) ** 2,
        blocks[conf_idx],
    )
    bootstrap_vs_fixed = _cluster_paired_rmse_ci(
        (dyn_conf_pred[conf_idx] - y_arr[conf_idx]) ** 2,
        (fixed_conf_pred[conf_idx] - y_arr[conf_idx]) ** 2,
        blocks[conf_idx],
    )

    # Confirm block-level wins of dynamic_regime over global_best and fixed_stratum.
    conf_blocks = np.unique(blocks[conf_mask])
    wins_global, wins_fixed = 0, 0
    for blk in conf_blocks:
        bm = conf_mask & (blocks == blk)
        r_dyn = _metrics_from_errors(dyn_conf_pred, y_arr, bm)["RMSE"]
        r_glob = _metrics_from_errors(global_conf_pred, y_arr, bm)["RMSE"]
        r_fix = _metrics_from_errors(fixed_conf_pred, y_arr, bm)["RMSE"]
        if r_dyn < r_glob:
            wins_global += 1
        if r_dyn < r_fix:
            wins_fixed += 1

    active_candidates = sorted({str(c) for c in dyn_cands[conf_mask] if c is not None})
    is_collapsed_to_single = len(active_candidates) <= 1 or pruned_tree.condition is None
    rescue = freeze_review.get("partial_extension") or freeze_review.get("contrast_rescue", {})
    if freeze_review.get("transfer", {}).get("result") == "frozen":
        rescue = freeze_review["transfer"]
    if not is_collapsed_to_single and rescue.get("result") == "frozen":
        # Veto a numerically uniform route; never use held labels to pick
        # another tree or to substitute either of the two methods.
        same = any(np.array_equal(dyn_conf_pred[conf_mask], predictions[k][conf_mask])
                   for k in active_candidates)
        rescue["equivalent_to_single"] = same
        is_collapsed_to_single = same

    if is_collapsed_to_single:
        verdict = "PRUNED_TO_GLOBAL"
    elif (
        dynamic_metrics["RMSE"] < global_metrics["RMSE"]
        and dynamic_metrics["RMSE"] <= fixed_metrics["RMSE"]
        and not boundary_audit["excessive"]
    ):
        verdict = "DYNAMIC_VALIDATED"
    elif fixed_metrics["RMSE"] < dynamic_metrics["RMSE"] and fixed_metrics["RMSE"] < global_metrics["RMSE"]:
        verdict = "FIXED_STRATUM_BETTER"
    else:
        verdict = "KEEP_GLOBAL_DEFAULT"

    if ledger is not None:
        ledger.mark_exposed(conf_fp)
    return {
        "version": VERSION,
        "proposer_origin": proposer_origin,
        "budget": budget.model_dump(),
        "split_blocks": splits["block_counts"],
        **({"rain_allocation": splits["rain_allocation"]} if "rain_allocation" in splits else {}),
        "discovery_fit_rows": int(disc_mask.sum()),
        **({"uniform_routing": automatic_routing} if automatic_routing is not None else {}),
        "initial_partition": dict(origin=proposer_origin, split=raw_tree.condition is not None,
                                  reason=raw_tree.reason, feature=raw_tree.condition.feature if raw_tree.condition else None),
        "freeze_review": freeze_review,
        "before_freeze_review": ungated_tree.model_dump(),
        **({"station_repair": repair_report} if repair_report is not None else {}),
        "discovery_added_rows": int((disc_mask & ~requested_mask).sum()),
        "preflight_added_rows": int((pilot_mask & ~requested_mask).sum()),
        "discovery_stability": stability,
        "sampling_rounds": sampling,
        "supplement_rows": int(added_mask.sum()),
        "confirmation_fingerprint": conf_fp,
        "pruned_log": pruned_log,
        "frozen_tree": pruned_tree.model_dump(),
        **({"daily_delivery": daily_delivery} if daily_delivery is not None else {}),
        **({"frozen_uniform_candidate": frozen_uniform,
            "development_uniform_candidate": uniform_candidate,
            "development_uniform_review": uniform_review} if rain_local_search is not None else {}),
        "group_optimization": local,
        "active_candidates_on_confirmation": active_candidates,
        "global_best_candidate": global_best_id,
        "fixed_stratum_mapping": {str(k): v for k, v in fixed_policy["stratum_mapping"].items()},
        "three_way_confirmation": {
            "equal_sample_count": int(conf_mask.sum()),
            "equal_independent_blocks": int(len(conf_blocks)),
            "global_best": global_metrics,
            "fixed_stratum": fixed_metrics,
            "dynamic_regime": dynamic_metrics,
            "sklearn_honest_tree": sklearn_metrics,
            "dynamic_block_wins_vs_global": f"{wins_global}/{len(conf_blocks)}",
            "dynamic_block_wins_vs_fixed": f"{wins_fixed}/{len(conf_blocks)}",
            "bootstrap_rmse_diff_vs_global": bootstrap_vs_global,
            "bootstrap_rmse_diff_vs_fixed": bootstrap_vs_fixed,
            "boundary_audit": boundary_audit,
        },
        "verdict": verdict,
    }


def build_observable_pair_frame(
    source_0: Sequence[float] | np.ndarray,
    source_1: Sequence[float] | np.ndarray,
    *,
    extra: dict[str, Sequence[Any] | np.ndarray] | None = None,
) -> pd.DataFrame:
    """Build strictly deployment-observable features from two aligned sources."""
    a = np.asarray(source_0, dtype=float)
    b = np.asarray(source_1, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("source_0 and source_1 must be 1D arrays of equal length")
    data: dict[str, Any] = {
        "source_0": a,
        "source_1": b,
        "abs_diff": np.abs(a - b),
        "pair_mean": 0.5 * (a + b),
        "pair_max": np.maximum(a, b),
    }
    if extra:
        for key, vals in extra.items():
            validate_observable_feature(key)
            arr = np.asarray(vals)
            if arr.shape != (len(a),):
                raise ValueError(f"Observable feature '{key}' must have length {len(a)}")
            data[key] = arr
    return pd.DataFrame(data)


def summarize_observable_features(X_obs: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Summarize visible observable features safely without exposing targets or errors."""
    out: dict[str, dict[str, Any]] = {}
    for col in X_obs.columns:
        validate_observable_feature(str(col))
        if pd.api.types.is_numeric_dtype(X_obs[col]):
            vals = X_obs[col].to_numpy(dtype=float)
            fin = vals[np.isfinite(vals)]
            if fin.size:
                out[str(col)] = {
                    "type": "numeric",
                    "min": float(np.min(fin)),
                    "p25": float(np.percentile(fin, 25)),
                    "median": float(np.median(fin)),
                    "p75": float(np.percentile(fin, 75)),
                    "max": float(np.max(fin)),
                }
        else:
            out[str(col)] = {
                "type": "categorical",
                "unique_values": sorted({str(v) for v in X_obs[col].dropna().tolist()})[:16],
            }
    return out


def apply_frozen_policy(
    frozen_tree: RegimeNode | dict[str, Any],
    X_obs: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Deploy a frozen honest-pruned regime tree using only observable inputs."""
    node = frozen_tree if isinstance(frozen_tree, RegimeNode) else RegimeNode(**frozen_tree)
    validate_regime_tree(node, observable_features=list(X_obs.columns), candidate_ids=list(predictions.keys()))
    mask = np.ones(len(X_obs), dtype=bool)
    out, cands, _ = _policy_predictions(node, X_obs, predictions, mask)
    return out, cands
