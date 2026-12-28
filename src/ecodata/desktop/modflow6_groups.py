"""Spatial-only development routing for MODFLOW 6 fields and individual scopes."""
import hashlib
import json

import numpy as np
import pandas as pd

from ecodata.algorithms import dynamic_regime_selection as regimes
from ecodata.algorithms.group_optimization import materialize, optimize
from ecodata.algorithms.registered_graph import graph_signature
from ecodata.algorithms.uniform_routing import uniform_first
from .paired_risk import PEAK_LIMIT

POLICY = "modflow6_spatial_v1"


def is_grouped(graph):
    return bool(graph and graph.get("policy") == POLICY)


def signature(graph):
    if not is_grouped(graph):
        return graph_signature(graph)
    return hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()


def _features(xy):
    return pd.DataFrame(xy, columns=["easting", "northing"])


def _partition(support, n):
    # Reuse the scoring queue's spatial units. Alternate whole blocks within
    # successive strips, never put the same unit on both sides of the search.
    blocks = np.full(n, -1, dtype=int)
    for index, block in enumerate(support["blocks"]):
        blocks[block["site_indices"]] = index
    if (blocks < 0).any():
        raise ValueError("空间分块未覆盖全部选型位置")
    side = max(2, round(len(support["blocks"]) ** .5))
    discovery = (blocks // side + blocks % side) % 2 == 0
    return blocks, discovery


def discovery_metrics(values, truth, support):
    """Summarize the original spatial queue without sending review scores to the proposer."""
    blocks, discovery = _partition(support, len(truth))
    errors = np.asarray(values[discovery], float) - truth[discovery]
    _, groups = np.unique(blocks[discovery], return_inverse=True)
    squares = errors ** 2
    by_block = np.sqrt(np.bincount(groups, weights=squares) / np.bincount(groups))
    return dict(rmse=float(np.sqrt(squares.mean())), mae=float(np.abs(errors).mean()),
                points=int(errors.size), block_rmse=float(by_block.mean()),
                sufficient=len(by_block) >= 2 and support["sufficient"])


def _supported_tree(tree, features, blocks, discovery, budget):
    """Remove overspecific subdivisions before looking at validation errors."""
    def visit(node, scope):
        if node.condition is None:
            return node
        mask = regimes.evaluate_condition(features, node.condition)
        for half in (scope & mask, scope & ~mask):
            for phase in (half & discovery, half & ~discovery):
                if (phase.sum() < budget.min_leaf_samples or
                        np.unique(blocks[phase]).size < budget.min_independent_units):
                    return node.model_copy(update=dict(condition=None, left=None, right=None,
                                                       reason="insufficient_spatial_split"))
        return node.model_copy(update=dict(left=visit(node.left, scope & mask),
                                           right=visit(node.right, scope & ~mask)))
    return visit(tree, np.ones(len(blocks), bool))


def propose(xy, truth, support, baseline, graphs, predictions, log):
    """Only selection rows arrive here. Independent confirmation stays sealed."""
    blocks, discovery = _partition(support, len(truth))
    validation = ~discovery
    budget = regimes.resolve_scale_budget(len(truth), blocks)
    log.update(unit="spatial_block", discovery_blocks=int(np.unique(blocks[discovery]).size),
               validation_blocks=int(np.unique(blocks[validation]).size), baseline=baseline)
    if (not support["sufficient"] or
            min(log["discovery_blocks"], log["validation_blocks"]) < budget.min_independent_units):
        log.update(reason="insufficient_spatial_support", launch_groups=False)
        return None
    features = _features(xy)
    margin, wins = .01, .5
    route = uniform_first(features.loc[discovery].reset_index(drop=True),
                          {k: values[discovery] for k, values in predictions.items()},
                          truth[discovery], blocks[discovery], baseline, budget, margin, wins, PEAK_LIMIT)
    for entry in (route.get("risk", {}), route.get("best_review", {})):
        if "severe_days" in entry:
            entry["severe_blocks"] = entry.pop("severe_days")
        if entry.get("axis") in ("time", "date"):
            entry["axis"] = "spatial_block"
    log.update(route)
    if not route["launch_groups"]:
        return None
    tree = regimes.propose_honest_sklearn_tree(
        features, predictions, truth, discovery, baseline_id=baseline, budget=budget)
    tree = _supported_tree(tree, features, blocks, discovery, budget)
    if tree.condition is None:
        log["outcome"] = "no_supported_split"
        return None
    tree, details = optimize(tree, features, predictions, truth, blocks, discovery, validation,
                             baseline, budget, margin, wins, peak_limit=PEAK_LIMIT)
    log["optimization"] = details
    if details["repair_comparison"].get("decision") == "rejected":
        log["outcome"] = "local_repair_not_verified"
        return None
    values, keys, leaves = regimes._policy_predictions(tree, features, predictions, discovery | validation)
    needed = set(keys)
    if len(needed) < 2 or not np.isfinite(values).all():
        log["outcome"] = "no_distinct_local_solution"
        return None
    boundary = regimes.audit_boundary_jumps(features, values, leaves, predictions[baseline], discovery | validation)
    log["boundary"] = boundary
    if boundary["excessive"] or not boundary["straddling_pairs"]:
        log["outcome"] = "boundary_not_verified"
        return None
    recipes = details["recipes"]
    for recipe in recipes.values():
        needed.update(recipe["parents"])
    return dict(policy=POLICY, tree=tree.model_dump(mode="json"), baseline=baseline,
                graphs={key: graph for key, graph in graphs.items() if key in needed},
                recipes=recipes, recipe_order=list(recipes))


def replay(policy, xy, single, run):
    """Apply the frozen tree and graph weights without any reference labels."""
    tree = regimes.RegimeNode.model_validate(policy["tree"])
    base = policy["baseline"]
    features = _features(xy)
    graphs = policy["graphs"]
    recipes = policy["recipes"]
    regimes.validate_regime_tree(tree, observable_features=list(features.columns),
                                 candidate_ids=[base, *graphs, *recipes])
    if base not in ("primary", "support") or any(is_grouped(g) for g in graphs.values()):
        raise ValueError("分组方案的对照源或嵌套算法无效")
    preds = {base: single.values.ravel()}
    for key, graph in graphs.items():
        if key != graph_signature(graph):
            raise ValueError("分组算法与冻结记录不一致")
        preds[key] = run(graph).values.ravel()
    materialize(preds, recipes, policy["recipe_order"])
    values, _, _ = regimes._policy_predictions(tree, features, preds, np.ones(len(xy), bool))
    if not np.isfinite(values).all():
        raise ValueError("分组方案未覆盖全部模型单元")
    return single.copy(data=values.reshape(single.shape))
