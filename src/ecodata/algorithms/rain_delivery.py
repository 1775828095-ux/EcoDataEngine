"""Freeze one operational daily rainfall policy without consulting confirmation outcomes."""
import numpy as np

from .dynamic_regime_selection import _policy_predictions, audit_boundary_jumps
from .group_optimization import _improves, _rain_ranking
from .rain_risk import local_risk


def assign_policy(policy, features, predictions, strata, mask=None):
    """The same observable-only router serves discovery, audit, export and later batches."""
    from .dynamic_regime_selection import RegimeNode
    if mask is None:
        mask = np.ones(len(features), dtype=bool)
    if policy["kind"] == "dynamic":
        values, keys, _ = _policy_predictions(RegimeNode(**policy["tree"]), features, predictions, mask)
        return values, keys
    keys = np.full(len(features), policy["default"], dtype=object)
    if policy["kind"] == "fixed":
        mapping = policy["strata"]
        keys[mask] = [mapping.get(str(s), policy["default"]) for s in np.asarray(strata)[mask]]
    elif policy["kind"] != "uniform":
        raise ValueError("Unknown daily delivery policy")
    values = np.full(len(features), np.nan)
    for key in set(keys[mask]):
        rows = mask & (keys == key)
        values[rows] = predictions[key][rows]
    return values, keys


def freeze_policy(features, predictions, truth, blocks, discovery, validation, base, budget,
                  tree, uniform, regions, original_ids, strata, policy, limit,
                  margin, win_fraction, jump_limit, *, confirmation=None):
    """Only development orders candidates. Validation can veto but never tune a weight."""
    background = predictions[base]
    panel = discovery | validation
    coverage = []
    if confirmation is not None:
        confirmation = np.asarray(confirmation, bool)
        if confirmation.shape != panel.shape or (confirmation & panel).any() or not confirmation.any():
            raise ValueError("Confirmation support must be nonempty and disjoint from discovery and validation")

    def covered(kind, name, key, group):
        if confirmation is None or key == base:
            return True
        days = len(np.unique(blocks[confirmation & group]))
        coverage.append(dict(kind=kind, group=str(name), candidate=key, confirmation_blocks=days,
                             action="retain" if days else "uncovered_keep_background"))
        return days > 0

    def covered_tree(node, scope):
        # Only inspect the input features of scheduled dates, never their outcomes.
        from .dynamic_regime_selection import evaluate_condition
        if node.condition is None:
            if covered("dynamic", node.node_id, node.candidate_id, scope):
                return node
            return node.model_copy(update=dict(candidate_id=base, reason="no_confirmation_support"))
        left = evaluate_condition(features, node.condition)
        return node.model_copy(update=dict(left=covered_tree(node.left, scope & left),
                                           right=covered_tree(node.right, scope & ~left)))

    evidence = []
    allowed = []
    vetoes = []
    if limit is None:
        raise ValueError("Rain policy needs a declared peak limit")

    def screen(values, mask, name):
        if mask.sum() < budget.min_leaf_samples or len(np.unique(blocks[mask])) < budget.min_independent_units:
            return dict(safe=False, phase=name, reason="insufficient_support")
        risk = local_risk(values[mask], background[mask], truth[mask], blocks[mask], limit, policy)
        wet_delta = int(np.sum((values[mask] > 0) != (truth[mask] > 0))
                        - np.sum((background[mask] > 0) != (truth[mask] > 0)))
        return dict(phase=name, occurrence_change=wet_delta,
                    safe=bool(risk["safe"] and wet_delta <= 0), risk=risk)

    def consider(option):
        values, keys = assign_policy(option, features, predictions, strata, panel)
        kind = option["kind"]
        entry = dict(kind=kind, algorithms=sorted(set(keys[panel])), eligible=False)
        evidence.append(entry)
        if kind != "uniform" and len(entry["algorithms"]) < 2:
            entry["reason"] = "collapsed"
            return
        entry["checks"] = [screen(values, discovery, "development"), screen(values, validation, "validation")]
        if not all(r["safe"] for r in entry["checks"]):
            entry["reason"] = "risk_or_occurrence"
            return
        if kind == "fixed":
            for name, region in regions:
                if not any(keys[region & panel] != base):
                    continue
                if not all(screen(values, region & mask, phase)["safe"]
                           for mask, phase in ((discovery, "development"), (validation, "validation"))):
                    entry.update(reason="regional_veto", group=name)
                    return
        if kind != "uniform":
            boundary = audit_boundary_jumps(features, values, keys, background, validation,
                                             max_boundary_jump_ratio=jump_limit)
            entry["boundary"] = boundary
            if boundary["excessive"]:
                entry["reason"] = "boundary_jump"
                return
        rank = _rain_ranking(values[discovery], background[discovery], truth[discovery],
                             blocks[discovery], limit, policy)
        if rank[-1] >= entry["checks"][0]["risk"]["baseline_rmse"] - 1.e-6 or not _improves(
                values[validation], background[validation], truth[validation], blocks[validation],
                margin, win_fraction, entry):
            entry["reason"] = "gain_not_verified"
            return
        entry.update(eligible=True, development_rank=rank)
        allowed.append((rank, option))

    # Only an alternative checked on the original, pre-pruning regions is
    # eligible. A pooled winner cannot bypass a local safety veto.
    if uniform and uniform != base:
        consider(dict(kind="uniform", default=uniform))
    if tree.condition is not None:
        guarded = covered_tree(tree, np.ones(len(features), dtype=bool))
        consider(dict(kind="dynamic", tree=guarded.model_dump()))

    # Calendar strata with no independent support retain the source, even if
    # the descriptive three-way comparison uses a global default there.
    mapping = {}
    for label in np.unique(strata[panel]):
        group = strata == label
        dev, val = group & discovery, group & validation
        if dev.sum() < budget.min_leaf_samples or np.unique(blocks[dev]).size < budget.min_independent_units:
            vetoes.append(dict(stratum=str(label), reason="insufficient_development_support"))
            continue
        # The research comparator has a validation-dependent global default.
        # Freeze an operational winner on discovery alone, using only full-domain IDs.
        key = min(original_ids, key=lambda k: _rain_ranking(
            predictions[k][dev], background[dev], truth[dev], blocks[dev], limit, policy))
        if key == base or not covered("fixed", label, key, group):
            continue
        values = predictions[key]
        record = dict(stratum=str(label), candidate=key)
        checks = [screen(values, dev, "development"), screen(values, val, "validation")]
        if (all(c["safe"] for c in checks)
                and checks[0]["risk"]["rmse"] < checks[0]["risk"]["baseline_rmse"]
                and _improves(values[val], background[val], truth[val], blocks[val], margin, win_fraction, record)):
            mapping[str(label)] = key
        else:
            vetoes.append(dict(record, checks=checks))
    if mapping:
        consider(dict(kind="fixed", default=base, strata=mapping))
    selected = min(allowed, key=lambda pair: pair[0])[1] if allowed else None
    return dict(selected=selected, candidates=evidence, stratum_vetoes=vetoes,
                confirmation_feature_coverage=coverage, confirmation_labels_used_for_selection=False,
                selection_basis="development_rank_with_validation_veto")
