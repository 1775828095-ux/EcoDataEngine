"""Freeze one operational daily rainfall policy without consulting confirmation outcomes."""
import numpy as np

from .dynamic_regime_selection import _policy_predictions, audit_boundary_jumps
from .group_optimization import _improves, _rain_ranking
from .rain_risk import local_risk


def quarter_policy_tree(policy):
    """Replay a frozen quarter policy with the month feature on native grid slabs."""
    from .dynamic_regime_selection import RegimeCondition, RegimeNode

    if policy["kind"] != "fixed" or not policy.get("strata") or not policy.get("default"):
        raise ValueError("Expected a frozen quarterly policy and a fallback")
    default = policy["default"]
    calendar = RegimeNode(node_id="quarter_default", candidate_id=default)
    for label, candidate in sorted(policy["strata"].items()):
        if label not in {"1", "2", "3", "4"} or not candidate:
            raise ValueError("Grid strata must be frozen quarter identifiers")
        end = 3 * int(label)
        calendar = RegimeNode(node_id="quarter_" + label,
            condition=RegimeCondition(feature="month", op="in", threshold=[end-2, end-1, end]),
            left=RegimeNode(node_id="selected_" + label, candidate_id=candidate), right=calendar)

    def apply_guard(node):
        # A region veto always wins. Elsewhere the calendar, not the old leaf,
        # chooses the candidate, matching assign_policy on the review panel.
        if node.condition is None:
            if not node.candidate_id:
                raise ValueError("Missing candidate on a frozen guard leaf")
            return node if node.candidate_id == default else calendar
        if node.left is None or node.right is None:
            raise ValueError("Incomplete regional guard")
        return node.model_copy(update=dict(left=apply_guard(node.left), right=apply_guard(node.right)))

    if "region_guard" in policy:
        return apply_guard(RegimeNode(**policy["region_guard"]))
    return calendar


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
        if "region_guard" in policy:
            from .dynamic_regime_selection import _discovery_leaves
            guard = RegimeNode(**policy["region_guard"])
            for leaf, scope in _discovery_leaves(guard, features, mask):
                if leaf.candidate_id == policy["default"]:
                    keys[scope] = policy["default"]
    elif policy["kind"] != "uniform":
        raise ValueError("Unknown daily delivery policy")
    values = np.full(len(features), np.nan)
    for key in set(keys[mask]):
        rows = mask & (keys == key)
        values[rows] = predictions[key][rows]
    return values, keys


def freeze_policy(features, predictions, truth, blocks, discovery, validation, base, budget,
                  tree, uniform, regions, original_ids, strata, policy, limit,
                  margin, win_fraction, jump_limit, *, confirmation=None, partition=None, recipes=None, probes=None,
                  uniform_only=False):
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

    def consider(option, *, recovery=None):

        values, keys = assign_policy(option, features, predictions, strata, panel)
        kind = option["kind"]
        entry = dict(kind=kind, algorithms=sorted(set(keys[panel])), eligible=False)
        if recovery is not None:
            entry["recovery"] = recovery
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
    if uniform_only:
        # The fixed-strata comparator is still reported in the research
        # benchmark. It cannot start a second search behind a uniform decision.
        return dict(selected=allowed[0][1] if allowed else None, candidates=evidence,
                    stratum_vetoes=[], local_recovery=[], confirmation_feature_coverage=coverage,
                    confirmation_labels_used_for_selection=False,
                    selection_basis="uniform_development_with_validation_veto")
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
    # A failed full-domain or calendar plan must not erase safe subregions.
    # Recovery is resolved before opening confirmation. Never retry a failed
    # confirmation, or replace an existing eligible plan on its evidence.
    recovery = []
    if not allowed and partition is not None and partition.condition is not None:
        from .dynamic_regime_selection import evaluate_condition
        from .group_optimization import Blend, MAX_ROUNDS
        probes = np.zeros_like(panel) if probes is None else np.asarray(probes, dtype=bool)
        if probes.shape != panel.shape or (probes & validation).any() or (
                confirmation is not None and (probes & confirmation).any()):
            raise ValueError("Daily risk probes must stay on the development panel")
        full = np.ones(len(features), dtype=bool)

        def map_leaves(node, scope, decision):
            if node.condition is None:
                key = decision(node.node_id, scope)
                return node.model_copy(update=dict(candidate_id=key, reason="local_daily_recovery"))
            left = evaluate_condition(features, node.condition)
            return node.model_copy(update=dict(left=map_leaves(node.left, scope & left, decision),
                                               right=map_leaves(node.right, scope & ~left, decision)))

        if mapping:
            fixed = dict(kind="fixed", default=base, strata=mapping)
            vals, ids = assign_policy(fixed, features, predictions, strata, panel | probes)
            blocked = []

            def guard(name, scope):
                if not np.any(ids[scope & panel] != base):
                    return base
                dev, val = scope & discovery, scope & validation
                good = (screen(vals, dev, "development")["safe"]
                        and screen(vals, val, "validation")["safe"]
                        and (not (scope & probes).any()
                             or screen(vals, scope & (discovery | probes), "development")["safe"]))
                # The same calendar rule must have scheduled coverage in this leaf.
                for label, key in mapping.items():
                    cells = scope & (strata == label)
                    if (cells & panel).any() and not covered("fixed_local", name, key, cells):
                        good = False
                if not good:
                    blocked.append(name)
                return "keep_calendar" if good else base

            guard_tree = map_leaves(partition, full, guard)
            if blocked:
                consider(dict(fixed, region_guard=guard_tree.model_dump()),
                         recovery=dict(kind="calendar_veto_only", rolled_back=blocked))

        def choose(name, scope):
            dev, val = scope & discovery, scope & validation
            log = dict(group=name, development=int(dev.sum()), validation=int(val.sum()),
                       selected=base, evaluated=0, reason="insufficient_support")
            recovery.append(log)
            if any(part.sum() < budget.min_leaf_samples
                   or np.unique(blocks[part]).size < budget.min_independent_units for part in (dev, val)):
                return base
            # Select exactly one discovery winner per original region. Include
            # shrinkage to the background when the unconstrained fit has spikes.
            x, y = background[dev], truth[dev]
            prior = float(np.sqrt(np.mean((x-y)**2)))
            best, score = None, None
            for key in original_ids:
                if key == base:
                    continue
                diff = predictions[key][dev] - x
                norm = float(diff @ diff)
                if not np.isfinite(norm) or norm <= 0:
                    continue
                weight = min(1., float(diff @ (y-x)) / norm)
                if not weight > 0:
                    continue
                for attempt in range(MAX_ROUNDS if recipes is not None else 1):
                    share = weight / (2 ** attempt) if recipes is not None else 1.
                    values = predictions[key] if share == 1. else Blend(predictions[key], background, share)
                    log["evaluated"] += 1
                    if np.sqrt(np.mean((values[dev] - y)**2)) >= prior - 1.e-6:
                        continue
                    if not screen(values, dev, "development")["safe"]:
                        continue
                    if (scope & probes).any() and not screen(values, scope & (discovery | probes), "development")["safe"]:
                        continue
                    rank = _rain_ranking(values[dev], x, y, blocks[dev], limit, policy)
                    if score is None or rank < score:
                        best, score = (key, share, values), rank
            if best is None:
                log["reason"] = "no_safe_development_gain"
                return base
            key, share, values = best
            log.update(candidate=key, share=share, development_rank=score)
            if not covered("dynamic_local", name, key, scope):
                log["reason"] = "missing_confirmation_support"
                return base
            if not screen(values, val, "validation")["safe"] or not _improves(
                    values[val], background[val], truth[val], blocks[val], margin, win_fraction, log):
                log["reason"] = "local_validation_veto"
                return base
            if share < 1.:
                identifier = f"rain_recovery_{len(recovery)}"
                if identifier in predictions:
                    raise ValueError("Daily recovery candidate identifier collision")
                recipes[identifier] = dict(operation="spatial.blend", parents=[key, base], weight=share)
                predictions[identifier] = values
                key = identifier
            log.update(selected=key, reason="verified_local_gain")
            return key

        repaired = map_leaves(partition, full, choose)
        if any(row["selected"] != base for row in recovery):
            consider(dict(kind="dynamic", tree=repaired.model_dump()), recovery=dict(kind="local_refit"))

    selected = min(allowed, key=lambda pair: pair[0])[1] if allowed else None
    return dict(selected=selected, candidates=evidence, stratum_vetoes=vetoes, local_recovery=recovery,
                confirmation_feature_coverage=coverage, confirmation_labels_used_for_selection=False,
                selection_basis="development_rank_with_validation_veto")
