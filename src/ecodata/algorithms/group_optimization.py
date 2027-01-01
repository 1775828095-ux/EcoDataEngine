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
            if recipe.get("operation") == "pm25.station_transfer":
                from .pm25_station_transfer import predict
                a, b = recipe["parents"]
                values[key] = predict(values[a], values[b], recipe)
                continue
            if recipe.get("operation") == "pm25.donor_consensus":
                from .pm25_direction import donor_consensus
                a, b = recipe["parents"]
                values[key] = donor_consensus(values[a], values[b], recipe)
                continue
            if recipe.get("operation") == "pm25.quiet_limit":
                from .pm25_local import limit_shift
                a, b, *live = recipe["parents"]
                values[key] = limit_shift(values[a], values[b], recipe, *(values[k] for k in live))
                continue
            if recipe.get("operation") == "pm25.agreement":
                from .pm25_local import agreement
                values[key] = agreement(*(values[p] for p in recipe["parents"]),
                                        direction=recipe.get("direction"))
                continue
            a, b = recipe["parents"]
            values[key] = blend_fields(values[a], values[b], recipe["weight"])


def _local_risk(candidate, baseline, truth, blocks, limit, *, rain_local_search=None):
    """Screen a leaf against the original source, using the same peak scale as review."""
    if rain_local_search is not None:
        from .rain_risk import local_risk
        return local_risk(candidate, baseline, truth, blocks, limit, rain_local_search)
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


def _peak_bounded_share(base, alternate, truth, blocks, limit, population_rmse):
    """Fit the alternate share on discovery only, under the existing block guard.

    With residual e and shift d, each block imposes A*t² + 2*B*t <= C.
    The source t=0 is feasible. Intersect the upper roots with the
    unconstrained least-squares optimum. No validation or probe rows here.
    """
    e = np.asarray(base, float) - truth
    d = np.asarray(alternate, float) - base
    if not (np.isfinite(d).all() and np.isfinite(e).all() and e.size):
        return 0.
    _, idx = np.unique(blocks, return_inverse=True)
    counts = np.bincount(idx)
    a = np.bincount(idx, weights=d*d)
    b = np.bincount(idx, weights=e*d)
    if a.sum() <= 0 or b.sum() >= 0:
        return 0.
    sq = np.bincount(idx, weights=e*e)
    errors = np.sqrt(sq / counts)
    ceiling = errors + limit * np.maximum(errors, min(population_rmse, np.sqrt(sq.sum()/len(e))))
    slack = np.maximum(0., counts * ceiling**2 - sq)
    moving = a > 0
    a, b, slack = a[moving], b[moving], slack[moving]
    root = np.sqrt(b*b + a*slack)
    # Rationalize the positive-b branch to avoid subtracting nearly equal roots.
    caps = (root - b) / a
    positive = b > 0
    caps[positive] = slack[positive] / (root[positive] + b[positive])
    # Stay inside the feasible interval; the normal risk check runs again
    # after blending (including any independent veto probes).
    return float(min(1., -b.sum()/a.sum(), caps.min() * (1. - 1.e-10)))


def _improves(candidate, previous, ref, blocks, margin, win_fraction, log):
    old_sq = (previous-ref)**2
    new_sq = (candidate-ref)**2
    _, ids = np.unique(blocks, return_inverse=True)
    wins = np.mean(np.bincount(ids, weights=new_sq) <= np.bincount(ids, weights=old_sq))
    old, new = float(np.sqrt(old_sq.mean())), float(np.sqrt(new_sq.mean()))
    log.update(validation_rmse=new, comparator_rmse=old, block_win_fraction=float(wins))
    return bool(np.isfinite(new) and new < old*(1-margin) and wins >= win_fraction)


def _rain_ranking(values, baseline, truth, blocks, limit, policy):
    """Compare admissible alternatives using only development observations."""
    _, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids)

    def errors(x):
        sq = np.square(np.asarray(x, float) - truth)
        return float(np.sqrt(sq.mean())), np.sqrt(np.bincount(ids, weights=sq) / counts)

    rmse, candidate = errors(values)
    reference, prior = errors(baseline)
    delta = candidate - prior
    severe = (delta > policy["absolute"]) & (delta > limit * np.maximum(reference, prior))
    return int(severe.sum()), float(np.max(delta[severe], initial=0.)), rmse


def development_uniform_review(preds, keys, truth, blocks, discovery, validation, probes, groups,
                               base, budget, limit, policy, margin, win_fraction):
    """Check original full-domain algorithms before exposing the sealed panel.

    Apply the same veto to every initial region, even those lost in pruning.
    Probes may veto. They cannot supply fit support or change the ranking.
    """
    log = dict(candidates=[], selected=None, ranking=["severe_blocks", "worst_increase", "rmse"])
    eligible = {}

    def check(key, scope):
        evidence = {}
        for phase, panel in (("development", discovery), ("validation", validation)):
            mask = panel & scope
            if mask.sum() < budget.min_leaf_samples or np.unique(blocks[mask]).size < budget.min_independent_units:
                evidence[phase] = dict(safe=False, samples=int(mask.sum()), reason="insufficient_support")
                continue
            if phase == "development":
                mask = mask | (probes & scope)
            evidence[phase] = _local_risk(preds[key][mask], preds[base][mask], truth[mask],
                                          blocks[mask], limit, rain_local_search=policy)
        return evidence

    for key in keys:
        if key == base:
            continue
        record = dict(candidate=key, eligible=False, groups=[])
        log["candidates"].append(record)
        checks = check(key, discovery | validation | probes)
        record.update(checks)
        if not all(panel["safe"] for panel in checks.values()):
            record["reason"] = "population_risk_or_support"
            continue
        rank = _rain_ranking(preds[key][discovery], preds[base][discovery],
                             truth[discovery], blocks[discovery], limit, policy)
        record["development_rank"] = rank
        reference = np.asarray(preds[base][discovery], float) - truth[discovery]
        if rank[2] >= np.sqrt(np.mean(reference**2)) - 1e-6:
            record["reason"] = "no_development_gain"
            continue
        if not _improves(preds[key][validation], preds[base][validation], truth[validation],
                         blocks[validation], margin, win_fraction, record):
            record["reason"] = "insufficient_validation_gain"
            continue
        for name, scope in groups:
            evidence = check(key, scope)
            record["groups"].append(dict(group=name, safe=all(p["safe"] for p in evidence.values()),
                                         **evidence))
        if not all(row["safe"] for row in record["groups"]):
            record["reason"] = "regional_risk_or_support"
            continue
        record.update(reason="verified", eligible=True)
        eligible[key] = rank
    if eligible:
        log["selected"] = min(eligible, key=eligible.get)
    return log["selected"], log


def rain_uniform_candidate(preds, keys, truth, blocks, discovery, validation, probes,
                           base, budget, limit, policy, margin, win_fraction):
    """Freeze one development-ranked, full-support alternative, then allow a veto only."""
    from .dynamic_regime_selection import _best_candidate_on_mask
    log = dict(screened_out=[])
    for panel in (discovery, validation):
        if panel.sum() < budget.min_leaf_samples or np.unique(blocks[panel]).size < budget.min_independent_units:
            return base, dict(log, reason="insufficient_support")
    _, scores = _best_candidate_on_mask(preds, truth, discovery, keys, baseline_id=base)
    for key in sorted(keys, key=lambda k: scores[k]["RMSE"]):
        if scores[key]["RMSE"] >= scores[base]["RMSE"] - 1e-6:
            break
        mask = discovery | probes
        risk = _local_risk(preds[key][mask], preds[base][mask], truth[mask], blocks[mask],
                           limit, rain_local_search=policy)
        if not risk["safe"]:
            log["screened_out"].append(dict(candidate=key, development=risk))
            continue
        candidate, original = preds[key][validation], preds[base][validation]
        check = _local_risk(candidate, original, truth[validation], blocks[validation],
                            limit, rain_local_search=policy)
        log.update(candidate=key, development=risk, validation=check)
        improves = _improves(candidate, original, truth[validation], blocks[validation],
                             margin, win_fraction, log)
        if improves and check["safe"]:
            return key, dict(log, reason="uniform_verified")
        return base, dict(log, reason="uniform_validation_failed")
    return base, dict(log, reason="no_safe_development_gain")


def optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin, win_fraction,
             *, peak_limit=None, rain_local_search=None, discovery_probes=None, graph_trials=None,
             protect_station_groups=False, station_specialists=None, station_anchors=None):
    """Production always uses the complete repair, followed by the release checks."""
    return _optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget,
                     margin, win_fraction, peak_limit=peak_limit, substitute=True, allow_rollback=True,
                     rain_local_search=rain_local_search, discovery_probes=discovery_probes,
                     graph_trials=graph_trials, protect_station_groups=protect_station_groups,
                     station_specialists=station_specialists, station_anchors=station_anchors)


def _optimize(tree, features, preds, truth, blocks, discovery, validation, base, budget, margin,
              win_fraction, *, peak_limit, substitute, allow_rollback,
              rain_local_search=None, discovery_probes=None, graph_trials=None, bounded_pollutant=False,
              protect_station_groups=False, station_specialists=None, station_anchors=None):
    """Private switches isolate repair actions in offline comparisons only."""
    from .dynamic_regime_selection import evaluate_condition, _best_candidate_on_mask, _policy_predictions
    original = list(preds)
    global_id, _ = _best_candidate_on_mask(preds, truth, discovery, original, baseline_id=base)
    recipes, trials = {}, []
    repair = False
    veto_plan = None
    at_risk = set()
    trial_keys = {}
    trial_logs = {}
    rain = rain_local_search is not None
    station_guard = (protect_station_groups and allow_rollback and not rain
                     and "pollutant_level" in features and peak_limit is not None)
    probes = np.zeros_like(discovery)
    if rain and peak_limit is None:
        raise ValueError("Rain group review requires a peak limit")
    if discovery_probes is not None:
        # Anchors are additional safety observations for every variable.
        # They never count as fitting support or validation samples.
        probes = np.asarray(discovery_probes, dtype=bool)
        if probes.shape != discovery.shape or (probes & validation).any():
            raise ValueError("Risk probes must stay inside discovery blocks")
        probes = probes & ~discovery

    # The population guard can be tighter than one noisy group's guard.
    # Both scales must come exclusively from the original discovery panel.
    pollutant = bounded_pollutant and not rain and "pollutant_level" in features and peak_limit is not None
    population_rmse = (float(np.sqrt(np.mean((preds[base][discovery] - truth[discovery])**2)))
                       if pollutant and discovery.any() else None)

    def risk_on(values, mask):
        return _local_risk(values, preds[base][mask], truth[mask], blocks[mask], peak_limit,
                           rain_local_search=rain_local_search)

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples and
                np.unique(blocks[mask]).size >= budget.min_independent_units)

    def improves(candidate, previous, mask, log):
        return _improves(candidate, previous, truth[mask], blocks[mask], margin, win_fraction, log)

    if graph_trials is not None and substitute:
        from .dynamic_regime_selection import _discovery_leaves
        focus = getattr(graph_trials, "focus_mask", None)
        if focus is not None:
            focus = np.asarray(focus, dtype=bool)
            if focus.shape != discovery.shape:
                raise ValueError("Graph trial focus must align with the development panel")
        # Pre-plan every graph request using only development outcomes. Check
        # validation support, but do not see its losses until all graphs exist.
        jobs = []
        for index, (leaf, scope) in enumerate(_discovery_leaves(tree, features, discovery | validation | probes)):
            train = discovery & scope
            if not supported(train) or not supported(validation & scope):
                continue
            winner, scores = _best_candidate_on_mask(preds, truth, train, original, baseline_id=base)
            focused = focus is not None and bool((focus & train).any())
            # When the source wins, compare the best enhancement with it.
            # Comparing the source with itself would report zero failures.
            compared = min((k for k in original if k != base), key=lambda k: scores[k]["RMSE"], default=base)
            problem = np.abs(preds[compared][train] - truth[train]) > np.abs(preds[base][train] - truth[train]) + 1e-6
            regressions = getattr(graph_trials, "regression_mask", None)
            if regressions is not None:
                problem = regressions(preds[compared][train], preds[base][train], truth[train])
            failures = int(np.count_nonzero(problem))
            screen = train | (scope & probes)
            unsafe = peak_limit is not None and not risk_on(preds[winner][screen], screen)["safe"]
            if station_guard and getattr(graph_trials, "local_only", False):
                # Also offer a replacement if an apparent gain depends on a
                # single part of the development period. No validation losses.
                dates = np.unique(blocks[train])
                if len(dates) < 2 * budget.min_independent_units:
                    continue
                for part in np.array_split(dates, 2):
                    m = train & np.isin(blocks, part)
                    if winner != base and np.sum((preds[winner][m]-truth[m])**2) >= np.sum((preds[base][m]-truth[m])**2):
                        focused = True
            if not (focused or unsafe or (winner == base and scores[base]["RMSE"] > 1e-6)):
                continue
            entry = dict(group=leaf.node_id, failures=failures, compared=compared,
                         graph_rmse={k: v["RMSE"] for k,v in scores.items()})
            jobs.append((not focused, index, train, entry, scope & probes))
        for _, index, train, request, probe_scope in sorted(jobs, key=lambda item: item[:2]):
            extra = graph_trials(request, features, train.copy(), np.where(train, truth, np.nan),
                                 list(original), budget) or {}
            for key, values in extra.items():
                if key in preds and preds[key] is not values:
                    raise ValueError("Duplicate group trial graph identifier")
                if np.shape(values) != truth.shape:
                    raise ValueError("Group trial predictions must align with the full application data")
                preds[key] = values
            if station_guard and getattr(graph_trials, "local_only", False):
                from .pm25_graph_offers import screen_offers
                # A cached prediction can be reused, its eligibility cannot.
                extra = screen_offers(index, request, extra, preds, recipes, base, train,
                                      probe_scope, truth, blocks,
                                      peak_limit, margin, win_fraction, population_rmse)
            trial_keys[index] = list(extra)
            trial_logs[index] = {k: request[k] for k in ("graph_trials", "trial_limit", "recommendation_error")
                                 if k in request}
            trial_logs[index].update(trial_compared=request["compared"], trial_regressions=request["failures"])

    if station_guard and (station_specialists or station_anchors):
        station_specialists = station_specialists or {}
        station_anchors = station_anchors or {}
        if station_anchors.keys() & (preds.keys() | station_specialists.keys()):
            raise ValueError("Duplicate PM2.5 anchor")
        scale = float(np.sqrt(np.mean((truth[discovery]-preds[base][discovery])**2))) if discovery.any() else 0.
        for values in station_anchors.values():
            if np.shape(values) != truth.shape or not np.isfinite(values).all():
                raise ValueError("Invalid PM2.5 calibration series")
        discovery_days = np.unique(blocks[discovery]).size if station_anchors else 0
        shares = {k: _peak_bounded_share(preds[base][discovery], raw[discovery],
                                         truth[discovery], blocks[discovery], peak_limit, scale)
                  for k, raw in station_anchors.items()}
        # A rejected whole-station partition need not disqualify a method
        # inside a different, supported leaf. Plan these offers before any
        # validation scores, leaving the original global candidate unchanged.
        from .dynamic_regime_selection import _discovery_leaves
        if preds.keys() & station_specialists.keys():
            raise ValueError("Duplicate station specialist")
        for key, values in station_specialists.items():
            if np.shape(values) != truth.shape or not np.isfinite(values).all():
                raise ValueError("Station specialist must cover the same finite cohort")
        for index, (_, scope) in enumerate(_discovery_leaves(tree, features, discovery | validation | probes)):
            train = discovery & scope
            if not supported(train) or not supported(validation & scope):
                continue
            current, original_scores = _best_candidate_on_mask(preds, truth, train, original, baseline_id=base)
            dates = np.unique(blocks[train])
            if len(dates) < 2 * budget.min_independent_units:
                continue
            halves = [train & np.isin(blocks, part) for part in np.array_split(dates, 2)]
            screen = train | (scope & probes)
            entry = trial_logs.setdefault(index, {})
            log = entry.setdefault("specialist_trials", {})
            # An unsafe or nonrepeatable winner must not eliminate safe
            # offers before ranking. Probes can veto but cannot train.
            def reference_ok(key):
                if key == base:
                    return True
                return (risk_on(preds[key][screen], screen)["safe"] and
                        all(np.mean((preds[key][m] - truth[m])**2) <
                            np.mean((preds[base][m] - truth[m])**2) for m in halves))

            if not reference_ok(current):
                ranked = sorted(original, key=lambda k: original_scores[k]["RMSE"])
                alternative = next(k for k in ranked if reference_ok(k))
                entry["specialist_reference"] = dict(rejected=current, comparison=alternative)
                current = alternative
            offers = dict(station_specialists)
            blends = {}
            for source, raw in station_anchors.items():
                # Another leaf's outlier must not cap this region. Allow a
                # larger local share only when both discovery halves support
                # it. Keep the station scale in every block risk constraint.
                def fit_share(m):
                    return _peak_bounded_share(
                        preds[base][m], raw[m], truth[m], blocks[m], peak_limit, scale)
                share = fit_share(train)
                if share > shares[source]:
                    # Shrink only the extra shift towards the pooled fit.
                    # Sparse leaves otherwise jump at adjacent thresholds.
                    extra = max(0., min(share, *map(fit_share, halves)) - shares[source])
                    share = shares[source] + extra * (len(dates) / discovery_days)
                if share <= 0:
                    continue
                key = (f"pm25_pooled/{source}" if share == shares[source] else f"pm25_local_{index}/{source}")
                if key in original or key in offers or key in station_anchors:
                    raise ValueError("Ambiguous local blend")
                blends[key] = dict(operation="spatial.blend", parents=[base, source], weight=1.-share)
                offers[key] = blend_fields(preds[base], raw, 1.-share)
            for key, values in offers.items():
                detail = log[key] = {}
                if key in blends:
                    detail["share"] = 1. - blends[key]["weight"]
                passed = improves(values[train], preds[current][train], train, detail)
                detail["discovery_rmse"] = detail.pop("validation_rmse")
                if not passed:
                    detail["reason"] = "no_discovery_gain"
                elif any(np.mean((values[m]-truth[m])**2) >= np.mean((preds[current][m]-truth[m])**2)
                         for m in halves):
                    detail["reason"] = "not_repeatable"
                elif not risk_on(values[screen], screen)["safe"]:
                    detail["reason"] = "local_risk"
                else:
                    detail["reason"] = "eligible"
                    if key in blends:
                        recipes[key] = blends[key]
                    preds[key] = values
                    trial_keys.setdefault(index, []).append(key)

    def visit(node, train, val, extra):
        if node.condition is not None:
            left = evaluate_condition(features,node.condition)
            return node.model_copy(update=dict(
                left=visit(node.left, train & left, val & left, extra & left),
                right=visit(node.right, train & ~left, val & ~left, extra & ~left)))
        entry = dict(group=node.node_id, discovery=int(train.sum()), validation=int(val.sum()),
                     fallback=global_id, rounds=[], initial=node.candidate_id)
        if len(trials) in trial_logs:
            entry.update(trial_logs[len(trials)], trial_keys=trial_keys.get(len(trials), []))

        def choose(key, reason):
            entry.update(selected=key, reason=reason)
            return node.model_copy(update=dict(candidate_id=key, reason=reason))

        def safe(key, mask):
            return key == base or not repair or risk_on(preds[key][mask], mask)["safe"]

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
        if veto_plan is not None and len(trials) in veto_plan:
            kept = veto_plan[len(trials)]
            trials.append(kept)
            return node.model_copy(update=dict(candidate_id=kept["selected"], reason=kept["reason"]))
        trials.append(entry)
        if veto_plan is not None:
            return no_substitute("repair_rejected")
        if repair and not substitute:
            return no_substitute("substitution_disabled_for_ablation")
        if not supported(train) or not supported(val):
            if repair or station_guard:
                return no_substitute("insufficient_group_support")
            return keep_global("insufficient_group_support")
        # Substitute the best complete graph for this group before fitting a blend.
        leaf_keys = original + trial_keys.get(len(trials) - 1, [])
        best, scores = _best_candidate_on_mask(preds,truth,train,leaf_keys,baseline_id=base)
        entry["graph_rmse"] = {k:s["RMSE"] for k,s in scores.items()}
        # Rank replacements on discovery only. An unsafe graph may still
        # contribute to a blend if the resulting prediction passes the guard.
        screen = train | extra
        periods = []
        if station_guard and station_anchors is not None:
            dates = np.unique(blocks[train])
            if len(dates) >= 2 * budget.min_independent_units:
                periods = [train & np.isin(blocks, part) for part in np.array_split(dates, 2)]

        def repeated(values, reference):
            return all(np.mean((values[m] - truth[m])**2) < np.mean((preds[reference][m] - truth[m])**2)
                       for m in periods)

        if periods and not repair:
            # The minimum pooled RMSE may be unsafe or owe its lead to
            # just one episode. Recover a repeatable alternative on the
            # original discovery rows BEFORE the one validation veto.
            def eligible(key):
                if key == global_id:
                    return risk_on(preds[key][screen], screen)["safe"]
                return (improves(preds[key][train], preds[global_id][train], train, {})
                        and risk_on(preds[key][screen], screen)["safe"]
                        and repeated(preds[key], global_id))

            hint = node.candidate_id
            if hint != best and hint in original and best in original and eligible(hint):
                # Recheck the proposed pair even after a sample expansion.
                entry["discovery_replacement"] = dict(raw=best, chosen=hint, reason="screened_pair")
                best = hint
            elif not eligible(best):
                ranked = sorted(leaf_keys, key=lambda k: scores[k]["RMSE"])
                replacement = next((k for k in ranked if k != best and k != global_id
                                    and eligible(k)), None)
                if replacement is not None:
                    entry["discovery_replacement"] = dict(raw=best, chosen=replacement,
                                                          reason="safe_repeatable")
                    best = replacement
                else:
                    # In a risky region the uniform route itself may be
                    # unsafe. Require repeatability against the raw fallback
                    # there, plus the original pooled win over both controls.
                    # Only independently screened registered offers have
                    # a source-relative fit on both halves of this very leaf.
                    scoped = any(t.get("leaf_review", {}).get("candidate") == best
                                 for t in entry.get("graph_trials", ()))
                    source_win = (scoped and best not in (base, global_id) and not eligible(global_id)
                                  and risk_on(preds[best][screen], screen)["safe"]
                                  and repeated(preds[best], base)
                                  and all(improves(preds[best][train], preds[k][train], train, {})
                                          for k in (base, global_id)))
                    choice = best if source_win else global_id
                    reason = "stable_against_source" if source_win else "no_repeatable_local"
                    entry["discovery_replacement"] = dict(raw=best, chosen=choice, reason=reason)
                    best = choice
        if rain and repair:
            # Freeze a safe replacement before testing it on validation. A large
            # average improvement does not erase a material spike in this region.
            ranks = {
                k: _rain_ranking(preds[k][train], preds[base][train], truth[train], blocks[train],
                                 peak_limit, rain_local_search)
                for k in leaf_keys if k not in (entry["replaces"], base)
                and scores[k]["RMSE"] < scores[base]["RMSE"] - 1e-6 and safe(k, screen)
            }
            entry["candidate_ranks"] = ranks
            if best == entry["replaces"] or best not in ranks:
                entry["screened_out"] = best
            best = min(ranks, key=ranks.get) if ranks else base
            entry["alternative"] = best
        elif (not safe(best, screen) or best == entry.get("replaces")
              or (repair and best != base and not repeated(preds[best], base))):
            entry["screened_out"] = best
            ranked = sorted(leaf_keys, key=lambda k: scores[k]["RMSE"])
            # A discovery winner can first fail in validation. Do not simply
            # re-submit it, or use validation scores to rank the alternatives.
            best = next(k for k in ranked if k != entry["replaces"] and safe(k, screen)
                        and (k == base or repeated(preds[k], base)))
            entry["alternative"] = best
        incumbent = scores[best]["RMSE"]
        loss = scores[global_id]["RMSE"]
        entry["failures"] = int(np.count_nonzero(
            np.abs(preds[global_id][train]-truth[train]) > np.abs(preds[base][train]-truth[train])+1e-6))
        # In both passes, prefer graphs that compensate the anchor's errors.
        # Every already evaluated graph can enter; fit at most MAX_ROUNDS
        # weights, and do not retry a rejected leaf blend unchanged.
        if ("screened_out" in entry or incumbent >= loss*(1-margin)) and incumbent > 0:
            anchor = best
            a = np.asarray(preds[anchor][train],float)
            others = sorted((k for k in leaf_keys if k!=anchor),key=lambda k:scores[k]["RMSE"])
            if repair:
                previous_recipe = recipes.get(entry["replaces"])
                if previous_recipe:
                    others = [k for k in others if {k,anchor} != set(previous_recipe["parents"])]
            # Rank by the improvement attainable *together*, on discovery
            # rows only. The nearest standalone runners-up may all make
            # the same mistake as the anchor and fill the entire budget.
            residual = a - truth[train]

            def potential(k):
                shift = np.asarray(preds[k][train], float) - a
                norm = float(shift @ shift)
                if norm <= 0 or not np.isfinite(norm):
                    return 0.
                reduction = -float(shift @ residual)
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
                constrained = repair and anchor == base and population_rmse is not None
                raw = w
                if constrained:
                    # The unconstrained optimum may be the unsafe endpoint.
                    # Search a smaller feasible change before giving up the leaf.
                    w = 1. - _peak_bounded_share(
                        a, b, truth[train], blocks[train], peak_limit, population_rmse)
                if not 0 < w < 1:
                    continue
                err = float(np.sqrt(np.mean((blend_fields(a,b,w)-truth[train])**2)))
                spec = dict(operation="spatial.blend",parents=[anchor,other],weight=w)
                entry["rounds"].append(dict(**spec,rmse=err))
                if constrained and abs(raw - w) > 1.e-8:
                    entry["rounds"][-1].update(peak_constrained=True, unconstrained_weight=raw)
                if err < incumbent*(1-margin):
                    if repair or (peak_limit is not None and risk_on(preds[best][screen], screen)["safe"]):
                        screened = (blend_fields(preds[anchor][screen], preds[other][screen], w)
                                    if extra.any() else blend_fields(a, b, w))
                        if not risk_on(screened, screen)["safe"]:
                            entry["rounds"][-1]["rejected"] = "local_peak_or_rmse_failed"
                            continue
                    if periods:
                        proposal = Blend(preds[anchor], preds[other], w)
                        reference = base if repair else global_id
                        if not repeated(proposal, reference):
                            # An unsafe first pass is already subject to mandatory
                            # local repair. Keep that rejected proposal as the
                            # comparator, rather than substituting the uniform
                            # route and making its replacement easier to approve.
                            if repair or risk_on(proposal[screen], screen)["safe"]:
                                entry["rounds"][-1]["rejected"] = "nonrepeatable_discovery_gain"
                                continue
                            entry["rounds"][-1]["requires_repair"] = True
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
                if (rain or station_guard) and allow_rollback:
                    # Freeze an independent veto for this same substitute before
                    # the pooled decision. A gain over the source alone need
                    # not be a gain over the graph this leaf would replace.
                    local = entry["independent_comparison"] = {}
                    local["passed"] = improves(preds[best][val], preds[entry["replaces"]][val], val, local)
                return choose(best, "verified_safe_substitute")
            return no_substitute("unverified_substitute")
        if best==global_id or incumbent >= loss*(1-margin):
            return keep_global("no_local_gain")
        if not improves(preds[best][val], preds[global_id][val], val, entry):
            return keep_global("local_validation_failed")
        selected = choose(best, "local_gain_verified")
        if station_guard and best == base and global_id != base:
            # A supported background win is an intentional local veto. Keep
            # its evidence distinct from a forced fallback for sparse data.
            evidence = {}
            if improves(preds[base][train], preds[global_id][train], train, evidence):
                entry["verified_background_win"] = evidence
                return selected.model_copy(update=dict(reason="local_baseline_fallback"))
        return selected

    chosen = visit(tree,discovery,validation,probes)
    comparison = {}
    # Screen both paths (tree and SliceLine) before sealed confirmation.
    # A large stable neighbour must not hide a supported leaf's regression.
    if peak_limit is not None:
        from .dynamic_regime_selection import _discovery_leaves
        output, _, _ = _policy_predictions(chosen, features, preds, validation)
        aggregate_risk = not risk_on(output[validation], validation)["safe"]
        risks = []
        validation_peak_groups = 0
        # Preserve traversal positions as distinct identities even for two
        # supplied leaves with the same display name.
        for index, (leaf, scope) in enumerate(_discovery_leaves(chosen, features, discovery | validation | probes)):
            train, val = discovery & scope, validation & scope
            if leaf.candidate_id == base:
                continue
            reasons, evidence = [], {}
            if not supported(train) or not supported(val):
                if aggregate_risk or rain:
                    reasons.append("insufficient_support")
            else:
                for phase, mask in (("development", train | (scope & probes)), ("validation", val)):
                    evidence[phase] = risk_on(preds[leaf.candidate_id][mask], mask)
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
            repaired = visit(chosen, discovery, validation, probes)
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
            risk = risk_on(candidate, validation)
            safety = ((validation_peak_groups > 0 or rain) and baseline_gain and
                      comparison["block_win_fraction"] >= win_fraction)
            repair = bool(risk["safe"] and (better or safety))
            comparison.update(baseline_comparison=reference, revised_risk=risk,
                              decision=("improved" if better else "safety_first") if repair else "rejected")
            if repair:
                chosen = repaired
            else:
                comparison["veto"] = "aggregate_risk" if not risk["safe"] else "insufficient_validation_gain"
                comparison["attempted_groups"] = [trials[i] for i in sorted(at_risk)]
                if (rain or station_guard) and allow_rollback:
                    # The two fixed rollback policies share the same checks.
                    # Keep independently verified siblings together, or, if
                    # that policy is unsafe, withdraw all risky routes as before.
                    # Never try subsets, refit graphs or restore a risky parent.
                    retained = {i: trials[i] for i in at_risk
                                if trials[i].get("independent_comparison", {}).get("passed")}
                    if len(retained) == len(at_risk):
                        # Do not retest an unchanged rejection against an easier comparator.
                        retained = {}
                    for veto_plan in ([retained, {}] if retained else [{}]):
                        repair, trials = True, []
                        fallback = visit(chosen, discovery, validation, probes)
                        values, keys, _ = _policy_predictions(fallback, features, preds, validation)
                        if veto_plan and np.array_equal(values[validation], candidate):
                            # A sibling may already have fallen back to the source.
                            # Changing its label alone is not a new rollback policy.
                            comparison["independent_review"] = dict(
                                indices=sorted(veto_plan), passed=False, reason="unchanged_rejection")
                            continue
                        review = risk_on(values[validation], validation)
                        gain = improves(values[validation], baseline, validation, review)
                        # Baseline rows may dilute the margin. Require the same
                        # gain and wins on active routes, plus a strict pooled gain.
                        active = validation & (keys != base)
                        if not gain and review["safe"] and supported(active) and np.any(validation & ~active):
                            local = risk_on(values[active], active)
                            gain = (local["safe"] and improves(values[active], preds[base][active], active, local)
                                    and review["validation_rmse"] < review["comparator_rmse"])
                            review["active_gain"] = dict(rows=int(active.sum()), passed=bool(gain), **local)
                        repair = bool(review["safe"] and (gain or all(t["selected"] == base for t in trials)))
                        if veto_plan:
                            comparison["independent_review"] = dict(review, passed=repair, indices=sorted(veto_plan))
                        comparison["rollback_review"] = review
                        if repair:
                            comparison["decision"] = "local_veto"
                            comparison["attempted_groups"] = [entry for i, entry in zip(
                                sorted(at_risk), comparison["attempted_groups"]) if i not in veto_plan]
                            chosen = fallback
                            break
                if not repair and station_guard:
                    # The local veto failed its pooled test too. Do not reintroduce
                    # the unsafe graph. There is no further search on validation.
                    for entry in trials:
                        entry.update(selected=base, reason="local_baseline_fallback")
                    chosen = tree.model_copy(update=dict(condition=None, left=None, right=None,
                                                         candidate_id=base, reason="local_baseline_fallback"))
                    comparison["decision"] = "baseline_after_veto"
                    repair = True
                if not repair:
                    trials = prior
    if station_guard:
        for entry in trials:
            if entry["reason"] in ("verified_safe_substitute", "local_gain_verified"):
                # A win against a risky uniform correction can mean that
                # retaining the raw input was the best local decision.
                entry["verified_choice"] = ("background" if entry["selected"] == base
                                            else "non_background")
    selected = {entry["selected"] for entry in trials}
    # A retained blend can itself depend on an earlier local calibration.
    for key in reversed(recipes):
        if key in selected:
            selected.update(recipes[key]["parents"])
    recipes = {k:v for k,v in recipes.items() if k in selected}
    return chosen, dict(groups=trials,recipes=recipes,global_candidate=global_id,
                        maximum_rounds=MAX_ROUNDS, local_repair=repair, repair_comparison=comparison)
