"""Training-only, bounded local adjustments for paired particulate concentrations."""

import numpy as np

BASE = "original_background"
PREFIX = "pm25.robust/"
METHOD = "pm25.robust"
CORRECTION_SHARE = .15
RATIO = "bias.prior_series_ratio"
SPATIAL_CLIP = PREFIX + "spatial_clip"
SUPPORTED_IDW = PREFIX + "supported_idw"
SUPPORTED_RATIO = PREFIX + "supported_ratio"


def _source_role(operations):
    """Only a direct estimator, optionally followed by a nonnegative bound."""
    if len(operations) == 2 and operations[-1] == "constraint.series_nonnegative":
        operations = operations[:1]
    if operations == [RATIO]:
        return RATIO
    if operations == ["fusion.idw"]:
        return "idw"
    return None


def registered_role(key, graph, routes):
    """Check the submitted signature and the actual, possibly bridged, execution."""
    from .registered_graph import graph_signature
    if graph_signature(graph) != key or len(routes) != 1 or routes[0].get("station_count") != 1:
        return None

    def role(plan):
        parent = "source:0"
        operations = []
        for node in plan["nodes"]:
            if node["parents"] != [parent]:
                return None
            parent = node["id"]
            operations.append(node["algorithm"])
        return _source_role(operations) if plan["output"] == parent else None

    resolved = routes[0].get("graph")
    if resolved and role(graph) == role(resolved):
        return role(graph)
    return None


def frozen_role(key, freeze):
    """Verify the desktop mutation ID back to its original, single input."""
    from .autonomous_decision import canonical
    if freeze.get("key") != key or freeze.get("confirmation_read") is not False:
        return None
    records = freeze["graph"]
    operations = []
    while key != "s0":
        node = records.get(key)
        if (not node or len(operations) >= 2 or "m" + canonical(node) != key
                or len(node["parents"]) != 1):
            return None
        operations.insert(0, node["operation"])
        key = node["parents"][0]
    if records.get(key) == dict(operation="source", parents=[], parameters={"source":"source0"}):
        return _source_role(operations)
    return None


def guarded(state, source, predictions):
    """Use the same provenance and direction check for initial, retry and replay."""
    background = predictions[BASE]
    value = apply(state, background, predictions[source])
    live = state.get("live")
    ratios = state.get("historical_ratios")
    # Existing frozen rules had only a literal ID and checked it with live support.
    historical = source in ratios if ratios is not None else live and source == RATIO
    if historical and source != live:
        shift = np.sign(value - background)
        supported = shift == state["drift"]
        if live:
            supported |= shift == np.sign(predictions[live] - background)
        # Experimental corroboration is frozen at fit time. When requested,
        # a consistent training bias cannot overrule a contrary live signal.
        if state.get("require_live_agreement") is True:
            supported = (shift == np.sign(predictions[live] - background)) if live else False
        value = np.where(supported, value, background)
    return value


def fit(background, observed, days, *, policy='repeatable'):
    """Freeze the station's error scale and high-band transition before discovery."""
    x, y = np.asarray(background, float), np.asarray(observed, float)
    if x.ndim != 1 or x.shape != y.shape or len(days) != len(x):
        raise ValueError("Unaligned PM2.5 fit observations")
    if (not np.isfinite([x, y]).all() or np.any(x < 0) or np.any(y < 0)
            or len(np.unique(days)) < 20):
        return None
    # An invariant signed bias needs no outlier protection. Keep the existing
    # raw comparison for stable calibration offsets.
    if np.ptp(y - x) <= 1.e-6:
        return None
    error = np.abs(y - x)
    # Winsorise the training errors only. Outliers must not set the correction budget.
    clipped = np.minimum(error, np.quantile(error, .9))
    scale = float(np.sqrt(np.mean(clipped ** 2)))
    if not np.isfinite(scale) or scale <= 1.e-6:
        return None
    if policy == "stable":
        return dict(method=METHOD, rows=len(x), days=len(np.unique(days)), scale=scale,
                    upper=float(np.quantile(x, .9)))
    if policy not in ("repeatable", "agreement"):
        raise ValueError("Unknown PM2.5 study policy")
    # Estimate typical risk on whole dates. A few noisy periods should not
    # determine the step size in an otherwise quiet part of the record.
    dates, group = np.unique(days, return_inverse=True)
    samples = np.bincount(group)
    daily_mse = np.bincount(group, weights=clipped**2) / samples
    daily_shift = np.bincount(group, weights=y-x) / samples
    windows = np.array_split(np.arange(len(dates)), 4)
    quiet = float(np.quantile([np.sqrt(daily_mse[i].mean()) for i in windows], .25))
    typical = min(scale, quiet, float(np.median(np.sqrt(daily_mse))))
    directions = np.sign([daily_shift[i].mean() for i in windows])
    drift = int((directions > 0).sum() >= 3) - int((directions < 0).sum() >= 3)
    state = dict(method=METHOD, rows=len(x), days=len(dates), calibration_version=2,
                 scale=scale, typical=typical, drift=drift, upper=float(np.quantile(x, .9)))
    if policy == "agreement":
        state["require_live_agreement"] = True
    return state


def quiet_scale(background, observed, days, scale):
    """Estimate a quiet-period error scale from complete training dates only."""
    x, y = np.asarray(background, float), np.asarray(observed, float)
    _, group = np.unique(days, return_inverse=True)
    mse = np.bincount(group, weights=(x-y)**2) / np.bincount(group)
    if len(mse) < 7:
        return scale
    # The same seven-date horizon used for the later shift audit. Equal day
    # weights prevent a densely observed date from setting the correction cap.
    windows = np.lib.stride_tricks.sliding_window_view(mse, 7)
    return min(scale, float(np.quantile(np.sqrt(windows.mean(axis=1)), .25)))


def spatial_evidence(base, live, observed, blocks, peak_limit):
    """Require training support, repeated improvement and no local spike."""
    from .group_optimization import _local_risk
    dates = np.unique(blocks)
    if len(dates) < 20 or not np.isfinite([base, live, observed]).all():
        return False
    for part in np.array_split(dates, 2):
        m = np.isin(blocks, part)
        if not _local_risk(live[m], base[m], observed[m], blocks[m], peak_limit)["safe"]:
            return False
        if not station_gain(live[m], base[m], observed[m], blocks[m], .01, .5, {}):
            return False
    return True


def training_guard(background, observed, days, limit):
    """A noisy part of the fitting period must not finance a large shift on quiet dates."""
    diff = np.asarray(observed, float) - np.asarray(background, float)
    _, group = np.unique(days, return_inverse=True)
    daily = np.bincount(group, weights=np.abs(diff)) / np.bincount(group)
    windows = np.lib.stride_tricks.sliding_window_view(daily, 7)
    # Only a persistent, one-sided training bias warrants trying a larger
    # correction. Direction is not evidence of either magnitude or safety.
    direction = 1 if np.all(diff > 0) else -1 if np.all(diff < 0) else 0
    return dict(quiet_date_limit=float(limit * windows.mean(axis=1).min()),
                persistent_direction=direction, directional_limit=float(np.quantile(daily, .1)))


def supported_sources(state):
    if not state.get("persistent_direction") or not state.get("verified_idw_source"):
        return []
    choices = [SUPPORTED_IDW] + ([SUPPORTED_RATIO] if state.get("use_live_ratio") else [])
    # Older frozen products have no cross-fit evidence. Replay exactly their
    # original candidate set; only new fits run the challenge below.
    if "support_vs_idw" not in state:
        return choices
    return [k for k in choices if state["support_vs_idw"].get(k) is True]


def extend_supported(state, predictions):
    """Only make larger moves when a contemporaneous donor corroborates the fit."""
    sources = supported_sources(state)
    if not sources:
        return
    direction, cap = state["persistent_direction"], state["directional_limit"]
    if (direction not in (-1, 1) or not np.isfinite(cap) or cap < 0
            or predictions.keys() & set(sources)):
        raise ValueError("Invalid directional PM2.5 sources")
    x = np.asarray(predictions[BASE], float)
    delta = direction * (predictions[state["verified_idw_source"]] - x)
    if SUPPORTED_IDW in sources:
        predictions[SUPPORTED_IDW] = x + direction * np.clip(delta, 0., cap)
    if SUPPORTED_RATIO in sources:
        ratio = predictions[RATIO]
        predictions[SUPPORTED_RATIO] = np.where((delta > 0) & (direction*(ratio-x) > 0), ratio, x)


def challenge_supported(state, background, live, observed, days, peak_limit):
    """Require incremental skill when the donor is already reliable on training dates.

    Fit each directional adjustment on the other half of the training dates.
    Do not score its ratio or shift budget on the rows that estimated them.
    This only screens the two stronger adjustments, never the ordinary pool.
    """
    base, donor, truth = (np.asarray(a, float) for a in (background, live, observed))
    days = np.asarray(days)
    if base.ndim != 1 or any(a.shape != base.shape for a in (donor, truth, days)):
        raise ValueError("Unaligned PM2.5 training support")
    dates = np.unique(days)
    candidates = {k: np.full_like(base, np.nan) for k in supported_sources(state)}
    if len(dates) < 20 or not np.isfinite([base, donor, truth]).all():
        return {k: False for k in candidates}
    for part in np.array_split(dates, 2):
        held = np.isin(days, part)
        fit = ~held
        fold = training_guard(base[fit], truth[fit], days[fit], peak_limit)
        total = base[fit].sum()
        fold.update(verified_idw_source=state["verified_idw_source"],
                    use_live_ratio=bool(SUPPORTED_RATIO in candidates and total > 0))
        preds = {BASE: base[held], fold["verified_idw_source"]: donor[held]}
        if fold["use_live_ratio"]:
            preds[RATIO] = base[held] * (truth[fit].sum() / total)
        extend_supported(fold, preds)
        for key, values in candidates.items():
            if key in preds:
                values[held] = preds[key]
    return {key: bool(spatial_evidence(donor, values, truth, days, peak_limit))
            for key, values in candidates.items()}


def limit_shift(base, prediction, recipe, live=None):
    """Replay a pre-confirmation correction budget using only observable signals."""
    cap = recipe["limit"]
    if (not np.isfinite(cap) or cap < 0 or np.shape(base) != np.shape(prediction)
            or not np.isfinite([base, prediction]).all()):
        raise ValueError("Invalid PM2.5 quiet limit")
    if recipe.get("training_consensus") and "direction" not in recipe:
        raise ValueError("Missing PM2.5 training consensus")
    if "direction" in recipe and live is None:
        raise ValueError("Missing contemporaneous PM2.5 support")
    if live is not None:
        share = recipe["share"]
        if (not np.isfinite(share) or not 0 <= share <= 1 or np.shape(live) != np.shape(base)
                or not np.isfinite(live).all()):
            raise ValueError("Invalid contemporaneous PM2.5 support")
        if "direction" in recipe:
            if recipe.get("training_consensus"):
                from .pm25_direction import stable_move
                if (not isinstance(recipe["direction"], dict) or share != CORRECTION_SHARE
                        or len(recipe.get("parents", ())) != 3
                        or recipe["parents"][:2] != [BASE, "pm25.spatial_consensus"]):
                    raise ValueError("Invalid PM2.5 training consensus")
                return stable_move(recipe["direction"], base, live, prediction, cap, share)
            from .pm25_direction import apply as apply_direction
            return apply_direction(recipe["direction"], base, prediction, live, cap, share)
        evidence = np.sign(prediction-base) * (live-base)
        if recipe.get("conflicts_only"):
            return np.where(evidence > 0, prediction, np.clip(prediction, base-cap, base+cap))
        cap = np.maximum(cap, share * evidence)
    return np.clip(prediction, base - cap, base + cap)


def check_station_panels(days, discovery, probes, validation, *, diagnostic=None, training=None):
    """Probes may share discovery dates, never validation or diagnostic dates."""
    if np.any(discovery & probes):
        raise ValueError("Station recovery panels overlap")
    seen = set() if training is None else set(training[3])
    for mask in (discovery | probes, validation, diagnostic):
        if mask is not None:
            dates = set(days[mask])
            if not seen.isdisjoint(dates):
                raise ValueError("Station development and review dates overlap")
            seen.update(dates)


def bounded_uniform_recovery(tree, features, predictions, truth, blocks, discovery, validation,
                             probes, diagnostic, calibration, budget, peak, margin, wins, audit, log):
    """Challenge a withdrawal with the frozen candidate after quiet-period protection."""
    from .group_optimization import _local_risk
    bank = dict(predictions)
    prepared, detail = guard_quiet_periods(
        tree, features, bank, truth, blocks, discovery, calibration, peak,
        margin, wins, budget, validation, probes, uniform_only=True)
    log["bounded_uniform_safe"] = False
    if not prepared or prepared[0].candidate_id == BASE:
        return None
    guarded, recipes, _ = prepared
    key = guarded.candidate_id
    spec = recipes[key]
    if "direction" not in spec or spec["parents"] != [BASE, tree.candidate_id, calibration["live"]]:
        return None
    bg, donor = predictions[BASE], calibration["series"]
    # If even the protected adjustment contradicts the spatial signal
    # during discovery, retain the withdrawal. Apply the same veto at use.
    move = bank[key][discovery] - bg[discovery]
    if np.any(move * (donor[discovery] - bg[discovery]) < 0):
        log["bounded_disagreement"] = True
        return None
    spec["direction"]["require_live_agreement"] = True
    values = limit_shift(bg, predictions[tree.candidate_id][:], spec, donor)
    for phase, mask in (("development", discovery), ("validation", validation), ("diagnostic", diagnostic)):
        risk = mask | probes if phase == "development" else mask
        if not _local_risk(values[risk], bg[risk], truth[risk], blocks[risk], peak)["safe"]:
            return None
        if not station_gain(values[mask], bg[mask], truth[mask], blocks[mask], margin, wins, {}):
            return None
    if (not review_correction(bg[diagnostic], values[diagnostic], truth[diagnostic],
                              blocks[diagnostic], peak)["passed"]
            or audit(values, diagnostic)["status"] != "checked"):
        return None
    predictions[key] = values
    log["bounded_uniform_safe"] = True
    return prepared, detail


def guard_quiet_periods(tree, features, predictions, truth, blocks, discovery, calibration, peak, margin, wins,
                        budget, validation, probes, *, uniform_only=False, upstream=None):
    """Challenge the selected policy on quiet dates, without reranking the tree."""
    from .dynamic_regime_selection import _discovery_leaves, _policy_predictions
    from .group_optimization import _local_risk
    check_station_panels(blocks, discovery, probes, validation, training=calibration.get("direction_fit"))
    output, _, _ = _policy_predictions(tree, features, predictions, discovery)
    baseline = predictions[BASE]
    current, background = output[discovery], baseline[discovery]
    ref, dates = truth[discovery], blocks[discovery]
    unique, ids = np.unique(dates, return_inverse=True)
    if len(unique) < 7 or np.array_equal(current, background):
        return None, {}
    count = np.bincount(ids)
    before = np.bincount(ids, weights=np.abs(background-ref)) / count
    quiet = float(np.lib.stride_tricks.sliding_window_view(before, 7).mean(axis=1).min())
    cap = min(calibration["limit"], peak * quiet)
    # Hourly series can visit several leaves on one date. Attribute harm
    # only to its own leaf; count a date just once at the station level.
    result = tree.model_copy(deep=True)
    leaves = list(_discovery_leaves(result, features, discovery | validation | probes))
    exposed = []
    for _, region in leaves:
        rows = region & discovery
        day, group = np.unique(blocks[rows], return_inverse=True)
        excess = np.abs(output[rows]-truth[rows]) - np.abs(baseline[rows]-truth[rows])
        exposed.append(day[np.bincount(group, weights=excess) > cap * np.bincount(group)])
    detail = dict(limit=cap, adverse_dates=int(np.unique(np.concatenate(exposed)).size))
    gain = station_gain(current, background, ref, dates, margin, wins, detail)
    detail["reason"] = ("weak_gain" if not gain else "quiet_risk"
                        if detail["adverse_dates"] >= budget.min_independent_units else "stable")
    live = calibration.get("live")
    # With weak station evidence, disagreement can reduce a historical
    # correction, never reverse it. Otherwise require repeated spatial skill.
    directional = live and (calibration.get("reliable_training_idw") or (
        not gain and calibration.get("paired_training")))
    # A station-wide policy also reaches quiet periods absent from the
    # discovery sample. Freeze the existing quiet budget even if all observed
    # moves were small. An agreement between sources does not bound the shift.
    if uniform_only and tree.condition is not None:
        raise ValueError("Expected an unconditional station policy")
    # A locally proposed spatial consensus can become station-wide after
    # pruning. It then needs the same quiet-date and direction checks as
    # a direct uniform correction, even if the original tree was local.
    spatial_root = bool(tree.condition is None and tree.candidate_id == "pm25.spatial_consensus"
                        and live and calibration.get("paired_training")
                        and calibration.get("direction_fit") is not None)
    if spatial_root:
        detail["station_wide_consensus"] = True
    if not uniform_only and not spatial_root and detail["reason"] == "stable" and not directional:
        return None, detail
    recipes, changes = {}, []
    for index, (leaf, region) in enumerate(leaves):
        rows = region & discovery
        source = leaf.candidate_id
        if source == BASE or not rows.any():
            continue
        weak_leaf = not gain and not station_gain(
            output[rows], baseline[rows], truth[rows], blocks[rows], margin, wins, {})
        affected = exposed[index].size
        needs_limit = (uniform_only or spatial_root or weak_leaf
                       or (detail["adverse_dates"] >= budget.min_independent_units and affected > 0))
        conflicts_only = not needs_limit and directional and source == PREFIX + RATIO
        if not needs_limit and not conflicts_only:
            continue
        key = ("pm25_conflict/" if conflicts_only else "pm25_quiet/") + source
        if key in predictions and key not in recipes:
            raise ValueError("Ambiguous PM2.5 quiet limit")
        spec = dict(operation="pm25.quiet_limit", parents=[BASE, source], limit=cap)
        support = None
        # Stronger moves require a live, matching displacement. Keep the
        # absolute ceiling on weak policies and unverified/indirect methods.
        if not uniform_only and live and (conflicts_only or (gain and source in (PREFIX + live, PREFIX + RATIO))):
            support = calibration["series"]
            spec.update(parents=[BASE, source, live], share=CORRECTION_SHARE,
                        conflicts_only=bool(conflicts_only))
        # A pruned tree can also end in one station-wide method.
        if (tree.condition is None and live and calibration.get("paired_training")
                and (uniform_only or spatial_root or source == PREFIX + live)):
            from .pm25_direction import fit as fit_direction, sustained_agreement
            origin = (upstream or {}).get(source, {})
            # A direct spatial estimate that already succeeds on every
            # discovery date needs neither a second fit nor a wider budget.
            spatial_risk = source == PREFIX + live and np.any(np.abs(current-ref) > np.abs(background-ref))
            consensus = spatial_root or (origin.get("operation") == "pm25.agreement"
                                         and set(origin["parents"]) == {BASE, PREFIX + live, PREFIX + RATIO})
            historical = source == PREFIX + RATIO
            if spatial_risk or consensus or historical:
                training = calibration.get("direction_fit")
                donor = calibration["series"][discovery]
                model = fit_direction(background, donor, ref, dates, training=training)
                if model is not None:
                    if consensus:
                        model["budget"] = "agreement"
                    elif historical:
                        # Unchallenged transfers need repeated spatial skill.
                        # After adverse periods, require persistent directional
                        # support before relying on the fitted error band alone.
                        stable = detail["reason"] == "stable"
                        if stable and calibration.get("reliable_training_idw"):
                            model["budget"] = "corroborated_ratio"
                        elif stable or not sustained_agreement(training, background, donor, dates):
                            model["budget"] = "quiet_history"
                        if training is not None:
                            from .pm25_direction import historical_support
                            bands = historical_support(
                                training, background, donor, ref, dates,
                                max(budget.min_leaf_samples, budget.min_independent_units),
                                budget.min_independent_units)
                            if model.get("budget") != "quiet_history":
                                bands = {k: v for k, v in bands.items() if k.startswith("upper_")}
                            model.update(bands)
                    support = calibration["series"]
                    # For a collapsed local policy the donor can veto a
                    # correction but can never expand its quiet-date cap.
                    spec.update(parents=[BASE, source, live],
                                share=0. if spatial_root else CORRECTION_SHARE, direction=model)
        candidate = limit_shift(baseline, predictions[source][:], spec, support)
        if spatial_root and not uniform_only and gain:
            # This additional guard is a challenger, not permission to
            # abandon a verified root. Decide on discovery only: an
            # uncertainty band that suppresses the signal is ineligible.
            # Both the incumbent and challenger retain the original vetoes.
            challenge = {}
            detail["guard_discovery"] = challenge
            if not station_gain(candidate[rows], baseline[rows], truth[rows], blocks[rows],
                                margin, wins, challenge):
                checks = uniform_review(tree, features, predictions[source], baseline, truth, blocks,
                                        discovery, probes, validation, budget, margin, wins, peak)
                detail["incumbent_review"] = checks
                if all(check["passed"] for check in checks.values()):
                    detail["retained_verified_root"] = True
                    return None, detail
                leaf.candidate_id, leaf.reason = BASE, "local_baseline_fallback"
                changes.append(dict(group=leaf.node_id, leaf=index, original=source, selected=BASE))
                continue
        checks = {}
        detail.setdefault("groups", []).append(dict(leaf=index, adverse_dates=int(affected), checks=checks))
        for name, panel in (("development", discovery), ("validation", validation)):
            mask = region & panel
            risk_mask = region & (panel | probes) if name == "development" else mask
            review = checks[name] = {}
            review["passed"] = bool(
                mask.sum() >= budget.min_leaf_samples
                and np.unique(blocks[mask]).size >= budget.min_independent_units
                and _local_risk(candidate[risk_mask], baseline[risk_mask], truth[risk_mask],
                                blocks[risk_mask], peak)["safe"]
                and station_gain(candidate[mask], baseline[mask], truth[mask], blocks[mask], margin, wins, review))
        if not all(v["passed"] for v in checks.values()):
            # Do not retain an unqualified, repeatedly harmful adjustment
            # when even the conservative replacement has insufficient gain.
            if uniform_only or "direction" in spec or (weak_leaf and affected >= budget.min_independent_units):
                leaf.candidate_id, leaf.reason = BASE, "local_baseline_fallback"
                changes.append(dict(group=leaf.node_id, leaf=index, original=source, selected=BASE))
            continue
        predictions[key] = candidate
        recipes[key] = spec
        changes.append(dict(group=leaf.node_id, leaf=index, original=source, selected=key))
        leaf.candidate_id, leaf.reason = key, "quiet_limit_verified"
    return ((result, recipes, changes) if changes else None), detail


def balance_terminal_support(tree, features, blocks, discovery, validation, budget):
    """Move a sparse terminal cut once without redefining either development group."""
    import pandas as pd

    from .dynamic_regime_selection import evaluate_condition

    if np.any(discovery & validation) or np.intersect1d(blocks[discovery], blocks[validation]).size:
        raise ValueError("Station discovery and validation dates must be separate")
    changes = []

    def enough(rows):
        return (rows.sum() >= budget.min_leaf_samples and
                np.unique(blocks[rows]).size >= budget.min_independent_units)

    def supported_cuts(values, panel, cuts, side, original=None):
        # Count rows and distinct blocks on both sides of all cuts without
        # allocating a rows-by-cuts matrix. A date may occur on both sides.
        x = values[panel]
        _, ids = np.unique(blocks[panel], return_inverse=True)
        first = np.full(ids.max()+1, np.inf)
        last = np.full_like(first, -np.inf)
        np.minimum.at(first, ids, x)
        np.maximum.at(last, ids, x)
        x.sort()
        first.sort()
        last.sort()
        n = np.searchsorted(x, cuts, side=side)
        low = np.searchsorted(first, cuts, side=side)
        high = len(last) - np.searchsorted(last, cuts, side=side)
        supported = ((np.minimum(n, len(x)-n) >= budget.min_leaf_samples) &
                     (np.minimum(low, high) >= budget.min_independent_units))
        if original is not None:
            # Moving one numeric cut makes each old/new pair nested. Keep at
            # least half of each original development group and never add
            # more rows or distinct dates than the receiving group had.
            old_n = np.searchsorted(x, original, side=side)
            old_low = np.searchsorted(first, original, side=side)
            old_high = len(last) - np.searchsorted(last, original, side=side)
            for previous, revised in ((old_n, n), (len(x)-old_n, len(x)-n),
                                      (old_low, low), (old_high, high)):
                supported &= (2 * revised >= previous) & (revised <= 2 * previous)
        return supported

    def visit(node, scope, path):
        c = node.condition
        if c is None or not scope.any() or c.feature not in features:
            return node
        # Never convert sealed rows, even when their contents are malformed.
        # A missing parent condition cannot count as a right-child observation.
        indices = np.flatnonzero(scope)
        column = features[c.feature].iloc[indices]
        numeric = c.op in ("<", "<=", ">", ">=")
        if numeric:
            column = pd.to_numeric(column, errors="coerce")
        if pd.api.types.is_numeric_dtype(column):
            valid = np.isfinite(column.to_numpy(dtype=float, na_value=np.nan))
        else:
            valid = column.notna().to_numpy()
        scope = scope.copy()
        scope[indices] = valid
        column = column.iloc[valid]

        def route(condition):
            result = np.zeros_like(scope)
            result[scope] = evaluate_condition({c.feature: column}, condition)
            return result

        side = route(c)
        left, right = scope & side, scope & ~side
        if node.left.condition is not None or node.right.condition is not None:
            return node.model_copy(update=dict(left=visit(node.left, left, path+"L"),
                                               right=visit(node.right, right, path+"R")))
        if (not numeric or c.feature in {"month", "hour", "quarter"}
                or not enough(left & discovery) or not enough(right & discovery)
                or enough(left & validation) == enough(right & validation)):
            return node
        values = np.full(len(scope), np.nan)
        values[scope] = column.to_numpy(dtype=float)
        unique = np.unique(values[scope & discovery])
        cuts = unique[:-1] / 2 + unique[1:] / 2
        # Only strict midpoints of adjacent discovery values can be proposed.
        eligible = (unique[:-1] < cuts) & (cuts < unique[1:])
        search = "left" if c.op in ("<", ">=") else "right"
        eligible &= supported_cuts(values, discovery & scope, cuts, search, c.threshold)
        eligible &= supported_cuts(values, validation & scope, cuts, search)
        if not np.any(eligible):
            return node
        choices = cuts[eligible]
        threshold = float(choices[np.argmin(np.abs(choices - c.threshold))])
        updated = c.model_copy(update=dict(threshold=threshold))
        new_side = route(updated)

        def counts(mask, split):
            return [int((scope & mask & s).sum()) for s in (split, ~split)]

        def units(mask, split):
            return [int(np.unique(blocks[scope & mask & s]).size) for s in (split, ~split)]

        changes.append(dict(group=node.node_id, path=path, feature=c.feature, op=c.op,
                            before=c.threshold, after=threshold,
                            previous_discovery=counts(discovery, side), discovery=counts(discovery, new_side),
                            previous_validation=counts(validation, side), validation=counts(validation, new_side),
                            previous_discovery_blocks=units(discovery, side),
                            discovery_blocks=units(discovery, new_side),
                            previous_validation_blocks=units(validation, side),
                            validation_blocks=units(validation, new_side)))
        return node.model_copy(update=dict(condition=updated))

    return visit(tree, discovery | validation, "root"), changes


def pool_sparse_siblings(tree, features, blocks, discovery, validation, budget):
    """Pool unsupported siblings before local ranking, without reading outcomes."""
    from .dynamic_regime_selection import evaluate_condition, RegimeNode

    def supported(scope):
        for panel in (discovery, validation):
            rows = scope & panel
            if rows.sum() < budget.min_leaf_samples or np.unique(blocks[rows]).size < budget.min_independent_units:
                return False
        return True

    pooled = []

    def visit(node, scope):
        if node.condition is None:
            return node
        side = evaluate_condition(features, node.condition)
        left, right = scope & side, scope & ~side
        if supported(scope) and not supported(left) and not supported(right):
            pooled.append(dict(group=node.node_id,
                               discovery=[int((s & discovery).sum()) for s in (left, right)],
                               validation=[int((s & validation).sum()) for s in (left, right)]))
            return RegimeNode(node_id=node.node_id, candidate_id=BASE, reason="pooled_before_selection")
        return node.model_copy(update=dict(left=visit(node.left, left), right=visit(node.right, right)))

    return visit(tree, discovery | validation), pooled


def apply(state, background, alternate):
    """Use no target, future-window statistic or sample-dependent normalisation."""
    x, alt = np.asarray(background, float), np.asarray(alternate, float)
    if (x.shape != alt.shape or x.ndim != 1 or not np.isfinite([x, alt]).all()
            or np.any(x < 0) or np.any(alt < 0)):
        raise ValueError("Invalid PM2.5 candidate support")
    scale, upper = state["scale"], state["upper"]
    if (state["method"] != METHOD or not np.isfinite([scale, upper]).all()
            or scale <= 0 or upper < 0):
        raise ValueError("Invalid PM2.5 calibration")
    gap = alt - x
    # Smooth saturation. Beyond the typical error scale, confidence decreases.
    # A high input on either side is protected, including downward adjustments.
    band = np.clip((np.maximum(x, alt) - upper) / scale, 0., 1.)
    # Old serialized rules keep their original scale.
    typical = state.get("typical", scale)
    if not np.isfinite(typical) or not 0 <= typical <= scale:
        raise ValueError("Invalid typical error scale")
    if typical <= 1.e-6:
        return x.copy()
    cap = CORRECTION_SHARE * typical * (1. - .5 * band)
    magnitude = cap * np.tanh(np.abs(gap) / cap) / np.maximum(1., np.abs(gap) / scale)
    # Limit corrections to the typical training error budget even on high-variance series.
    if "correction_cap" in state:
        if not np.isfinite(state["correction_cap"]) or state["correction_cap"] < 0:
            raise ValueError("Invalid PM correction cap")
        magnitude = np.minimum(magnitude, state["correction_cap"])
    return x + np.copysign(np.minimum(magnitude, np.abs(gap)), gap)


def extend(state, predictions):
    """Reconstruct every local predictor before materializing any learned blends."""
    extend_supported(state, predictions)
    for source in state["parents"]:
        key = PREFIX + source
        if key in predictions or source == BASE or source.startswith(PREFIX):
            raise ValueError("Ambiguous PM2.5 candidate identifier")
        predictions[key] = guarded(state, source, predictions)
    if state.get("spatial_source"):
        x = np.asarray(predictions[BASE], float)
        diff = predictions[state["spatial_source"]] - x
        cap = state["spatial_cap"]
        if SPATIAL_CLIP in predictions or not np.isfinite(cap) or cap < 0:
            raise ValueError("Invalid spatial correction")
        predictions[SPATIAL_CLIP] = x + np.clip(diff, -cap, cap)
    for source, (slope, offset) in state.get("repair_sources", {}).items():
        key = PREFIX + source
        if key in predictions:
            raise ValueError("Ambiguous repair source")
        x = np.asarray(predictions[BASE], float)
        predictions[key] = apply(state, x, np.maximum(0., slope*x + offset))


def correction_guard(background, candidate, observed, peak_limit):
    """Veto only. Never refit or clip predictions on confirmation observations.

    By the triangle inequality the absolute error increase cannot exceed the
    magnitude of the adjustment. Use MAE rather than RMSE here so a handful
    of large errors cannot inflate the allowance for the entire station.
    """
    base, pred, truth = (np.asarray(v, float) for v in (background, candidate, observed))
    if base.ndim != 1 or not base.size or pred.shape != base.shape or truth.shape != base.shape:
        raise ValueError("Unaligned station confirmation")
    if not np.isfinite([base, pred, truth]).all():
        raise ValueError("Nonfinite station confirmation")
    limit = float(peak_limit * np.mean(np.abs(base - truth)))
    shift = float(np.max(np.abs(pred - base)))
    return dict(passed=shift <= limit, maximum_shift=shift, limit=limit)


def fit_repair_sources(background, observed, offset):
    """Station bias and source calibration use only the isolated fitting period."""
    from .quality_aware import fit_affine_source
    from ecodata.core.exceptions import SchemaError
    x, y = np.asarray(background, float), np.asarray(observed, float)
    params = {"station.bias.holdout": [1., float(offset)]}
    try:
        slope, intercept = fit_affine_source(x, y)
    except SchemaError:
        return params
    if slope > 0 and np.isfinite([slope, intercept]).all():
        params["source_affine"] = [slope, intercept]
    return params


def review_correction(background, candidate, observed, blocks, peak_limit):
    """A large move triggers a census, never a refit on confirmation."""
    from .group_optimization import _local_risk
    from .rain_risk import stable_error_gain
    result = correction_guard(background, candidate, observed, peak_limit)
    if result["passed"]:
        return result
    x, y, ref = (np.asarray(v, float) for v in (background, candidate, observed))
    dates, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids)
    before = np.sqrt(np.bincount(ids, weights=(x-ref)**2) / counts)
    after = np.sqrt(np.bincount(ids, weights=(y-ref)**2) / counts)
    large = np.abs(y-x) > result["limit"]
    affected = np.isin(blocks, np.unique(blocks[large]))
    # Above the previous amplitude limit, require direct evidence that
    # each affected date is no worse. Ordinary changes retain the net rule.
    harmed = int(np.count_nonzero((after > before) & np.isin(dates, blocks[large])))
    risk = _local_risk(y[affected], x[affected], ref[affected], blocks[affected], peak_limit)
    full = _local_risk(y, x, ref, blocks, peak_limit)
    gain = stable_error_gain(before, after, counts)
    # A quiet week can have a much smaller baseline error than an entire
    # season. Check each complete seven-date window without retuning.
    width = min(7, len(dates))
    sums = np.r_[0., np.cumsum(before**2 * counts)]
    sizes = np.r_[0, np.cumsum(counts)]
    scales = np.sqrt(np.maximum(0., sums[width:] - sums[:-width]) /
                     (sizes[width:] - sizes[:-width]))
    windows = np.lib.stride_tricks.sliding_window_view
    b = windows(before, width)
    c = windows(after, width)
    unsafe = int(np.count_nonzero(np.any(c-b > peak_limit*np.maximum(b, scales[:, None]), axis=1)))
    result.update(triggered=True, harmed_large_dates=harmed, unsafe_windows=unsafe, dates=len(dates), affected_days=int(np.unique(blocks[affected]).size),
                  affected=risk, full=full, stable_mse_gain=gain,
                  passed=bool(len(dates) >= 7 and not harmed and not unsafe and full["safe"] and risk["safe"]
                              and risk["rmse"] < risk["baseline_rmse"] and gain > 0))
    return result


def station_gain(candidate, baseline, truth, blocks, margin, win_fraction, detail):
    """All station candidates use the original gain and block-win requirements."""
    from .group_optimization import _improves
    return _improves(candidate, baseline, truth, blocks, margin, win_fraction, detail)


def uniform_review(tree, features, candidate, background, truth, blocks, discovery,
                    probes, validation, budget, margin, win_fraction, peak_limit):
    """An unchanged predictor must also be safe outside its former region."""
    from .dynamic_regime_selection import _discovery_leaves
    from .group_optimization import _local_risk
    checks = {}
    for name, mask in (("development", discovery), ("validation", validation)):
        detail = {}
        checks[name] = detail
        panel = (mask | probes) if name == "development" else mask
        detail["passed"] = station_gain(candidate[mask], background[mask], truth[mask], blocks[mask],
                                      margin, win_fraction, detail)
        detail["regions"] = []
        for _, region in _discovery_leaves(tree, features, panel):
            support = region & mask
            if (support.sum() < budget.min_leaf_samples
                    or np.unique(blocks[support]).size < budget.min_independent_units):
                risk = dict(safe=False, reason="insufficient_support")
            else:
                risk = _local_risk(candidate[region], background[region], truth[region],
                                   blocks[region], peak_limit)
            detail["regions"].append(risk)
            detail["passed"] &= risk["safe"]
    return checks


def moderate_shift(tree, features, predictions, truth, blocks, diagnostic, limit):
    """Freeze one attenuated policy from diagnostic dates before confirmation."""
    from .dynamic_regime_selection import _discovery_leaves, _policy_predictions
    from .group_optimization import Blend
    original, _, _ = _policy_predictions(tree, features, predictions, diagnostic)
    base = predictions[BASE]
    check = correction_guard(base[diagnostic], original[diagnostic], truth[diagnostic], limit)
    if check["passed"]:
        return None
    # Occasional large shifts face the date-level audit. Systematic shifts
    # also need a candidate bounded using the quietest diagnostic window.
    _, ids = np.unique(blocks[diagnostic], return_inverse=True)
    errors = np.abs(truth[diagnostic] - base[diagnostic])
    daily = np.bincount(ids, weights=errors) / np.bincount(ids)
    shifts = np.abs(original[diagnostic] - base[diagnostic])
    daily_shift = np.bincount(ids, weights=shifts) / np.bincount(ids)
    if len(daily) < 7 or np.median(daily_shift) <= check['limit']:
        return None
    cap = limit * float(np.min(np.lib.stride_tricks.sliding_window_view(daily, 7).mean(axis=1)))
    if cap <= 0:
        return None
    result = tree.model_copy(deep=True)
    recipes, changes = {}, []
    for i, (leaf, region) in enumerate(_discovery_leaves(result, features, diagnostic)):
        key = leaf.candidate_id
        if not region.any() or key == BASE:
            continue
        shift = float(np.max(np.abs(original[region] - base[region])))
        if shift <= cap:
            continue
        name = f"station_damped_{i}"
        if name in predictions:
            raise ValueError("Duplicate damped correction")
        share = cap / shift
        predictions[name] = Blend(base, predictions[key], 1.-share)
        recipes[name] = dict(operation="spatial.blend", parents=[BASE, key], weight=1.-share)
        changes.append(dict(group=leaf.node_id, leaf=i, original=key, selected=name,
                            share=share, diagnostic_limit=cap))
        leaf.candidate_id = name
        leaf.reason = "moderated_correction"
    return (result, recipes, changes) if changes else None


def agreement(background, first, second, live=None, *, direction=None):
    """Only keep a corroborated step when the fitted residual supports it."""
    proposal = np.median(np.stack([background, first, second]), axis=0)
    if live is None and direction is None:
        # Original three-input recipes, including two arbitrary repair sources.
        return proposal
    if live is None or not isinstance(direction, dict):
        raise ValueError("Incomplete PM2.5 consensus support")
    from .pm25_direction import _predict
    base, donor = np.asarray(background, float), np.asarray(live, float)
    if (base.ndim != 1 or donor.shape != base.shape
            or not np.isfinite([base, donor, proposal]).all()):
        raise ValueError("Misaligned PM2.5 consensus sources")
    gap = donor - base
    residual = _predict(direction, np.column_stack([base, gap]))
    # Same-sign estimates can share the same bias. A step d is expected
    # to reduce squared error iff 2*d*E[truth-base | base,gap] > d**2.
    # This can veto a proposal, never enlarge or reverse it.
    step = proposal - base
    supported = (step * gap > 0) & (step * (2 * residual - step) > 0)
    return np.where(supported, proposal, base)


def _partial_fallback(leaf, features, previous, background, truth, blocks, train, probes,
                      validation, diagnostic, budget, margin, win_fraction, peak_limit):
    """Keep a validated side of a failing leaf using a development-only cut."""
    from .dynamic_regime_selection import RegimeCondition, RegimeNode
    from .group_optimization import _local_risk

    level = features["pollutant_level"].to_numpy(float)
    threshold = float(np.median(level[train]))
    low = level <= threshold
    if not np.isfinite(threshold):
        return None
    # Only one side may survive. No search for the best cut on validation.
    for keep in (low, ~low):
        if not (diagnostic & ~keep).any():
            continue
        for phase in (train, validation, diagnostic):
            mask = phase & keep
            if (mask.sum() < budget.min_leaf_samples
                    or np.unique(blocks[mask]).size < budget.min_independent_units
                    or not station_gain(previous[mask], background[mask], truth[mask],
                                     blocks[mask], margin, win_fraction, {})):
                break
            if phase is train:
                mask |= probes & keep
            if not _local_risk(previous[mask], background[mask], truth[mask],
                               blocks[mask], peak_limit)["safe"]:
                break
        else:
            left = keep is low
            def child(side, retain):
                return RegimeNode(node_id=leaf.node_id + side,
                                  candidate_id=leaf.candidate_id if retain else BASE,
                                  reason="retained_region" if retain else "local_baseline_fallback")
            return RegimeNode(node_id=leaf.node_id, reason="partial_fallback",
                              condition=RegimeCondition(feature="pollutant_level", op="<=", threshold=threshold),
                              left=child("_low", left), right=child("_high", not left))
    return None


def repair_groups(tree, features, predictions, recipes, truth, blocks, fit, probes, validation,
                  diagnostic, candidates, budget, margin, win_fraction, peak_limit, audit, extra_sources=(),
                  *, allow_split=True):
    """Search only on exposed rows, never inspect the remaining dates."""
    from .dynamic_regime_selection import _discovery_leaves
    from .group_optimization import Blend, _local_risk, _peak_bounded_share

    if any(np.any(diagnostic & part) for part in (fit, probes, validation)):
        raise ValueError("Repair and development must be disjoint")
    result = tree.model_copy(deep=True)
    log = []
    background = predictions[BASE]
    exposed = fit | probes | validation | diagnostic
    def leaves(node, depth):
        if node.condition is None:
            yield depth
        else:
            yield from leaves(node.left, depth+1)
            yield from leaves(node.right, depth+1)

    # Keep leaf indices aligned with the final tree even after a local split.
    parts = list(zip(_discovery_leaves(result, features, exposed), leaves(result, 0)))
    added = 0
    for position, ((leaf, region), depth) in enumerate(parts):
        index = position + added
        original = leaf.candidate_id
        check = region & diagnostic
        if original == BASE or not check.any():
            continue

        def safe(values, scope):
            return _local_risk(values[scope], background[scope], truth[scope],
                               blocks[scope], peak_limit)["safe"]

        previous = predictions[original]
        local = _local_risk(previous[check], background[check], truth[check], blocks[check], peak_limit)
        screening = audit(previous, check) if local["safe"] else None
        if screening and screening["status"] == "checked":
            continue
        train, valid = region & fit, region & validation
        entry = dict(group=leaf.node_id, leaf=index, original=original, local_risk=local,
                     diagnostic_blocks=int(np.unique(blocks[check]).size), trials=[])
        if screening:
            entry["branch_audit"] = {k: screening[k] for k in ("status", "reason") if k in screening}
        log.append(entry)
        best = None
        supported = all(mask.sum() >= budget.min_leaf_samples and
                        np.unique(blocks[mask]).size >= budget.min_independent_units
                        for mask in (train, valid, check))
        if supported:
            # Rank the existing guarded algorithms and bounded mixtures with
            # the original input. No new API request or fit on sealed labels.
            rank = train | check
            scale = float(np.sqrt(np.mean((background[rank] - truth[rank])**2)))
            # RMSE alone always prefers the largest move when its optimum
            # is outside [0,1]. Keep smaller moves for the paired tail test.
            # The same scale is used for all contenders within this leaf.
            guarded = [k for k in candidates if k.startswith(PREFIX)]
            best_score = None
            _, ids = np.unique(blocks[rank], return_inverse=True)
            counts = np.bincount(ids)

            def errors(v):
                return np.sqrt(np.bincount(ids, weights=(v[rank]-truth[rank])**2) / counts)

            reference_errors = errors(background)
            guarded.extend(extra_sources)
            for pos, key in enumerate(guarded):
                if key in extra_sources and best is not None and source not in extra_sources:
                    break
                values = predictions[key]
                share = _peak_bounded_share(background[rank], values[rank], truth[rank],
                                            blocks[rank], peak_limit, scale)
                offers = [(BASE, 1.)]
                if share > 0:
                    offers.extend((BASE, share / divisor) for divisor in (1, 2, 4, 8))
                for other in guarded[:pos]:
                    # Fit a complementary pair only on exposed dates.
                    offers.append((other, None))
                    a, b = predictions[other][rank], values[rank]
                    delta = b - a
                    norm = float(delta @ delta)
                    if norm > 0:
                        fraction = float((truth[rank] - a) @ delta / norm)
                        if 0 < fraction < 1:
                            offers.append((other, fraction))
                for parent, fraction in dict.fromkeys(offers):
                    if fraction is None:
                        option = agreement(background, predictions[parent], values)
                    else:
                        option = values if fraction == 1 else Blend(predictions[parent], values, 1. - fraction)
                    if np.array_equal(option[rank], previous[rank]):
                        continue
                    trial = dict(parent=parent, source=key, share=fraction)
                    entry["trials"].append(trial)
                    if not (safe(option, train | (region & probes)) and safe(option, check)
                            and station_gain(option[rank], background[rank], truth[rank],
                                          blocks[rank], margin, win_fraction, trial)):
                        continue
                    assessment = audit(option, check)
                    trial["audit"] = assessment["status"]
                    if trial["audit"] != "checked":
                        continue
                    # Compare worst-decile increases in daily RMSE as well as
                    # pooled RMSE. A tie favours a single existing predictor.
                    excess = np.maximum(0., errors(option) - reference_errors)
                    tail = float(np.sort(excess)[-int(np.ceil(.1 * len(excess))):].mean())
                    trial["tail_excess"] = tail
                    score = (trial["validation_rmse"] + tail, fraction != 1.)
                    if best_score is None or score < best_score:
                        best_score = score
                        best, source, weight, anchor = option, key, fraction, parent
        chosen = BASE
        if best is not None:
            # Only the top-ranked substitute faces validation. A veto ends
            # search for this leaf, preserving every unaffected sibling.
            entry["validation"] = {}
            if safe(best, valid) and station_gain(best[valid], background[valid], truth[valid],
                                               blocks[valid], margin, win_fraction, entry["validation"]):
                chosen = source
                if weight != 1.:
                    chosen = f"station_repair_{index}"
                    if chosen in predictions:
                        raise ValueError("Duplicate station repair identifier")
                    predictions[chosen] = best
                    if weight is None:
                        recipes[chosen] = dict(operation="pm25.agreement", parents=[BASE, anchor, source])
                    else:
                        recipes[chosen] = dict(operation="spatial.blend", parents=[anchor, source],
                                               weight=1. - weight)
        if (allow_split and chosen == BASE and local["severe_blocks"] and supported
                and depth < budget.max_depth and "pollutant_level" in features):
            split = _partial_fallback(leaf, features, previous, background, truth, blocks,
                                      train, probes & region, valid, check, budget,
                                      margin, win_fraction, peak_limit)
            if split is not None:
                leaf.condition, leaf.left, leaf.right = split.condition, split.left, split.right
                leaf.candidate_id, leaf.reason = None, split.reason
                retained = index if split.left.candidate_id != BASE else index + 1
                entry.update(selected=original, supported=True, leaf=retained,
                             fallback_leaf=2*index+1-retained, threshold=split.condition.threshold)
                added += 1
                continue
        entry.update(selected=chosen, supported=bool(supported))
        leaf.candidate_id = chosen
        leaf.reason = "local_baseline_fallback" if chosen == BASE else "verified_safe_substitute"
    return result, log


def recover_station(tree, features, predictions, order, truth, blocks, discovery, probes,
                    validation, budget, peak_limit, *, margin=.01, win_fraction=.5):
    """Rank on discovery, then give one bounded blend an independent veto."""
    from .dynamic_regime_selection import _discovery_leaves
    from .group_optimization import _local_risk

    check_station_panels(blocks, discovery, probes, validation)
    for mask in (discovery, validation):
        if mask.sum() < budget.min_leaf_samples or np.unique(blocks[mask]).size < budget.min_independent_units:
            return None, {}
    base, anchor = predictions[BASE], predictions[SPATIAL_CLIP]
    checks = {}

    def screen(values, mask, risk_mask):
        detail = {}
        gain = station_gain(values[mask], base[mask], truth[mask], blocks[mask],
                            margin, win_fraction, detail)
        risk = _local_risk(values[risk_mask], base[risk_mask], truth[risk_mask],
                           blocks[risk_mask], peak_limit)
        local_peak = any(_local_risk(values[r], base[r], truth[r], blocks[r], peak_limit)["severe_blocks"]
                         for _, r in _discovery_leaves(tree, features, risk_mask) if r.any())
        detail.update(passed=bool(gain and risk["safe"] and not local_peak), risk=risk, local_peak=local_peak)
        return detail

    for key in order:
        if key.startswith(PREFIX):
            values = .5 * predictions[key] + .5 * anchor
            checks[key] = {"development": screen(values, discovery, discovery | probes)}
    eligible = [key for key in checks if checks[key]["development"]["passed"]]
    if not eligible:
        return None, checks
    best = min(eligible, key=lambda k: checks[k]["development"]["validation_rmse"])
    test = screen(.5 * predictions[best] + .5 * anchor, validation, validation)
    checks[best]["validation"] = test
    return (best if test["passed"] else None), checks


def add_features(state, features, predictions):
    """Reconstruct a signed, observable contrast on any deployment slice."""
    key = state.get("contrast_source", state.get("live"))
    if key:
        source = np.asarray(predictions[key], float)
        background = np.asarray(predictions[BASE], float)
        if (source.shape != background.shape or source.shape != (len(features),)
                or not np.isfinite([source, background]).all()):
            raise ValueError("Misaligned PM2.5 predictor")
        features["pm25_source_delta"] = source - background
        if state.get("local_specialists"):
            features["pm25_source_gap"] = np.abs(source - background)


def specialist_recipes(state, *, training=None):
    """A live spatial neighbour can corroborate a frozen historical adjustment."""
    live = state.get("verified_idw_source")
    if not live or not state.get("local_specialists"):
        return {}
    history = state["repair_sources"]
    calibration = "source_affine" if "source_affine" in history else "station.bias.holdout"
    if calibration not in history:
        return {}
    recipe = dict(operation="pm25.agreement", parents=[BASE, PREFIX + live, PREFIX + calibration])
    if training is not None:
        from .pm25_direction import fit
        base, donor, truth = (np.asarray(x, float) for x in training[:3])
        dates = np.asarray(training[3])
        if (base.ndim != 1 or any(x.shape != base.shape for x in (donor, truth, dates))
                or not np.isfinite([base, donor, truth]).all()):
            raise ValueError("Invalid PM2.5 consensus training pairs")
        # Use the raw IDW gap. The bounded live estimate can shrink again
        # at large gaps, so it cannot reconstruct this feature on replay.
        model = fit(base, donor, truth, dates)
        if model is not None:
            recipe["parents"].append(live)
            recipe["direction"] = model
    return {"pm25.spatial_consensus": recipe}


def discovery_cuts(panel, discovery=None, *, extra=False, exposed=None):
    """Use observed inputs only. Retry with risk bands and signed tendencies."""
    axes = ("pm25_source_delta", "pm25_source_gap", "background", "temporal_change")
    names = axes + ("pollutant_level", "change_per_hour", "pollutant_rise") if extra else axes
    for name in names:
        if name not in panel:
            continue
        x = np.asarray(panel[name], float)
        sample = x if discovery is None else x[discovery]
        if not np.isfinite(sample).all() or np.ptp(sample) == 0:
            continue
        if exposed is not None and not np.isfinite(x[exposed]).all():
            continue
        if name == "pollutant_level" and "background" in panel:
            bg = np.asarray(panel["background"], float)
            if np.array_equal(sample, bg if discovery is None else bg[discovery]):
                continue
        cuts = set(np.quantile(sample, [.25, .5, .75]))
        if name in ("pm25_source_delta", "change_per_hour"):
            cuts.add(0.)
        if extra:
            # Revisit the actual diagnostic bands. The high band includes
            # ties at its lower edge, whereas the tree tests <= on the left.
            lo, hi = np.quantile(sample, [1/3, 2/3])
            seen = {int((sample <= c).sum()) for c in cuts} if name in axes else set()
            cuts = [] if name in axes else sorted(cuts)
            cuts.extend([lo, np.nextafter(hi, -np.inf)])
        for cut in sorted(cuts):
            if extra:
                size = int((sample <= cut).sum())
                if size in seen or not 0 < size < len(sample):
                    continue
                seen.add(size)
            yield name, float(cut), x <= cut


def propose_split(panel, predictions, observed, blocks, budget, *, gates=None, diagnostics=None):
    """Compare simple cuts only within discovery. A one-period win cannot pick a cut."""
    if budget.max_depth < 1 or BASE not in predictions or len(predictions) < 2:
        return None
    dates = np.unique(blocks)
    if len(dates) < 2*budget.min_independent_units:
        return None
    panels = [np.isin(blocks, part) for part in np.array_split(dates, 2)]
    keys = list(predictions)
    errors = (np.stack([np.asarray(predictions[k], float) for k in keys])-observed)**2
    if not np.isfinite(errors).all():
        return None
    global_idx = int(errors.mean(axis=1).argmin())
    winner, best = None, 0.
    if gates is not None:
        from .group_optimization import _improves, _local_risk
        margin, win_fraction, limit = gates
        baseline = np.asarray(predictions[BASE])
        uniform = np.asarray(predictions[keys[global_idx]])
        if diagnostics is None:
            diagnostics = {}
        diagnostics.update(screened=list(keys), cuts=0, repeatable=0, supported=0)
    def repeatable_pairs(sides, primary):
        # Leave an admissible first choice alone. Only a failed, gated cut
        # may search further, always on the same two discovery periods.
        if all(errors[k, side & half].mean() < errors[other, side & half].mean()
               for k, other, side in zip(primary, reversed(primary), sides) for half in panels):
            yield primary
        if gates is None:
            return
        # Compare one row at a time. Never build a pair-by-sample tensor.
        low, high = [np.stack([errors[:, side & half].mean(axis=1) for half in panels])
                     for side in sides]
        for i in range(len(keys)):
            eligible = (low > low[:, i:i+1]).all(axis=0) & (high < high[:, i:i+1]).all(axis=0)
            if i == primary[0]:
                eligible[primary[1]] = False
            for j in np.flatnonzero(eligible):
                yield i, int(j)

    def safe_side(k, side, cache):
        if k in cache:
            return cache[k]
        values = np.asarray(predictions[keys[k]])[side]
        cache[k] = ((k == global_idx or _improves(
            values, uniform[side], observed[side], blocks[side], margin, win_fraction, {}))
            and _local_risk(values, baseline[side], observed[side], blocks[side], limit)["safe"])
        return cache[k]

    def search(extra):
        nonlocal winner, best
        for name, cut, left in discovery_cuts(panel, extra=extra):
            sides = [left, ~left]
            if any(side.sum() < budget.min_leaf_samples or any(
                    np.unique(blocks[side & half]).size < budget.min_independent_units
                    for half in panels) for side in sides):
                continue
            if gates is not None:
                diagnostics["cuts"] += 1
            primary = tuple(int(errors[:, side].mean(axis=1).argmin()) for side in sides)
            if primary[0] == primary[1]:
                # The same uniform winner already minimizes both sides.
                continue
            repeatable = supported = False
            safe_left, safe_right = {}, {}
            for i, j in repeatable_pairs(sides, primary):
                repeatable = True
                if gates is not None:
                    # Each method faces the original local screens at most
                    # once per side. The joint comparison remains mandatory.
                    if not safe_side(i, left, safe_left) or not safe_side(j, sides[1], safe_right):
                        continue
                    values = np.where(left, predictions[keys[i]], predictions[keys[j]])
                    if not _improves(values, uniform, observed, blocks, margin, win_fraction, {}):
                        continue
                    supported = True
                routed = np.where(left, errors[i], errors[j])
                score = min(float(np.mean((errors[global_idx]-routed)[half])) for half in panels)
                if score > best:
                    best = score
                    winner = dict(node_id="pm25_local", condition=dict(feature=name, op="<=", threshold=float(cut)),
                                  left=dict(node_id="low", candidate_id=keys[i]),
                                  right=dict(node_id="high", candidate_id=keys[j]))
                if (i, j) == primary and score > 0:
                    break
            if gates is not None:
                # Count supported cuts, not the number of viable pairs.
                diagnostics["repeatable"] += int(repeatable)
                diagnostics["supported"] += int(supported)

    search(False)
    if gates is not None and winner is None:
        first_count = diagnostics["cuts"]
        search(True)
        diagnostics["additional_cuts"] = diagnostics["cuts"] - first_count
    return winner
