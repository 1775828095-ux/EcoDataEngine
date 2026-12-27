"""Training-only, bounded local adjustments for paired particulate concentrations."""

import numpy as np

BASE = "original_background"
PREFIX = "pm25.robust/"
METHOD = "pm25.robust"
RATIO = "bias.prior_series_ratio"
SPATIAL_CLIP = PREFIX + "spatial_clip"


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
    cap = .15 * typical * (1. - .5 * band)
    magnitude = cap * np.tanh(np.abs(gap) / cap) / np.maximum(1., np.abs(gap) / scale)
    # Limit corrections to the typical training error budget even on high-variance series.
    if "correction_cap" in state:
        magnitude = np.minimum(magnitude, state["correction_cap"])
    return x + np.copysign(np.minimum(magnitude, np.abs(gap)), gap)


def extend(state, predictions):
    """Reconstruct every local predictor before materializing any learned blends."""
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
    """Keep the standard route, plus reproducible gains below the default 1%."""
    from .group_optimization import _improves
    if _improves(candidate, baseline, truth, blocks, margin, win_fraction, detail):
        return True
    if margin != .01 or detail["block_win_fraction"] < win_fraction:
        return False
    _, ids = np.unique(blocks, return_inverse=True)
    savings = np.bincount(ids, weights=(baseline-truth)**2 - (candidate-truth)**2)
    if len(savings) < 6 or not np.isfinite(savings).all():
        return False
    # Ties on unchanged dates cannot supply evidence. Require repeat wins
    # and a positive pooled gain after omitting the largest contribution.
    tol = 64 * np.finfo(float).eps * max(1., float(np.sum((baseline-truth)**2)))
    changed = np.abs(savings) > tol
    wins = int(np.sum(savings > tol))
    remaining = float(savings.sum() - savings.max())
    accepted = bool(wins >= 3 and wins > changed.sum()/2 and remaining > tol)
    detail["small_gain"] = dict(passed=accepted, wins=wins, changed=int(changed.sum()),
                                residual_savings=remaining)
    return accepted


def stable_delivery(gate, baseline, candidate, truth, blocks, peak_limit):
    """Second review for a trial, never for a hard veto or missing support."""
    from .group_optimization import _local_risk
    if gate["status"] != "TRIAL_AVAILABLE" or not gate.get("candidate_trial_available"):
        return
    for phase in ("selection", "confirmation"):
        panel = gate[phase]
        bounds = panel["uncertainty"].get("leave_one_unit_out_range")
        if (not panel["sufficient"] or not panel["aggregate_gain"] or not bounds
                or not bounds[1] < -panel["roundoff_only_tolerance"]
                or (panel["local_risk"]["status"] not in ("NO_OBSERVED_DEGRADATION", "WITHIN_DECLARED_LIMITS")
                    and not (gate.get("daily_peak_recheck")
                             and panel["local_risk"]["status"] == "UNASSESSED_TOLERANCE"))):
            return
    if not _local_risk(candidate, baseline, truth, blocks, peak_limit)["safe"]:
        return
    gate.update(status="RECOMMENDED_WITHIN_OBSERVED_WINDOWS", recommended=True,
                candidate_trial_available=False, decision="RECOMMEND",
                prior_status="TRIAL_AVAILABLE", additional_review="leave_one_block_out")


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


def agreement(background, first, second):
    """Use the smaller correction if both bounded estimates agree on direction."""
    return np.median(np.stack([background, first, second]), axis=0)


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
                  diagnostic, candidates, budget, margin, win_fraction, peak_limit, audit, extra_sources=()):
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
        # A compensated loss can keep the incumbent, but still prepare a
        # backup before the independent dates are opened.
        if (screening and screening["status"] == "checked"
                and screening.get("basis") != "pm25_net_gain_v1"):
            continue
        train, valid = region & fit, region & validation
        entry = dict(group=leaf.node_id, leaf=index, original=original, local_risk=local,
                     diagnostic_blocks=int(np.unique(blocks[check]).size), trials=[])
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
                    trial["net_only"] = assessment.get("basis") == "pm25_net_gain_v1"
                    if trial["audit"] != "checked":
                        continue
                    # Compare worst-decile increases in daily RMSE as well as
                    # pooled RMSE. A tie favours a single existing predictor.
                    excess = np.maximum(0., errors(option) - reference_errors)
                    tail = float(np.sort(excess)[-int(np.ceil(.1 * len(excess))):].mean())
                    trial["tail_excess"] = tail
                    score = (trial["net_only"], trial["validation_rmse"] + tail, fraction != 1.)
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
        if (chosen == BASE and local["severe_blocks"] and supported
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
                    validation, budget, peak_limit):
    """Compare bounded alternatives before opening independent confirmation."""
    from .dynamic_regime_selection import _discovery_leaves
    from .group_optimization import _local_risk
    base = predictions[BASE]
    checks = {}
    masks = (discovery | probes, validation)
    if any(m.sum() < budget.min_leaf_samples or np.unique(blocks[m]).size < budget.min_independent_units
           for m in masks):
        return None, checks
    anchor = predictions[SPATIAL_CLIP]
    for key in order:
        if not key.startswith(PREFIX):
            continue
        # Test the same equal-weight blend that will be reconstructed at delivery.
        values = .5 * predictions[key] + .5 * anchor
        panels = []
        for mask in masks:
            risk = _local_risk(values[mask], base[mask], truth[mask], blocks[mask], peak_limit)
            if risk["severe_blocks"]:
                break
            if any(_local_risk(values[r], base[r], truth[r], blocks[r], peak_limit)["severe_blocks"]
                   for _, r in _discovery_leaves(tree, features, mask) if r.any()):
                break
            panels.append(risk)
        else:
            m = masks[0] | masks[1]
            pooled = _local_risk(values[m], base[m], truth[m], blocks[m], peak_limit)
            if pooled["safe"] and pooled["rmse"] < pooled["baseline_rmse"]:
                checks[key] = [*panels, pooled]
    best = min(checks, key=lambda k: checks[k][-1]["rmse"], default=None)
    return best, checks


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


def propose_split(panel, predictions, observed, blocks, budget):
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
    # The deployed source contrast and concentrations recur across seasons.
    # Never consult features or outcomes from the confirmation period.
    for name in ("pm25_source_delta", "background", "temporal_change"):
        if name not in panel:
            continue
        values = np.asarray(panel[name], float)
        if not np.isfinite(values).all() or np.ptp(values) == 0:
            continue
        cuts = list(np.quantile(values, [.25, .5, .75]))
        if name == "pm25_source_delta":
            cuts.append(0.)
        for cut in sorted(set(cuts)):
            left = values <= cut
            sides = [left, ~left]
            if any(side.sum() < budget.min_leaf_samples or any(
                    np.unique(blocks[side & half]).size < budget.min_independent_units
                    for half in panels) for side in sides):
                continue
            ids = [int(errors[:,side].mean(axis=1).argmin()) for side in sides]
            if ids[0] == ids[1]:
                continue
            routed = np.where(left, errors[ids[0]], errors[ids[1]])
            # Each side must support its own choice against the opposite
            # specialist across distinct discovery periods.
            if any(errors[k,side & half].mean() >= errors[other,side & half].mean()
                   for k,other,side in zip(ids, reversed(ids), sides) for half in panels):
                continue
            score = min(float(np.mean((errors[global_idx]-routed)[half])) for half in panels)
            if score > best:
                best = score
                winner = dict(node_id="pm25_local", condition=dict(feature=name, op="<=", threshold=float(cut)),
                              left=dict(node_id="low", candidate_id=keys[ids[0]]),
                              right=dict(node_id="high", candidate_id=keys[ids[1]]))
    return winner
