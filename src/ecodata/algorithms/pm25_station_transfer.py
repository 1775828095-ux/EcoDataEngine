"""Station-specific spatial residuals with time-block uncertainty.

Fit on earlier paired dates only. Discovery chooses one predictor or one
complementary pair. Validation, diagnostics and confirmation have vetoes only.
"""
import numpy as np

from .group_optimization import _local_risk
from .pm25_fallback import _period_balance
from .pm25_local import BASE, check_station_panels, review_correction, station_gain


def _fit(b, live, y):
    # Huber regression with ridge shrinkage. Normalise both variables from
    # this fit alone. No inference-time recomputation of scaling or weights.
    x = np.column_stack((b, live - b))
    center = np.median(x, axis=0)
    width = np.maximum(1., np.quantile(abs(x - center), .75, axis=0))
    design = np.column_stack((np.ones(len(y)), np.clip((x-center)/width, -4., 4.)))
    target = y - b
    weights = np.ones(len(y))
    for _ in range(8):
        wx = design.T * weights
        coef = np.linalg.solve(wx @ design + np.diag([0., 1., 1.]), wx @ target)
        errors = abs(target - design @ coef)
        weights = np.minimum(1., max(1.e-6, 2.*np.median(errors)) / np.maximum(errors, 1.e-6))
    return [*center.tolist(), *width.tolist(), *coef.tolist()]


def _regress(b, live, coeff):
    x, gap, sx, sg, a, u, v = coeff
    return a + u*np.clip((b-x)/sx, -4., 4.) + v*np.clip((live-b-gap)/sg, -4., 4.)


def _recipes(calibration):
    b, live, y, days = calibration["direction_fit"]
    if len(days) < 30 or len(np.unique(days)) != len(days):
        return {}
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in (b, live, y)):
        return {}
    error = np.empty(len(days))
    folds = []
    for hold in np.array_split(np.argsort(days), 3):
        fit = np.ones(len(days), bool)
        fit[hold] = False
        model = _fit(b[fit], live[fit], y[fit])
        error[hold] = y[hold] - b[hold] - _regress(b[hold], live[hold], model)
        folds.append(model)
    pooled = _fit(b, live, y)
    bank = {}
    for scale in ("level", "absolute"):
        residual = error / np.maximum(1., (live+b)*.5) if scale == "level" else error
        for pct in (15, 25):
            low, high = np.quantile(residual, [pct/100., 1.-pct/100.])
            for fit, models in (("pooled", [pooled]), ("consensus", folds)):
                key = f"pm25_transfer/{fit}/{scale}/{pct}"
                bank[key] = dict(operation="pm25.station_transfer", parents=[BASE, calibration["live"]],
                                 scale=scale, models=models, bounds=[float(low), float(high)])
    return bank


def predict(background, live, recipe):
    """Subtract a directional uncertainty allowance before moving toward IDW."""
    b, live = np.asarray(background, float), np.asarray(live, float)
    if recipe.get("kind") == "curve":
        from .pm25_transfer_curve import predict as curve
        return curve(b, live, recipe)
    if recipe.get("kind") == "historical":
        step, floor = recipe["bias"], recipe["gap_floor"]
        if (b.ndim != 1 or live.shape != b.shape or floor < 0
                or not np.isfinite([step, floor]).all()):
            raise ValueError("Invalid PM2.5 local bias")
        return np.maximum(0., np.where(((live-b)*step > 0) | (abs(live-b) <= floor), b+step, b))
    models = np.asarray(recipe["models"], float)
    errors = np.asarray(recipe["bounds"], float)
    if (b.ndim != 1 or live.shape != b.shape or models.shape not in ((3, 7), (1, 7))
            or not np.isfinite(models).all() or np.any(models[:, 2:4] <= 0)
            or errors.shape != (2,) or not np.isfinite(errors).all() or errors[0] > errors[1]
            or recipe["scale"] not in ("level", "absolute")):
        raise ValueError("Invalid PM2.5 station transfer model or inputs")
    sign = np.sign(live - b)
    amount = np.minimum.reduce([sign * _regress(b, live, m) for m in models])
    reserve = np.maximum(0., np.where(sign > 0, -errors[0], errors[1]))
    if recipe["scale"] == "level":
        reserve *= np.maximum(1., .5*(b+live))
    step = np.clip(amount - reserve, 0., np.abs(live - b))
    return b + sign * step


def add_axes(frame, bg, live, models):
    """Compare IDW with the midpoint of the two sources in units of concentration."""
    bg, live, models = (np.asarray(v, float) for v in (bg, live, models))
    if (bg.ndim != 1 or live.shape != bg.shape or models.shape != (3, 7)
            or not np.isfinite(models).all() or np.any(models[:, 2:4] <= 0)
            or not np.isfinite([bg, live]).all()):
        raise ValueError("Invalid PM2.5 transfer routing parameters")
    gap = live - bg
    level = np.maximum(1., (live+bg)*.5)
    # Squared-error advantage of IDW is 2*gap*(truth-bg-gap/2).
    # Use a predicted residual. Take the least favourable fit across periods.
    support = np.minimum.reduce([np.sign(gap)*_regress(bg, live, m) for m in models])
    return frame.assign(pm25_source_delta=gap, pm25_source_gap=abs(gap),
                        pm25_relative_gap=gap / level,
                        pm25_donor_margin=(support-.5*abs(gap))/level)


def _select(axes, bank, controls, y, days, budget, margin, wins, peak, log):
    """Rank predictors on discovery only, using time slices and daily losses."""
    from .pm25_routing import uniform_first

    bg = bank[BASE]
    masks = [np.ones(len(y), bool)]
    masks.extend(np.isin(days, group) for group in np.array_split(np.unique(days), 2))
    minimum = max(budget.min_leaf_samples, budget.min_independent_units)
    def eligible(values, mask):
        args = values[mask], bg[mask], y[mask], days[mask]
        return station_gain(*args, margin, wins, {}) and _local_risk(*args, peak)["safe"]

    def rank(values):
        balance = [_period_balance(values[m], bg[m], y[m], days[m]) for m in masks]
        if balance[0] <= 0 or min(balance[1:]) < 0:
            return None
        rmse = [np.mean((values[m]-y[m])**2)**.5 for m in masks]
        return float(min(balance[1:]) + balance[0] - rmse[0])

    contenders = {}
    for k, pred in bank.items():
        if k != BASE and eligible(pred, masks[0]):
            score = rank(pred)
            if score is not None:
                contenders[k] = score
    log["stable"] = len(contenders)
    if contenders:
        key = max(contenders, key=contenders.get)
        screen = uniform_first(axes, {BASE: bg, key: bank[key]}, y, days, BASE, budget,
                               margin, wins, peak)
        log["screen"] = screen
        if screen["candidate"] == key:
            return None, None, key, key

    comparator = min(np.sum((x-y)**2) for x in controls.values())
    best = None
    tested = 0
    competitive = 0
    for axis in ("pm25_source_delta", "pm25_source_gap", "background",
                 "pm25_relative_gap", "pm25_donor_margin"):
        if axis not in axes:
            continue
        feature = axes[axis].to_numpy()
        cuts = np.quantile(feature, [.25, .5, .75])
        if axis == "pm25_donor_margin":
            cuts = np.append(cuts, 0.)
        for cut in np.unique(cuts):
            left = feature <= cut
            if min(left.sum(), (~left).sum()) < minimum:
                continue
            pair = []
            for side in (left, ~left):
                pool = {BASE: 0.}
                for k, v in bank.items():
                    if k != BASE and eligible(v, side):
                        # Local gains must repeat in both discovery periods.
                        parts = [m & side for m in masks[1:]]
                        if not all(m.sum() >= budget.min_independent_units for m in parts):
                            continue
                        gain = [np.mean((bg[m]-y[m])**2 - (v[m]-y[m])**2) for m in parts]
                        if min(gain) >= 0:
                            pool[k] = min(gain) + np.mean(gain)
                pair.append(max(pool, key=pool.get))
            a, b = pair
            if a == b:
                continue
            tested += 1
            v = np.where(left, bank[a], bank[b])
            if (np.sum((v-y)**2) >= comparator or not eligible(v, masks[0])
                    or any(np.sum((v-y)**2) >= np.sum((bank[k]-y)**2) for k in pair)):
                continue
            competitive += 1
            score = rank(v)
            if score is not None and (best is None or score > best[0]):
                best = score, (axis, float(cut), a, b)
    log.update(pairs=tested, competitive=competitive)
    return best[1] if best else None


def _historical_pair(bg, live, calibration, controls, y, days, train, budget, margin, wins, peak, log):
    """One fixed local split, only when discovery has no viable transfer rule."""
    b, neighbor, truth, dates = calibration["direction_fit"]
    residual = truth - b
    cut = float(np.median(b))
    gap_floor = float(np.median(abs(neighbor-b)))
    trimmed = np.minimum(abs(residual), np.quantile(abs(residual), .9))
    cap = float(.15*np.sqrt(np.mean(trimmed**2)))
    bank, recipes, keys = {BASE: bg}, {}, []
    for j, idx in enumerate((b <= cut, b > cut)):
        key = BASE
        if np.count_nonzero(idx) >= 12:
            r = residual[idx][np.argsort(dates[idx])]
            lo, hi = np.quantile(r, [.25, .75])
            bias = float(np.clip(max(0., lo) + min(0., hi), -cap, cap))
            if all(np.median(part)*bias > 0 for part in np.array_split(r, 3)):
                key = "pm25_transfer/historical/" + str(j)
                recipe = dict(operation="pm25.station_transfer", kind="historical",
                              parents=[BASE, calibration["live"]], bias=bias, gap_floor=gap_floor)
                recipes[key] = recipe
                bank[key] = predict(bg, live, recipe)
        keys.append(key)
    a, b_key = keys
    if a == b_key or np.array_equal(bank[a][train], bank[b_key][train]):
        return None
    out = np.where(bg <= cut, bank[a], bank[b_key])
    if np.sum((out[train]-y[train])**2) >= min(np.sum((v[train]-y[train])**2) for v in controls.values()):
        return None
    for part in np.array_split(np.unique(days[train]), 2):
        m = train & np.isin(days, part)
        args = out[m], bg[m], y[m], days[m]
        if (np.count_nonzero(abs(out[m]-bg[m]) > 1.e-6) < budget.min_leaf_samples
                or not station_gain(*args, margin, wins, {}) or not _local_risk(*args, peak)["safe"]
                or _period_balance(*args) < 0):
            return None
    if _period_balance(out[train], bg[train], y[train], days[train]) <= 0:
        return None
    log["historical"] = True
    return ("background", cut, a, b_key), bank, recipes


def propose(features, controls, calibration, truth, days, train, probes, valid, diagnostic,
            budget, margin, wins, peak, audit, boundary_limit, partition, log):
    from .dynamic_regime_selection import (RegimeCondition, RegimeNode, _uniform_region_vetoes,
                                          audit_boundary_jumps)
    check_station_panels(days, train, probes, valid, diagnostic=diagnostic,
                         training=calibration["direction_fit"])
    bg, live = controls[BASE], controls[calibration["live"]]
    log["result"] = "insufficient_support"
    minimum = max(budget.min_independent_units, budget.min_leaf_samples)
    if any(np.unique(days[m]).size < minimum for m in (train, valid, diagnostic)):
        return None
    recipes = _recipes(calibration)
    if not recipes:
        return None
    bank = {BASE: bg, **{k: predict(bg, live, rec) for k, rec in recipes.items()}}
    folds = recipes["pm25_transfer/consensus/level/15"]["models"]
    axes = add_axes(features, bg, live, folds)
    log.update(result="no_stable_choice", methods=len(recipes))
    choice = _select(axes.loc[train], {k: v[train] for k, v in bank.items()},
                     {k: v[train] for k, v in controls.items()}, truth[train], days[train],
                     budget, margin, wins, peak, log)
    if choice is None and "background" in axes:
        pair = _historical_pair(bg, live, calibration, controls, truth, days, train,
                                budget, margin, wins, peak, log)
        if pair is not None:
            choice, bank, recipes = pair
    if choice is None:
        from .pm25_transfer_curve import nominate
        result = nominate(axes, calibration, bg, live, truth, days, train,
                          budget, margin, wins, peak, log)
        if result is None:
            return None
        choice, bank, recipes = result
    name, cut, a, b = choice
    if name in ("pm25_relative_gap", "pm25_donor_margin"):
        log["models"] = folds
    else:
        axes = axes.drop(columns=["pm25_relative_gap", "pm25_donor_margin"])
    log.update(columns=list(axes.columns), feature=name, threshold=cut, selected=[a, b])
    if name is None:
        output = bank[a]
        areas = [(a, np.ones(len(days), bool))]
        nodes = [RegimeNode(node_id="transfer", candidate_id=a, reason="robust_spatial_residual")]
        tree = nodes[0]
        vetoes = _uniform_region_vetoes(partition, axes, output, bg, truth, days, train,
                                         valid, probes, budget, peak, a)
        if vetoes:
            log.update(result="regional_veto", vetoes=vetoes)
            return None
    else:
        left = axes[name].to_numpy() <= cut
        output = np.where(left, bank[a], bank[b])
        areas = [(a, left), (b, ~left), ("combined", np.ones(len(days), bool))]
        nodes = [RegimeNode(node_id="transfer_" + suffix, candidate_id=k, reason="robust_spatial_residual")
                 for suffix, k in zip(("L", "R"), (a, b))]
        tree = RegimeNode(node_id="transfer", left=nodes[0], right=nodes[1],
                          condition=RegimeCondition(feature=name, op="<=", threshold=cut))
    checks = [("development", train)]
    if probes.any():
        checks.append(("development_with_probes", train | probes))
    checks.extend([("validation", valid), ("diagnostic", diagnostic)])
    for stage, panel in checks:
        if name is not None:
            if any(np.array_equal(output[panel], bank[k][panel]) for k in (a, b)):
                log["result"] = stage + "_uniform"
                return None
            boundary = audit_boundary_jumps(features, output, np.where(left, "L", "R"), bg, panel,
                                            max_boundary_jump_ratio=boundary_limit)
            if boundary["excessive"]:
                log["result"] = stage + "_boundary"
                return None
        for key, side in areas:
            mask = panel & side
            if np.unique(days[mask]).size < minimum:
                log["result"] = stage + "_support"
                return None
            if key == BASE:
                continue
            args = output[mask], bg[mask], truth[mask], days[mask]
            if not station_gain(*args, margin, wins, {}):
                log["result"] = stage + "_gain"
                return None
            if not _local_risk(*args, peak)["safe"]:
                log["result"] = stage + "_risk"
                return None
            if stage == "diagnostic":
                if not review_correction(bg[mask], output[mask], truth[mask], days[mask], peak)["passed"]:
                    log["result"] = stage + "_correction"
                    return None
                if audit(output, mask)["status"] != "checked":
                    log["result"] = stage + "_audit"
                    return None
    changes = [dict(leaf=i, group=node.node_id, selected=node.candidate_id, original=BASE)
               for i, node in enumerate(nodes) if node.candidate_id != BASE]
    log["result"] = "frozen"
    return tree, axes, changes, {k: recipes[k] for k in (a, b) if k != BASE}, bank
