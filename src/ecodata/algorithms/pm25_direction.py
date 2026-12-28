"""Station-level PM2.5 direction checks using fit and discovery dates."""

import numpy as np


def _fit(features, residual, days):
    # Bound the leverage of peaks and weight dates equally, including for
    # stations reporting more than once per day.
    _, ids, count = np.unique(days, return_inverse=True, return_counts=True)
    scale = 1. / np.sqrt(count[ids])
    low, high = np.quantile(features, [.1, .9], axis=0)
    center = (low + high) / 2
    span = np.where(high > low, (high - low) / 2, 1.)
    x = np.clip((features - center) / span, -1., 1.)
    x[:, high == low] = 0.
    design = np.column_stack([np.ones(len(days)), x]) * scale[:, None]
    y = np.clip(residual, *np.quantile(residual, [.1, .9])) * scale
    # One unit of shrinkage on the two slopes, none on the intercept.
    beta = np.linalg.solve(design.T @ design + np.diag([0., 1., 1.]), design.T @ y)
    return dict(center=center.tolist(), span=span.tolist(), beta=beta.tolist())


def _predict(model, features):
    center, span, beta = (np.asarray(model[key], float) for key in ("center", "span", "beta"))
    if (center.shape != (2,) or span.shape != (2,) or beta.shape != (3,)
            or not all(np.isfinite(a).all() for a in (center, span, beta)) or np.any(span <= 0)):
        raise ValueError("Invalid PM2.5 direction coefficients")
    x = np.clip((features - center) / span, -1., 1.)
    return beta[0] + beta[1] * x[:, 0] + beta[2] * x[:, 1]


def fit(background, live, truth, days, *, training=None, retain_folds=False):
    """Estimate signed residuals and typical errors on withheld date blocks."""
    if np.unique(days).size < 30:
        return None
    if training is not None:
        # Preserve the early season in the estimate of directional uncertainty.
        # The only labels here are prior fit and discovery, never validation,
        # diagnostics or confirmation.
        if np.intersect1d(training[3], days).size:
            raise ValueError("Overlapping PM2.5 direction samples")
        background, live, truth, days = (
            np.concatenate([early, recent]) for early, recent in
            zip(training, (background, live, truth, days), strict=True))
    dates, ids = np.unique(days, return_inverse=True)
    features = np.column_stack([background, live - background])
    residual = truth - background
    folds = []
    error = np.empty_like(residual, dtype=float)
    for part in np.array_split(dates, 3):
        held = np.isin(days, part)
        model = _fit(features[~held], residual[~held], days[~held])
        if retain_folds:
            folds.append(model)
        error[held] = residual[held] - _predict(model, features[held])
    # The central error band describes typical uncertainty, not a
    # probability of acceptance. The unchanged independent gates follow.
    daily = np.bincount(ids, weights=error) / np.bincount(ids)
    model = _fit(features, residual, days)
    model.update(error=np.quantile(daily, [.2, .8]).tolist(), dates=len(dates),
                 typical_level=float(np.quantile(background, .75)))
    if retain_folds:
        model["folds"] = folds
    return model


def stable_move(direction, background, live, consensus, cap, share):
    """Bound the consensus by evidence shared by all three training subfits."""
    folds = direction.get("folds")
    errors = np.asarray(direction.get("error"), float)
    if (not isinstance(folds, list) or len(folds) != 3 or not all(isinstance(f, dict) for f in folds)
            or errors.shape != (2,) or not np.isfinite(errors).all() or errors[0] > errors[1]
            or np.ndim(background) != 1):
        raise ValueError("Invalid PM2.5 training folds")
    gap = live - background
    sign = np.sign(gap)
    features = np.column_stack([background, gap])
    fitted = sign * _predict(direction, features)
    bound = fitted.copy()
    for model in folds:
        bound = np.minimum(bound, sign * _predict(model, features))
    # A missing or conflicting consensus needs support from the signed
    # residual band before it can move. Never exceed the spatial gap,
    # the quiet limit, or the weakest fit's supported magnitude.
    support = fitted + np.where(sign > 0, errors[0], -errors[1])
    allowed = np.maximum(sign * (consensus - background), share * support)
    magnitude = np.clip(np.minimum(np.minimum(allowed, bound), np.abs(gap)), 0., cap)
    return background + sign * magnitude


def sustained_agreement(training, background, live, days):
    """Does the central half of daily donor contrasts back the fitted ratio
    in BOTH time periods? A strong outlier cannot certify the whole season.
    """
    if training is None:
        return False
    early, donor, observed, dates = training
    direction = np.sign(np.sum(observed - early))
    for x, y, period in ((early, donor, dates), (background, live, days)):
        _, ids = np.unique(period, return_inverse=True)
        daily = np.bincount(ids, weights=direction * (y - x)) / np.bincount(ids)
        if not np.quantile(daily, .25) > 0:
            return False
    return True


def historical_support(training, background, live, truth, days, min_dates, min_period=2):
    """Learn input bands from fit only and check low-level bias twice."""
    def daily(x, donor, observed, dates):
        _, idx, counts = np.unique(dates, return_inverse=True, return_counts=True)
        return [np.bincount(idx, weights=v) / counts for v in (x, donor, observed)]

    early = daily(*training)
    # A source with a sustained positive bias can be above the station's
    # historical high threshold even before it reaches its own upper band.
    upper = [float(np.quantile(v, .75)) for v in early[:2]]
    high = float(np.quantile(early[2], .9))
    if high > 0:
        upper = [min(v, high) for v in upper]
    periods = early, daily(background, live, truth, days)
    # Mere disagreement is not evidence of harm. Learn separately for
    # upward and downward steps, using no confirmation or validation labels.
    veto = []
    for sign in (-1, 1):
        evidence = []
        for x, donor, obs in periods:
            conflicts = (x >= upper[0]) & (donor >= upper[1]) & ((donor - x) * sign < 0)
            evidence.append((obs - x)[conflicts] * sign)
        # Require the conflict itself to recur in both periods. One
        # seasonal episode cannot impose a new veto on the entire station.
        if (sum(map(len, evidence)) >= min_dates and min(map(len, evidence)) >= min_period
                and any(np.quantile(v, .25) <= 0 for v in evidence)):
            veto.append(sign)
    rule = dict(upper_inputs=upper, upper_veto=veto)
    low = float(np.median(early[0]))
    offsets = []
    for x, donor, obs in periods:
        rows = (x < low) & (donor > x)
        if rows.sum() < min_dates:
            return rule
        offsets.append(float(np.quantile((obs - x)[rows], .25)))
    # Demand repeated evidence of underestimation, even in the weaker
    # period. No release for flat or contrary observations.
    if min(offsets) > 0:
        rule.update(low_level=low, low_offset=min(offsets))
    return rule


def apply(model, background, prediction, live, cap, share):
    """Keep the source on ambiguous dates. Never reverse a correction."""
    errors = np.asarray(model["error"], float)
    if (errors.shape != (2,) or not np.isfinite(errors).all() or errors[0] > errors[1]):
        raise ValueError("Invalid PM2.5 direction interval")
    gap = live - background
    expected = _predict(model, np.column_stack([background, gap]))
    direction = np.sign(prediction - background)
    support = np.where(direction > 0, expected + errors[0], -expected - errors[1])
    # Release only the corroborated part of a *previously bounded* move.
    # A persistent historical effect alone never raises the quiet limit.
    budget = model.get("budget", "residual")
    if budget == "agreement":
        # The proposal is already the smaller of the two same-sign moves.
        room = share * np.abs(gap)
    elif budget == "corroborated_ratio":
        # The training IDW was independently useful in both time halves.
        # Keep the bounded historical step, never substitute the raw IDW.
        room = np.abs(prediction - background)
    elif budget in ("residual", "quiet_history"):
        room = share * support
    else:
        raise ValueError("Invalid PM2.5 direction budget")
    matching = direction * gap > 0
    limit = np.where(matching, np.maximum(cap, room), cap)
    # A historical ratio can make a large move even when the two donors
    # practically coincide. At low concentrations, let only a measured,
    # same-direction displacement carry the step beyond the scaled cap.
    # IDW and min-of-two agreement are already bounded by that displacement.
    # The other cases already have either repeated spatial evidence or
    # measured adverse periods in the direction and quiet-risk review.
    typical = model.get("typical_level", 0.)
    if not np.isfinite(typical) or typical < 0:
        raise ValueError("Invalid PM2.5 reference level")
    if typical > 0 and budget == "quiet_history":
        relative = cap * np.maximum(background, 0.) / typical
        spatial = np.maximum(direction * gap, 0.)
        quiet = np.maximum(relative, spatial)
        if "low_offset" in model or "low_level" in model:
            low, offset = model.get("low_level", np.nan), model.get("low_offset", np.nan)
            if not np.isfinite([low, offset]).all() or min(low, offset) <= 0:
                raise ValueError("Invalid PM2.5 low band")
            # Preserve both caps. Release a fraction of the smaller observed
            # bias only on dates supported by both the donor and the model.
            allowance = np.minimum(cap, share * np.minimum(support, offset))
            # A historical bias must not immediately consume the entire
            # allowance when the live displacement is small. Interpolate
            # on a relative scale and leave a zero budget at zero.
            # The donor gap already contributes to quiet. Do not include
            # it a second time when interpolating the historical component.
            joint = np.sqrt(relative * np.maximum(allowance, 0.))
            quiet = np.where((background < low) & (gap > 0) & (direction > 0),
                             np.maximum(quiet, joint), quiet)
        limit = np.where(background < typical, np.minimum(limit, quiet), limit)
    if "upper_inputs" in model or "upper_veto" in model:
        upper = np.asarray(model.get("upper_inputs"), float)
        veto = model.get("upper_veto")
        if (upper.shape != (2,) or not np.isfinite(upper).all() or np.any(upper < 0)
                or not isinstance(veto, list) or any(s not in (-1, 1) for s in veto)):
            raise ValueError("Invalid PM2.5 upper band")
        # The observed high-day label is unavailable at deployment.
        conflict = (background >= upper[0]) & (live >= upper[1]) & (direction * gap < 0)
        limit = np.where(conflict & np.isin(direction, veto), 0., limit)
    amount = np.minimum(np.abs(prediction - background), limit)
    return np.where(support > 0, background + direction * amount, background)
