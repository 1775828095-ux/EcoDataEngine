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


def fit(background, live, truth, days, *, training=None):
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
    error = np.empty_like(residual, dtype=float)
    for part in np.array_split(dates, 3):
        held = np.isin(days, part)
        model = _fit(features[~held], residual[~held], days[~held])
        error[held] = residual[held] - _predict(model, features[held])
    # The central error band describes typical uncertainty, not a
    # probability of acceptance. The unchanged independent gates follow.
    daily = np.bincount(ids, weights=error) / np.bincount(ids)
    model = _fit(features, residual, days)
    model.update(error=np.quantile(daily, [.2, .8]).tolist(), dates=len(dates),
                 typical_level=float(np.quantile(background, .75)))
    return model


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
        limit = np.where(background < typical, np.minimum(limit, np.maximum(relative, spatial)), limit)
    amount = np.minimum(np.abs(prediction - background), limit)
    return np.where(support > 0, background + direction * amount, background)
