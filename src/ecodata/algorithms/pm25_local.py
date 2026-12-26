"""Training-only, bounded local adjustments for paired PM2.5 concentrations."""

import numpy as np

BASE = "original_background"
PREFIX = "pm25.robust/"
METHOD = "pm25.robust"


def fit(background, observed, days):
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
    return dict(method=METHOD, rows=len(x), days=len(np.unique(days)),
                scale=scale, upper=float(np.quantile(x, .9)))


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
    cap = .15 * scale * (1. - .5 * band)
    magnitude = cap * np.tanh(np.abs(gap) / cap) / np.maximum(1., np.abs(gap) / scale)
    return x + np.copysign(np.minimum(magnitude, np.abs(gap)), gap)


def extend(state, predictions):
    """Reconstruct every local predictor before materializing any learned blends."""
    for source in state["parents"]:
        key = PREFIX + source
        if key in predictions or source == BASE or source.startswith(PREFIX):
            raise ValueError("Ambiguous PM2.5 candidate identifier")
        predictions[key] = apply(state, predictions[BASE], predictions[source])
