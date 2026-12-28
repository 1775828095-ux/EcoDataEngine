"""Paired daily precipitation review. These limits are operational, not fitted."""
from datetime import date

import numpy as np

ISOLATED_FRACTION = .05
HARD_MULTIPLE = 2.


def peak_review(b, c, counts, days, limit, tolerance, *, census):
    """Never infer runs from shuffled inspection order or adjacent sample indices."""
    b, c = np.asarray(b, float), np.asarray(c, float)
    ref = float(np.sqrt(np.average(b*b, weights=counts)))
    scale = np.maximum(b, ref)
    delta = c - b
    raw = delta > limit * scale
    severe = raw & (delta > tolerance)
    hard = severe & (delta > HARD_MULTIPLE * limit * scale)
    try:
        ordinal = np.array([date.fromisoformat(str(d)).toordinal() for d in days])
        known = len(np.unique(ordinal)) == len(b)
    except ValueError:
        known = False
    consecutive = bool(known and np.any(np.diff(np.sort(ordinal[severe])) == 1))
    allowance = int(ISOLATED_FRACTION * len(b)) if census and known else 0
    # A perfect comparator cannot fund even one isolated miss.
    peak_ok = not hard.any() and not consecutive and severe.sum() <= allowance
    return dict(severe_blocks=int(raw.sum()), material_severe_blocks=int(severe.sum()),
                isolated_budget=allowance, dates_verified=known, consecutive_severe=consecutive,
                hard_blocks=int(hard.sum()), hard_limit=HARD_MULTIPLE * limit, peak_ok=bool(peak_ok))


def local_risk(candidate, baseline, truth, blocks, limit, policy):
    """Development/validation veto per leaf, never used to re-fit on sealed labels."""
    days, ids = np.unique(blocks, return_inverse=True)
    counts = np.bincount(ids)
    def errors(values):
        squares = np.square(np.asarray(values, float) - truth)
        return np.sqrt(squares.mean()), np.sqrt(np.bincount(ids, weights=squares) / counts)
    ref, b = errors(baseline)
    overall, c = errors(candidate)
    absolute = float(policy["absolute"])
    if not np.isfinite(absolute) or absolute < 0:
        raise ValueError("Expected an evidence-backed nonnegative rain tolerance")
    peak = peak_review(b, c, counts, days, limit, absolute, census=True)
    return dict(**peak, safe=bool(np.isfinite(overall) and overall <= ref and peak["peak_ok"]),
                rmse=float(overall), baseline_rmse=float(ref))


def stable_error_gain(b, c, counts):
    """Raw pooled MSE gain (mm²) after dropping the single largest positive contribution."""
    mass = np.asarray(counts, float)
    gain = mass * (b*b - c*c)
    i = int(np.argmax(gain))
    if len(gain) == 1 or gain[i] <= 0:
        return float(gain.sum()/mass.sum())
    keep = np.arange(len(gain)) != i
    return float(gain[keep].sum()/mass[keep].sum())
