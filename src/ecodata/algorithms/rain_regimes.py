"""Training-only rain occurrence and two-source candidates for aligned amounts in mm."""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .dynamic_regime_selection import RegimeCondition, RegimeNode, validate_regime_tree

GATED = "rain.occurrence_gated_blend"
SHRUNK = "rain.disagreement_shrinkage"
WET_ONLY = "rain.common_wet_shrinkage"
_LEGACY = "rain_pair_mm_v1"
_VERSION = "rain_pair_mm_v2"
# Fixed before assessment. One six-row leaf of background-only prior support.
_SUPPORT = 6
_SWITCH = .75  # Require 3:1 odds from both occurrence checks to reverse the primary.


def _vectors(*values):
    arrays = [np.asarray(a, dtype=float) for a in values]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Rain amounts require aligned one-dimensional series")
    return arrays


def _check_source(source_id):
    if not isinstance(source_id, str) or not source_id.strip() or source_id in {
            "original_background", GATED, SHRUNK, WET_ONLY}:
        raise ValueError("A distinct auxiliary source identifier is required")


def _primary_design(bg):
    return np.column_stack((np.log1p(bg), bg > 0))


def _design(bg, other):
    # Fixed millimetre scale and explicit zeros separate occurrence from intensity.
    return np.column_stack((np.log1p(bg), np.log1p(other), np.log1p(np.abs(other-bg)),
                            bg > 0, other > 0))


def _bands(a, cut):
    """Dry, ordinary and intense primary rain, observable at deployment."""
    return np.where(a == 0, 0, np.where(a <= cut, 1, 2))


def _amount_profile(a, b, y, cut):
    """Freeze three conditional reliability estimates, never a target time series."""
    groups = _bands(a, cut)
    primary_error = np.abs(a-y)
    gap = primary_error if b is None else np.abs(a-b)
    profile = []
    for band in range(3):
        mask = groups == band
        if b is not None:
            # Identical sources tell us nothing about which source to trust.
            mask &= gap > 0
        n = int(mask.sum())
        # For primary-only history, retain exact matches in the residual
        # distribution. One noisy date cannot loosen a usually exact primary.
        scale = float(np.median(gap[mask])) if n else 0.
        # Each pair gets one bounded vote. If the primary is exact its vote
        # is zero. An outlier far from both predictions votes close to half.
        if b is None or not n:
            share = .5
        else:
            left = primary_error[mask]
            right = np.abs(b[mask]-y[mask])
            share = float(np.mean(left / (left + right)))
        profile.append(dict(count=n, scale_mm=scale, share=share))
    return profile


def _switches(a, b, y):
    """Reversing a primary report needs corroboration in similar training pairs."""
    onset = (a == 0) & (b > 0)
    clearing = (a > 0) & (b == 0)

    def supported(mask, correct):
        return bool(mask.sum() >= _SUPPORT and correct[mask].mean() >= _SWITCH)

    return dict(onset=supported(onset, y > 0), clearing=supported(clearing, y == 0),
                min_wet_mm=float(y[y > 0].min()),
                max_clear_mm=float(a[clearing & (y == 0)].max(initial=0.)))


def fit(background, secondary, observed, *, source_id):
    """Fit on training rows ONLY. No calendar, observation or ID list is serialized.

    The caller supplies the already aligned, independently reserved training subset.
    Invalid triples are not imputed. A single source or class cannot support this model.
    """
    _check_source(source_id)
    vectors = _vectors(background, secondary, observed)
    valid = np.logical_and.reduce([np.isfinite(a) & (a >= 0) for a in vectors])
    a, b, y = (v[valid] for v in vectors)
    wet = y > 0
    if len(a) < 12 or min(wet.sum(), (~wet).sum()) < 3:
        return None
    if np.allclose(a, b, atol=1e-8, rtol=1e-7):
        return None

    # Bounded votes for the auxiliary share. An extreme reference cannot pull
    # the blend outside the segment. One equal-share vote regularizes sparse data.
    gap = np.abs(b-a)
    scale = float(np.median(gap[gap > 0]))
    support = gap / (gap + scale)
    toward_b = np.clip((y-a)*np.sign(b-a), 0., gap) / (gap + scale)
    share = float((.5 + toward_b.sum()) / (1. + support.sum()))
    amount = (1.-share)*a + share*b
    model = LogisticRegression(max_iter=500).fit(_design(a, b), wet)
    cut = float(np.quantile(amount[amount > 0], .75))
    return dict(version=_VERSION, unit="mm", source_id=source_id, training_count=len(a),
                fit_basis="paired_sources", auxiliary_training_count=len(a),
                wet_count=int(wet.sum()), coefficients=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]), auxiliary_share=share,
                disagreement_scale=scale, strong_cut=cut, switches=_switches(a, b, y),
                amount_profile=_amount_profile(a, b, y, cut))


def fit_primary(background, observed, *, source_id):
    """Calibrate occurrence from earlier primary/observation pairs in mm.

    source_id binds the secondary input at deployment only. There is no fitted
    secondary weight or historical auxiliary series. Use the primary's median
    absolute error in each band to shrink the equal share.
    """
    _check_source(source_id)
    a, y = _vectors(background, observed)
    valid = np.isfinite(a) & np.isfinite(y) & (a >= 0) & (y >= 0)
    a, y = a[valid], y[valid]
    wet = y > 0
    if len(a) < 12 or min(wet.sum(), (~wet).sum()) < 3 or np.ptp(a) == 0:
        return None
    gap = np.abs(y-a)
    active = ~np.isclose(a, y, atol=1e-8, rtol=1e-7)
    if not active.any():
        return None
    model = LogisticRegression(max_iter=500).fit(_primary_design(a), wet)
    cut = float(np.quantile(a[a > 0], .75))
    return dict(version=_VERSION, unit="mm", source_id=source_id, training_count=len(a),
                fit_basis="primary_observations_only", auxiliary_training_count=0,
                wet_count=int(wet.sum()), coefficients=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]), auxiliary_share=.5,
                disagreement_scale=float(np.median(gap[active])),
                strong_cut=cut, amount_profile=_amount_profile(a, None, y, cut))


def _dynamic_weights(state, a, b, gap, probability):
    """A Cauchy influence function bounds changes even for extreme disagreement."""
    paired = state.get("fit_basis", "paired_sources") == "paired_sources"
    profile = state["amount_profile"]
    settings = np.asarray([[p["count"], p["scale_mm"], p["share"]] for p in profile], float)
    if (settings.shape != (3, 3) or not np.isfinite(settings).all() or (settings < 0).any()
            or (settings[:, 2] > 1).any() or not (0 < state["strong_cut"] < np.inf)
            or (not paired and (np.any(settings[:, 2] != .5) or "switches" in state))):
        raise ValueError("Invalid frozen rain model profile")
    n, scale, share = settings[_bands(a, state["strong_cut"])].T
    # Compare dimensionless distances without squaring large amounts in mm.
    denom = np.maximum(scale, gap)
    s = np.divide(scale, denom, out=np.zeros_like(a), where=denom > 0)
    d = np.divide(gap, denom, out=np.zeros_like(a), where=denom > 0)
    trust = np.divide(s*s, s*s+d*d, out=np.zeros_like(a), where=denom > 0)
    weight = share * n / (n + _SUPPORT) * trust
    wet = a > 0
    if paired:
        switches = state["switches"]
        # A tiny spatial interpolation trace cannot alone create a wet day.
        onset = (switches["onset"] & (probability >= _SWITCH)
                 & (weight*b >= switches["min_wet_mm"]))
        clear = (switches["clearing"] & (b == 0) & (probability <= 1.-_SWITCH)
                 & (a <= switches["max_clear_mm"]))
        wet = np.where(wet, ~clear, onset)
    # The two amount-only candidates cannot create wet days or erase wet
    # reports. Only the occurrence model above can explicitly change a report.
    robust = np.where(a > 0, weight * trust, 0.)
    return wet, weight, robust


def _replay(state, background, secondary):
    a, b = _vectors(background, secondary)
    if any(not np.isfinite(v).all() or (v < 0).any() for v in (a, b)):
        raise ValueError("Rain prediction requires two complete nonnegative amounts")
    share, scale = state["auxiliary_share"], state["disagreement_scale"]
    beta = np.asarray(state["coefficients"], dtype=float)
    basis = state.get("fit_basis", "paired_sources")
    if basis == "primary_observations_only":
        if share != .5 or state.get("auxiliary_training_count") != 0:
            raise ValueError("Invalid primary-only rain model")
        design = _primary_design(a)
    elif basis == "paired_sources":
        design = _design(a, b)
    else:
        raise ValueError("Unknown rain model training basis")
    if (state["version"] not in (_LEGACY, _VERSION) or state["unit"] != "mm" or beta.shape != (design.shape[1],)
            or not np.isfinite(beta).all() or not np.isfinite(state["intercept"])
            or not (0 < share < 1 and 0 < scale < np.inf)):
        raise ValueError("Invalid frozen rain model")
    # A fixed summation order also keeps the threshold invariant across chunk sizes.
    probability = expit((design * beta).sum(axis=1) + state["intercept"])
    gap = np.abs(b-a)
    amount = (1.-share)*a + share*b
    columns = dict(rain_probability=probability, rain_intensity=amount,
                   rain_disagreement=gap, rain_auxiliary=b)
    common = (a > 0) & (b > 0)
    if state["version"] == _LEGACY:
        wet, weight = probability >= .5, share
        shrink = share * (scale / (scale + gap))
        robust = (1.-shrink)*a + shrink*b
    else:
        wet, weight, shrink = _dynamic_weights(state, a, b, gap, probability)
        amount = a + weight*(b-a)
        robust = a + shrink*(b-a)
    return columns, {GATED: np.where(wet, amount, 0.), SHRUNK: robust,
                     WET_ONLY: np.where(common, robust, a)}, wet, weight, shrink


def apply(state, background, secondary):
    """Replay one fitted state on any size chunk, with no reference input or refit."""
    columns, candidates, *_ = _replay(state, background, secondary)
    return columns, candidates


def auxiliary_deltas(state, bg, secondary):
    """Signed mm from the auxiliary amount with weights and wet decisions held fixed."""
    a, b = _vectors(bg, secondary)
    _, candidates, wet, weight, shrink = _replay(state, a, b)
    return {GATED: np.where(wet, weight*(b-a), 0.), SHRUNK: shrink*(b-a),
            WET_ONLY: candidates[WET_ONLY]-a}


def balance_daily_split(state, features, blocks, split, budget, seed):
    """Allocate whole days before exposing any scores. Never touch the sealed panel.

    Only a training-derived feature partition is allowed. Swap surplus dates
    between unscored pools, preserving both sample sizes. A leaf with too few
    dates in total remains unsupported; it cannot finance another leaf.
    """
    from .dynamic_regime_selection import _discovery_leaves
    discovery = split["discovery"].copy()
    validation = split["honest_validation"].copy()
    panel = discovery | validation
    if np.unique(np.asarray(blocks)[panel]).size != panel.sum():
        return split
    minimum = max(budget.min_leaf_samples, budget.min_independent_units)
    tree = propose(state, features, panel, min_leaf_samples=2 * minimum)
    if tree is None:
        return split
    groups = [(node.node_id, mask) for node, mask in _discovery_leaves(tree, features, panel)]
    rng = np.random.default_rng(int(seed))
    log = []
    for label, group in groups:
        for src, dst, destination in ((discovery, validation, "validation"),
                                      (validation, discovery, "discovery")):
            need = minimum - int((dst & group).sum())
            if need <= 0 or int((src & group).sum()) < minimum + need:
                continue
            # Exchange whole dates with groups that retain the required support.
            donors = []
            for other, subset in groups:
                if label == other:
                    continue
                rows = np.flatnonzero(dst & subset)
                if len(rows) > minimum:
                    donors.extend(rng.permutation(rows)[:len(rows)-minimum])
            if len(donors) < need:
                continue
            move = rng.choice(np.flatnonzero(src & group), size=need, replace=False)
            back = rng.choice(donors, size=need, replace=False)
            src[move], dst[move] = False, True
            src[back], dst[back] = True, False
            log.append(dict(group=label, destination=destination, exchanged_dates=need))
    if not log:
        return split
    return dict(split, discovery=discovery, honest_validation=validation,
                rain_allocation=dict(exchanges=log, minimum=minimum, used_outcomes=False,
                                     confirmation_unchanged=True))


def propose(state, features, mask, *, min_leaf_samples=6):
    """Offer a depth-two partition, leaving candidate ranking to discovery.

    Only count support on the requested discovery rows. Training cut points are
    immutable. Sparse leaves are omitted, never padded with validation records.
    """
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != (len(features),) or min_leaf_samples < 1:
        raise ValueError("Expected a row-aligned boolean discovery mask and positive support")
    if mask.sum() < 2 * min_leaf_samples:
        return None
    x = features.loc[mask, ["rain_probability", "rain_intensity", "rain_disagreement"]]
    if not np.isfinite(x.to_numpy(dtype=float)).all():
        return None

    def leaf(name, key):
        return RegimeNode(node_id=name, candidate_id=key, reason="rain_training_proposal")

    def split(name, feature, op, cut, left, right):
        return RegimeNode(node_id=name, condition=RegimeCondition(feature=feature, op=op,
                          threshold=cut), left=left, right=right, reason="rain_training_split")

    def supported(left, right):
        return min(len(left), len(right)) >= min_leaf_samples

    def intensity_or_disagreement(rows):
        for feature, cut, low, high in (
            ("rain_intensity", state["strong_cut"], "rain_ordinary", "rain_strong"),
            ("rain_disagreement", state["disagreement_scale"], "rain_close", "rain_apart"),
        ):
            if supported(rows[rows[feature] <= cut], rows[rows[feature] > cut]):
                return split(feature, feature, "<=", cut, leaf(low, GATED), leaf(high, SHRUNK))
        return None

    dry, wet = x[x.rain_probability < .5], x[x.rain_probability >= .5]
    if supported(dry, wet):
        tree = split("rain_occurrence", "rain_probability", "<", .5, leaf("rain_dry", GATED),
                     intensity_or_disagreement(wet) or leaf("rain_wet", SHRUNK))
    else:
        tree = intensity_or_disagreement(x)
    if tree is None:
        return None
    return validate_regime_tree(tree, observable_features=list(x.columns),
                                candidate_ids=[GATED, SHRUNK], max_depth=2)
