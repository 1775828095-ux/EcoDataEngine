"""Training-only, bounded local adjustments for paired PM2.5 concentrations."""

import numpy as np

BASE = "original_background"
PREFIX = "pm25.robust/"
METHOD = "pm25.robust"
RATIO = "bias.prior_series_ratio"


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
    return x + np.copysign(np.minimum(magnitude, np.abs(gap)), gap)


def extend(state, predictions):
    """Reconstruct every local predictor before materializing any learned blends."""
    for source in state["parents"]:
        key = PREFIX + source
        if key in predictions or source == BASE or source.startswith(PREFIX):
            raise ValueError("Ambiguous PM2.5 candidate identifier")
        predictions[key] = guarded(state, source, predictions)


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
