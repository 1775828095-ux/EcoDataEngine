"""Decide whether local search is warranted, before proposing a partition."""

import numpy as np

from .group_optimization import _improves, _local_risk


PEAK_LIMIT = .20  # experimental operating point, not an instrument tolerance


def _slices(features, blocks, axes=None):
    # Fixed diagnostic bands, not deployable decision rules. Only a genuine
    # alert permits the partitioner to learn a rule on observable inputs.
    for name in (features.columns if axes is None else axes):
        if name not in features:
            continue
        field = features[name]
        if field.dtype.kind not in "biuf":
            continue
        values = field.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or not np.ptp(values):
            continue
        low, high = np.quantile(values, [1/3, 2/3])
        yield name, "low", values <= low
        yield name, "middle", (values > low) & (values < high)
        yield name, "high", values >= high
        # A mass of zeros or tied coordinates may swallow a small affected tail.
        if axes is None:
            if low == values.min():
                yield name, "positive_tail", values > low
            if high == values.max():
                yield name, "lower_tail", values < high
    for j, dates in enumerate(np.array_split(np.unique(blocks), 3)):
        yield "time", str(j + 1), np.isin(blocks, dates)


def uniform_first(features, predictions, truth, blocks, base, budget, margin, wins, peak, *,
                  rain_local_search=None, axes=None):
    """Rank common-support candidates. All arguments are discovery-only."""
    from .dynamic_regime_selection import _best_candidate_on_mask

    blocks = np.asarray(blocks)
    truth = np.asarray(truth, float)
    predictions = {key: np.asarray(v, float) for key, v in predictions.items()}
    if (blocks.shape != (len(features),) or base not in predictions or
            any(v.shape != blocks.shape or not np.isfinite(v).all() for v in [truth, *predictions.values()])):
        raise ValueError("Uniform screening requires finite aligned discovery predictions")

    def supported(mask):
        return (mask.sum() >= budget.min_leaf_samples and
                np.unique(blocks[mask]).size >= budget.min_independent_units)

    all_rows = np.ones(len(blocks), bool)
    options = [k for k in predictions if k != base]
    result = dict(rows=len(blocks), candidate=base, launch_groups=False, reason="insufficient_support")
    if not options or not supported(all_rows):
        return result
    _, scores = _best_candidate_on_mask(predictions, truth, all_rows, options)
    order = sorted(options, key=lambda k: scores[k]["RMSE"])
    background = predictions[base]
    bands = [(axis, side, mask) for axis, side, mask in _slices(features, blocks, axes)
             if supported(mask) and supported(~mask)]
    def examine(values, mask):
        risk = _local_risk(values[mask], background[mask], truth[mask], blocks[mask], peak,
                           rain_local_search=rain_local_search)
        # Keep the daily absolute tolerance and the isolated-day allowance intact.
        return risk, (not risk["peak_ok"] if rain_local_search is not None else bool(risk["severe_blocks"]))

    supported_split = (len(blocks) >= 2 * budget.min_leaf_samples and
                       any(axis != "time" or axis in features for axis, _, _ in bands))
    alert_candidate = None
    result.update(reason="no_uniform_gain", best=order[0], compared=len(order))
    for key in order:
        values = predictions[key]

        def gain(mask, detail):
            return _improves(values[mask], background[mask], truth[mask], blocks[mask],
                             margin, wins, detail)

        detail = {}
        improves = gain(all_rows, detail)
        risk, peak_loss = examine(values, all_rows)
        if key == order[0]:
            result["best_review"] = dict(**detail, severe_days=risk["severe_blocks"])
        # A broad failure or a tie is not a reason to grow a tree. Require
        # evidence of benefit elsewhere, including when the source wins overall.
        alert = None
        if improves and peak_loss and supported_split:
            alert = dict(axis="date", severe_days=risk["severe_blocks"])
        else:
            for axis, side, mask in bands:
                local, local_peak = examine(values, mask)
                if local["safe"]:
                    continue
                repeated = _improves(background[mask], values[mask], truth[mask], blocks[mask],
                                     margin, wins, {})
                if rain_local_search is not None:
                    repeated = repeated and local["rmse"]-local["baseline_rmse"] > rain_local_search["absolute"]
                if (repeated or local_peak) and (improves or gain(~mask, {})):
                    alert = dict(axis=axis, band=side, rows=int(mask.sum()), **local)
                    break
        if alert and supported_split:
            # A lower-ranked uniform recipe must not hide an actual local
            # loss of the best eligible one. Broad losers can only nominate
            # a risk if no uniform candidate meets the gain requirements.
            if improves or alert_candidate is None:
                alert_candidate = dict(candidate=key, **alert)
            if improves:
                break
        elif improves and risk["safe"]:
            result.update(candidate=key, reason="uniform_first")
            return result
    if alert_candidate is not None:
        result.update(reason="local_degradation", launch_groups=True, risk=alert_candidate)
    return result
