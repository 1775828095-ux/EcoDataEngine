"""Discovery-only routing for automatic PM2.5 station fusion."""

import numpy as np

from .group_optimization import _improves, _local_risk


def _slices(features, blocks):
    # Fixed diagnostic bands, not deployable decision rules. Only a genuine
    # alert permits the partitioner to learn a rule on observable inputs.
    for name in ("pollutant_level", "pm25_source_delta", "pm25_source_gap", "temporal_change"):
        if name not in features:
            continue
        values = features[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.ptp(values):
            continue
        low, high = np.quantile(values, [1/3, 2/3])
        yield name, "low", values <= low
        yield name, "middle", (values > low) & (values < high)
        yield name, "high", values >= high
    for j, dates in enumerate(np.array_split(np.unique(blocks), 3)):
        yield "time", str(j + 1), np.isin(blocks, dates)


def uniform_first(features, predictions, truth, blocks, base, budget, margin, wins, peak):
    """Rank deployable station candidates. All arguments are discovery-only."""
    from .dynamic_regime_selection import _best_candidate_on_mask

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
    bands = [(axis, side, mask) for axis, side, mask in _slices(features, blocks)
             if supported(mask) and supported(~mask)]
    alert_candidate = None
    result.update(reason="no_uniform_gain", best=order[0], compared=len(order))
    for key in order:
        values = predictions[key]

        def gain(mask, detail):
            return _improves(values[mask], background[mask], truth[mask], blocks[mask],
                             margin, wins, detail)

        detail = {}
        improves = gain(all_rows, detail)
        risk = _local_risk(values, background, truth, blocks, peak)
        if key == order[0]:
            result["best_review"] = dict(**detail, severe_days=risk["severe_blocks"])
        # A broad failure or a tie is not a reason to grow a tree. Require
        # evidence of benefit elsewhere, including when the source wins overall.
        alert = None
        if improves and risk["severe_blocks"]:
            alert = dict(axis="date", severe_days=risk["severe_blocks"])
        else:
            for axis, side, mask in bands:
                local = _local_risk(values[mask], background[mask], truth[mask], blocks[mask], peak)
                if local["safe"]:
                    continue
                repeated = _improves(background[mask], values[mask], truth[mask], blocks[mask],
                                     margin, wins, {})
                if (repeated or local["severe_blocks"]) and (improves or gain(~mask, {})):
                    alert = dict(axis=axis, band=side, rows=int(mask.sum()), **local)
                    break
        if alert:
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
