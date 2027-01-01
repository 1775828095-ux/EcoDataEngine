"""Development-only screening of registered PM2.5 station graph trials."""
import numpy as np

from .group_optimization import _improves, _local_risk, _peak_bounded_share
from .spatial_fusion_task import blend_fields


def screen_offers(index, request, extra, preds, recipes, base, train, probes, truth,
                  blocks, peak_limit, margin, win_fraction, population_rmse):
    """Share predictions across leaves, never the fitted weights or eligibility."""
    bg = preds[base]
    masks = [train & np.isin(blocks, part)
             for part in np.array_split(np.unique(blocks[train]), 2)]
    screen = train | probes
    scale = population_rmse if population_rmse is not None else np.sqrt(
        np.mean((bg[train] - truth[train]) ** 2))
    approved = {}
    trials = {t["key"]: t for t in request.get("graph_trials", []) if t.get("status") == "SCORED"}
    for order, (key, values) in enumerate(extra.items()):
        record = trials.get(key, {})
        info = record["leaf_review"] = {}
        # Require a consistent direction in both chronological halves.
        # Fit no coefficient on veto probes, validation or confirmation.
        share = min(_peak_bounded_share(bg[m], values[m], truth[m], blocks[m],
                                        peak_limit, scale) for m in [train, *masks])
        info["share"] = share
        if share <= 0:
            info["reason"] = "no_repeatable_direction"
            continue
        trial = values if share == 1 else blend_fields(bg, values, 1. - share)
        ok = _improves(trial[train], bg[train], truth[train], blocks[train],
                       margin, win_fraction, info)
        info["discovery_rmse"] = info.pop("validation_rmse")
        if not ok:
            info["reason"] = "no_discovery_gain"
            continue
        if not _local_risk(trial[screen], bg[screen], truth[screen], blocks[screen], peak_limit)["safe"]:
            info["reason"] = "local_risk"
            continue
        accepted = key
        if share < 1:
            accepted = f"pm25_graph_blend_{index}_{order}"
            if accepted in recipes or accepted in preds:
                raise ValueError("Duplicate station graph blend")
            recipes[accepted] = dict(operation="spatial.blend", parents=[base, key], weight=1. - share)
            preds[accepted] = trial
        info.update(reason="eligible", candidate=accepted)
        approved[accepted] = trial
    return approved
