"""Default limits for optional station mutation searches after baseline scoring."""
from math import ceil, isfinite


DEFAULT_BUDGET = dict(objective_limit=80, total_call_limit=120, proposal_limit=256, wall_seconds=30)
MAX_DEFAULT_FACTOR = 16


def paired_search_budget(station_count, record_count, overrides=None):
    """Scale counts by station workload, and time by station or paired-record workload."""
    factor = min(MAX_DEFAULT_FACTOR, max(1, ceil(station_count / 2)))
    limits = {key: value * factor for key, value in DEFAULT_BUDGET.items()}
    time_factor = min(MAX_DEFAULT_FACTOR, max(factor, ceil(record_count / 10_000)))
    limits["wall_seconds"] = DEFAULT_BUDGET["wall_seconds"] * time_factor
    limits.update(overrides or {})
    for key in ("objective_limit", "total_call_limit", "proposal_limit"):
        if type(limits[key]) is not int or limits[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    seconds = limits["wall_seconds"]
    if type(seconds) not in (float, int) or not isfinite(seconds) or seconds < 0:
        raise ValueError("wall_seconds must be finite and nonnegative")
    return limits


def station_search_slots(station_count, budget):
    """Distribute bounded search across the ordered scorable cohort, including both ends."""
    if budget["wall_seconds"] <= 0:
        return ()
    slots = min(station_count, budget["objective_limit"], budget["total_call_limit"],
                budget["proposal_limit"] // 4, max(1, int(budget["wall_seconds"] / 5)))
    if slots <= 1:
        return (station_count // 2,) if slots else ()
    return tuple(i * (station_count - 1) // (slots - 1) for i in range(slots))
