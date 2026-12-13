"""Prospective chronological station partitions based only on timestamp support."""
import hashlib
from itertools import product
from numbers import Integral

import numpy as np
import pandas as pd

from ecodata.evaluation.blocked_confirmation import POLICY, time_block_edges


def sample_requirements(spec):
    """Describe input evidence in terms of actual registered resources and support."""
    from .task_resources import required_resources

    aid = spec.id
    resources = required_resources(spec)
    paired = aid.startswith(('bias.prior_series_', 'bias.xsdba_', 'fusion.station_grid_'))
    if paired and not aid.startswith('bias.prior_series_'):
        resources.update(('training_reference', 'historical_simulation'))
    if aid.startswith('bias.prior_series_'):
        resources.add('fitted_state')
    profiles = []
    if paired:
        modes = {'sampling': 'aligned_distinct_prior_times', 'unit': 'same_verified_unit',
                 'station_tasks': 'same_station_observation_and_concurrent_grid_value'}
        if aid.startswith('bias.prior_series_'):
            modes['purpose'] = 'derive_missing_fitted_state'
        if aid.endswith('monthly_ratio'):
            modes['months'] = list(range(1, 13))
        if aid.startswith('bias.xsdba_'):
            modes['minimum_pairs'] = 2 if aid.endswith('_scaling') else 'max(20, 2 * nquantiles)'
        profiles.append(dict(profile='paired_station_grid_history', **modes))
    elif 'prior_training_grid' in spec.input_kinds and aid == 'reconstruction.prior_grid_forest':
        profiles.append(dict(profile='prior_labeled_grid_cells', minimum_cells=20,
                             requires='aligned covariates covering prior and application periods'))
    elif spec.requires_training and 'fitted_state' not in resources and aid != 'bias.dynamic_regime':
        profiles.append(dict(profile='algorithm_specific_training', selector='registered_algorithm_or_task_adapter'))
    if spec.requires_observations:
        profiles.append(dict(profile='measured_observations', split='retained_training_only'))
    if aid == 'bias.dynamic_regime':
        profiles.append(dict(profile='spatial_training_support', minimum_pairs=12,
                             requires='multiple located positions with varying sampled background'))
    elif 'station_table' in spec.input_kinds and 'target_grid' in spec.input_kinds:
        profiles.append(dict(profile='located_station_cohort', requires='distinct station positions and target geometry'))
    if spec.requires_auxiliary:
        resources.add('auxiliaries')
    return dict(profiles=profiles, resources=sorted(resources))


def missing_monthly_pair_support(request, frames):
    """Missing calendar months matter even when the count threshold is already met."""
    options = (*request.get('recommended_graphs', ()), *request.get('recommended_recipes', ()))
    if not any('bias.prior_series_monthly_ratio' in (
            [node['algorithm'] for node in option.get('graph', option).get('nodes', ())]
            or option.get('steps', ())) for option in options):
        return False
    clocks = [pd.DatetimeIndex(frame.loc[frame.observed.ge(0) & frame.background.gt(0), 'grid_time']).month
              for frame in frames]
    return len(set().union(*clocks)) < 12


def station_training_minimum(request, times=None):
    """Respect the calibration contract of each specified graph/recipe."""
    minimum = max(3, int(request.get('minimum_training', 3)))
    monthly = False
    for option in (*request.get('recommended_graphs', ()), *request.get('recommended_recipes', ())):
        graph = option.get('graph', option)
        nodes = list(graph.get('nodes', ()))
        if not nodes:
            nodes = [{'algorithm': step} for step in option.get('steps', ())]
        for node in nodes:
            algorithm = node['algorithm']
            if algorithm == 'bias.dynamic_regime':
                minimum = max(minimum, 12)
            if algorithm.startswith('bias.xsdba_') and algorithm != 'bias.xsdba_scaling':
                minimum = max(minimum, 20, 2 * int(node.get('parameters', {}).get('nquantiles', 20)))
            if algorithm == 'bias.prior_series_monthly_ratio':
                monthly = True
    if monthly:
        minimum = max(minimum, 12)
        if times is not None:
            months = pd.Index(pd.DatetimeIndex(times).month)
            first = np.flatnonzero(~months.duplicated())
            minimum = max(minimum, int(first[-1]) + 1 if len(first) == 12 else len(months) + 1)
    return minimum


def _nearest_indices(preferred, low, high):
    preferred = min(high, max(low, preferred))
    for distance in range(max(preferred - low, high - preferred) + 1):
        if preferred - distance >= low:
            yield preferred - distance
        if distance and preferred + distance <= high:
            yield preferred + distance


def _viable_start(ticks, low, high, stop, required):
    """Search downward. Skip starts that provably cannot fill a deficient block."""
    blocks = POLICY['blocks']
    last = int(ticks[stop - 1])
    while high >= low:
        edges = time_block_edges(ticks, high, stop)
        upper = high
        for j, (left, right) in enumerate(zip(edges, edges[1:])):
            per_block = required[j]
            if right - left >= per_block:
                continue
            # Moving the start earlier moves both edges earlier. For this block
            # ever to hold m observations its left edge must include right-m.
            target = right - per_block
            if target < low:
                return None
            latest = (blocks * int(ticks[target]) - j * last) // (blocks - j)
            if latest < int(ticks[low]):
                return None
            upper = min(upper, int(ticks.searchsorted(latest, side='right')) - 1)
        if upper == high:
            return high
        high = upper
    return None


def _best_partial(ticks, floor, cut, end, per_block):
    """Maximize filled required slots without enumerating pairs of cut points."""
    n = len(ticks)
    if n - floor < 2:
        return cut, end
    stages = POLICY['blocks']
    per_stage = stages * per_block
    theoretical_max = min(2 * per_stage, n - floor)
    goals = sorted(product(range(per_block + 1), repeat=stages), key=sum, reverse=True)

    def filled(start, stop):
        edges = time_block_edges(ticks, start, stop)
        return sum(min(per_block, b - a) for a, b in zip(edges, edges[1:]))

    best = filled(cut, end) + filled(end, n)
    best_cuts = (cut, end)
    for split in _nearest_indices(end, floor + 1, n - 1):
        if best == theoretical_max:
            break
        confirmation = filled(split, n)
        if confirmation + min(split - floor, per_stage) <= best:
            continue
        for goal in goals:
            selection = sum(goal)
            if selection + confirmation <= best:
                break
            latest = split - selection
            if latest < floor:
                continue
            first = _viable_start(ticks, floor, min(cut, latest), split, goal)
            if first is None and latest > cut:
                first = _viable_start(ticks, cut + 1, latest, split, goal)
            if first is not None:
                best_cuts = (first, split)
                best = confirmation + selection
                break
    return best_cuts


def station_partition_plan(times, *, minimum_training=3, training_through=None, fixed_cuts=None):
    """Freeze disjoint cuts before computing residuals or looking at scores."""
    clock = pd.DatetimeIndex(times).as_unit('ns')
    if clock.hasnans or clock.has_duplicates or not clock.is_monotonic_increasing:
        raise ValueError('Station partition requires distinct increasing real timestamps')
    if not isinstance(minimum_training, Integral) or minimum_training < 1:
        raise ValueError('A positive integer training minimum is required')
    floor = int(minimum_training)
    if training_through is not None:
        floor = max(floor, int(clock.searchsorted(pd.Timestamp(training_through), side='right')))
    n = len(clock)
    ticks = clock.asi8
    cut = min(n, max(floor, n // 2))
    end = min(n, max(cut, n // 2 + n // 4))
    if fixed_cuts is not None:
        if (len(fixed_cuts) != 2 or not all(isinstance(x, Integral) for x in fixed_cuts)
                or not 0 <= fixed_cuts[0] <= fixed_cuts[1] <= n):
            raise ValueError('Invalid frozen chronological station boundaries')
        cut, end = map(int, fixed_cuts)
        if training_through is not None and cut < clock.searchsorted(pd.Timestamp(training_through), side='right'):
            raise ValueError('A frozen evaluation window contains previously exposed station times')
    elif end == cut and n - cut >= 2:
        end = cut + (n - cut) // 2
    per_block = POLICY['min_times_per_block']
    per_stage = POLICY['blocks'] * per_block

    def counts(start, stop):
        return np.diff(time_block_edges(ticks, start, stop)).tolist()

    if fixed_cuts is None and floor + 2 * per_stage <= n and min(counts(cut, end) + counts(end, n)) < per_block:
        required = (per_block,) * POLICY['blocks']
        for split in _nearest_indices(end, floor + per_stage, n - per_stage):
            if min(counts(split, n)) < per_block:
                continue
            latest = split - per_stage
            first = _viable_start(ticks, floor, min(cut, latest), split, required)
            if first is None and latest > cut:
                first = _viable_start(ticks, cut + 1, latest, split, required)
            if first is not None:
                cut, end = first, split
                break
    if fixed_cuts is None and min(counts(cut, end) + counts(end, n)) < per_block:
        cut, end = _best_partial(ticks, floor, cut, end, per_block)
    # When even the fitting minimum is scarce, never silently sacrifice fitting
    # support to manufacture a formally valid score.
    selection = counts(cut, end)
    confirmation = counts(end, n)
    train_gap = max(0, floor - cut)
    def gaps(values):
        return [max(0, per_block - x) for x in values]
    first_gaps, last_gaps = gaps(selection), gaps(confirmation)
    ready = not (train_gap or any(first_gaps + last_gaps))
    reason = '' if ready else (f'拟合期缺 {train_gap} 个时刻，选型期各时间块分别缺 {first_gaps} 个时刻，'
                                f'确认期各时间块分别缺 {last_gaps} 个时刻')
    digest = hashlib.sha256(ticks.astype('<i8', copy=False).tobytes()).hexdigest()
    return dict(ready=ready, train_end=cut, selection_end=end, training_count=cut,
                fixed_cuts=[cut,end] if fixed_cuts is not None else None,
                minimum_training=int(minimum_training), training_through=str(training_through) if training_through is not None else None,
                selection_counts=selection, confirmation_counts=confirmation, training_shortfall=train_gap,
                selection_shortfalls=first_gaps, confirmation_shortfalls=last_gaps, reason=reason,
                times_sha256=digest)
