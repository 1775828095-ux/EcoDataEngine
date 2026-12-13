"""Task-shared evidence from already partitioned local station and grid readers."""
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import pandas as pd

from .sample_values import RECOMMENDATION_SAMPLE_LIMIT, RECOMMENDATION_SAMPLE_POOL, export_sample
from .sampling_plan import distributed
from .workflow_resources import protected_metadata


def point_keys(frame, grid):
    if grid:
        return zip(frame.native_t, frame.native_y, frame.native_x)
    return zip(frame.station.astype(str), (pd.Timestamp(value).isoformat() for value in frame.time))


def station_partition(trial, execution, grid):
    """Use native record identity even when several stations hit the same grid cell."""
    from ecodata.engines.units import UnitEngine

    train = trial.training
    forbidden = set(point_keys(trial.formal, grid))
    forbidden.update(point_keys(trial.development, grid))
    values = train.background if grid else train.observed
    scale, offset = (1., 0.) if grid else UnitEngine().affine(execution['unit'], execution['obs_unit'])
    return {key: float(value * scale + offset) for key, value in zip(point_keys(train, grid), values)
            if key not in forbidden}, sorted(set(point_keys(trial.formal, grid)))


def record_coordinates(entry, frame, grid):
    if grid:
        times = entry.setdefault('grid_time_labels', {})
        for index, timestamp in frame[['native_t', 'grid_time']].drop_duplicates().itertuples(index=False, name=None):
            times[str(index)] = pd.Timestamp(timestamp).isoformat()
        columns = ['native_y', 'native_x', 'grid_lat', 'grid_lon']
    else:
        columns = ['station', 'latitude', 'longitude']
    if all(column in frame for column in columns):
        locations = entry.setdefault('locations', {})
        for *position, latitude, longitude in frame[columns].drop_duplicates().itertuples(index=False, name=None):
            key = ','.join(map(str, position))
            coordinates = [float(latitude), float(longitude)]
            known = locations.setdefault(key, [])
            if coordinates not in known:
                known.append(coordinates)


def grid_holdout_times(task, index):
    side = task['window_graph_inputs'].index(index)
    result = set()
    for pair in task['locked_holdout']['times']:
        native = pair[side]
        if isinstance(native, (tuple, list)):
            result.update(native[:2])
        else:
            result.add(native)
    return result


def mark_shared_consumers(gated, tasks):
    owners = defaultdict(set)
    for task in tasks:
        for fid in task['context']['fields']:
            owners[fid].add((task['candidate'], task['operation']))
    for requests in owners.values():
        if len(requests) > 1:
            for key in requests:
                if key in gated:
                    gated[key]['shared_sample_partition'] = True


def attach_shared_samples(scan, gated, tasks):
    from . import station_recommendation as station
    from .holdout_plan import field_key

    consumers = defaultdict(list)
    for task in tasks:
        for fid in set(task['context']['fields']):
            consumers[fid].append(task)
    registry = scan.setdefault('shared_sample_registry', {})
    trials = {}
    # Reserve first across station tasks that share either input. The same grid
    # cell or raw observation can have a different role in each task.
    from . import station_preflight
    from .station_shared_scope import shared_review_scope
    protected = station_preflight.protected_records()
    shared = {t['id']: t for group in consumers.values() if len(group) > 1 for t in group}
    frames, unresolved = {}, set()
    errors = scan['_shared_station_preflight_errors'] = {}
    for tid, task in shared.items():
        execution = gated[task['candidate'], task['operation']]
        if (execution.get('route') != 'station_grid' or execution.get('action') != 'fusion'
                or not execution.get('locked_holdout')):
            continue
        try:
            rows = station.matched_rows(scan, execution)
            occupied, unknown = shared_review_scope(scan, task, rows, gated, consumers)
            unresolved.update(unknown)
            if occupied:
                keys = {side: sorted(set().union(*(occupied.get(src, ()) for grid, src
                                                   in station_preflight.sources(execution) if grid == is_grid)))
                        for side, is_grid in [('grid', True), ('observation', False)]}
                execution['station_other_review_keys'] = keys
                rows = {method: independent_station_rows(frame, {'shared_development_keys': keys})
                        for method, frame in rows.items()}
            station_preflight.reserve(execution, rows, protected)
            frames[tid] = rows
        except station.READ_ERRORS as error:
            errors[tid] = str(error)
            unresolved.update(source for _, source in station_preflight.sources(execution))
    collisions = station_preflight.conflicts(protected)
    if collisions:
        protected = station_preflight.protected_records()
        for tid, rows in frames.items():
            task = shared[tid]
            execution = gated[task['candidate'], task['operation']]
            frames[tid] = station_preflight.reconcile(execution, rows, collisions, retry=True)
            station_preflight.reserve(execution, frames[tid], protected)
        collisions = station_preflight.conflicts(protected)
    screening_records, scored_records = defaultdict(set), defaultdict(set)
    for tid, rows in frames.items():
        task = shared[tid]
        execution = gated[task['candidate'], task['operation']]
        if collisions:
            station_preflight.reconcile(execution, rows, collisions, retry=False)
        if any(source in unresolved for _, source in station_preflight.sources(execution)):
            for plan in execution['station_acceptance_plans'].values():
                plan['confirmation_sealed'] = False
                plan['partial_scores_reserved'] = False
        try:
            trials[tid] = station.screening_trial(station_preflight.screening_rows(rows, execution, protected), execution)
        except station.READ_ERRORS as error:
            errors[tid] = str(error)
            continue
        if trials[tid][1]:
            station_preflight.record_screen(trials[tid][0], execution, screening_records, scored_records)
        scan.setdefault('_prepared_shared_trials', {})[tid] = (execution, trials[tid])
    for tid in frames:
        task = shared[tid]
        station_preflight.attach_screen_records(gated[task['candidate'], task['operation']], screening_records, scored_records)
    for fid, uses in consumers.items():
        if len(uses) < 2:
            continue
        dataset, variable = fid.split('.')
        index, offset = int(dataset[1:]) - 1, int(variable[1:]) - 1
        row = scan['rows'][index]
        field = row['fields'][offset]
        if field_key(index, field) not in scan.get('station_reserved_fields', ()):
            continue
        entry = registry.get(fid)
        if entry is not None and entry['tasks'] != sorted(t['id'] for t in uses):
            raise ValueError('Shared-field consumers changed after reservation; prepare a fresh task scan')
        if entry is None:
            entry = dict(file_index=index, file=row.get('name'), field=field['name'], tasks=sorted(t['id'] for t in uses),
                         development=[], final={}, support={}, samples=[], issued=0)
            registry[fid] = entry
            allowed = None
            sealed_times = set()
            sealed_groups = defaultdict(set)
            days_by_index = {}
            try:
                if (any(protected_metadata(meta) for meta in (row, row.get('metadata', {}), field))
                        or any(f['name'].casefold() == 'split' for f in row['fields'])):
                    raise ValueError('Explicit source partition requires its own retained-row reader')
                for task in uses:
                    execution = gated[task['candidate'], task['operation']]
                    if not execution.get('locked_holdout') or execution.get('holdout_lock_error'):
                        raise ValueError('No verified local holdout')
                    if execution['route'] == 'windowed_grid_recipe':
                        sealed_times.update(grid_holdout_times(execution, index))
                        entry['final'][task['id']] = execution['locked_holdout']
                        continue
                    if execution['route'] == 'indexed_table_recipe':
                        from . import indexed_table_recipe
                        side = [i for i, _ in execution['fields']].index(index)
                        with ExitStack() as stack:
                            source = indexed_table_recipe.pair(stack, scan, execution)[side]
                            category = source.category
                        if category not in {'station', 'day', 'month'}:
                            raise ValueError('Unknown table reserve index')
                        groups = execution['locked_holdout']['groups']
                        sealed_groups[category].update(map(str, groups))
                        entry['final'][task['id']] = dict(category=category, groups=groups)
                        continue
                    if execution['route'] == 'independent_grid_search':
                        days = execution['locked_holdout']['days']
                        sealed_groups['day'].update(str(day)[:10] for day in days)
                        entry['final'][task['id']] = dict(days=days)
                        continue
                    if execution['route'] != 'station_grid' or execution.get('wind_components'):
                        raise ValueError('No verified native record mapping for this shared field')
                    if task['id'] in errors:
                        raise ValueError(errors[task['id']])
                    if task['id'] not in trials:
                        trials[task['id']] = station.reserve_trial(scan, execution)
                        scan.setdefault('_prepared_shared_trials', {})[task['id']] = (execution, trials[task['id']])
                    trial, methods = trials[task['id']]
                    entry['support'][task['id']] = {
                        'development': len(trial.development), 'formal': len(trial.formal),
                        'development_shortfall': max(0, station.MIN_DEVELOPMENT - len(trial.development)),
                        'formal_shortfall': max(0, station.MIN_FORMAL - len(trial.formal))}
                    if not methods:
                        raise ValueError('Insufficient disjoint station samples')
                    grid = index == execution['grid_index']
                    source_values, final = station_partition(trial, execution, grid)
                    record_coordinates(entry, trial.training, grid)
                    record_coordinates(entry, trial.formal, grid)
                    if grid:
                        days_by_index.update(zip(trial.training.native_t, trial.training.grid_time.dt.strftime('%Y-%m-%d')))
                    entry['key_axes'] = ['time_index','row','column'] if grid else ['station','observation_time']
                    confirmation = protected[(index, field['name'])]['confirmation']
                    entry['final'][task['id']] = sorted(set(final) | confirmation)
                    if allowed is None:
                        allowed = source_values
                    else:
                        allowed = {key: value for key, value in allowed.items() if key in source_values}
                keys = [k for k in (allowed or {}) if k[0] not in sealed_times]
                if sealed_groups:
                    def available(key):
                        day = days_by_index[key[0]] if days_by_index else key[1][:10]
                        return (day not in sealed_groups['day'] and day[:7] not in sealed_groups['month']
                                and str(key[0]) not in sealed_groups['station'])
                    keys = [key for key in keys if available(key)]
                picks = distributed(keys, RECOMMENDATION_SAMPLE_POOL)
                entry['available_development'] = len(keys)
                entry['development'] = list(picks)
                entry['samples'] = export_sample([allowed[k] for k in picks],
                                                 limit=RECOMMENDATION_SAMPLE_POOL)['perturbed_samples']
                entry['issued'] = min(len(picks), RECOMMENDATION_SAMPLE_LIMIT)
                entry['_permitted_keys'] = set(keys)
            except station.READ_ERRORS as error:
                entry['reason'] = str(error)
        for task in uses:
            for detail in task['context'].get('pair_details', ()):
                if detail.get('id') == fid:
                    detail.update(perturbed_samples=entry['samples'][:RECOMMENDATION_SAMPLE_LIMIT],
                                  recommendation_sample_basis='shared_development_partition',
                                  sample_unit=field.get('unit'))
            execution = gated[task['candidate'], task['operation']]
            if execution['route'] == 'station_grid':
                side = 'grid' if index == execution['grid_index'] else 'observation'
                reserve = list(dict.fromkeys(entry['development'] + entry.get('followup_development', [])))
                execution.setdefault('shared_development_keys', {})[side] = reserve
                entry.setdefault('_execution_reserves', []).append(reserve)


def additional_samples(scan, index, field, task_id):
    offset = scan['rows'][index]['fields'].index(field)
    entry = scan.get('shared_sample_registry', {}).get(f'D{index+1}.F{offset+1}')
    if entry and task_id in entry['tasks']:
        start = entry['issued']
        extra = entry['samples'][start:]
        identities = entry['development'][start:start + len(extra)]
        issued = scan.setdefault('_followup_sample_keys', {}).setdefault((index, field['name']), set())
        remaining = max(0, RECOMMENDATION_SAMPLE_POOL - RECOMMENDATION_SAMPLE_LIMIT - len(issued))
        records = [(key, value) for key, value in zip(identities, extra) if key not in issued][:remaining]
        issued.update(key for key, _ in records)
        extra = [value for _, value in records]
        entry['issued'] = len(entry['samples'])
        if extra:
            return dict(status='available', perturbed_samples=extra)
        return dict(status='unavailable', basis=entry.get('reason') or 'no_additional_permitted_samples',
                    issued=start, limit=RECOMMENDATION_SAMPLE_POOL)
    return None


def station_followup(scan, index, field, task_id, profile, *, max_samples=RECOMMENDATION_SAMPLE_POOL):
    """Select related, unused native records from that task's retained training rows."""
    prepared = scan.get('_station_evidence_trials', {}).get(task_id)
    if prepared is None:
        return None
    execution, trial = prepared
    grid = index == execution['grid_index']
    expected = (execution['grid_name'] if grid else execution['table_name'])
    row = scan['rows'][index]
    if (index not in (execution['grid_index'], execution['table_index']) or field['name'] != expected
            or execution.get('wind_components')
            or any(protected_metadata(meta) for meta in (row, row.get('metadata', {}), field))
            or any(item['name'].casefold() == 'split' for item in row['fields'])):
        return dict(status='unavailable', basis='no_authorized_native_partition')
    offset = row['fields'].index(field)
    ledger = scan.get('shared_sample_registry', {}).get(f'D{index+1}.F{offset+1}')
    train = trial.training
    if train.empty:
        return dict(status='unavailable', basis='no_retained_training_rows')
    keys = list(point_keys(train, grid))
    excluded = set(point_keys(trial.formal, grid)) | set(point_keys(trial.development, grid))
    if ledger is not None:
        permitted = ledger.get('_permitted_keys', set())
        excluded.update(ledger['development'][:RECOMMENDATION_SAMPLE_LIMIT])
    else:
        permitted = set(keys)
        first = distributed(range(len(train)), RECOMMENDATION_SAMPLE_LIMIT)
        excluded.update(keys[i] for i in first)

    issued = scan.setdefault('_followup_sample_keys', {}).setdefault((index, field['name']), set())
    remaining = RECOMMENDATION_SAMPLE_POOL - RECOMMENDATION_SAMPLE_LIMIT - len(issued)
    if remaining <= 0:
        return dict(status='unavailable', basis='authorized_followup_budget_exhausted')
    remaining = min(remaining, max_samples)

    if grid:
        locations = list(zip(train.native_y, train.native_x))
        times = train.grid_time
        values = train.background
    else:
        if profile == 'spatial_variation' and not {'latitude', 'longitude'} <= set(train):
            return dict(status='unavailable', basis='retained_observations_have_no_verified_locations')
        locations = (list(zip(train.latitude, train.longitude))
                     if {'latitude', 'longitude'} <= set(train) else train.station.astype(str))
        times = train.time
        values = train.observed
    unit = execution['unit']
    if ledger is not None and not grid:
        from ecodata.engines.units import UnitEngine

        scale, offset = UnitEngine().affine(unit, execution['obs_unit'])
        values = values * scale + offset
        unit = execution['obs_unit']

    candidates = pd.DataFrame(dict(record=keys, location=list(locations), time=pd.to_datetime(times).to_numpy(),
                                   value=values.to_numpy()))
    candidates = candidates.loc[candidates.record.isin(permitted - excluded - issued)
                                & candidates.time.notna() & np.isfinite(candidates.value)]
    candidates = candidates.drop_duplicates('record')
    groups, selected = [], []
    if profile == 'distribution':
        selected = distributed(candidates.record.tolist(), remaining) if remaining > 1 else candidates.record.tolist()[:1]
        series = candidates.set_index('record').loc[selected, 'value'] if selected else ()
        extra = export_sample(series, limit=remaining)['perturbed_samples']
    else:
        spatial = profile == 'spatial_variation'
        independent, varied = ('time', 'location') if spatial else ('location', 'time')
        if spatial and not grid:
            candidates = candidates.loc[candidates.location.map(lambda xy: all(np.isfinite(xy)))]
        eligible = []
        for _, block in candidates.groupby(independent, sort=False):
            block = block.drop_duplicates(varied)
            if len(block) >= 2 and (not spatial or block.value.nunique() > 1):
                eligible.append(block)
        count = min(4, remaining // 2, len(eligible))
        blocks = distributed(eligible, count) if count > 1 else eligible[:count]
        for block in blocks:
            size = min(4, remaining - len(selected) - 2 * (count - len(groups) - 1))
            if spatial:
                low, high = block.value.idxmin(), block.value.idxmax()
                middle = block.loc[~block.index.isin([low, high])].head(size - 2).index
                block = block.loc[[low, *middle, high]]
            else:
                block = block.sort_values('time').iloc[distributed(range(len(block)), size)]
            samples = export_sample(block.value, limit=size)['perturbed_samples']
            selected.extend(block.record.tolist())
            groups.append(dict(samples=samples, relationship='same_time_different_locations' if spatial
                               else 'same_location_chronological'))
        extra = [value for group in groups for value in group['samples']]
    if not extra:
        return dict(status='unavailable', basis='no_unused_training_records_matching_profile')
    issued.update(selected)
    if ledger is not None:
        # Protect newly disclosed records when this shared input is read for another task.
        ledger.setdefault('followup_development', []).extend(selected)
        for view in ledger.get('_execution_reserves', ()):
            view.extend(key for key in selected if key not in view)
    payload = dict(status='available', basis='retained_training_partition', unit=unit, sample_profile=profile)
    if groups:
        payload['sample_groups'] = groups
    else:
        payload['perturbed_samples'] = extra
    return payload


def paired_station_followup(scan, task, index, name):
    """Export aligned, unused development rows as pairs, within both fields' allowance."""
    prepared = scan.get('_station_evidence_trials', {}).get(task['id'])
    if not prepared:
        return dict(status='unavailable', basis='no_verified_retained_station_pairs')
    execution, trial = prepared
    if execution.get('wind_components') or trial.training.empty:
        return dict(status='unavailable', basis='no_verified_retained_station_pairs')
    grid = (execution['grid_index'], execution['grid_name'])
    obs = (execution['table_index'], execution['table_name'])
    if (index, name) not in (grid, obs):
        return dict(status='outside_scope', basis='not_a_paired_task_field')

    retained = trial.training.reset_index(drop=True)
    eligible = np.isfinite(retained[['observed', 'background']]).all(axis=1).to_numpy(copy=True)
    initial = distributed(range(len(retained)), RECOMMENDATION_SAMPLE_LIMIT)
    issued = scan.setdefault('_followup_sample_keys', {})
    operands = []
    remaining = RECOMMENDATION_SAMPLE_POOL - RECOMMENDATION_SAMPLE_LIMIT
    for side, (file_index, field_name) in enumerate((grid, obs)):
        row = scan['rows'][file_index]
        offset, field = next((n, item) for n, item in enumerate(row['fields']) if item['name'] == field_name)
        fid = f'D{file_index+1}.F{offset+1}'
        if (fid not in task['context']['fields'] or
                any(protected_metadata(meta) for meta in (row, row.get('metadata', {}), field)) or
                any(item['name'].casefold() == 'split' for item in row['fields'])):
            return dict(status='unavailable', basis='paired_source_has_no_authorized_development_partition')
        keys = list(point_keys(retained, side == 0))
        reserved = set(point_keys(trial.formal, side == 0)) | set(point_keys(trial.development, side == 0))
        previous = issued.setdefault((file_index, field_name), set())
        remaining = min(remaining, RECOMMENDATION_SAMPLE_POOL - RECOMMENDATION_SAMPLE_LIMIT - len(previous))
        ledger = scan.get('shared_sample_registry', {}).get(fid)
        if ledger is not None:
            permitted = ledger.get('_permitted_keys', set())
            reserved.update(ledger['development'][:RECOMMENDATION_SAMPLE_LIMIT])
        else:
            permitted = set(keys)
            reserved.update(keys[i] for i in initial)
        eligible &= [key in permitted and key not in reserved and key not in previous for key in keys]
        operands.append((fid, keys, previous, ledger))
    if remaining < 2:
        return dict(status='unavailable', basis='authorized_followup_budget_exhausted')

    candidates = retained.loc[eligible].sort_values('grid_time')
    groups = [group.drop_duplicates(['grid_time']).drop_duplicates(['time'])
              for _, group in candidates.groupby('station', sort=False)]
    group = max(groups, key=len, default=None)
    if group is None or len(group) < 2:
        return dict(status='unavailable', basis='no_unused_pairs_at_distinct_times_for_one_station')
    picked = distributed(group.index.tolist(), remaining)
    # Both series are in the same unit. A shared map keeps the sign of each residual.
    from ecodata.core.outbound_samples import masked_column
    masked = masked_column(retained.loc[picked, ['background', 'observed']].to_numpy().ravel())
    if None in masked:
        return dict(status='unavailable', basis='paired_values_not_representable')
    values = masked[::2], masked[1::2]
    for _, keys, previous, ledger in operands:
        selected = [keys[i] for i in picked]
        previous.update(selected)
        if ledger is not None:
            ledger.setdefault('followup_development', []).extend(selected)
            for view in ledger.get('_execution_reserves', ()):
                view.extend(key for key in selected if key not in view)
    return dict(status='available', basis='retained_training_partition', unit=execution['unit'],
                sample_profile='paired_station_grid_history', relationship='same_station_chronological',
                paired_fields=dict(grid=operands[0][0], observation=operands[1][0]),
                sample_pairs=[dict(grid=background, observation=observation)
                              for background, observation in zip(*values)])


def independent_station_rows(frame, task, *, keep_training=False):
    """Keep authorized development points out of a later, re-partitioned station review."""
    keys = task.get('shared_development_keys')
    if not keys or frame.empty:
        return frame
    reserved = pd.Series(False, index=frame.index)
    for side, items in keys.items():
        lookup = set(map(tuple, items))
        if lookup:
            reserved |= pd.Series([k in lookup for k in point_keys(frame, side == 'grid')], index=frame.index)
    if keep_training and reserved.any():
        from ecodata.algorithms.station_partition import station_partition_plan, station_training_minimum

        for _, group in frame.loc[frame.observed.notna()].groupby('station', sort=False):
            group = group.sort_values('grid_time')
            while len(group) and reserved.loc[group.index].any():
                minimum = station_training_minimum(task, group.grid_time)
                end = station_partition_plan(group.grid_time, minimum_training=minimum)['train_end']
                scored = group.index[end:]
                exposed = scored[reserved.loc[scored]]
                if not len(exposed):
                    reserved.loc[group.index[:end]] = False
                    break
                group = group.drop(index=exposed)
    return frame.loc[~reserved]
