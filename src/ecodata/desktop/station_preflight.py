"""Reserve native station and grid records before any recommendation trial."""
from collections import defaultdict

import pandas as pd

from .shared_samples import point_keys
from .station_bulk import eligible_station_rows, plan_before_station_trial, reserved_station_keys
from .station_grid import EXACT, NEAREST


def reserve(execution, rows, protected):
    methods = {step for recipe in execution['recipe_steps'] for step in recipe if step in (EXACT, NEAREST)}
    if not methods:
        raise ValueError('此任务没有登记可用于验收的站点时间配对方法')
    if execution.get("station_screening_keys"):
        # A new preparation round cannot reuse the previous score reserve.
        scored = reserved_station_keys(execution, ('station_screening_score_keys', 'station_preflight_protected_keys'))
        execution["station_screening_score_keys"] = {side: sorted(keys) for side, keys in scored.items()}
        from .shared_samples import independent_station_rows

        rows = {method: independent_station_rows(frame, dict(shared_development_keys=scored))
                for method, frame in rows.items()}
    plans = plan_before_station_trial(rows, methods, execution)
    execution['station_acceptance_plans'] = plans
    execution.setdefault('mutation_reservation', {'status': 'INSUFFICIENT'})[
        'station_preflight'] = 'native_record_reservation_v1'
    for method, frame in rows.items():
        for station, group in frame.groupby('station', sort=False):
            plan = plans.get(str(station))
            if not plan or plan['method'] != method:
                continue
            plan['confirmation_sealed'] = plan['can_confirm']
            plan['partial_scores_reserved'] = not plan['can_confirm']
            times = pd.DatetimeIndex(plan['times'])
            split = plan['split']
            before = group.loc[group.grid_time.isin(times[:split['selection_end']])]
            for grid, source in sources(execution):
                protected[source]['before_confirmation'].update(point_keys(before, grid))
            for phase, start in [('confirmation', split['selection_end']), ('evaluation', split['train_end'])]:
                held = group.loc[group.grid_time.isin(times[start:])]
                for grid, source in sources(execution):
                    protected[source][phase].update(point_keys(held, grid))
                    if phase == 'evaluation' and plan['partial_scores_reserved']:
                        protected[source]['partial_scores'].update(point_keys(held, grid))


def sources(task):
    grid_names = task.get('wind_components') or [task['grid_name']]
    for name in grid_names:
        yield True, (task['grid_index'], name)
    yield False, (task['table_index'], task['table_name'])


def protected_records():
    return defaultdict(lambda: {'evaluation': set(), 'confirmation': set(), 'before_confirmation': set(),
                                'partial_scores': set()})


def conflicts(ledger):
    return {source: item['before_confirmation'] & item['confirmation'] for source, item in ledger.items()
            if not item['before_confirmation'].isdisjoint(item['confirmation'])}


def reconcile(task, rows, collisions, *, retry):
    """A shared native value cannot confirm one station after selecting another."""
    plans = task['station_acceptance_plans']
    result = {}
    for method, frame in rows.items():
        drop = pd.Series(False, index=frame.index)
        if not frame.empty:
            for grid, source in sources(task):
                if source in collisions:
                    drop |= pd.Series([k in collisions[source] for k in point_keys(frame, grid)], index=frame.index)
        for station, group in frame.loc[drop].groupby('station', sort=False):
            plan = plans.get(str(station))
            if not plan or not (plan['can_confirm'] or plan['partial_scores_reserved']):
                continue
            frozen = pd.DatetimeIndex(plan['times'][plan['split']['selection_end']:])
            hits = group.loc[group.grid_time.isin(frozen)].index
            if retry:
                drop.loc[hits] = False
            elif len(hits) and plan['method'] == method:
                plan['confirmation_sealed'] = False
                plan['partial_scores_reserved'] = False
                plan['isolation_reason'] = '确认记录与另一站点或任务的训练或选型记录重合'
        result[method] = frame.loc[~drop] if retry else frame
    return result


def record_screen(trial, task, records, scored_records):
    for frame in (trial.training, trial.development, trial.formal, *trial.fitting_history.values()):
        if not frame.empty:
            for grid, source in sources(task):
                records[source].update(point_keys(frame, grid))
    for frame in (trial.development, trial.formal):
        if not frame.empty:
            for grid, source in sources(task):
                scored_records[source].update(point_keys(frame, grid))


def attach_screen_records(task, records, scored_records):
    for name, ledger in (("station_screening_keys", records), ("station_screening_score_keys", scored_records)):
        previous = reserved_station_keys(task, (name,))
        task[name] = {
            side: sorted(set(previous.get(side, ())).union(*(ledger[source] for grid, source in sources(task)
                                                             if grid == is_grid)))
            for side, is_grid in [('grid', True), ('observation', False)]}


def screening_rows(rows, execution, protected):
    """Even another station hitting the same grid cell cannot expose its reserve."""
    allowed = {step for recipe in execution['recipe_steps'] for step in recipe}
    execution['station_preflight_protected_keys'] = {
        side: sorted(set().union(*(protected[source]['evaluation'] for grid, source in sources(execution)
                                   if grid == is_grid)))
        for side, is_grid in [('grid', True), ('observation', False)]}
    result = {}
    for method, frame in rows.items():
        if method not in allowed:
            continue
        frame = eligible_station_rows(frame, method, execution) if not frame.empty else frame
        plans = execution["station_acceptance_plans"]
        alternatives = {key for key, plan in plans.items()
                        if plan.get("pretrial_sampling") and plan["method"] != method}
        if alternatives:
            frame = frame.loc[~frame.station.astype(str).isin(alternatives)]
        confirmation = pd.Series(False, index=frame.index)
        evaluation = confirmation.copy()
        if not frame.empty:
            for grid, source in sources(execution):
                sets = protected[source]
                if not sets['evaluation']:
                    continue
                keys = list(point_keys(frame, grid))
                confirmation |= pd.Series([key in sets['confirmation'] or key in sets['partial_scores']
                                           for key in keys], index=frame.index)
                evaluation |= pd.Series([key in sets['evaluation'] for key in keys], index=frame.index)
        result[method] = frame.loc[~confirmation].assign(preflight_fit_allowed=~evaluation.loc[~confirmation])
    return result
