"""Map other tasks' reserved review scopes onto actual station/grid record identities."""
from collections import defaultdict
from contextlib import ExitStack
from numbers import Integral

import numpy as np
import pandas as pd

from .shared_samples import grid_holdout_times, point_keys
from .station_preflight import sources


def native_window(scan, other, index):
    """Return raw row/column ranges for every spatial read possible in this locked window."""
    from rasterio.warp import Resampling
    from rasterio.windows import Window
    from . import windowed_grid_recipe as grids
    with ExitStack() as stack:
        primary, backup, shared, _ = grids.pair(stack, scan, other)
        if [primary.source_index, backup.source_index] != list(other['window_graph_inputs']):
            raise ValueError('源网格顺序发生变化')
        window = Window(*other['locked_holdout']['window'])
        if window.intersection(shared) != window:
            raise ValueError('锁定窗口超出共同覆盖')
        if index == primary.source_index:
            grid = primary
        else:
            grid = backup
            choices = {grids.ALIGN[step] for recipe in other.get('recipe_steps', ()) for step in recipe if step in grids.ALIGN}
            mode = Resampling.nearest if choices == {Resampling.nearest} else Resampling.bilinear
            window = grids.backup_window(primary, backup, window, mode)
        left, right = int(window.col_off), int(window.col_off + window.width)
        top, bottom = int(window.row_off), int(window.row_off + window.height)
        if grid.native_x_reversed:
            left, right = grid.width - right, grid.width - left
        if grid.native_y_reversed:
            top, bottom = grid.height - bottom, grid.height - top
        return [left, top, right, bottom]


def daily_axes(scan, other, source, frame):
    """A UTC daily accumulation belongs to its interval start, even if labelled at the end."""
    if not other.get('cf_daily'):
        return None, None
    import xarray as xr
    from .scan import local_member
    with ExitStack() as stack:
        axes = {}
        for index, name in other['fields']:
            path = stack.enter_context(local_member(scan['rows'][index]))
            ds = stack.enter_context(xr.open_dataset(path, cache=False))
            axis = ds.time
            bounds = ds[axis.attrs.get('bounds', 'time_bounds')].transpose('time', ...)
            ticks = pd.DatetimeIndex(axis.values)
            starts = pd.DatetimeIndex(bounds.values[:, 0])
            if starts.hasnans or starts.size != ticks.size:
                raise ValueError('日网格的原生 UTC 时间区间不完整')
            axes[(index, name)] = (ticks, starts.normalize())
    ticks, dates = axes[source]
    positions = frame.native_t.to_numpy(dtype=int)
    if (not (0 <= positions).all() or not (positions < len(ticks)).all()
            or not ticks[positions].as_unit('ns').equals(pd.DatetimeIndex(frame.grid_time).as_unit('ns'))):
        raise ValueError('独立网格的原生时刻与站点配对记录不一致')
    common = None
    for _, days in axes.values():
        common = days.unique() if common is None else common.intersection(days)
    return dates, common.sort_values()


def scope_rule(scan, other, source, frame, grid):
    route = other['route']
    lock = other.get('locked_holdout')
    if not lock or other.get('holdout_lock_error'):
        raise ValueError('缺少可复核的原生留出范围')
    if route == 'windowed_grid_recipe' and grid:
        # window_graph_inputs follows the actual grid ordering after resolution-based swapping.
        native = grid_holdout_times(other, source[0])
        if any(not isinstance(t, Integral) or isinstance(t, bool) or t < 0 for t in native):
            raise ValueError('空间窗口或非原生时刻不能映射为网格时间范围')
        rule = dict(axis='native_t', values=sorted(map(int, native)))
        try:
            rule['native_window'] = native_window(scan, other, source[0])
        except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, ImportError) as error:
            rule['whole_time_reason'] = str(error)
        return rule
    if route == 'indexed_table_recipe':
        from . import indexed_table_recipe
        side = list(map(tuple, other['fields'])).index(source)
        with ExitStack() as stack:
            table = indexed_table_recipe.pair(stack, scan, other)[side]
            category = table.category
        groups = set(map(str, lock['groups']))
        if category == 'station' and not grid:
            return dict(axis='station', values=sorted(groups))
        if category in ('day', 'month'):
            return dict(axis=('grid_' if grid else 'observation_') + category, values=sorted(groups))
        raise ValueError('表格分组没有可核对的站点、日期或月份身份')
    if route == 'independent_grid_search' and grid:
        days = pd.DatetimeIndex(lock['days']).normalize()
        dates, common = daily_axes(scan, other, source, frame)
        prior_to = None
        if len(days) and not other.get('target_grid') and not other.get('verified_recipe_alignment'):
            # Grid selection can also use pre-review calibration days.
            if common is None:
                prior_to = days.min().strftime('%Y-%m-%d')
            else:
                prior = common[common < days.min()]
                if len(prior):
                    chosen = prior[np.linspace(0, len(prior)-1, min(4, len(prior)), dtype=int)]
                    days = days.union(chosen)
        if dates is not None:
            return dict(axis='native_t', values=np.flatnonzero(dates.isin(days)).tolist())
        return dict(axis='grid_day', values=days.strftime('%Y-%m-%d').tolist(), prior_to=prior_to)
    raise ValueError(f'尚未核对 {route} 对该字段的原生留出范围')


def occupied_mask(frame, rule):
    axis = rule['axis']
    if axis == 'native_t':
        mask = frame.native_t.isin(rule['values'])
        if 'native_window' in rule:
            left, top, right, bottom = rule['native_window']
            mask &= frame.native_x.between(left, right, inclusive='left') & frame.native_y.between(top, bottom, inclusive='left')
        return mask
    if axis == 'station':
        return frame.station.astype(str).isin(rule['values'])
    clock = frame.grid_time if axis.startswith('grid_') else frame.time
    labels = clock.dt.strftime('%Y-%m' if axis.endswith('_month') else '%Y-%m-%d')
    mask = labels.isin(rule['values'])
    if rule.get('prior_to'):
        mask |= labels < rule['prior_to']
    return mask


def outside_other_reviews(frame, task):
    """Apply the same frozen scopes also to cells/stations first read in full-volume execution."""
    for rule in task.get('station_other_review_scopes', ()):
        frame = frame.loc[~occupied_mask(frame, rule)]
    return frame


def shared_review_scope(scan, task, rows, gated, consumers):
    """Return occupied native keys and any unprovable source scopes, restricted to shared fields."""
    station_task = gated[task['candidate'], task['operation']]
    occupied, unresolved, rules = defaultdict(set), {}, []
    for grid, source in sources(station_task):
        index, name = source
        field_ids = [f'D{index+1}.F{i+1}' for i, f in enumerate(scan['rows'][index]['fields']) if f['name'] == name]
        others = {item['id']:item for fid in field_ids for item in consumers.get(fid, ())
                  if item['id'] != task['id']}
        for other_task in others.values():
            other = gated.get((other_task['candidate'], other_task['operation']), {})
            if other.get('route') == 'station_grid':
                continue
            try:
                if len(field_ids) != 1:
                    raise ValueError('同名字段的原生位置不唯一')
                columns = ['native_t','native_y','native_x','grid_time'] if grid else ['station','time']
                pieces = [frame[columns] for frame in rows.values() if not frame.empty]
                frame = pd.concat(pieces, ignore_index=True).drop_duplicates() if pieces else pd.DataFrame(columns=columns)
                rule = scope_rule(scan, other, source, frame, grid)
                rules.append(dict(rule, source=source))
                if not frame.empty:
                    occupied[source].update(point_keys(frame.loc[occupied_mask(frame, rule)], grid))
            except (IndexError, KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError) as error:
                unresolved[source] = f"{other_task['id']}：{error}"
    if rules:
        station_task['station_other_review_scopes'] = rules
    else:
        station_task.pop('station_other_review_scopes', None)
    return dict(occupied), unresolved
