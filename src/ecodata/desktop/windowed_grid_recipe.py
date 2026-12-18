"""Windowed fixed recipes for regular CF grids and GeoTIFF fields."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import ceil, floor

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, transform_bounds
from rasterio.windows import Window, bounds, from_bounds, transform

from ecodata.engines.units import UnitEngine
from ecodata.spatial.regridding import remap_grid_window as remap, reconstruction_grid_input, window_alignment_methods

from . import recipe_trials, group_delivery
from .scan import local_member

FORMATS = {"GeoTIFF", "NetCDF", "HDF5"}
CONSERVATIVE = "spatial.regrid.conservative"
TEMPORAL = "temporal.semantic"
ALIGN = window_alignment_methods()
BLOCK = 32


@dataclass
class Grid:
    crs: CRS
    transform: object
    width: int
    height: int
    read: object
    held: Window
    times: np.ndarray | None = None
    holdout_time: int = 0
    support: str = "point"
    temporal: str = "static"
    interval: np.ndarray | None = None
    sampling_axis: str | None = None
    outbound: dict | None = None
    physical_definition: str | None = None
    source_index: int | None = None
    native_x_reversed: bool = False
    native_y_reversed: bool = False
    source_id: str | None = None

    @property
    def whole(self):
        return Window(0, 0, self.width, self.height)


def held_window(width, height, axis, reversed_axis=False):
    length = height if axis == "y" else width
    held = max(1, length // 5)
    start = 0 if reversed_axis else length - held
    return Window(0, start, width, held) if axis == "y" else Window(start, 0, held, height)


def source(stack, row, field, unit):
    path = stack.enter_context(local_member(row))
    attrs = field
    if row["format"] == "GeoTIFF":
        import rasterio

        ds = stack.enter_context(rasterio.open(path))
        band = field["band"]
        attrs = {**field, **ds.tags(), **ds.tags(band)}
        if not ds.crs or ds.transform.b or ds.transform.d or ds.transform.a <= 0 or ds.transform.e >= 0:
            raise ValueError("栅格需有明确投影及规则像元轴")
        scale, offset = UnitEngine().affine(attrs.get("unit") or ds.units[band - 1], unit)
        if attrs.get("flag_values") or attrs.get("flag_meanings") or attrs.get("data_kind") == "categorical":
            raise ValueError("分类像元需专用评分方案")

        def read(window, _):
            data = ds.read(band, window=window, masked=True).astype(float).filled(np.nan)
            return (data * ds.scales[band - 1] + ds.offsets[band - 1]) * scale + offset

        support = attrs.get("spatial_semantics") or "grid_estimate"
        return Grid(ds.crs, ds.transform, ds.width, ds.height, read,
                    held_window(ds.width, ds.height, "y" if ds.height > 1 else "x"), support=support,
                    sampling_axis="row" if ds.height > 1 else "column",
                    physical_definition=attrs.get("physical_definition"), source_id=attrs.get("source_id"))

    ds = stack.enter_context(xr.open_dataset(path, cache=False))
    array = ds[field["name"]]
    attrs = {**field, **ds.attrs, **array.attrs}
    axes = [next((name for name in names if name in array.dims), None)
            for names in (("lat", "latitude", "y"), ("lon", "longitude", "x"))]
    y, x = axes
    if not y or not x or set(array.dims) - {y, x, "time"}:
        raise ValueError("该固定方案需要可定位的规则二维网格或时空网格")
    crs_value = attrs.get("crs")
    mapping = array.attrs.get("grid_mapping")
    if not crs_value and mapping in ds:
        crs_value = ds[mapping].attrs.get("spatial_ref") or ds[mapping].attrs.get("crs_wkt")
    if not crs_value:
        raise ValueError("缺少明确网格坐标基准")
    if attrs.get("flag_values") is not None or attrs.get("data_kind") == "categorical":
        raise ValueError("分类像元需专用评分方案")
    scale, offset = UnitEngine().affine(attrs.get("units") or attrs.get("unit"), unit)
    xx, yy = (np.asarray(ds[axis], dtype=float) for axis in (x, y))
    if any(values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() for values in (xx, yy)):
        raise ValueError("网格坐标须为有限的一维轴")
    dx, dy = np.diff(xx), np.diff(yy)
    if not all(diff[0] != 0 and np.allclose(diff, diff[0]) for diff in (dx, dy)):
        raise ValueError("网格坐标间隔不一致")
    from .sampling_plan import sampling_order
    ordered = sampling_order(array, "time" if "time" in array.dims else None)
    held_axis = next((dim for dim in ordered.dims if dim != "time" and ordered.sizes[dim] > 1), y)
    held = held_window(len(xx), len(yy), "y" if held_axis == y else "x",
                       dy[0] > 0 if held_axis == y else dx[0] < 0)
    if dx[0] < 0:
        array = array.isel({x: slice(None, None, -1)})
    if dy[0] > 0:
        array = array.isel({y: slice(None, None, -1)})
    affine = from_origin(xx.min() - abs(dx[0])/2, yy.max() + abs(dy[0])/2, abs(dx[0]), abs(dy[0]))
    times, intervals, holdout_time = None, None, 0
    temporal = "static"
    if "time" in array.dims:
        times = array.time.values
        temporal = attrs.get("temporal_semantics")
        if (temporal not in {"instantaneous", "mean", "accumulation"} or not len(times)
                or not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any()
                or (np.diff(times) <= np.timedelta64(0, "ns")).any()):
            raise ValueError("须有明确、递增且无重复的时间统计坐标")
        if temporal != "instantaneous":
            edges = ds.get(array.time.attrs.get("bounds", "time_bounds"))
            if edges is None:
                raise ValueError("累计或平均网格缺少时间区间")
            intervals = edges.transpose("time", ...).values
            if (intervals.shape != (len(times), 2) or not np.issubdtype(intervals.dtype, np.datetime64)
                    or np.isnat(intervals).any() or (intervals[:, 1] <= intervals[:, 0]).any()
                    or (intervals[1:, 0] < intervals[:-1, 1]).any()):
                raise ValueError("时间区间无效或重叠")
        holdout_time = len(times) - max(1, len(times)//5)

    def read(window, time):
        selection = {x: slice(int(window.col_off), int(window.col_off + window.width)),
                     y: slice(int(window.row_off), int(window.row_off + window.height))}
        if time is not None:
            selection["time"] = time
        return np.asarray(array.isel(selection).transpose(y, x), dtype=float) * scale + offset

    return Grid(CRS.from_user_input(crs_value), affine, len(xx), len(yy), read, held, times, holdout_time,
                attrs.get("spatial_semantics") or "grid_estimate", temporal, intervals,
                "time" if times is not None else held_axis, physical_definition=attrs.get("physical_definition"),
                native_x_reversed=bool(dx[0] < 0), native_y_reversed=bool(dy[0] > 0),
                source_id=attrs.get("source_id"))


def intersection(base, other, base_window, other_window, *, contained):
    extent = transform_bounds(other.crs, base.crs, *bounds(other_window, other.transform))
    result = from_bounds(*extent, transform=base.transform)
    lower, upper = (ceil, floor) if contained else (floor, ceil)
    left = max(int(base_window.col_off), lower(result.col_off + (-1e-7 if contained else 1e-7)))
    top = max(int(base_window.row_off), lower(result.row_off + (-1e-7 if contained else 1e-7)))
    right = min(int(base_window.col_off + base_window.width), upper(result.col_off + result.width + (1e-7 if contained else -1e-7)))
    bottom = min(int(base_window.row_off + base_window.height), upper(result.row_off + result.height + (1e-7 if contained else -1e-7)))
    return Window(left, top, max(0, right-left), max(0, bottom-top))


def clock_pairs(a, b):
    if a.times is None:
        return [(None, None)]
    if a.interval is not None:
        _, left, right = np.intersect1d(a.times, b.times, assume_unique=True, return_indices=True)
        return [(int(i), int(j)) for i, j in zip(left, right, strict=True)
                if np.array_equal(a.interval[i], b.interval[j])]
    # Exact matches remain untouched. Interpolation uses two actual adjacent
    # observations and does not bridge a longer break or extrapolate endpoints.
    cadence = np.min(np.diff(b.times)) if len(b.times) > 1 else np.timedelta64(0, "ns")
    out = []
    for i, (time, right) in enumerate(zip(a.times, np.searchsorted(b.times, a.times), strict=True)):
        if right < len(b.times) and b.times[right] == time:
            out.append((i, int(right)))
        elif 0 < right < len(b.times) and b.times[right]-b.times[right-1] == cadence:
            weight = float((time-b.times[right-1])/cadence)
            out.append((i, (int(right-1), int(right), weight)))
    return out


def pair(stack, scan, task):
    from .holdout_plan import exposures
    rows = [scan["rows"][index] for index, _ in task["fields"]]
    if rows[0]["ref"] == rows[1]["ref"] and rows[0].get("containers") == rows[1].get("containers"):
        raise ValueError("同一输入不能组成两个独立来源")
    a, b = [source(stack, row, field, task["unit"]) for row, field in zip(rows, task["field_metadata"], strict=True)]
    for grid, (index, _), field in zip((a, b), task["fields"], task["field_metadata"], strict=True):
        grid.source_index = index
        grid.outbound = exposures(scan, index, field)
    geog = a.crs == b.crs == CRS.from_epsg(4326)
    continuous = {a.support, b.support} <= {"grid_estimate", "point"}
    conservation = a.support == b.support and a.support in {"cell_mean", "flux"} and geog
    if a.temporal != b.temporal or not (continuous or conservation):
        raise ValueError("两源需相同时间统计口径和连续空间支持；单元均值或通量需同 CRS 守恒适配")
    if a.crs == b.crs and abs(a.transform.a * a.transform.e) < abs(b.transform.a * b.transform.e):
        a, b = b, a
    shared = intersection(a, b, a.whole, b.whole, contained=True)
    if not shared.width or not shared.height:
        raise ValueError("两源没有共同空间范围")
    times = clock_pairs(a, b)
    if not times:
        raise ValueError("两源缺少一致区间或有据可插值的时间范围")
    return a, b, shared, times


def available(scan, task):
    with ExitStack() as stack:
        grid, other, _, times = pair(stack, scan, task)
    temporal = [TEMPORAL] if any(isinstance(right, tuple) for _, right in times) else []
    space = [CONSERVATIVE] if grid.support in {"cell_mean", "flux"} else [step for step in ALIGN if step != CONSERVATIVE]
    task["window_graph_inputs"]=[grid.source_index,other.source_index]
    return [[*temporal, step] for step in space]


def backup_window(a, b, window, method, *, limit=None):
    limit = limit or b.whole
    source_window = intersection(b, a, limit, window, contained=False)
    if method != Resampling.nearest and source_window.width and source_window.height:
        left = max(int(limit.col_off), int(source_window.col_off)-1)
        top = max(int(limit.row_off), int(source_window.row_off)-1)
        right = min(int(limit.col_off + limit.width), int(source_window.col_off + source_window.width)+1)
        bottom = min(int(limit.row_off + limit.height), int(source_window.row_off + source_window.height)+1)
        source_window = Window(left, top, right-left, bottom-top)
    return source_window


def read_pair(a, b, window, time, method, *, limit=None):
    i, j = time
    source_window = backup_window(a, b, window, method, limit=limit)
    left = a.read(window, i)
    aligned = np.full(left.shape, np.nan)
    target_affine = transform(window, a.transform)
    if source_window.width and source_window.height:
        if isinstance(j, tuple):
            from ecodata.algorithms.spatial_fusion_task import blend_fields
            first, last, weight = j
            values = blend_fields(b.read(source_window, last), b.read(source_window, first), weight)
        else:
            values = b.read(source_window, j)
        aligned = remap(values, transform(source_window, b.transform), b.crs,
                        left.shape, target_affine, a.crs, method)
    return left, aligned, target_affine


def combine(left, right, task, steps, temporal):
    variable = task["quantity"]
    attrs = dict(physical_variable=variable, units=task["unit"], data_kind="continuous",
                 spatial_semantics="grid_estimate", temporal_semantics=temporal)
    frames = [xr.Dataset({variable: (("y", "x"), values, attrs)}) for values in (left, right)]
    return recipe_trials.combine(frames, variable, steps)[0][variable].values


def window_algorithm_graph(registry, graph, task, grid, affine, time, left, right,*,other_grid=None):
    """Bind both physical input grids to the actual window, never to its reference."""
    from ecodata.algorithms.platform_search import make_context
    from ecodata.algorithms.registered_graph import execute_field_graph

    if grid.crs != CRS.from_epsg(4326):
        raise ValueError("当前公共格点图执行器需要 EPSG:4326；投影坐标不能作为经纬度处理")
    shape=left.shape
    name=task["quantity"]
    coords=dict(lat=affine.f+(np.arange(shape[0])+.5)*affine.e,
                lon=affine.c+(np.arange(shape[1])+.5)*affine.a)
    attrs=dict(units=task["unit"],physical_variable=name,physical_definition=grid.physical_definition,
               data_kind="continuous",spatial_semantics=grid.support,temporal_semantics=grid.temporal)
    inputs=[]
    for role,values,source_grid in zip(("primary","background"),(left,right),(grid,other_grid or grid)):
        ds=xr.Dataset({name:(("lat","lon"),values,dict(attrs,spatial_semantics=source_grid.support))},coords=coords,
                      attrs=dict(crs=grid.crs.to_string(),source_id=role))
        if grid.times is not None:
            ds=ds.expand_dims(time=[grid.times[time]])
            if grid.interval is not None:
                ds['time_bounds']=(('time','bounds'),grid.interval[time:time+1])
                ds.time.attrs['bounds']='time_bounds'
        inputs.append((role,ds.sortby("lat").sortby("lon")))
    request=dict(task="multisource",variable=name,unit=task["unit"],semantic_type="continuous",
                 temporal_semantics=grid.temporal,target_lat=inputs[0][1].lat.values,
                 target_lon=inputs[0][1].lon.values)
    context,_,_=make_context(inputs,request)
    ds,trace=execute_field_graph(graph,registry,context,auto_bridge=True)
    want=inputs[0][1][name]
    actual=ds[name]
    if (actual.attrs.get("units")!=task["unit"] or set(actual.dims)!=set(want.dims)
            or any(not np.array_equal(actual[axis],want[axis]) for axis in want.dims)):
        raise ValueError("推荐图输出不满足当前窗的维度、单位或目标坐标")
    if "time" in actual.dims:actual=actual.isel(time=0,drop=True)
    return actual.sel(**coords).transpose('lat','lon').values,trace


def held_grid(a, b, shared, times, *, allow_topup=False):
    from .holdout_plan import time_boundary

    if a.times is None and a.crs != b.crs:
        raise ValueError("两源投影不同，尚未核实空间留出块在两源上都独立")
    limits = []
    for grid in (a, b):
        boundary = grid.holdout_time
        events = grid.outbound or {}
        for entry in events.values():
            partition = entry.get("partition") or {}
            expected = "time_windows" if grid.times is not None else "spatial_blocks"
            if entry["basis"] != expected or partition.get("axis") != grid.sampling_axis:
                raise ValueError("外发窗口与网格回检轴不一致，无法证明两者独立")
            if grid.times is None and partition["holdout_start"] != partition["size"] - max(1, partition["size"] // 5):
                raise ValueError("外发范围与预留空间块的边界不一致")
            if grid.times is None:
                start, length = ("row", "height") if grid.sampling_axis == "row" else ("column", "width")
                if any((window["stop_index"] if "stop_index" in window else window[start] + window[length])
                       > partition["holdout_start"] for window in entry["windows"]):
                    raise ValueError("记录中的外发空间窗口与预留空间块重叠")
        if grid.times is not None:
            boundary = max(boundary, time_boundary(events, grid.sampling_axis))
        limits.append(boundary)
    if a.times is None:
        return intersection(a, b, a.held, b.held, contained=True), times
    held = [(i, j) for i, j in times if i >= limits[0] and
            (min(j[:2]) if isinstance(j, tuple) else j) >= limits[1]]
    # Reserve a review and a confirmation time before sampling. A later interpolated
    # pair may reuse the same source time, so only independent native indices count.
    if allow_topup and len(held) < 2 and not (a.outbound or b.outbound):
        occupied = {v for _, j in held for v in (j[:2] if isinstance(j, tuple) else (j,))}
        for i, j in reversed(times[1:]):
            native = j[:2] if isinstance(j, tuple) else (j,)
            if any(t == i for t, _ in held) or occupied.intersection(native):
                continue
            held.append((i, j))
            occupied.update(native)
            if len(held) == 2:
                break
        held.sort(key=lambda item: item[0])
    return shared, held


def freeze_holdout(scan, task):
    with ExitStack() as stack:
        window, times = held_grid(*pair(stack, scan, task), allow_topup=task.get('shared_sample_partition', False))
    return {"window": [window.col_off, window.row_off, window.width, window.height], "times": times}


def review(scan, task, steps, *, independent=False):
    method = next((ALIGN[step] for step in steps if step in ALIGN), None)
    if method is None:
        return dict(status="pending", basis="joint_recipe_adapter_unavailable", count=0, checks=[],
                    reason="网格方案缺少已登记的重网格步骤，无法试跑评分。")
    with ExitStack() as stack:
        a, b, shared, times = pair(stack, scan, task)
        graph=task.get('trial_graph')
        traces=[]
        if graph is not None:
            from ecodata.algorithms.platform_search import platform_registry
            registry=platform_registry()
            if not a.physical_definition or a.physical_definition!=b.physical_definition:
                raise ValueError("两份背景需要已核实且一致的物理定义才能评价同变量图")
        if not independent:
            shared, times = held_grid(a, b, shared, times, allow_topup=task.get('shared_sample_partition', False))
            if (plan := task.get("locked_holdout")) is not None:
                actual = {"window": [shared.col_off, shared.row_off, shared.width, shared.height], "times": times}
                if plan != actual:
                    raise ValueError("锁定的时空回检范围与当前外发记录不一致")
        if not independent and task.get('recipe_review_units',{}).get('times'):
            approved={repr(tuple(item)) for item in task['recipe_review_units']['times']}
            times=[item for item in times if repr(tuple(item)) in approved]
        cols, rows = (max(1, ceil(size/BLOCK) - int(0 < size % BLOCK < 4 and size > BLOCK)) if size else 0
                      for size in (shared.width, shared.height))
        scope = task.get("bayesian_review_scope")
        phase = scope["mask_phase"] if scope else None if independent else task.get("bayesian_mask_phase")

        def trial(index):
            time, cell = divmod(index, rows * cols)
            y, x = divmod(cell, cols)
            w = Window(shared.col_off + x*BLOCK, shared.row_off + y*BLOCK,
                       shared.width-x*BLOCK if x == cols-1 else BLOCK,
                       shared.height-y*BLOCK if y == rows-1 else BLOCK)
            left, right, affine = read_pair(a, b, w, times[time], method,
                                            limit=b.held if a.times is None and not independent else b.whole)
            group = f"{time}/{y}/{x}"
            support = np.isfinite(left) & np.isfinite(right)
            if min(left.shape) < 3 or not support.any():
                return group, None, "insufficient_score_support"
            left, right = np.where(support, left, np.nan), np.where(support, right, np.nan)
            def execute(first,second,phase):
                if graph is None:return combine(first,second,task,steps,a.temporal)
                values,trace=window_algorithm_graph(registry,graph,task,a,affine,times[time][0],first,second,other_grid=b)
                if not traces or (len(traces)==1 and traces[0]['unit']==group):
                    traces.append(dict(unit=group,phase=phase,trace=trace))
                return values
            candidate_output = execute(left,right,'coverage')
            if (support & ~np.isfinite(candidate_output)).any():
                return group, None, "recipe_output_missing_on_reference"
            predictions = [reconstruction_grid_input(values,affine,a.crs,method) for values in (left,right)]
            mask = support & np.isfinite(predictions[0]) & np.isfinite(predictions[1])
            if phase is not None:
                points = recipe_trials.reference_positions(left.size, phase, index)
                partition = np.zeros_like(mask)
                partition.flat[points] = True
                mask &= partition
            truth = np.where(mask, left, np.nan)
            candidate = execute(*predictions,'reduced_scale_score')
            baselines = sorted(predictions, key=lambda values: np.nansum((values - truth)**2))
            metrics, failure = recipe_trials.score(candidate, baselines[0], truth, "reduced_scale_grid_proxy",
                                                   retained=np.stack(predictions), request=task.get("scoring_request"))
            if metrics and a.crs.is_geographic and not (affine.b or affine.d):
                from ecodata.evaluation.spatial_structure import compare_fields

                coordinates = dict(lat=affine.f + (np.arange(truth.shape[0]) + .5) * affine.e,
                                   lon=affine.c + (np.arange(truth.shape[1]) + .5) * affine.a)
                attrs = dict(units=task["unit"])
                reference = xr.DataArray(truth, dims=("lat", "lon"), coords=coordinates, attrs=attrs)
                threshold = (task.get("scoring_request") or {}).get("event_threshold")
                metrics["spatial_structure"] = {
                    label: compare_fields(reference.copy(data=values), reference, threshold=threshold)
                    for label, values in (("candidate", candidate), ("baseline", baselines[0]))
                }
            return group, metrics, failure

        unit = "withheld_spatial_block" if a.times is None else "withheld_time_and_spatial_block"
        report=recipe_trials.audit(len(times) * rows * cols, unit, trial, scope=scope,seed=task.get('window_trial_seed'))
        if graph is not None:report.update(evaluated_graph=graph,graph_execution=traces)
        return report


def grouped_window_product(task, graphs, a, b, affine, times, pairs, template, method, *, api_key, progress, deployment=None):
    """Use the previously reserved dates and the existing reduced-scale evaluator."""
    import pandas as pd
    from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame
    from ecodata.algorithms.group_racing import WindowPrediction
    from ecodata.algorithms.group_optimization import grid_features
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.registered_graph import graph_signature
    from .recommendations import recommend_regime_plan
    registry = platform_registry()
    if a.times is None or len(times) != len(pairs):
        raise ValueError("分组复核需要冻结的候选图和完整的多日期配对网格")
    if task.get("mutation_reservation", {}).get("status") != "RESERVED":
        raise ValueError("当前网格没有与推荐隔离的封存日期")
    reserved = set(pd.to_datetime(task.get("mutation_confirmation_times", ())))
    stamps = pd.DatetimeIndex([a.times[t] for t, _ in times])
    sealed = stamps.isin(reserved)
    days = stamps.normalize()
    if (len(set(days[~sealed])) < 4 or len(set(days[sealed])) < 2 or
            set(days[~sealed]) & set(days[sealed])):
        raise ValueError("需要互不重叠的开发日期与封存日期，不能用同一天的像元代替")
    candidates = {graph_signature(o["graph"]): o["graph"] for o in graphs}
    def predict(t, left, right, needed, frame_affine=affine):
        outputs = {"primary_grid": left, "secondary_grid": right}
        for key, graph in candidates.items():
            if key in needed:
                outputs[key], _ = window_algorithm_graph(
                    registry, graph, task, a, frame_affine, t, left, right, other_grid=b)
        return outputs
    rows, references, dates, seals, pixels = [], [], [], [], []
    support_counts = []
    for index, ((t, _), (left, right)) in enumerate(zip(times, pairs, strict=True)):
        inputs = [reconstruction_grid_input(x, affine, a.crs, method) for x in (left, right)]
        # Deterministic area-spread panel with a random location in every band.
        rng = np.random.default_rng(index)
        size = min(64, left.size)
        positions = rng.integers(np.arange(size)*left.size//size, np.arange(1,size+1)*left.size//size)
        # The conservative round trip can lose edge support. Fix the same
        # comparable cells before considering any candidate prediction.
        selected = (np.isfinite(left.flat[positions]) & np.isfinite(inputs[0].flat[positions])
                    & np.isfinite(inputs[1].flat[positions]))
        positions = positions[selected]
        initial_count = len(positions)
        if initial_count<size:
            # Complete the spatial panel before scoring. Only the finite
            # support mask is eligible for the draw, never error magnitudes.
            available = np.isfinite(left) & np.isfinite(inputs[0]) & np.isfinite(inputs[1])
            available.flat[positions] = False
            pool = np.flatnonzero(available)
            count = min(size-initial_count,len(pool))
            if count:
                edges = np.arange(count+1)*len(pool)//count
                add = pool[rng.integers(edges[:-1],edges[1:])]
                positions = np.sort(np.concatenate((positions,add)))
        support_counts.append(dict(frame=index,drawn=size,initial_comparable=initial_count,
                                   supplemented=len(positions)-initial_count,comparable=len(positions)))
        if not len(positions):
            raise ValueError("缩尺度参考样本不足")
        first, second = inputs
        rows.append(build_observable_pair_frame(first.flat[positions],second.flat[positions],
            extra=grid_features(positions,left.shape,a.times[t],affine)))
        references.extend(left.flat[positions])
        dates.extend([days[index].isoformat()] * len(positions))
        seals.extend([sealed[index]] * len(positions))
        pixels.append(positions)
    sample_features = pd.concat(rows, ignore_index=True)
    frames = np.repeat(np.arange(len(times)), [len(pos) for pos in pixels])

    def evaluate(index, key):
        inputs = [reconstruction_grid_input(x, affine, a.crs, method) for x in pairs[index]]
        result = predict(times[index][0], *inputs, {key})
        return result[key].flat[pixels[index]]

    preds = {"primary_grid": sample_features["source_0"].to_numpy(),
             "secondary_grid": sample_features["source_1"].to_numpy()}
    for key in candidates:
        preds[key] = WindowPrediction(frames, lambda index, k=key: evaluate(index, k))
    from .group_graph_trials import GraphTrials, grid_seeds, grid_family_seeds
    def execute(key, graph):
        candidates[key] = graph
        values = WindowPrediction(frames,lambda index: evaluate(index,key))
        preds[key] = values
        return values,dict(support="aligned_grid",planner="auto_bridge")
    trials = GraphTrials(task["quantity"],task["unit"],2,execute,
        [*candidates.values(),*(grid_family_seeds() if getattr(a,"temporal",None)=="instantaneous" and getattr(a,"support",None) in {"point","grid_estimate"} else grid_seeds())],positive=bool(task.get("nonnegative")),
        api_key=api_key,progress=progress,continuation=task.get("search_after_rejection"),
        context=dict(role="aligned_grids",time_support=getattr(a,"temporal",None)))
    report = recommend_regime_plan(sample_features, preds, references, dates,graph_trials=trials,
        confirmation_mask=np.asarray(seals), fixed_strata=pd.DatetimeIndex(dates).quarter,
        variable=task["quantity"], baseline_id="primary_grid", task_id="windowed_grid_fusion",
        candidate_descriptions={k:[n["algorithm"] for n in g["nodes"]] for k,g in candidates.items()},
        task_goal="在共同网格上恢复原始产品空间结构，评价为缩尺度重建代理误差",
        refine_groups=True, api_key=api_key, progress=progress, review_unit=task["unit"])
    report["reference_basis"] = "reduced_scale_grid_proxy"
    report["candidate_frames"] = {k:len(preds[k].done) for k in candidates}
    report["available_frames"] = len(times)
    report["sample_support"] = support_counts
    report["candidate_graphs"] = dict(candidates)
    if report["verdict"] not in {"DYNAMIC_VALIDATED", "GLOBAL_RETRY_VALIDATED"}:
        return report, None
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, assign_tree_candidates
    tree = RegimeNode(**report["frozen_tree"])
    from ecodata.algorithms.group_optimization import materialize
    mixes = report.get("group_optimization",{}).get("recipes",{})
    counts = {}
    report["assignment_counts"] = counts
    out = template.copy(deep=True)
    if deployment is None:
        deployment = ((t, left, right, affine) for (t,_),(left,right) in zip(times,pairs,strict=True))
    processed = set()
    changed = [False, False]
    for t, left, right, current_affine in deployment:
        index = out.indexes["time"].get_loc(a.times[t])
        if index in processed:
            raise ValueError("重复的分组输出时间")
        processed.add(index)
        valid = np.flatnonzero(np.isfinite(left.ravel()) & np.isfinite(right.ravel()))
        values = np.full(left.size,np.nan)
        counts["outside_joint_support"] = counts.get("outside_joint_support",0)+left.size-len(valid)
        vals = {}
        for start in range(0,len(valid),65536):
            pos = valid[start:start+65536]
            chunk_features = build_observable_pair_frame(left.flat[pos],right.flat[pos],
                extra=grid_features(pos,left.shape,a.times[t],current_affine))
            assigned, _ = assign_tree_candidates(tree, chunk_features)
            needed = set(assigned)-vals.keys()
            parents = {p for k in needed if k in mixes for p in mixes[k]["parents"]}
            vals.update(predict(t,left,right,(needed | parents)-vals.keys(),current_affine))
            materialize(vals,mixes,needed)
            for key in set(assigned):
                selected = pos[assigned == key]
                counts[key] = counts.get(key,0)+len(selected)
                values[selected] = vals[key].flat[selected]
        if not np.isfinite(values[valid]).all() or (task.get("nonnegative") and (values[valid]<0).any()):
            raise ValueError("分组产品未通过共同有效区的完整性或物理检查")
        for i, source in enumerate((left, right)):
            changed[i] |= not np.array_equal(values[valid], source.flat[valid])
        out[task["quantity"]].values[index] = values.reshape(left.shape)
    if len(processed)!=out.sizes["time"]:
        raise ValueError("分组输出未覆盖完整时轴")
    report.update(review_rows=len(sample_features),deployment_frames=len(processed),
                  delivered_family="MULTISOURCE" if all(changed) else "SINGLE_SOURCE")
    out.attrs["evaluation_basis"] = "reduced_scale_grid_proxy"
    out.attrs["group_policy"] = "frozen_before_confirmation"
    if report.get("batch_review",{}).get("status")=="checked":
        from ecodata.algorithms.dynamic_regime_selection import split_honest_blocks, _policy_predictions
        from ecodata.algorithms.group_optimization import Blend
        from ecodata.evaluation import blocked_confirmation
        from .sampled_grid import _summaries
        samples = dict(preds)
        for k,spec in mixes.items():
            x,y = spec["parents"]
            samples[k] = Blend(samples[x],samples[y],spec["weight"])
        masks = split_honest_blocks(np.asarray(dates),confirmation_mask=np.asarray(seals),seed=20261205)
        def summaries(mask):
            predicted,_,_ = _policy_predictions(tree,sample_features,samples,mask)
            scores = []
            for date in np.unique(np.asarray(dates)[mask]):
                use = mask & (np.asarray(dates)==date)
                truth = np.asarray(references)[use]
                baseline = min((preds[k][use] for k in ("primary_grid","secondary_grid")),
                               key=lambda v:np.sum((v-truth)**2))
                metrics,reason = recipe_trials.score(predicted[use],baseline,truth,"reduced_scale_grid_proxy",
                    retained=baseline,request=dict(task.get("scoring_request") or {},
                                                   variable=task["quantity"],unit=task["unit"]))
                if not metrics:
                    raise ValueError(reason)
                scores.append(dict(unit=date,**metrics))
            if np.array_equal(mask, masks["confirmation"]):
                report["confirmation_metrics"] = group_delivery.pooled_metrics(scores)
            return _summaries(scores,task["unit"])
        gate = blocked_confirmation.review(*summaries(masks["honest_validation"]),
            *summaries(masks["confirmation"]),quality_pass=bool(np.isfinite(out[task["quantity"]]).all()),
            risk_limits=task.get("review_risk_limits"))
        gate.update(accuracy_recommended=False,reference_basis="reduced_scale_grid_proxy")
        report["delivery_review"] = gate
    return report, out


def grouped_static_product(task, a, b, affine, left, right, template, method, *, api_key=None, progress=None):
    """Freeze a spatial policy without introducing a synthetic time dimension."""
    from . import spatial_group_policy as routing
    from .group_graph_trials import GraphTrials, grid_seeds, grid_family_seeds
    from ecodata.algorithms.platform_search import platform_registry, BlockedSearchValidation, BlockedReference
    from ecodata.evaluation import blocked_confirmation
    from ecodata.evaluation.quality_gates import ResultQualityGate
    name, unit = task["quantity"],task["unit"]
    registry = platform_registry()
    x,y = np.meshgrid(template.x.values,template.y.values)
    select_ref = task.get("static_selection_reference")
    final_ref = task.get("static_independent_reference")
    measured = select_ref is not None and final_ref is not None
    if min(left.shape)<4 or not np.isfinite(left).all() or not np.isfinite(right).all():
        return dict(status="INCOMPLETE_INPUT_SUPPORT"), None
    def reference(obj):
        v = obj.reference
        if (set(v.dims)!={"lat","lon"} or v.attrs.get("units")!=unit or obj.variable!=name
                or not v.lat.to_index().isin(template.y.values).all()
                or not v.lon.to_index().isin(template.x.values).all()):
            raise ValueError("Static reference must match field, unit and application cells")
        return v.transpose("lat","lon").reindex(lat=template.y.values,lon=template.x.values).values
    if measured:
        if not isinstance(select_ref,BlockedSearchValidation) or not isinstance(final_ref,BlockedReference):
            raise ValueError("Unverified spatial review roles")
        blocked_confirmation.validate_partition_support(select_ref.blocks, final_ref.blocks)
        truth = reference(select_ref)
        selection = np.isfinite(truth)
        inputs = left,right
    else:
        # These same-field reconstruction diagnostics cannot certify accuracy.
        inputs = tuple(reconstruction_grid_input(v,affine,a.crs,method) for v in (left,right))
        truth = left
        selection = routing.spatial_blocks(x,y).reshape(x.shape)%3!=1
    common = np.isfinite(inputs[0]) & np.isfinite(inputs[1])
    if measured and not common.all():
        return dict(status="INCOMPLETE_INPUT_SUPPORT"), None
    selection &= common
    graphs = {}
    def compute(graph,pair):
        result,_ = window_algorithm_graph(registry,graph,task,a,affine,None,*pair,other_grid=b)
        valid = np.isfinite(pair[0]) & np.isfinite(pair[1])
        if not np.isfinite(result[valid]).all() or (task.get("nonnegative") and (result[valid]<0).any()):
            raise ValueError("Invalid static candidate")
        return result
    def trials(index):
        def execute(key,graph):
            outputs = compute(graph,inputs)
            graphs[key] = graph
            return outputs.flat[index],dict(route="window_algorithm_graph")
        seeds = [o["graph"] for o in task.get("recommended_graphs",())]
        return GraphTrials(name,unit,2,execute,[*seeds,*(grid_family_seeds() if getattr(a,"support",None) in {"point","grid_estimate"} else grid_seeds())],positive=bool(task.get("nonnegative")),
            api_key=api_key,progress=progress,continuation=task.get("search_after_rejection"),
        context=dict(role="aligned_grids",time_support="static"))
    fields = dict(primary=inputs[0],secondary=inputs[1])
    policy = routing.fit(*inputs,x,y,truth,selection,fields,base="primary",incumbent="primary",trials=trials)
    policy.update(graphs=graphs,reference_basis="independent_spatial_reference" if measured else
                  "reduced_scale_grid_proxy", accuracy_confirmed=False)
    if policy["status"]!="FROZEN":
        return policy,None
    def deploy(pair):
        cache = dict(primary=pair[0],secondary=pair[1])
        def resolve(key,ix):
            if key not in cache:
                cache[key] = compute(graphs[key],pair)
            return cache[key].flat[ix]
        return routing.deploy(policy,*pair,x,y,pair[0],resolve)
    panel,counts = deploy(inputs)
    if measured:
        test = reference(final_ref)
        held = np.isfinite(test)
        if (selection & held).any():
            raise ValueError("Overlapping spatial reference positions")
    else:
        held, test = common & ~selection,truth
        policy["proxy_support"] = dict(total=int(common.size),comparable=int(common.sum()))
    if not routing.confirm(policy,x,y,test,held,panel,inputs[0],name,unit):
        policy.update(status="GROUP_AUDIT_FAILED")
        return policy,None
    values,counts = deploy((left,right)) if not measured else (panel,counts)
    policy["assignment_counts"] = counts
    if np.array_equal(values,left) or np.array_equal(values,right):
        return dict(policy,status="SINGLE_SOURCE"),None
    out = template.copy(deep=True)
    out[name].values[:] = values
    original = template.copy(deep=True)
    original[name].values[:] = left
    check = ResultQualityGate().validate(original,out,variable=name,semantic_type="continuous",
        nonnegative=bool(task.get("nonnegative")),expected_output_unit=unit)
    if check["status"]=="BLOCK":
        return dict(policy,status="QUALITY_FAILED"),None
    if measured:
        candidate,base = (ds.rename({"y":"lat","x":"lon"}) for ds in (out,original))
        gate = blocked_confirmation.review(select_ref(candidate),select_ref(base),
            final_ref(candidate),final_ref(base),quality_pass=True,risk_limits=task.get("review_risk_limits"))
        residual = values[held] - test[held]
        score = dict(count=len(residual), RMSE=float(np.sqrt(np.mean(residual**2))),
                     MAE=float(np.mean(np.abs(residual))))
        policy.update(delivery_review=gate,accuracy_confirmed=bool(gate["recommended"]),
                      confirmation_metrics=score, delivered_family="MULTISOURCE")
    out.attrs.update(group_policy="frozen_spatial",evaluation_basis=policy["reference_basis"])
    return policy,out


def promote_grouped(task, report, search, model_id):
    return group_delivery.can_deliver(task, report, search, model_id)


def check_grid_memory(window, times):
    """The dense path retains float64 frames while stacking a second copy."""
    import psutil
    minimum = int(window.width) * int(window.height) * len(times) * np.dtype(float).itemsize * 2
    available = psutil.virtual_memory().available
    if minimum > available:
        raise ValueError(f"整网格处理至少需要 {minimum/2**30:.2f} GiB，当前可用 {available/2**30:.2f} GiB。"
                         "未启动全量计算。已有分块执行记录时，可单独复验冻结网格方案。")


def run(scan, task_id, task, folder, model_id, progress, *, regime_key=None):
    import json
    from .pair_processing import artifact

    search = None
    execution = dict(task=task_id, methods=task["recipes"][0], mutation_status="此网格尚无适配的原版变异评分入口")
    with ExitStack() as stack:
        a, b, window, times = pair(stack, scan, task)
        variable = task["quantity"]
        from .gap_comparison import MODEL_IDS
        gap_requested = model_id in MODEL_IDS and task.get("dual_source_gap_recovery")
        from ecodata.algorithms.registered_graph import has_recommender
        graphs=task.get('recommended_graphs',[])
        if graphs:
            alignments={row.get('alignment') for row in graphs}
            if len(alignments)!=1 or next(iter(alignments)) not in ALIGN:
                raise ValueError("冻结推荐图需明确同一合法网格准备方法")
            steps=[next(iter(alignments))]
        else:
            steps, = task["recipes"]
            if has_recommender():steps=[step for step in steps if step!=recipe_trials.BLEND]
        execution['methods']=steps
        method = next(ALIGN[step] for step in steps if step in ALIGN)
        if a.support in {"cell_mean", "flux"} and method != "conservative":
            raise ValueError("单元均值或通量需使用已登记的保守对齐契约")
        continuation = bool(task.get("search_after_rejection") or graphs or has_recommender())
        seeds = (((a.times is None and continuation) or (a.temporal in {"instantaneous", "accumulation"} and len(times) >= 3)) and a.crs == CRS.from_epsg(4326)
                 and (continuation or recipe_trials.BLEND in steps))
        if continuation and (not a.physical_definition or a.physical_definition != b.physical_definition):
            raise ValueError("双源物理定义缺失或冲突，不能冒充同变量融合")
        if continuation and not seeds and not gap_requested:
            raise ValueError("当前网格变异支持EPSG:4326静态栅格，或至少三个真实共同时间的已声明瞬时量/带日区间累计量；未执行被拒方案")
        if a.times is not None:
            if (continuation and group_delivery.supported(model_id) and not gap_requested
                    and task.get("target_format") in (None, "", "NetCDF")):
                from .sampled_grid import try_stream
                product = try_stream(stack, scan, task_id, task, folder, progress, a, b, window, times, method, regime_key)
                if product is not None:
                    return product
            check_grid_memory(window, times)
        gap_inputs = []
        results, shared_times, shared_fields, valid_times, coverage = [], [], [], [], []
        locked = task.get('locked_holdout', {}).get('times')
        search_times = {repr(tuple(time)) for time in locked} if continuation and locked is not None else None
        search_window = Window(*task['locked_holdout']['window']) if search_times is not None else window
        row = int(search_window.row_off-window.row_off)
        col = int(search_window.col_off-window.col_off)
        yslice = slice(row, row+int(search_window.height))
        xslice = slice(col, col+int(search_window.width))
        for time in times:
            left, right, affine = read_pair(a, b, window, time, method)
            # In the desktop evaluate-gain route the gap flag may not be set.
            # Check the native primary before intersecting the two validity masks.
            if (a.times is None and model_id in MODEL_IDS | {"data_only"}
                    and a.crs == CRS.from_epsg(4326)
                    and a.support in {"point", "grid_estimate"}
                    and b.support in {"point", "grid_estimate"}
                    and a.physical_definition and a.physical_definition == b.physical_definition
                    and not np.isfinite(left).all()):
                gap_requested = True
            if gap_requested:
                gap_inputs.append((left, right))
                continue
            support = np.isfinite(left) & np.isfinite(right)
            count = int(support.sum())
            coverage.append(dict(time=str(a.times[time[0]]) if a.times is not None else None,
                                 joint_cells=count, window_cells=support.size, fraction=count / support.size))
            if seeds:
                left, right = np.where(support, left, np.nan), np.where(support, right, np.nan)
            values = left.copy() if continuation else combine(left, right, task, steps, a.temporal)
            results.append(values)
            if seeds and support[yslice, xslice].any() and (search_times is None or repr(tuple(time)) in search_times):
                if a.times is not None:shared_times.append(a.times[time[0]])
                shared_fields.append((left[yslice,xslice], right[yslice,xslice]))
                valid_times.append(time)
        axes = dict(x=affine.c + (np.arange(int(window.width))+.5)*affine.a,
                    y=affine.f + (np.arange(int(window.height))+.5)*affine.e)
        if gap_requested:
            from .wrf_grid_gaps import run as compare_grid_gaps

            coords = dict(lat=axes["y"], lon=axes["x"])
            dims = ("lat", "lon")
            if a.times is not None:
                dims = ("time", *dims)
                coords["time"] = a.times[[i for i, _ in times]]
            inputs = []
            for idx, samples in enumerate(zip(*gap_inputs)):
                src = (a,b)[idx]
                values = samples[0] if a.times is None else np.stack(samples)
                attrs = dict(units=task["unit"], temporal_semantics=src.temporal, physical_variable=variable,
                             spatial_semantics=src.support, physical_definition=src.physical_definition,
                             data_kind="continuous")
                dataset = xr.Dataset({variable:(dims,values,attrs)},coords=coords,attrs=dict(crs=a.crs.to_string()))
                if a.interval is not None:
                    dataset["time_bounds"] = (("time","bounds"),a.interval[[i for i, _ in times]])
                inputs.append(dataset)
            if a.times is None and a.source_id:
                from .wrf_grid_gaps import static_references
                inputs[0].attrs["source_id"] = a.source_id
                task = dict(task, **static_references(scan, task, inputs[0], variable))
            return compare_grid_gaps(scan,task_id,task,inputs,folder,progress,model_id=model_id,
                                    prepared_alignment=dict(method=str(method), source_order=[a.source_index,b.source_index],
                                                            window_origin=[int(window.col_off), int(window.row_off)],
                                                            source_shape=[a.height, a.width],
                                                            native_reversed=[a.native_y_reversed, a.native_x_reversed]))
        if a.times is None:
            dims, values = ("y", "x"), results[0]
        else:
            dims, values = ("time", "y", "x"), np.stack(results)
            axes["time"] = a.times[[i for i, _ in times]]
        ds = xr.Dataset({variable: (dims, values, dict(units=task["unit"], temporal_semantics=a.temporal,
                        physical_variable=variable, spatial_semantics=a.support))}, coords=axes,
                        attrs=dict(crs=a.crs.to_string(), spatial_x="x", spatial_y="y"))
        if a.physical_definition:
            ds[variable].attrs["physical_definition"] = a.physical_definition
        if a.interval is not None:
            ds["time_bounds"] = (("time", "bounds"), a.interval[[i for i, _ in times]])
            ds.time.attrs["bounds"] = "time_bounds"
            ds.time.encoding["units"] = ds.time_bounds.encoding["units"] = "seconds since 1970-01-01"
        minimum = 1 if a.times is None else 3
        execution['joint_grid_coverage'] = coverage
        if continuation and len(shared_fields) < minimum:
            raise ValueError(f"合法网格变异需要至少 {minimum} 个含双源有效格点的时间切片，当前有 {len(shared_fields)} 个")
        if seeds and len(shared_fields) >= minimum:
            template = ds.isel(y=yslice,x=xslice)
            updated, search, decision = mutate(task_id, dict(task,prepared_spatial_support=[a.support,b.support]), template,
                shared_times if a.times is not None else None, shared_fields, folder, model_id, progress)
            scope = dict(x=template.x,y=template.y)
            if a.times is not None:scope['time']=shared_times
            ds[variable].loc[scope] = updated
            execution["mutation_status"] = decision
            if search and a.times is not None:
                from .station_recommendation import READ_ERRORS
                try:
                    execution['station_comparison'] = compare_with_station_holdout(
                        scan,task,a,template,shared_times,shared_fields,search)
                except READ_ERRORS as error:
                    execution['station_comparison'] = dict(status='COMPARISON_FAILED',reason=str(error))
            execution["searched_joint_coverage"] = [
                dict(time=str(stamp),joint_cells=int(np.isfinite(pair[0]).sum()),window_cells=pair[0].size,
                     fraction=float(np.isfinite(pair[0]).mean()))
                for stamp,pair in zip(shared_times if a.times is not None else [None],shared_fields)]
        grouped_file = None
        grouped_details = None
        if a.times is None and seeds and task.get("action","fusion")=="fusion":
            from .wrf_grid_gaps import static_references
            from ecodata.core.exceptions import EcoDataError
            try:
                static_task = dict(task)
                if a.source_id:
                    original = ds.rename({"y":"lat","x":"lon"}).assign_attrs(source_id=a.source_id)
                    static_task.update(static_references(scan,task,original,variable))
                review,grouped = grouped_static_product(static_task,a,b,affine,left,right,ds,method,
                    api_key=regime_key,progress=progress)
                if grouped is not None:
                    if group_delivery.can_deliver(task,review,search,model_id,static=True):
                        delivery = group_delivery.accept(search, review, "aligned-filled-fusion.nc")
                        ds = grouped
                        execution.update(delivery_status=delivery["status"],group_delivery=delivery,
                            mutation_status="静态空间分组通过独立实测复核，已交付冻结组合。")
                    else:
                        grouped_file,grouped_details = artifact(grouped,"grouped-static-candidate.nc",variable)
            except (ValueError,TypeError,KeyError,RuntimeError,OSError,EcoDataError) as exc:
                review = dict(status="UNAVAILABLE",reason=str(exc)[:300])
            execution["group_review"] = review
        if a.times is not None and seeds and len(shared_fields) >= 6 and all(np.isfinite(pair[0]).all() for pair in shared_fields):
            from ecodata.core.exceptions import EcoDataError
            try:
                def all_frames():
                    for pair_time in times:
                        yield pair_time[0], *read_pair(a,b,window,pair_time,method)
                review, grouped = grouped_window_product(task, graphs, a, b, transform(search_window,a.transform),
                    valid_times, shared_fields, ds, method, api_key=regime_key, progress=progress,
                    deployment=all_frames())
                if grouped is not None:
                    if promote_grouped(task,review,search,model_id):
                        delivery = group_delivery.accept(search, review, "aligned-filled-fusion.nc")
                        ds = grouped
                        execution.update(delivery_status=delivery["status"],group_delivery=delivery,
                            mutation_status="分组组合通过缩尺度重建复核，已交付完整分组网格，实测精度未确认。")
                    else:
                        grouped_file, grouped_details = artifact(grouped, "grouped-proxy-fusion.nc", variable)
            except (ValueError, KeyError, OSError, EcoDataError) as exc:
                review = dict(verdict="UNAVAILABLE", reason=str(exc))
            execution["group_review"] = review
        file, details = artifact(ds, "aligned-filled-fusion.nc", variable)
        if execution.get("group_delivery"):
            folder.mkdir(parents=True, exist_ok=True)
            product = folder / file[0]
            product.write_bytes(file[1])
            search["default_product"] = str(product)
    files=[file,('joint-grid-coverage.json',json.dumps({
        'by_time':execution['joint_grid_coverage'],
        'searched':execution.get('searched_joint_coverage',[]),
        'station_comparison':execution.get('station_comparison'),
        'search_coverage':(search or {}).get('search_coverage'),
    },ensure_ascii=False,indent=2).encode('utf8'))]
    artifacts=[details]
    if grouped_file is not None:
        files.append(grouped_file)
        artifacts.append(grouped_details)
    if search and search.get('candidate_trial_available') and search.get('candidate_product'):
        from pathlib import Path
        files.append(('trial-candidate.nc', Path(search['candidate_product']).read_bytes()))
    if search and search.get('multisource_diagnostic_product'):
        from pathlib import Path
        files.append(('multisource-diagnostic.nc',Path(search['multisource_diagnostic_product']).read_bytes()))
    return dict(files=files, source_formats=[scan["rows"][index]["format"] for index, _ in task["fields"]],
                target_format="NetCDF", original_report=[execution], grid_searches={task_id: search} if search else {},
                local=dict(artifacts=artifacts, reason="已执行公共网格变异和最终交付检查。" if continuation else "已执行验收通过的网格对齐、备源补位及融合方案。"))


def compare_with_station_holdout(scan, task, primary, template, times, pairs, search):
    """Compare the frozen multisource candidate and both sources on identical observed points."""
    from . import station_grid
    from .shared_samples import independent_station_rows
    from .station_bulk import eligible_station_rows, reserved_station_keys
    from .station_recommendation import matched_rows, READ_ERRORS

    candidate = search.get('multisource_diagnostic_product')
    if not candidate or not search.get('confirmation_times'):
        return dict(status='UNAVAILABLE', reason='缺少已导出的多源候选或封存确认时刻')
    validation = [row for row in task.get('validation_station_tasks', ())
                  if row['grid_index'] == primary.source_index and row.get('locked_holdout')]
    if not validation:
        return dict(status='UNAVAILABLE', reason='未绑定主网格对应的站点观测留出任务')
    rows = []
    stamp = pd.DatetimeIndex(times)
    confirm = stamp.intersection(pd.to_datetime(search['confirmation_times']))
    for source in validation:
        methods = [m for m in (station_grid.EXACT,station_grid.NEAREST)
                   if any(m in steps for steps in source['recipe_steps'])]
        if not methods:
            continue
        if source['unit'] != task['unit'] or source.get('temporal_semantics','instantaneous') != 'instantaneous':
            continue
        try:
            matched = matched_rows(scan,source)
        except READ_ERRORS:
            continue
        usable = pd.concat([eligible_station_rows(matched[method],method,source) for method in methods])
        usable = usable.loc[usable.grid_time.isin(confirm)].drop_duplicates(['station','grid_time'])
        keys = reserved_station_keys(source,('shared_development_keys','station_screening_keys'))
        usable = independent_station_rows(usable,dict(shared_development_keys=keys))
        columns = ['station','grid_time','observed','grid_lon','grid_lat']
        rows.append(usable[columns])
    if not rows:
        return dict(status='UNAVAILABLE', reason='封存时段没有可核对的站点观测')
    reference = pd.concat(rows,ignore_index=True)
    key = ['station','grid_time']
    conflict = reference.groupby(key)[['observed','grid_lon','grid_lat']].transform('nunique').gt(1).any(axis=1)
    reference = reference.loc[~conflict].drop_duplicates(key)
    t = stamp.get_indexer(reference.grid_time)
    y = pd.Index(template.y.values).get_indexer(reference.grid_lat,method='nearest',tolerance=1e-4)
    x = pd.Index(template.x.values).get_indexer(reference.grid_lon,method='nearest',tolerance=1e-4)
    inside = (x>=0) & (y>=0) & (t>=0)
    t,y,x = t[inside],y[inside],x[inside]
    first,second = (np.stack(source)[t,y,x] for source in zip(*pairs))
    joint = np.isfinite(first) & np.isfinite(second)
    obs = reference.loc[inside,'observed'].to_numpy()[joint]
    if not len(obs):
        return dict(status='UNAVAILABLE',reason='封存站点与双源有效格点没有交集')
    with xr.open_dataset(candidate) as field:
        predicted = field[task['quantity']].sel(time=stamp).transpose('time','lat','lon').values[t,y,x][joint]
    if not np.isfinite(predicted).all():
        return dict(status='INCOMPLETE_CANDIDATE',required=len(obs),predicted=int(np.isfinite(predicted).sum()))
    def errors(values):
        residual = values-obs
        return dict(RMSE=float(np.sqrt(np.mean(residual**2))),MAE=float(np.mean(np.abs(residual))))
    return dict(status='SCORED',basis='sealed_station_observations',used_for_selection=False,
                points=len(obs),station_count=int(reference.loc[inside].iloc[np.flatnonzero(joint)].station.nunique()),
                candidate=errors(predicted),primary=errors(first[joint]),backup=errors(second[joint]))


def mutate(task_id, task, template, times, pairs, folder, model_id, progress):
    from ecodata.algorithms.platform_search import SearchInput, with_recommendations
    from ecodata.core.exceptions import EcoDataError
    from .local_search import pareto_comparison, submit
    from .result_summary import ranked_candidates
    from .service import fusion_evidence
    from ecodata.algorithms.registered_graph import has_recommender
    graphs=task.get('recommended_graphs',[])
    autonomous=bool(graphs or has_recommender())

    variable = task["quantity"]
    inputs = []
    for index, arrays in enumerate(zip(*pairs)):
        names=[variable]+(['time_bounds'] if 'time_bounds' in template else [])
        frame = (template[names] if times is None else template[names].sel(time=times)).rename({"x": "lon", "y": "lat"}).copy(deep=True)
        frame[variable].values[:] = arrays[0] if times is None else np.stack(arrays)
        frame[variable].attrs["data_kind"] = "continuous"
        if task.get('prepared_spatial_support'):
            frame[variable].attrs['spatial_semantics']=task['prepared_spatial_support'][index]
        frame.attrs.update(source_id=f"accepted-source-{index}", spatial_x="lon", spatial_y="lat")
        frame.lat.attrs["units"], frame.lon.attrs["units"] = "degrees_north", "degrees_east"
        inputs.append(SearchInput(f"source-{index}.nc", "primary" if not index else "background",
                                  bytes(frame.to_netcdf(engine="h5netcdf"))))
    request = dict(task="multisource", variable=variable, physical_variable=variable, unit=task["unit"],
                   semantic_type="continuous", temporal_semantics=template[variable].attrs.get("temporal_semantics", "UNKNOWN"), processing_goal="spatial_fusion",
                   initial_algorithms=[recipe_trials.BLEND], observation_crs="EPSG:4326", mutation_control="random",
                   aligned_joint_support=True,continue_proposal_search=True)
    if graphs:
        request['initial_algorithms']=[]
        request['bound_grid_alignment']=graphs[0]['alignment']
        request=with_recommendations(request,graphs)
    else:
        request = with_recommendations(request, [dict(id=task_id, task=task_id, steps=[recipe_trials.BLEND],
                                                     scope=dict(variable=variable))])
    if task.get('search_after_rejection'):
        request.pop('recommended_recipes', None)
        request.pop('recommended_graphs',None)
        request['initial_algorithms'] = []
    if task.get('mutation_reservation'):
        request['recommendation_isolation']=task['mutation_reservation']
        reserved = task.get('mutation_confirmation_times',[])
        if times is not None and not set(pd.to_datetime(reserved)) <= set(pd.to_datetime(times)):
            request['recommendation_isolation'] = dict(status='INSUFFICIENT',reason='Reserved times lack joint source support')
            reserved = []
        request['confirmation_times']=reserved
    if task.get('review_risk_limits'):
        request['review_risk_limits']=task['review_risk_limits']
    path = folder/"spatial-search"
    try:
        result = submit(inputs, request, path, model_id=model_id, progress=progress)
        if result.get("status") != "PASS" or not result.get("product"):
            raise ValueError("原版搜索未提供可用产物")
        if ((task.get("search_after_rejection") or autonomous)
                and not result.get("post_mutation_acceptance", {}).get("recommended")
                and result.get("delivery_status") != "BASELINE_RETAINED"):
            raise ValueError("变异产物未获最终验收，且没有可交付的质量基线")
        with xr.open_dataset(result["product"]) as product:
            aligned = product[variable].rename({"lat": "y", "lon": "x"})
            aligned = (aligned.transpose("y", "x").sel(y=template.y, x=template.x) if times is None else aligned.transpose("time", "y", "x").sel(y=template.y, x=template.x, time=times)).load()
            masks = [np.isfinite(left) & np.isfinite(right) for left, right in pairs]
            support = masks[0] if times is None else np.stack(masks)
            if not np.isfinite(aligned.values[support]).all():
                raise ValueError("寻优产物在预先固定的双源有效格点上缺失")
            aligned = aligned.where(xr.DataArray(support, dims=aligned.dims, coords=aligned.coords))
    except (EcoDataError, OSError, ValueError, RuntimeError, KeyError) as error:
        if task.get("search_after_rejection") or autonomous:
            raise
        return (template[variable] if times is None else template[variable].sel(time=times)), None, "保留验收方案，原版搜索未生成可替换产物："+str(error)
    rankings = ranked_candidates(path, result)
    evidence = dict(candidate_product=result.get("candidate_product"),
                    candidate_trial_available=result.get('candidate_trial_available',False) or result.get("recommendation_review",{}).get("candidate_trial_available",False),
                    best=result.get("delivered_best") or result["best"], selected_graph=result.get("delivered_graph") or result["selected_graph"], evidence=fusion_evidence(result),
                    confirmed_initial=result["confirmed_initial"], rankings=rankings, pareto_comparison=pareto_comparison(rankings))
    evidence.update(delivery_status=result.get('delivery_status'),post_mutation_acceptance=result.get('post_mutation_acceptance'),
                    search_coverage=result.get('search_coverage'),
                    recommendation_validation=result.get('recommendation_validation'),transfer_trace=result.get('transfer_trace'))
    evidence['confirmation_times']=request.get('confirmation_times',[])
    evidence['multisource_diagnostic_product']=next(
        (entry['product'] for entry in result.get('retained_products',())
         if entry['role']=='multisource_candidate' and entry['status']=='QUALITY_VALID'),None)
    if result.get('delivery_status')=='BASELINE_RETAINED':
        evidence['search_selected_graph']=result.get('selected_graph')
        evidence['selected_graph']=result.get('delivered_graph') or {'output':'source:0','nodes':[]}
    if task.get('search_after_rejection') or autonomous:
        return aligned, evidence, ('推荐未过初筛，已用其他合法候选寻优并完成最终检查。' if task.get('search_after_rejection')
                                  else '推荐图已提交公共数值搜索，交付方案由最终关卡决定。')
    if not result.get('post_mutation_acceptance',{}).get('recommended'):
        return (template[variable] if times is None else template[variable].sel(time=times)), evidence, '保留已验收方案；变异增强未通过冻结后独立复检'
    return aligned, evidence, "双源完整时段使用原版变异寻优结果"
