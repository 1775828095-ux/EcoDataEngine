"""Backward graph requirements and local, disjoint development/acceptance windows.

Calendar-window preparation is intentionally limited to CF-dated NetCDF/HDF5
application inputs. Native station/raster protocols retain their own splits.
No values from a reserved window are loaded until the selected graph is fixed.
"""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import ceil, prod

import numpy as np
import xarray as xr

from .holdout_plan import exposures, field_key
from .scan import local_member
from .workflow_resources import needed_resources, protected_metadata, retained_rows

NETCDF = {"NetCDF", "HDF5", "HDF5-NetCDF"}
MAX_CLOCK = 1_000_000
MAX_FIELD_CELLS = 2_000_000
MIN_ACCEPTANCE_DAYS = 5
REFERENCE_ROLES = {"test", "final_test", "holdout", "heldout", "formal", "validation",
                   "independent_validation", "reference", "truth", "validation_reference"}


class SamplePlanError(ValueError):
    """Missing verifiable coverage or resources, not algorithm incompatibility."""


@dataclass(frozen=True)
class Window:
    start: str
    stop: str  # exclusive UTC day
    members: tuple[str, ...] = ()  # exactly frozen/published days; empty means the entire window

    def indices(self, clock, bounds=None):
        days = np.asarray(clock).astype("datetime64[D]")
        start, stop = np.datetime64(self.start), np.datetime64(self.stop)
        keep = (days >= start) & (days < stop)
        if self.members:
            keep &= np.isin(days, np.asarray(self.members, dtype="datetime64[D]"))
        if bounds is not None:
            # A label in the window is not sufficient for a preceding or spanning accumulation.
            keep &= (bounds[:,0] >= start) & (bounds[:,1] <= stop)
        return np.flatnonzero(keep)

    def receipt(self):
        return dict(start_day=self.start, stop_day_exclusive=self.stop)


@dataclass(frozen=True)
class Lock:
    window: Window
    days: tuple[str, ...]
    sources: tuple[tuple[str, str], ...]
    reference: str | None
    signature: str

    def receipt(self):
        return dict(version="calendar-window-v1", id=self.signature, days=len(self.days), **self.window.receipt())


@dataclass(frozen=True)
class Plan:
    requirements: dict
    windows: tuple[Window, ...] = ()
    lock: Lock | None = None
    reason: str = ""
    native_fields: tuple[str, ...] = ()  # Entire bounded clocks used in a native trial.


def requirements(row, registry):
    """Walk backwards only from the requested output and retain per-node roots."""
    graph = row["graph"]
    nodes = {node["id"]: node for node in graph["nodes"]}
    bindings = {source["id"]: source for source in row["field_bindings"]}
    if len(nodes) != len(graph["nodes"]) or nodes.keys() & bindings.keys():
        raise SamplePlanError("算法图存在重复的输入或步骤标识")
    recorded, active, fields = {}, set(), {}
    def walk(key):
        if key in bindings:
            fields.setdefault(key, bindings[key])
            return (key,)
        if key in active or key not in nodes:
            raise SamplePlanError(f"算法图存在循环或未绑定的输入：{key}")
        if key in recorded:
            return recorded[key]["raw_inputs"]
        node = nodes[key]
        active.add(key)
        plugin = registry.get(node["algorithm"])
        item = dict(id=key, algorithm=node["algorithm"], parents=list(node["parents"]),
                    resources=sorted(needed_resources({"nodes":[node]}, registry)), raw_inputs=(),
                    uses_training=plugin.spec.requires_training, requires_observations=plugin.spec.requires_observations)
        recorded[key] = item
        roots = tuple(dict.fromkeys(root for parent in node["parents"] for root in walk(parent)))
        active.remove(key)
        item["raw_inputs"] = roots
        item["min_time_samples"] = int(plugin.spec.input_contract.get("min_time_samples") or 1)
        return roots
    walk(graph["output"])
    if set(recorded) != set(nodes) or not fields:
        raise SamplePlanError("算法图有未通向最终产物的步骤，或没有原始输入")
    minima = dict.fromkeys(fields, 1)
    for node in recorded.values():
        for source in node["raw_inputs"]:
            minima[source] = max(minima[source], node["min_time_samples"])
    return dict(backward=list(recorded.values()), fields=list(fields.values()), minimum=minima,
                resource_bindings=sorted(row.get("resource_bindings", {}).items()))


def _datetime_labels(dataset, data, field_id):
    from .sampling_plan import time_dimension
    axis = time_dimension(data, dataset)
    if axis is None:
        scalar = data.coords.get("time")
        if scalar is not None and scalar.ndim == 0:
            values = np.asarray(scalar.values)
            basis = scalar.attrs.get("time_basis") or data.attrs.get("time_basis") or dataset.attrs.get("time_basis")
            if values.dtype.kind == "M" and not np.isnat(values) and str(basis).strip().upper() == "UTC":
                return None, None  # One verified epoch is a snapshot, not an independent calendar split.
        if scalar is not None or any(str(dim).lower() in {"time", "date", "datetime"} for dim in data.dims):
            raise SamplePlanError(f"{field_id} 的时间坐标未解码，不能证明分区独立")
        return None, None
    if axis not in dataset.coords or dataset[axis].size > MAX_CLOCK:
        raise SamplePlanError(f"{field_id} 的时间索引不可用或超出检查上限")
    values = np.asarray(dataset[axis].values)
    if (values.ndim != 1 or values.dtype.kind != "M" or np.isnat(values).any()
            or not np.all(values[1:] > values[:-1])):
        raise SamplePlanError(f"{field_id} 需要唯一、递增的公历时间坐标")
    return axis, values



def _bounds(dataset, axis, values):
    declared = dataset[axis].attrs.get("bounds") or dataset[axis].encoding.get("bounds")
    name = declared or ("time_bounds" if "time_bounds" in dataset else None)
    if not name:
        return None
    if name not in dataset or dataset[name].ndim != 2 or axis not in dataset[name].dims:
        raise SamplePlanError("时间边界缺失或无法与字段时间轴配对")
    array = np.asarray(dataset[name].transpose(axis, ...).values)
    if (array.shape != (len(values), 2) or array.dtype.kind != "M" or np.isnat(array).any()
            or not np.all((array[:,0] <= values) & (values <= array[:,1]) & (array[:,0] < array[:,1]))):
        raise SamplePlanError("时间窗边界不规范，无法证明样本不重叠")
    return array

def _clock(source, field, field_id, *, reference=False):
    """Only inspect coordinates and split labels; do not read the field values."""
    from .sampling_plan import member_available
    if (source["ref"][1] or source.get("containers")) and not member_available(source):
        raise SamplePlanError(f"{field_id} 的归档成员不能在试跑预算内定位")
    with local_member(source) as path, xr.open_dataset(path, cache=False) as dataset:
        data = dataset[field["name"]]
        if not reference and (protected_metadata(dataset.attrs) or protected_metadata(data.attrs)):
            raise SamplePlanError(f"{field_id} 已保留为独立验收数据")
        axis, values = _datetime_labels(dataset, data, field_id)
        if axis is None:
            return None
        split = dataset.get("split")
        if split is not None and split.ndim != 0 and split.dims != (axis,):
            raise SamplePlanError(f"{field_id} 的样本标记不能按时间安全隔离")
        labels = np.asarray(split.values).astype(str) if split is not None else None
        if reference:
            allowed = np.ones(len(values), bool)
            if labels is not None:
                allowed &= np.isin(np.char.lower(np.char.strip(labels)), ["test", "final_test", "holdout", "heldout", "formal", "validation", "independent_validation"])
        else:
            if labels is not None and not np.all(retained_rows(labels)):
                raise SamplePlanError(f"{field_id} 含原生开发/验收标记，应使用其独立分区入口")
            allowed = np.ones(len(values), bool)
        return dict(axis=axis, labels=values, days=values.astype("datetime64[D]"),
                    bounds=_bounds(dataset, axis, values), allowed=allowed, per_time=prod(data.sizes[dim] for dim in data.dims if dim != axis))


def _exposed(scan, binding, field, clock):
    index = int(binding["field_id"].split(".")[0][1:]) - 1
    covered = set(scan.get("_workflow_development_days", {}).get(binding["field_id"], ()))
    for event in exposures(scan, index, field).values():
        if event.get("basis") != "time_windows" or (event.get("partition") or {}).get("axis") != clock["axis"]:
            raise SamplePlanError(f"{binding['field_id']} 已使用无法定位的样本，不能证明验收独立")
        for item in event.get("windows", ()):
            if item.get("axis") != clock["axis"] or not {"start_index", "stop_index"} <= item.keys():
                raise SamplePlanError(f"{binding['field_id']} 的历史样本范围不明")
            covered.update(map(str, clock["days"][item["start_index"]:item["stop_index"]]))
    return covered


def _reference(scan, row, fields):
    ident = row.get("acceptance_reference")
    if not ident:
        return None
    from .workflow_inputs import _field
    binding = next((item for item in row["field_bindings"] if item["field_id"] == ident), None)
    if not binding or not binding.get("protected") or str(binding.get("role", "")).casefold() not in REFERENCE_ROLES:
        raise SamplePlanError("正式评分字段必须是已声明、受保护的独立观测参考")
    used = {item["field_id"] for item in fields} | set(row.get("resource_bindings", {}).values())
    if ident in used:
        raise SamplePlanError("验收参考不能同时是算法输入或训练资源")
    record, field = _field(scan, binding, allow_protected=True)
    source_path = record["ref"][0]
    for item in row["field_bindings"]:
        if item["field_id"] in used and source_path == _field(scan, item)[0]["ref"][0]:
            raise SamplePlanError("正式评分参考必须独立于算法输入文件")
    if record["format"] not in NETCDF:
        raise SamplePlanError("正式评分目前只支持已声明的 CF 时间参考字段")
    return binding, record, field


def _selected_affine_days(graph, clocks, requirements):
    """For the exact station-calibration route, reserve dates A actually keeps."""
    from ecodata.algorithms.prior_graph_replay import (
        MIN_SELECTED_STATION_AFFINE_DAYS, selected_station_affine_graph,
    )
    if not selected_station_affine_graph(graph):
        return ()
    from pandas import DatetimeIndex, to_datetime

    selector = graph["nodes"][0]
    params = selector.get("parameters", {})
    root = selector["parents"][0] if len(selector["parents"]) == 1 else None
    requested = params.get("timestamps")
    if (root not in clocks or set(params) != {"timestamps"} or not isinstance(requested, (tuple,list))
            or not requested or len(requested) > 366):
        raise SamplePlanError("固定站先期仿射需要原始站点时间轴和明确的 UTC 日选择")
    clock = clocks[root]
    wanted = DatetimeIndex(to_datetime(requested, errors="raise"))
    labels = DatetimeIndex(clock["labels"])
    if (wanted.tz is not None or wanted.hasnans or not wanted.is_unique or not wanted.is_monotonic_increasing
            or not wanted.isin(labels).all() or not np.all(np.diff(wanted.to_numpy()) == np.timedelta64(1, "D"))):
        raise SamplePlanError("固定站先期仿射必须选择原始资料中真实、连续的 UTC 日；不补造日期")
    needed = MIN_SELECTED_STATION_AFFINE_DAYS
    if len(wanted) < 2 * needed:
        raise SamplePlanError(f"固定站先期仿射的开发和独立验收各需要至少 {needed} 个已选 UTC 日")
    requirements["minimum"][root] = max(needed, requirements["minimum"][root])
    return tuple(map(str, wanted.to_numpy(dtype="datetime64[D]")))


def prepare(scan, row, registry, *, locked=None):
    """Create or recheck a plan using only declared roles and coordinate labels."""
    from .workflow_inputs import _field, residual_observation_sources
    from .workflow_station_grid import station_grid_observation_sources
    req = requirements(row, registry)
    source_ids = {item["field_id"] for item in req["fields"]}
    resources = set(row.get("resource_bindings", {}).values())
    def bounded_trial(reason):
        # Native routes read the original clock, not a sub-window. The lock key
        # includes a task ID, so inspect the other tasks' reservations as well.
        fields = source_ids | resources
        for other in scan.get("_workflow_sample_locks", {}).values():
            if other.reference in fields or any(fid in fields for fid, _ in other.sources):
                raise SamplePlanError("原生整段试跑的字段或辅助资源已用于其他任务的锁定验收，不能读取")
        return Plan(req, reason=reason, native_fields=tuple(sorted(fields)))

    if station_grid_observation_sources(row["graph"]):
        if locked or row.get("acceptance_reference"):
            raise SamplePlanError("站点格网应用与评分标签须单独隔离，当前不能用本任务的保留期实测补缺并评分")
        return Plan(req, reason="使用有界的原生站点应用块和独立先期训练资料；此路线不宣称已独立评分")
    # Existing station training views enforce their own native partition.
    if any(item.get("training_view") for item in req["fields"]):
        if locked or row.get("acceptance_reference"):
            raise SamplePlanError("不能把冻结的日历验收改为另一种样本分区")
        return Plan(req, reason="沿用平台原生站点训练分区；不在这里标记通用整链验收")
    if any(item.get("protected") for item in req["fields"]):
        raise SamplePlanError("算法输入不能引用受保护的验收字段")
    source_rows = [(item, *_field(scan, item)) for item in req["fields"]]
    station_ports = residual_observation_sources(row["graph"])
    application_rows = [(item, source, field) for item, source, field in source_rows
                        if item["id"] not in station_ports]
    if any(source["format"] not in NETCDF for _, source, _ in application_rows):
        reserved_fields = {fid for item in scan.get("_workflow_sample_locks", {}).values()
                           for fid,_ in item.sources}
        if locked or row.get("acceptance_reference") or reserved_fields & {i["field_id"] for i,_,_ in source_rows}:
            raise SamplePlanError("锁定后新增的格式不能证明与验收窗口独立")
        return Plan(req, reason="原生表格/栅格入口；未证明通用整链验收分区")
    clocks, seen, reference, ref_clock = {}, set(), _reference(scan, row, req["fields"]), None
    field_ids = {}
    for item, source, field in application_rows:
        clock = _clock(source, field, item["field_id"])
        if clock is None:
            continue
        clocks[item["id"]] = clock
        field_ids[item["id"]] = item["field_id"]
        seen.update(_exposed(scan, item, field, clock))
    from ecodata.algorithms.semantic_interval_residual import public_native as native_interval_residual

    if (scope:=native_interval_residual(row["graph"])) and scope[0] in clocks:
        raw=next(item for item,_,_ in application_rows if item["id"]==scope[0])
        profile=raw.get("field_profile") or {}
        if profile.get("temporal_semantics")=="interval_mean" and profile.get("physical_variable")=="air_temperature":
            reserved={fid for lock in scan.get("_workflow_sample_locks",{}).values() for fid,_ in lock.sources}
            if (locked or reference or seen or reserved & {item["field_id"] for item,_,_ in source_rows}
                    or len(clocks)!=1 or not 4<=len(clocks[scope[0]]["labels"])<=192):
                raise SamplePlanError("原始同 UTC 区间实测只能作为明确应用输入；不替换任何冻结/已用验收分区")
            return bounded_trial("保留真实原时界和独立原站测资料；此次只验证执行，不宣称验收评分")
    from ecodata.algorithms.station_series import public_horizontal_hourly_median

    if (horizontal:=public_horizontal_hourly_median(row["graph"])) and "training_reference" in row.get("resource_bindings",{}):
        reserved={fid for lock in scan.get("_workflow_sample_locks",{}).values() for fid,_ in lock.sources}
        if (locked or reference or seen or reserved & {item["field_id"] for item,_,_ in source_rows}
                or set(clocks)!={horizontal[0]} or not 4<=len(clocks[horizontal[0]]["labels"])<=168):
            raise SamplePlanError("真实原始格和独立先期测站只作有界运行验证，不能绕过锁定验收")
        return bounded_trial("保留真实分阶段地理和完整 UTC 小时，独立先期观测补缺；不宣称正式评分")
    from .workflow_train010 import hourly_shape,fallback_shape
    from ecodata.algorithms.native_extreme_bilinear import public as native_grid_extreme

    from ecodata.algorithms.native_cressman_calendar import PCHIP as HOURLY_PCHIP
    hourly_scope=hourly_shape(row["graph"])
    if hourly_scope and ({"target_grid","training_reference"} if hourly_scope[0]["algorithm"]==HOURLY_PCHIP
                         else {"target_grid","observations"})<=row.get("resource_bindings",{}).keys():
        if locked or reference or len(clocks)!=1 or not 3<=len(next(iter(clocks.values()))["labels"])<=168:
            raise SamplePlanError("有界站点小时估计是独立执行检查，不替换已锁定的正式验收日")
        return bounded_trial("有界的实际原始小时站测和 UTC 时点；不宣称独立验收评分")
    from .workflow_train013 import shape as c13_fit_shape,roles as c13_fit_roles

    if (fit:=c13_fit_shape(row["graph"])) and set(c13_fit_roles(fit[2]))<=set(row.get("resource_bindings",{})):
        native_count=len(next(iter(clocks.values()))["labels"]) if len(clocks)==1 else 0
        if (locked or reference or seen or
                (native_count!=1 if fit[2]=="calibrated" else native_count not in range(28,32))):
            raise SamplePlanError("真实独立站测残差只作整链试跑，不替换已有试跑隔离/正式验收数据")
        return bounded_trial("保留原始匹配 UTC 和独立站测，核验实际数值连接；未评分")
    from ecodata.algorithms import native_cubic_intervals

    if native_cubic_intervals.public(row["graph"]) and "target_grid" in row.get("resource_bindings",{}):
        if locked or reference or len(clocks)!=1 or not 4<=len(next(iter(clocks.values()))["labels"])<=168:
            raise SamplePlanError("有界真实小时立方和时段平均只作执行验证，不更换原来锁定的正式验收资料")
        return bounded_trial("用完整原始 UTC 小时边界核验立方和时段平均；不宣称正式评分")

    from .workflow_metpy_daily import eqm_ordinary as eqm_ordinary_snapshot
    from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE,ORDINARY_TARGET

    if (eqm_ordinary_snapshot(row["graph"])
            and {ORDINARY_RESOURCE,ORDINARY_TARGET,"historical_simulation","training_reference"}
                  <=set(row.get("resource_bindings",{}))):
        if locked or reference:
            raise SamplePlanError("先期订正后的单一实际 UTC 时点只能验证实际链，不作为正式验收样本")
        if len(clocks)!=1 or len(next(iter(clocks.values()))["labels"])!=1:
            raise SamplePlanError("当前核验的 EQM 到 Ordinary 仅限一个有真实 UTC 的原生时点")
        return bounded_trial("已声明的单一原生 UTC 时点和当前独立站测，另有先期训练；不假装有独立验收期")
    from ecodata.algorithms import selected_semantic_idw,native_monthly_minimum,native_clip_cressman
    if native_clip_cressman.public(row["graph"]) and {"observations","target_grid"}<=set(row.get("resource_bindings",{})):
        if locked or reference or len(clocks)!=1 or not 3<=len(next(iter(clocks.values()))["labels"])<=24:
            raise SamplePlanError("真实 PM2.5 现场测量残差只核验特定 UTC，不能替换锁定验收窗口")
        return bounded_trial("有限实际原始时点的模拟裁剪和独立当前站测残差；不宣称正式评分")
    if selected_semantic_idw.public(row["graph"]) and "target_grid" in row.get("resource_bindings",{}):
        if locked or reference or len(clocks)!=1 or not 4<=len(next(iter(clocks.values()))["labels"])<=168:
            raise SamplePlanError("明确选中的真实短时段 IDW 是运行核验，不替换已锁验收窗口")
        return bounded_trial("保留完整原始小时边界，先实际聚合、再选一个明确 UTC 时段，不宣称正式评分")
    if not clocks:
        if locked or reference:
            raise SamplePlanError("当前算法没有可继承的时间验收窗口")
        return Plan(req, reason="无时间轴；未证明通用整链验收分区")

    # Conversely, never reserve for scoring what an earlier full-clock trial
    # already consumed. Shared geometry and prior-only inputs remain reusable.
    native_fields = scan.get("_workflow_native_trial_fields", set())
    if source_ids & native_fields or row.get("acceptance_reference") in native_fields:
        raise SamplePlanError("该字段已在原生整段试跑中使用，不能重新划为独立验收样本")
    chosen_affine_days = _selected_affine_days(row["graph"], clocks, req)
    from ecodata.algorithms import monthly_xclim_station_affine

    monthly_station=monthly_xclim_station_affine.public(row["graph"])
    from .workflow_metpy_daily import pair as native_metpy_pair
    from ecodata.algorithms.native_metpy_daily import STATS as NATIVE_STATION_STATS
    import re

    station_scope=native_metpy_pair(row["graph"])
    from ecodata.algorithms import native_median_extreme,native_range_eqm

    native_controls=bool(station_scope or native_grid_extreme(row["graph"]) or fallback_shape(row["graph"])
        or native_median_extreme.public(row["graph"]) or native_monthly_minimum.public(row["graph"])
        or any(native_range_eqm.public(row["graph"],node) for node in row["graph"]["nodes"]))
    station_fields=set(row.get("resource_bindings",{}).values()) if native_controls else set()
    group_width=None
    if (station_scope and station_scope[1]["algorithm"]==NATIVE_STATION_STATS
            and {"observations","target_grid"}<=set(row.get("resource_bindings",{}))):
        n=station_scope[1]["parameters"].get("target_frequency")
        if station_scope[0]["algorithm"]=="station.metpy_cressman" and n=="MS":
            monthly_station=True
        elif isinstance(n,str) and re.fullmatch(r"[2-9][0-9]*D|1[0-9]+D",n) and int(n[:-1])<=128:
            group_width=int(n[:-1])
        else:
            raise SamplePlanError("已核验的日站点相位统计需明确的有界日组")
    application_days = set.intersection(*(set(map(str, np.unique(c["days"][c["allowed"]]))) for c in clocks.values()))
    if chosen_affine_days:
        application_days.intersection_update(chosen_affine_days)
    common = application_days.copy()
    if reference:
        item, source, field = reference
        ref_clock = _clock(source, field, item["field_id"], reference=True)
        if ref_clock is None or _exposed(scan, item, field, ref_clock):
            raise SamplePlanError("独立评分参考没有未使用的可核验时间")
        common &= set(map(str, np.unique(ref_clock["days"][ref_clock["allowed"]])))
    reference_id = reference[0]["field_id"] if reference else None
    min_days = scan.get("workflow_min_acceptance_days", MIN_ACCEPTANCE_DAYS)
    if isinstance(min_days, bool) or not isinstance(min_days, int) or min_days < MIN_ACCEPTANCE_DAYS:
        raise SamplePlanError(f"整链验收至少需要 {MIN_ACCEPTANCE_DAYS} 个独立 UTC 日")
    identities = tuple(sorted({**{item["field_id"]:item.get("member_token") or "" for item,_,_ in source_rows},
                               **{item["field_id"]:item.get("member_token") or "" for item in row["field_bindings"]
                                  if item["field_id"] in station_fields}}.items()))
    if locked and station_fields and dict(locked.sources)!=dict(identities):
        raise SamplePlanError("日站点工作流冻结后的原始站网/先期资料/几何不能替换")
    if locked and monthly_station:
        old_blocks=monthly_xclim_station_affine.month_blocks(locked.days)
        if len(old_blocks)<2 or tuple(day for block in old_blocks for day in block)!=locked.days:
            raise SamplePlanError("不能用不完整的已锁窗口重建月样本；保留旧窗口，新的月图要独立验收")
    if locked and group_width and len(locked.days)%group_width:
        raise SamplePlanError("日站点统计的新分组不能覆盖原先冻结的完整 UTC 日组")
    if locked:
        if locked.reference != reference_id or not set(locked.days) <= common - seen:
            raise SamplePlanError("新版算法无法覆盖已锁定的验收样本；没有换样")
        old = dict(locked.sources)
        if any(fid in old and old[fid] != ver for fid, ver in identities):
            raise SamplePlanError("锁定后原始文件版本有变化")
        held = locked.window
        lock = locked
    else:
        eligible = sorted(day for day in common - seen if not seen or day > max(seen))
        if len(eligible) < min_days:
            raise SamplePlanError(f"共同、未使用的验收日只有 {len(eligible)} 天，需要至少 {min_days} 天")
        end = str(np.datetime64(eligible[-1]) + np.timedelta64(1, "D"))
        def count(root, start, stop):
            clock = clocks[root]
            days = clock["days"]
            if chosen_affine_days:
                return len(Window(start, stop, chosen_affine_days).indices(clock["labels"], clock["bounds"]))
            if clock["bounds"] is not None:
                return len(Window(start, stop).indices(clock["labels"], clock["bounds"]))
            return int(np.searchsorted(days, np.datetime64(stop)) - np.searchsorted(days, np.datetime64(start)))
        def long_enough(size):
            return all(count(root, eligible[-size], end) >= n
                       for root,n in req["minimum"].items() if root in clocks)
        if not long_enough(len(eligible)):
            raise SamplePlanError("共同验收窗口缺少算法要求的时间样本")
        low, high = min_days, len(eligible)
        while low < high:
            mid = (low + high) // 2
            if long_enough(mid):
                high = mid
            else:
                low = mid + 1
        second_development_day = sorted(application_days)[1] if len(application_days) > 1 else None
        max_with_development = sum(day > second_development_day for day in eligible) if second_development_day else 0
        selected = None
        sizes=(max(low,min(max_with_development,ceil(len(application_days)/5))),low)
        if group_width:
            sizes=tuple(dict.fromkeys(ceil(size/group_width)*group_width for size in sizes))
        if monthly_station:
            months=monthly_xclim_station_affine.month_blocks(eligible)
            sizes=(tuple(len(eligible)-eligible.index(block[0]) for block in reversed(months[:-1]))
                   if months and months[-1][-1]==eligible[-1] else ())
        for size in sizes:
            if monthly_station:
                group=eligible[-size:]
                ms=monthly_xclim_station_affine.month_blocks(group)
                month_days=[d for m in ms for d in m]
                if len(ms)<2 or month_days!=group or len(group)<low or size>max_with_development:
                    continue
            if group_width and (size>max_with_development or size>len(eligible)):
                continue
            tail = Window(eligible[-size], end)
            if group_width and any(count(root,tail.start,tail.stop)!=size for root in clocks):
                continue
            if all(count(root, tail.start, tail.stop) * c["per_time"] <= MAX_FIELD_CELLS for root,c in clocks.items()):
                selected = (tail, eligible[-size:])
                break
        if selected is None:
            raise SamplePlanError("共同验收窗口超出网格试跑内存预算")
        held, held_days = selected
        held = replace(held, members=tuple(held_days))
        digest = sha256(json.dumps([row["task"], identities, held_days, reference_id], ensure_ascii=False).encode()).hexdigest()
        lock = Lock(held, tuple(held_days), identities, reference_id, digest)

    if ref_clock is not None:
        ref_count = len(held.indices(ref_clock["labels"], ref_clock["bounds"]))
        if ref_count * ref_clock["per_time"] > MAX_FIELD_CELLS:
            raise SamplePlanError("独立参考验收窗口超出内存预算；请预先声明有界范围")
    for root,clock in clocks.items():
        count = len(held.indices(clock["labels"], clock["bounds"]))
        if count < req["minimum"][root] or count * clock["per_time"] > MAX_FIELD_CELLS:
            raise SamplePlanError(f"{field_ids[root]} 不满足已锁验收窗口的算法长度或内存约束")
    # Respect other workflow reservations on the same original field.
    other_locks = scan.get("_workflow_sample_locks", {})
    reserved = [item.window.start for item in other_locks.values()
                if item.signature != lock.signature and set(dict(item.sources)) & set(dict(identities))]
    stop = min([held.start, *reserved])
    early_common = sorted(day for day in application_days if day < stop)
    if len(early_common) < 2:
        raise SamplePlanError("验收窗口之前没有至少两个共同开发日")
    first = max(str(c["days"][0]) for c in clocks.values())
    # Expand only into development dates, keeping native coordinates and a deterministic bound.
    windows = []
    sizes={min(limit,len(early_common)) for limit in (8,32,128,512,len(early_common))}
    if group_width:
        sizes={size//group_width*group_width for size in sizes if size>=group_width}
    if monthly_station:
        months=monthly_xclim_station_affine.month_blocks(early_common)
        sizes={early_common.index(b[-1])+1 for b in months[1:]}
    for size in sorted(sizes):
        if monthly_station:
            group=early_common[:size]
            if [d for m in monthly_xclim_station_affine.month_blocks(group) for d in m]!=group:
                continue
        start = max(first, early_common[0])
        end = min(stop, str(np.datetime64(early_common[size - 1]) + np.timedelta64(1, "D")))
        window = Window(start, end, chosen_affine_days)
        counts = {root:len(window.indices(c["labels"], c["bounds"])) for root,c in clocks.items()}
        if any(n < req["minimum"][root] or n * clocks[root]["per_time"] > MAX_FIELD_CELLS
               or (group_width and n!=size) for root,n in counts.items()):
            continue
        if window not in windows:
            windows.append(window)
    if not windows:
        raise SamplePlanError("没有满足整链输入要求、且在试跑内存预算内的共同开发窗口")
    return Plan(req, tuple(windows), lock)


def mark_development(scan, plan, window):
    for binding in plan.requirements["fields"]:
        # Log a whole calendar interval rather than the numerical values opened within it.
        day = np.datetime64(window.start)
        stop = np.datetime64(window.stop)
        scan.setdefault("_workflow_development_days", {}).setdefault(binding["field_id"], set()).update(
            map(str, np.arange(day, stop, np.timedelta64(1, "D"))))


def read_window(row, field, stack: ExitStack, window, *, reference=False):
    from .workflow_inputs import _subset
    dataset = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))
    data = dataset[field["name"]]
    axis, values = _datetime_labels(dataset, data, field["name"])
    if axis is None:
        if data.size > MAX_FIELD_CELLS:
            raise SamplePlanError("静态资源超过试跑内存预算")
        return _subset(dataset, field, {}).load()
    bounds = _bounds(dataset, axis, values)
    indices = window.indices(values, bounds)
    if not len(indices) or len(indices) * prod(data.sizes[d] for d in data.dims if d != axis) > MAX_FIELD_CELLS:
        raise SamplePlanError(f"{field['name']} 在分区内没有数据或超出试跑内存预算")
    take = slice(int(indices[0]), int(indices[-1]) + 1) if np.all(np.diff(indices) == 1) else indices
    tile = {axis:take}
    if reference:
        part = data.isel(tile)
        split = dataset.get("split")
        if split is not None and split.dims == (axis,):
            values = np.asarray(split.isel(tile).values).astype(str)
            keep = np.flatnonzero(np.isin(np.char.lower(np.char.strip(values)),
                ["test", "final_test", "holdout", "heldout", "formal", "validation", "independent_validation"]))
            part = part.isel({axis:keep})
        return part.load()
    return _subset(dataset, field, tile).load()


def _same_timed_station_depth(actual, predicted, observed_dataset, product, resource):
    """Only accept the application's actual surveyed support, without relabeling a prediction."""
    from pyproj import CRS
    from ecodata.algorithms.prior_graph_replay import _bounds as verified_bounds
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    sid = resource["verified_station_id"]
    loc = ("lat", "lon")
    if (actual.dims != ("time",) or predicted.dims != ("time",)
            or any(axis not in predicted.coords or axis not in actual.coords
                   or predicted[axis].dims or actual[axis].dims
                   or not np.isfinite(predicted[axis].item()) or not np.isfinite(actual[axis].item())
                   or not np.isclose(predicted[axis].item(), actual[axis].item(), atol=1e-8, rtol=0)
                   for axis in loc)
            or any(dataset.attrs.get(key) != sid for dataset in (observed_dataset, product)
                   for key in ("station_id", "entity_id") if key in dataset.attrs)
            or any(not (dataset.attrs.get("station_id") or dataset.attrs.get("entity_id"))
                   for dataset in (observed_dataset,product))
            or any(not ds.attrs.get("crs") for ds in (observed_dataset,product))
            or observed_dataset.attrs.get("ecodata_resource_provenance") != "measured"
            or observed_dataset.attrs.get("source_id") in (
                None, "", resource.get("historical_source_id"), resource.get("observed_source_id"))
            or not CRS.from_user_input(observed_dataset.attrs["crs"]).equals(CRS.from_user_input(product.attrs["crs"]))):
        raise SamplePlanError("独立雨量验收必须来自同一真实站点、坐标和 CRS")
    if any(field.attrs.get("physical_variable") != "precipitation_amount"
            or field.attrs.get("temporal_semantics") != "accumulation" or field.attrs.get("units") != "mm"
            for field in (actual,predicted)):
        raise SamplePlanError("固定站验收必须相同比较真实的 UTC 日累计降水毫米值")
    obs, sim = (observed_dataset.sel(time=actual.time.values), product.sel(time=predicted.time.values))
    if not (_utc_declared(obs,obs[actual.name]) and _utc_declared(sim,sim[predicted.name])):
        raise SamplePlanError("固定站验收需要两个明确一致的 UTC 时间声明")
    b0,b1=verified_bounds(obs,actual.name),verified_bounds(sim,predicted.name)
    if (b0 is None or b1 is None or not np.array_equal(b0,b1)
            or not np.all(np.diff(b0,axis=1)==np.timedelta64(1,"D"))):
        raise SamplePlanError("固定站验收实际 UTC 每日累计区间不相同")


def score(scan, row, lock, product, *, resources=None):
    """Read reference values only after the frozen graph has returned its result."""
    if not lock.reference:
        return dict(status="not_scored", reason="没有绑定独立实测参考；验收窗口只检验整链能否运行")
    reference = _reference(scan, row, requirements_fields(row))
    proof = (resources or {}).get("prior_graph_replay", {})
    geometry_proof = proof.get("verified_native_spatial_quantile") or {}
    with ExitStack() as stack:
        _, source, field = reference
        data = None
        if geometry_proof.get("held_reference_policy")=="exact_measured_target_areas":
            from ecodata.algorithms.spatial_quantile_prior import require_held_area_measurement_origin

            data = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(source)), cache=False))
            try:
                require_held_area_measurement_origin(data,field["name"],product,proof)
            except ValueError as exc:
                raise SamplePlanError(str(exc)) from exc
        actual = read_window(source, field, stack, lock.window, reference=True)
        predicted = product[row["scope"]["variable"]]
        held = np.asarray(lock.days, dtype="datetime64[D]")
        if any("time" not in item.coords or item.time.dims != ("time",)
               or item.time.dtype.kind != "M" for item in (predicted, actual)):
            raise SamplePlanError("正式评分需要标明 UTC 时间坐标的产物及独立参考")
        predicted = predicted.isel(time=np.flatnonzero(np.isin(predicted.time.values.astype("datetime64[D]"), held)))
        actual = actual.isel(time=np.flatnonzero(np.isin(actual.time.values.astype("datetime64[D]"), held)))
        scoped_station_pair=(predicted.attrs.get("spatial_semantics")=="point_estimate"
                             and actual.attrs.get("spatial_semantics")=="point"
                             and proof.get("status")=="REFITTED_ON_REPLAYED_HISTORY"
                             and proof.get("verified_station_id") and proof.get("replayed_both_independent_inputs")
                             and proof.get("used_application_values_for_fitting") is False
                             and (proof.get("native_interval_hours"),proof.get("product_interval_hours"))==(12,24)
                             and ((proof.get("operations") in (["temporal.semantic"], ["temporal.semantic_resample"])
                                   and product.attrs.get("calibration_signature")=="prior_series_ratio")
                                  or (proof.get("operations") in (["temporal.semantic"], ["temporal.semantic_resample"])
                                      and bool(proof.get("complete_earlier_utc_calendar_years"))
                                      and product.attrs.get("calibration_signature")=="prior_series_monthly_ratio")
                                  or (proof.get("operations") in (["temporal.semantic"], ["temporal.semantic_resample"])
                                      and proof.get("verified_wet_day_affine") is True
                                      and product.attrs.get("calibration_signature")=="prior_series_affine")))
        if scoped_station_pair:
            ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(source)), cache=False))
            _same_timed_station_depth(actual,predicted,ds,product,proof)
        scoped_centre_pair=(predicted.attrs.get("spatial_semantics")=="grid_estimate"
                            and actual.attrs.get("spatial_semantics")=="point"
                            and proof.get("status")=="REFITTED_ON_REPLAYED_HISTORY"
                            and proof.get("operations")==["bridge.points_to_grid"]
                            and proof.get("verified_independent_centre_measurements") is True
                            and proof.get("used_application_values_for_fitting") is False
                            and ((proof.get("affine_scope")=="single_pooled_fit_on_verified_matching_centre_estimates_and_measurements"
                                  and product.attrs.get("calibration_signature")=="prior_series_affine")
                                 or (proof.get("verified_centre_calibration") in {"bias.xsdba_eqm","bias.xsdba_dqm"}
                                     and product.attrs.get("bias_adjustment_applied")==proof.get("verified_centre_calibration"))))
        if scoped_centre_pair:
            from ecodata.algorithms.raster_reconstruction_task import _utc_declared

            ds = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(source)), cache=False))
            # Coordinates/times and CRS still have to match exactly below.
            if (ds.attrs.get("ecodata_resource_provenance")!="measured"
                    or ds.attrs.get("source_id") in (None,"",proof.get("observed_source_id"),proof.get("historical_source_id"))
                    or any(f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
                           or f.attrs.get("temporal_semantics")!="instantaneous"
                           or f.dims!=("time","lat","lon")
                           or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
                           or not np.array_equal(f.time.values,f.time.values.astype("datetime64[h]"))
                           for f in (predicted,actual))
                    or any("time_bounds" in d for d in (ds,product))
                    or not (_utc_declared(ds,actual) and _utc_declared(product,predicted))):
                raise SamplePlanError("格点验收必须比较独立实测的同一实际 UTC 整时温度，不得冒用训练源或其他观测口径")
        scoped_daily_centre_pair = False
        if geometry_proof.get("held_reference_policy"):
            from ecodata.algorithms.spatial_quantile_prior import checked_held_support

            if data is None:
                data = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(source)), cache=False))
            try:
                scoped_daily_centre_pair = checked_held_support(actual,predicted,data,product,proof,geometry_proof)
            except ValueError as exc:
                raise SamplePlanError(str(exc)) from exc
        for name in ("physical_variable", "spatial_semantics", "temporal_semantics"):
            if name=="spatial_semantics" and (scoped_station_pair or scoped_centre_pair or scoped_daily_centre_pair):
                continue
            if not predicted.attrs.get(name) or predicted.attrs.get(name) != actual.attrs.get(name):
                raise SamplePlanError(f"验收产物和独立观测的 {name} 不一致")
        expected_crs = predicted.attrs.get("crs") or product.attrs.get("crs")
        if predicted.ndim > 1:
            dataset = stack.enter_context(xr.open_dataset(stack.enter_context(local_member(source)), cache=False))
            actual_crs = actual.attrs.get("crs") or dataset.attrs.get("crs")
            if not expected_crs or not actual_crs:
                raise SamplePlanError("验收网格必须声明坐标参考系")
            from pyproj import CRS
            if CRS.from_user_input(expected_crs) != CRS.from_user_input(actual_crs):
                raise SamplePlanError("验收产物和独立观测网格的坐标参考系不一致")
        if set(predicted.dims) != set(actual.dims):
            raise SamplePlanError("验收产物和独立观测的维度不一致")
        try:
            predicted, actual = xr.align(predicted, actual.transpose(*predicted.dims), join="exact")
        except ValueError as error:
            raise SamplePlanError("验收产物与独立观测未在同一批时间和网格上配对") from error
        from ecodata.engines.units import UnitEngine
        if not predicted.attrs.get("units") or not actual.attrs.get("units"):
            raise SamplePlanError("验收产物和独立观测必须有单位")
        factor, offset = UnitEngine().affine(predicted.attrs["units"], actual.attrs["units"])
        truth = np.asarray(actual, dtype=float)
        pred = np.asarray(predicted, dtype=float) * factor + offset
        if not np.isfinite(truth).all() or not np.isfinite(pred).all():
            raise SamplePlanError("正式评分不允许静默剔除缺测或失败样本")
        if "time" not in actual.coords or not set(lock.days) <= set(map(str, actual.time.values.astype("datetime64[D]"))):
            raise SamplePlanError("产物没有覆盖全部锁定验收日")
        with np.errstate(over="raise", invalid="raise"):
            delta = pred - truth
            return dict(status="scored", pairs=delta.size, distinct_utc_days=len(lock.days), unit=actual.attrs["units"],
                        rmse=float(np.sqrt(np.mean(delta**2))), mae=float(np.mean(np.abs(delta))), bias=float(np.mean(delta)))


def requirements_fields(row):
    used = {parent for node in row["graph"]["nodes"] for parent in node["parents"]}
    return [field for field in row["field_bindings"] if field["id"] in used]
