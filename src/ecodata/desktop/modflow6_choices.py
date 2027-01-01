"""Alternate MODFLOW 6 projects use recorded scores and frozen graphs on the same inputs."""
import io
import json
from math import isfinite
from pathlib import Path

import numpy as np
import xarray as xr

from .modflow6_groups import is_grouped, signature as graph_signature
from .modflow6_fusion import FILL, WEIGHT
from .scan import assert_current


def _audit(result):
    data = dict(result["files"]).get("modflow6_fusion.json")
    return json.loads(data) if data else {"fields": []}


def _methods(graph):
    if is_grouped(graph):
        methods = list(dict.fromkeys(_methods(g) for g in graph["graphs"].values()))
        if graph["recipes"]:
            methods.append("局部加权")
        return "空间分组 · " + " / ".join(methods)
    names = {FILL: "辅助源补缺", WEIGHT: "主辅源加权平均"}
    return " → ".join(names.get(n["algorithm"], n["algorithm"]) for n in graph["nodes"])


def _options(row, index):
    scope = row.get("scope", {})
    label = "MODFLOW 6 · " + row["field"]
    if "layer" in scope:
        label += f" · L{scope['layer'] + 1}"
    if "period" in scope:
        label += f" · P{scope['period'] + 1}"
    if not row.get("selection_count") or not row.get("baseline"):
        return []
    scores = row.get("single_source_scores", {})
    control = scores.get("primary", row.get("primary_baseline", row["baseline"]))
    entries = [("primary", None, control, "主源最近邻补缺" if row["original_gaps"] else "保留主源")]
    if "support" in scores:
        entries.append(("support", None, scores["support"], "仅使用辅助源"))
    for trial in row["candidates"]:
        if trial.get("status") == "PASS" and trial.get("resolved"):
            graph = trial["resolved"]
            entries.append((None, graph, trial["scores"], _methods(graph)))
    default = graph_signature(row["selected_graph"]) if row["default"] == "fusion" else "primary"
    options = {}
    proxy = row["basis"] == "masked_primary_recovery"
    for single, graph, score, title in entries:
        signature = single or graph_signature(graph)
        if signature in options or score["points"] != row["selection_count"] or not all(
                isfinite(score[k]) for k in ("rmse", "mae", "block_rmse")):
            continue
        params = {node["id"]: node["parameters"] for node in (graph or {}).get("nodes", [])
                  if node.get("parameters")}
        if is_grouped(graph):
            params = dict(tree=graph["tree"], recipes=graph["recipes"])
        options[signature] = dict(
            phase="modflow6", key=f"mf6:{index}:{signature}", task=label,
            field=row["field"], scope=scope, field_index=index, unit=row["unit"],
            title=title, selected=signature == default, graph=graph, single_source=single,
            source_type="单源" if single else "融合", parameters=params,
            reference_basis="PRIMARY_GRID_RECONSTRUCTION_PROXY" if proxy else row["basis"],
            metrics=dict(RMSE=score["rmse"], MAE=score["mae"], count=score["points"],
                         objective=score["block_rmse"]))
    if default not in options or len(options) < 2:
        return []
    ranked = sorted(options.values(), key=lambda r: (not r["selected"], r["metrics"]["objective"]))
    for rank, choice in enumerate(ranked, 1):
        choice["rank"] = rank
    return ranked


def choices(result):
    return [choice for i, row in enumerate(_audit(result)["fields"]) for choice in _options(row, i)]


def cards(result):
    for option in choices(result):
        proxy = option["reference_basis"] == "PRIMARY_GRID_RECONSTRUCTION_PROXY"
        note = "同批选型位置评分，另存不改变默认工程。"
        yield dict(task=option["task"], title=option["title"], rank=option["rank"],
                   selected=option["selected"], source_type=option["source_type"],
                   selection_label="默认交付", summary_label="默认交付",
                   metrics=option["metrics"], parameters=json.dumps(option["parameters"]) if option["parameters"] else "",
                   proxy=proxy, format_line="MODFLOW 6 · " + option["unit"], reason=note,
                   selection_reason="按分块复核结果交付，以下列出同批选型评分。",
                   selection_reference="主源遮点恢复" if proxy else option["reference_basis"])


class _Replay:
    """Apply only one substitution, retaining the original choices everywhere else."""
    def __init__(self, audit, choice):
        self.bindings = audit["bindings"]
        self.choice = choice
        self.remaining = {(r["field"], json.dumps(r.get("scope"), sort_keys=True)): (i, r)
                          for i, r in enumerate(audit["fields"])}
        if len(self.remaining) != len(audit["fields"]):
            raise ValueError("MODFLOW 6 任务范围重复")

    def for_scope(self, field, scope):
        index, row = self.remaining.pop((field, json.dumps(scope, sort_keys=True)))
        return row, self.choice if index == self.choice["field_index"] else None


def _comparison(result, alternate, choice):
    def read(item):
        raw = dict(item["files"])["prepared_groundwater_grid.nc"]
        return xr.load_dataset(io.BytesIO(raw), decode_times=False, decode_timedelta=False)
    original, updated = read(result), read(alternate)
    field = choice["field"]
    xr.testing.assert_equal(original.drop_vars(field), updated.drop_vars(field))
    left, right = xr.align(original[field], updated[field], join="exact")
    if left.dims != right.dims or left.attrs["units"] != right.attrs["units"]:
        raise ValueError("MODFLOW 6 候选维度或单位不匹配")
    same = (left == right) | (left.isnull() & right.isnull())
    scope = choice["scope"]
    if scope:
        axis = "layer" if "layer" in scope else "period"
        allowed = (original.node_layer == scope[axis] if axis not in left.dims
                   else xr.DataArray(np.arange(left.sizes[axis]) == scope[axis], dims=axis))
        if bool((~same & ~allowed).any()):
            raise ValueError("候选改动超出选定范围")
    count = int((~same).sum())
    if choice["selected"] and count:
        raise ValueError("MODFLOW 6 默认方案回放不一致")
    return dict(same_values=count == 0, changed_cells=count)


def export(scan, result, key, destination, progress):
    """Regenerate and read back a separate project. Never copy solver outputs from a different plan."""
    from . import modflow6
    from .service import export_bundle

    destination = Path(destination).resolve()
    assert_current(scan)
    if destination in {Path(p).resolve() for p, *_ in scan["signature"]}:
        raise ValueError("不能覆盖原始输入或默认工程包")
    candidates = choices(result)
    choice = next((r for r in candidates if r["key"] == key), None)
    if choice is None:
        raise ValueError("所选方案没有真实通过的数值评价记录")
    selected = next(r for r in candidates if r["field_index"] == choice["field_index"] and r["selected"])
    replay = _Replay(_audit(result), choice)
    prepared = modflow6.prepare(scan, progress, replay=replay)
    if replay.remaining:
        raise ValueError("MODFLOW 6 输入文件已变化")
    alternate = modflow6.execute(scan, prepared, progress, solve=result["local"]["native_ready"])
    comparison = _comparison(result, alternate, choice)
    receipt = dict(selection="USER_SELECTED", chosen_key=key, default_key=selected["key"],
                   field=choice["field"], scope=choice["scope"], plan=choice["title"],
                   single_source=choice["single_source"], validation_metrics=choice["metrics"],
                   reference_basis=choice["reference_basis"], selection_performed=False,
                   original_engineering_archive_changed=False, native_model_executed=alternate["local"]["native_ready"],
                   default_product_comparison=comparison)
    for filename, value in (("selection.json", receipt), ("graph.json", choice["graph"] or
                             {"single_source": choice["single_source"], "method": choice["title"]})):
        alternate["files"].append((filename, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode()))
    assert_current(scan)
    export_bundle(alternate, destination)
    return destination
