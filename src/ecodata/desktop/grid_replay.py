"""Repeat a recorded pointwise deployment without substituting it for selection."""
from contextlib import ExitStack
import json
from pathlib import Path

import netCDF4

from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from .grid_resume import checkpoint_root
from .scan import assert_current, local_member


def replay(scan, receipt, folder, progress):
    assert_current(scan)
    graph = receipt.get("graph", {})
    records = graph.get("records", {})
    rows = scan["rows"]
    sources = [r["parameters"]["source"] for r in records.values() if r["operation"] == "source"]
    if (receipt.get("status") != "PASS" or not rows or any(r["format"] != "NetCDF" for r in rows)
            or sorted(sources) != sorted(f"source{i}" for i in range(len(rows)))):
        raise ValueError("需要通过回读的冻结执行记录及匹配的 NetCDF 源文件。")
    with ExitStack() as stack:
        files = [Path(stack.enter_context(local_member(row))) for row in rows]
        datasets = [stack.enter_context(netCDF4.Dataset(str(p))) for p in files]
        if len(files) > 1:
            by_id = {getattr(ds, "source_id", None): path for ds, path in zip(datasets, files)}
            if set(by_id) != set(sources):
                raise ValueError("多源复验要求文件 source_id 与冻结图的输入端口一一对应。")
            by_source = {ds.source_id: ds for ds in datasets}
            files = [by_id[f"source{i}"] for i in range(len(files))]
            datasets = [by_source[f"source{i}"] for i in range(len(files))]
        ref = datasets[0]
        # Legacy receipts only carry shape. Never infer from directory order.
        names = [name for name in ref.variables
                 if ("variable" not in receipt or name == receipt["variable"])
                 and all(name in ds.variables and list(ds[name].shape) == receipt["shape"]
                         and ds[name].dimensions and ds[name].dimensions[0] == "time"
                         for ds in datasets)]
        if len(names) != 1:
            raise ValueError("无法唯一绑定已冻结的时空变量。")
        name = names[0]
        dims = dict(zip(ref[name].dimensions, ref[name].shape))
        for ds in datasets:
            if name not in ds.variables or ds[name].dtype.kind != "f" or not getattr(ds, "crs", None):
                raise ValueError("复验需要相同的浮点变量和明确坐标系。")
            for obj, other, keys in ((ds, ref, ("crs",)), (ds["time"], ref["time"], ("units","calendar")),
                                     (ds[name], ref[name], ("physical_definition","standard_name"))):
                if any(getattr(obj,k,None) != getattr(other,k,None) for k in keys):
                    raise ValueError("复验输入的空间、时间或物理定义不一致。")
            if any(hasattr(ds[name], k) for k in ("scale_factor","add_offset","missing_value","grid_mapping")) or any(
                    hasattr(ds[d],"bounds") for d in dims):
                raise ValueError("当前冻结复验不支持打包变量、额外映射或区间坐标。")
        output = Path(folder) / "reproduced.nc"
        progress("正在按冻结图分块执行并全量回读，不重新选优。")
        output.parent.mkdir(exist_ok=True, parents=True)
        cache = checkpoint_root(ref[name], receipt["block_frames"], output)

        def verify(report):
            assert_current(scan)
            for key in ("sha256_numeric", "values_written", "values_read_back", "finite_values", "shape"):
                if report[key] != receipt[key]:
                    raise ValueError("复验与冻结记录不一致，禁止交付："+key)

        report = stream_frozen_graph(files, name, graph, output, block_frames=receipt["block_frames"],
            model_constraints={"nonnegative": records[graph["key"]]["operation"]=="constraint.series_nonnegative"},
            progress=progress, checkpoint_dir=cache, verify_before_publish=verify)
    report.update(output=output.name, variable=name, replay_verified=True)
    return dict(mode="grid_replay", source_formats=["NetCDF"], target_format="NetCDF",
        files=[("replay.json",json.dumps(report,indent=2).encode())], grid_product=output,
        original_report=[report], search=None, processing_completed=True,
        local=dict(native_ready=False, artifacts=[dict(name=output.name,dimensions=dims,fields=[name])],
                   reason="冻结方案全量复验通过。仅验证执行一致性，未重新选优或验证科学精度。"))
