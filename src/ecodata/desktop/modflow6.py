"""Desktop bridge for the existing single-period MODFLOW 6 GWF scenario."""
import json
from pathlib import PurePosixPath

from ecodata.models import RequirementStore
from ecodata.models.adapters.modflow6_flopy import validate_grid
from ecodata.models.scenario import execute_scenario, recognise_inputs, suggest_roles
from .scan import assert_current, read_selected


def _span(values):
    import numpy as np
    lo, hi = np.nanmin(values), np.nanmax(values)
    return f"{lo:g}" if lo == hi else f"{lo:g} 至 {hi:g}"


def _summary(row):
    result = "融合" if row["default"]=="fusion" else (
        "单源最近邻补缺" if row["original_gaps"] else "保留主源")
    names = {"fusion.series_missing_fallback":"辅助源补缺","fusion.primary_weighted_mean":"主辅源加权平均"}
    steps = " → ".join(names.get(n["algorithm"],n["algorithm"]) for n in row.get("selected_graph",{}).get("nodes",[]))
    if row.get("selected_origin") == "spatial_policy":
        policy = row["spatial_policy"]
        counts = policy.get("assignment_counts",{})
        recipes = policy["group_optimization"]["recipes"]
        def label(key):
            if key in recipes:
                return "分组加权（"+"、".join(label(k) for k in recipes[key]["parents"])+"）"
            if key in {"primary","support","outside_support"}:
                return {"primary":"主源","support":"辅助源","outside_support":"共同覆盖外保留原方案"}[key]
            graph = policy["resolved_graphs"][key]
            return " → ".join(names.get(n["algorithm"],n["algorithm"]) +
                (f"（输入 {n['parameters']['primary_index']+1} 占 {n['parameters']['primary_share']:.1%}）"
                 if n["algorithm"]=="fusion.primary_weighted_mean"
                 and {"primary_index","primary_share"} <= n.get("parameters",{}).keys() else "")
                 for n in graph["nodes"])
        steps = "空间分组 " + "、".join(f"{label(k)} {n} 个单元" for k,n in counts.items() if n) if counts else "空间分组候选"
    check = row["review"]
    line = (f"{row['field']} · {result} · 配对 {row['pairs_before']} → {row['pairs_after']}。"
            f"最优候选 {steps or '无'}。")
    if "confirmation" in row:
        line += (f"空间复核 {row['confirmation_count']} 点，分块 RMSE "
                 f"{row['confirmation_baseline']['block_rmse']:.5g} → "
                 f"{row['confirmation']['block_rmse']:.5g} {row['unit']}。")
    if row["basis"]=="masked_primary_recovery":
        line += "评价主源遮点恢复，未验证实测精度。"
    elif row["basis"]=="synthetic_benchmark":
        line += "合成参考验证。"
    if row.get("provider_error"):
        line += row["provider_error"] + "已转入本地对照。"
    elif row.get("agent"):
        line += f"推荐交互 {len(row['agent']['turns'])} 轮。"
    if row.get("selected_origin") == "spatial_policy":
        line += "按冻结的空间分组规则选择组合。"
    elif "selected_origin" in row:
        line += "候选来自线上提案。" if row["selected_origin"]=="provider" else "候选来自本地算法库。"
    return line + check.get("reason","已通过分块复核。" if check.get("recommended") else "双源未通过复核。")


def prepare(scan, progress, *, provider=None):
    assert_current(scan)
    grids = [r for r in scan["rows"] if r["format"] in {"NetCDF", "HDF5", "HDF5-NetCDF"}]
    if not grids:
        raise ValueError("MODFLOW 6 需要含地下水字段的 NetCDF")
    from .modflow6_advanced import prepare_if_advanced
    advanced = prepare_if_advanced(grids,progress,provider)
    if advanced is not None:
        assert_current(scan)
        return advanced
    if len(grids)>1:
        from .modflow6_sources import bind
        from .modflow6_fusion import fuse
        from ecodata.io.structures import export_structure
        profile = RequirementStore().get("modflow6")
        progress("核对各文件的模型字段、来源、单位和网格中心")
        ds, jobs, bindings = bind(grids,profile)
        reports = []
        from .service import ProviderAccountError, RequestCapacityError
        account_error = None
        def guarded(payload):
            nonlocal account_error
            if account_error:
                raise OSError(account_error)
            try:
                return provider(payload)
            except (ProviderAccountError, RequestCapacityError) as exc:
                account_error = str(exc)
                progress(account_error + " 后续使用本地候选。")
                raise OSError(account_error) from exc
        guarded.supports_group_graphs = getattr(provider,"supports_group_graphs",False) is True
        for key, job in jobs.items():
            values, report = fuse(ds,job,guarded if provider and not account_error else None,progress)
            if account_error:
                report["provider_error"] = account_error
            if report["original_gaps"] and report["default"]=="single" and not report.get("confirmation"):
                raise ValueError(f"{key} 原始缺口缺少可核验的恢复证据，停止生成工程。"+_summary(report))
            ds[key] = values.assign_attrs(modflow_delivery=report["default"])
            reports.append(report)
        validate_grid(ds)
        assert_current(scan)
        name = "assembled_groundwater_grid.nc"
        for key in ("source_id","modflow_role","provenance"):
            ds.attrs.pop(key,None)
        ds.attrs["provenance"]="assembled model inputs; see modflow6_fusion.json"
        inputs = recognise_inputs([(name,export_structure(ds,"NetCDF")[0])])
        audit = dict(bindings=bindings,fields=reports)
        return _prepared(profile,inputs,name,audit)
    row = grids[0]
    name = PurePosixPath(row["name"]).name
    progress("正在检查地下水网格、单位、边界和应力期")
    inputs = recognise_inputs([(name, read_selected(row))])
    profile = RequirementStore().get("modflow6")
    ds = inputs[0].dataset
    fields = profile["preparation_scenario"]["inputs"][0]["fields"]
    rename = {}
    for field in fields:
        key = field["name"]
        matches = [k for k in (key, *field["aliases"]) if k in ds.data_vars]
        if len(matches) != 1:
            raise ValueError(f"{name} 需要唯一的 {key} 字段，匹配到 {matches}")
        actual = matches[0]
        if ds[actual].attrs.get("units") != field["unit"]:
            raise ValueError(f"{actual} 需要明确的单位 {field['unit']}，请先核实或换算")
        if actual != key:
            rename[actual] = key
    arrays, boundary, dx, dy, days, steps = validate_grid(ds.rename(rename))
    return _prepared(profile,inputs,name,None,(arrays,boundary,dx,dy,days,steps))


def _prepared(profile,inputs,name,audit,checked=None):
    arrays, boundary, dx, dy, days, steps = checked or validate_grid(inputs[0].dataset)
    assignments = suggest_roles(profile, inputs)
    if assignments.get("groundwater_grid") != name:
        raise ValueError("地下水网格未通过模型输入匹配，请检查字段与坐标定义")
    ny, nx = arrays["top"].shape
    lines = [f"MODFLOW 6 · 单层稳态地下水流（GWF） · {name}",
             f"{ny} 行 × {nx} 列，格距 {dx:g} × {dy:g} 米，定水头边界 {len(boundary)} 格。",
             f"单应力期 {days:g} 天，{steps} 个时间步。米制投影已核对，计算行序为从北到南。",
             "已核验 6 个字段，以下为输入值范围。",
             "层顶、层底、初始水头、定水头边界（米）  " + "  /  ".join(
                 _span(arrays[k]) for k in ("top", "bottom", "initial_head", "constant_head")),
             "水力传导系数、补给强度（米/天）  " + "  /  ".join(
                 _span(arrays[k]) for k in ("hydraulic_conductivity", "recharge")),
             "由 FloPy 写出并回读输入。默认仅导出，可选本地数值试算。"]
    if audit:
        lines.append(f"已绑定 {len(audit['bindings'])} 个来源字段，{len(audit['fields'])} 项双源任务。")
        lines.extend(_summary(row) for row in audit["fields"])
    return profile, inputs, assignments, audit, lines


def execute(scan, prepared, progress, *, solve=False):
    assert_current(scan)
    from . import modflow6_advanced
    if isinstance(prepared[0],modflow6_advanced.Domain):
        return modflow6_advanced.execute(scan,prepared,progress,solve)
    profile, inputs, assignments, audit, _ = prepared
    progress("正在生成 MODFLOW 6 输入并回读检查")
    result = execute_scenario(profile, inputs, assignments)
    check = result.quality.get("native_format", {})
    if not result.quality["passed"] or not check.get("verified"):
        raise ValueError(check.get("reason") or "地下水输入未通过格式检查")
    manifest = json.loads(result.files["modflow6_manifest.json"])
    names = manifest["files"]
    if "mfsim.nam" not in names or not all(result.files.get(n) for n in names):
        raise ValueError("MODFLOW 6 原生文件不完整")
    assert_current(scan)
    reason = (f"已生成 {len(names)} 个原生输入文件，FloPy 已回读网格、六个字段和边界。"
              "解压后以 mfsim.nam 为入口。平台未执行地下水求解。")
    files = dict(result.files)
    if solve:
        from .modflow6_solver import run_solver
        progress("正在调用本地 MODFLOW 6 并核对末步水头和水量平衡")
        report, outputs = run_solver(files, manifest, result.output)
        assert_current(scan)
        files.update(outputs)
        manifest["validation"].update(official_software_read=True, official_model_run=True)
        manifest["solver"] = report
        reason = (f"已生成 {len(names)} 个原生输入文件。MODFLOW 6 正常结束，末步水头 "
                  f"{report['head_min_m']:.5g} 至 {report['head_max_m']:.5g} 米，定水头边界核对通过，"
                  f"水量收支相对差 {report['abs_budget_discrepancy_percent']:.5g}%。本次未做实测率定。")
    if audit:
        import numpy as np
        for key in result.output.data_vars:
            if key in inputs[0].dataset and not np.allclose(
                    inputs[0].dataset[key].values,result.output[key].values,equal_nan=True,rtol=1e-7,atol=0):
                raise ValueError(f"{key} 最终工程与选中方案不一致")
        files["modflow6_fusion.json"] = json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False).encode()
        manifest["fusion_report"] = "modflow6_fusion.json"
        manifest["fusion_fields"] = [row["field"] for row in audit["fields"] if row["default"]=="fusion"]
        reason += " " + " ".join(_summary(row) for row in audit["fields"])
    files["modflow6_manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    artifact = dict(name="prepared_groundwater_grid.nc", dimensions=dict(result.output.sizes),
                    fields=list(result.output.data_vars))
    formats = "MODFLOW 6 原生文本、NetCDF、JSON" + ("、HDS、CBC、LST" if solve else "")
    return dict(mode="modflow6", files=list(files.items()), search=None,
                source_formats=["NetCDF"], target_format=formats,
                original_report=[manifest], processing_completed=True, failed_tasks=[],
                local=dict(native_ready=solve, reason=reason, artifacts=[artifact]))
