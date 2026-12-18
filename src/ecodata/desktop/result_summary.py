"""Readable desktop report for completed local searches."""
import json
from math import isfinite
from pathlib import Path

from .output_review import FAMILY_NAMES, collect_steps, plan_name


def seed_usage(folder, search):
    """Separate locally scored recommendations from actual mutations of them."""
    receipts=search.get('recommendation_validation',[])
    if not receipts:
        return None
    passed=[row for row in receipts if row.get('status')=='PASS' and row.get('metrics')]
    parents={key for row in passed for key in row.get('keys',[])}
    path=folder/'transitions.json'
    transitions=json.loads(path.read_text(encoding='utf8')) if path.is_file() else None
    return dict(recommended=len(receipts),scored=len(passed),mutations=None if transitions is None else
        sum(row.get('actual_execution') is True and row.get('parent') in parents for row in transitions))


def nonspatial_winner(search, graphs):
    """Read the deployed graph and the backend's own score, without reranking."""
    best=search.get('delivered_best') or search.get('best') or {}
    if search.get('service')!='PlatformSearch/PortraitMutation' or not search.get('product') or best.get('key') not in graphs:
        return None
    seen=set()
    steps=[]

    def visit(key):
        if key in seen or key not in graphs:
            return
        seen.add(key)
        node=graphs[key]
        for parent in node.get('parents',[]):
            visit(parent)
        if node['operation']!='source':
            steps.append(node['operation'])

    visit(best['key'])
    return dict(steps=steps,metrics=best.get('metrics') or {},
        recommendation_review=search.get('recommendation_review'),delivery_status=search.get('delivery_status'),
        mutation_executed=bool(search.get('mutation_new_executions')),
        validation_best_delivered=search.get('final_validation_best_delivered'))


def scored_metrics(score):
    return bool(score.get("count") or score.get("denominator")) and all(
        isinstance(score.get(name), (int, float)) and isfinite(score[name]) for name in ("RMSE", "MAE"))


def station_method(best, *, paired=False):
    trace = best.get("trace") or ()
    steps = list(dict.fromkeys(node["operation"] for node in trace
                               if node.get("operation") and node["operation"] != "source"
                               and not node["operation"].startswith("resource.")))
    family = best.get("source_family")
    if not family and paired and trace:
        inputs = [node for node in trace if node.get("operation") == "source"]
        resources = [node for node in trace if (node.get("operation") or "").startswith("resource.")]
        has_observations = any(
            node["operation"] in {"resource.state", "resource.conditioning_observations"}
            or node.get("parameters", {}).get("resource") == "training_reference" for node in resources)
        if len(inputs) > 1 or (inputs and has_observations):
            family = "MULTISOURCE"
        elif len(inputs) == 1 and not resources:
            family = "SINGLE_SOURCE"
    if not steps and best.get("key") == "s0":
        family = "SINGLE_SOURCE"
        steps = ["spatial.source"]
    return steps, family


def candidate_options(result):
    """List scored candidates with a saved path for deploying the exact graph."""
    from .output_review import search_alignment, searches
    options = []
    def add_default(task, delivery, product):
        from .output_review import delivery_card
        if product and Path(product).is_file() and scored_metrics(delivery["metrics"]):
            card = delivery_card(task,delivery,"NetCDF")
            options.append(dict(task=task, key="regime.dynamic_partition", rank=1, phase="grouped",
                metrics=card["metrics"], steps=card["steps"], title=card["title"],
                source_type=card["source_type"], parameters={}, selected=True, trial=False,
                reference_basis=delivery["basis"], product=product, default_product=product,
                trace=card["steps"]))
    for task, search in searches(result).items():
        if delivery := search.get("group_delivery"):
            add_default(task, delivery, search.get("default_product"))
        if not search.get("search_folder"):
            continue
        folder = Path(search["search_folder"])
        if not all((folder / name).is_file() for name in
                   ("candidate_results.json", "request.json", "summary.json", "graphs.json", "product.nc")):
            continue
        if not (folder / "replay_inputs" / "index.json").is_file() and not (folder.parent / "inputs").is_dir():
            continue
        alignment = search_alignment(result, search)
        for row in search.get("rankings", ()):
            score = row["metrics"]
            if not row.get("exportable") or not scored_metrics(score):
                continue
            steps = [*alignment, *(row.get("steps") or [row["algorithm"]])]
            options.append(dict(task=task, search_folder=str(folder), key=row["key"],
                rank=row["rank"], metrics=score, steps=steps, title=plan_name(steps, row["family"]),
                source_type=FAMILY_NAMES.get(row["family"], "来源待核验"), parameters=row.get("parameters", {}),
                selected=row["selected"], phase=row["phase"],
                comparison_product=search.get("default_product"),
                reference_basis=search.get("evidence", {}).get("reference_basis", "UNKNOWN")))
    for group in result.get("original_report", ()):
        if not isinstance(group, dict) or not isinstance(group.get("report"), list):
            continue
        for detail in group["report"]:
            run = detail.get("mutation_search") or {}
            best = run.get("best") or {}
            default = run.get("product")
            if delivery := run.get("group_delivery"):
                add_default(f"{group['task']} · 站点 {run['station']}",delivery,default)
            chosen = run.get("candidate_product") or (None if run.get("group_delivery") else default)
            review = run.get("recommendation_review") or {}
            if (not default or not chosen or not Path(chosen).is_file() or not Path(default).is_file()
                    or not scored_metrics(best.get("metrics") or {})
                    or (best.get("quality") or {}).get("status") != "PASS"
                    or not scored_metrics(run.get("independent_evaluation") or {})
                    or not review.get("recommended") and review.get("status") != "TRIAL_AVAILABLE"):
                continue
            score = dict(best["metrics"])
            score["count"] = score.get("count") or score["denominator"]
            steps, family = station_method(best, paired=bool(run.get("paired_protocol")))
            if not steps:
                continue
            options.append(dict(task=f"{group['task']} · 站点 {run['station']}", key=best["key"],
                rank=1, metrics=score, steps=steps, title=plan_name(steps, family),
                source_type=FAMILY_NAMES.get(family, "来源待核验"), parameters={},
                selected=default == chosen, phase="station", reference_basis="HELD_STATION_OBSERVATIONS",
                product=chosen, default_product=default, trace=best.get("trace", []),
                trial=not review.get("recommended")))
    return options


def write_candidate_archive(product, report, graph, destination):
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile, ZIP_DEFLATED

    with NamedTemporaryFile(dir=destination.parent, suffix=".zip", delete=False) as stream:
        stage = Path(stream.name)
    try:
        with ZipFile(stage, "w", ZIP_DEFLATED) as archive:
            archive.write(product, "selected-product.nc")
            archive.writestr("selection.json", json.dumps(report, ensure_ascii=False, indent=2, default=str))
            archive.writestr("graph.json", json.dumps(graph, ensure_ascii=False, indent=2, default=str))
        with ZipFile(stage) as archive:
            if archive.testzip():
                raise ValueError("所选产品 ZIP 回读失败")
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
    return destination


def export_station_candidate(row, destination):
    import numpy as np
    import xarray as xr

    chosen = Path(row["product"]).resolve(strict=True)
    default = Path(row["default_product"]).resolve(strict=True)
    destination = Path(destination).resolve()
    if destination in {chosen, default}:
        raise ValueError("不能覆盖已验证产物")
    with xr.open_dataset(chosen) as product, xr.open_dataset(default) as background:
        product, background = xr.align(product, background, join="exact")
        fields = [name for name in product.data_vars if name in background.data_vars
                  and np.issubdtype(product[name].dtype, np.number)
                  and name not in product.coords and name not in background.coords]
        if not fields:
            raise ValueError("所选方案没有可回读的预测字段")
        same = all(np.array_equal(product[name].values, background[name].values, equal_nan=True) for name in fields)
    report = dict(selection="USER_SELECTED", chosen_key=row["key"], validation_metrics=row["metrics"],
                  reference_basis=row["reference_basis"], trial_available=row["trial"],
                  native_writeback=False, original_engineering_archive_changed=False,
                  default_product_comparison=dict(same_values=same))
    return write_candidate_archive(chosen, report, dict(executed_steps=row["trace"]), destination)


def export_evaluated_candidate(folder,key,destination, *, comparison_product=None):
    """Deploy a user-chosen, passed graph; keep the default engineering ZIP intact."""
    from ecodata.core.temporary import TemporaryDirectory
    import hashlib,math
    from ecodata.algorithms.platform_search import SearchInput,execute_evaluated_candidate
    folder=Path(folder).resolve();destination=Path(destination).resolve()
    def load(path):return json.loads(path.read_text(encoding='utf8'))
    rows=load(folder/'candidate_results.json');summary=load(folder/'summary.json')
    selected=next((r for r in rows if r['key']==key and r['status']=='PASS'),None)
    if selected is None:raise ValueError('所选方案没有真实通过的数值评价记录')
    if not selected.get('fixed_support_sha256') or selected['fixed_support_sha256']!=summary['best'].get('fixed_support_sha256'):
        raise ValueError('所选方案与默认方案的评价队列不一致')
    if not selected['metrics']['count'] or not all(math.isfinite(selected['metrics'][m]) for m in ('RMSE','MAE')):
        raise ValueError('所选方案缺少有效评价指标')
    protocol=load(folder/'request.json');inputs=[];protected={folder/'product.nc'}
    replay=folder/'replay_inputs'
    if (replay/'index.json').exists():
        records=load(replay/'index.json')
    else:
        replay=folder.parent/'inputs'
        records=[dict(path=r['source_filename'],filename=r['source_filename'],role=r['role'],
            metadata=r.get('declarations'),sha256=r['sha256']) for r in protocol['inputs']]
    for record in records:
        path=(replay/record['path']).resolve()
        if not path.is_relative_to(replay.resolve()):raise ValueError('候选输入引用越界')
        protected.add(path)
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('候选输入指纹已变化，不能复用旧评分')
        inputs.append(SearchInput(record['filename'],record['role'],raw,record.get('metadata')))
    if comparison_product:
        protected.add(Path(comparison_product).resolve())
    if destination in protected or destination.is_relative_to(folder):
        raise ValueError('不能覆盖搜索证据或输入')
    with TemporaryDirectory(prefix='ecodata-candidate-') as temporary:
        receipt=execute_evaluated_candidate(inputs,folder,key,Path(temporary)/'deployment')
        if receipt.get('status','PASS')!='PASS':raise ValueError('所选方案产品未通过质量核验')
        import numpy as np
        import xarray as xr
        with xr.open_dataset(comparison_product or folder/'product.nc') as default,xr.open_dataset(receipt['product']) as chosen:
            from ecodata.evaluation.metrics import align_score_fields
            right,left=align_score_fields(chosen[protocol['request']['variable']],default[protocol['request']['variable']])
            values=right.values.astype(float)-left.values.astype(float);finite=values[np.isfinite(values)]
            comparison=dict(same_values=bool(np.array_equal(left.values,right.values,equal_nan=True)),
                max_abs_difference=float(np.max(np.abs(finite))) if len(finite) else None,
                scope='同一输入上的产品数值差异，不是独立精度评价')
        report=dict(selection='USER_SELECTED',automatic_winner='regime.dynamic_partition' if comparison_product else summary['best']['key'],chosen_key=key,
            validation_metrics=selected['metrics'],reference_basis=summary['selection_comparison'].get('selection_reference_basis',summary['selection_comparison']['reference_basis']),
            same_evaluation_support=True,original_engineering_archive_changed=False,native_writeback=False,native_model_executed=False,
            note='所选方案的数据产品；不替换默认工程包，不代表独立实测精度提升',deployment=receipt,
            default_product_comparison=comparison)
        return write_candidate_archive(receipt['product'], report, receipt['graph'], destination)


def ranked_candidates(folder, search):
    path = folder / "candidate_results.json"
    if not path.exists() and search.get('static_protocol'):
        folder = folder / "search"
        path = folder / "candidate_results.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf8"))
    passed = [row for row in rows if row["status"] == "PASS"]
    graphs=json.loads((folder/"graphs.json").read_text(encoding="utf8"))
    selected=(search.get('delivered_graph') or {}).get('key',search["best"]["key"])
    # The original winner is authoritative, including ties within its numerical tolerance.
    passed.sort(key=lambda row: (
        row["key"] != selected, row["metrics"].get("objective",row["metrics"]["RMSE"]), row["algorithm_nodes"], row["key"]))
    return [
        dict(rank=rank, key=row["key"], family=row["source_family"],
             phase=row["phase"], metrics=row["metrics"], algorithm=graphs[row["key"]]["operation"],
             steps=collect_steps(row["key"], graphs), parameters=graphs[row["key"]].get("parameters", {}),
             exportable=bool(row.get("fixed_support_sha256")
                             and row["fixed_support_sha256"] == search["best"].get("fixed_support_sha256")),
             same_predictions_as=row.get('same_validation_predictions_as'),
             selected=row["key"]==selected,review_status=(search.get('recommendation_review') or {}).get('status'))
        for rank,row in enumerate(passed,1)
    ]


def describe(result):
    from .recommendations import recipe_name

    lines = ["本地处理完成 · ZIP 可导出"]
    searches = result.get("grid_searches") or result.get("batch_searches") or {}
    if result.get("search"):
        searches = {"本次任务":dict(best=result["search"]["best"],
                    selected_graph=result["search"]["selected_graph"],
                    evidence=result["fusion_evidence"], rankings=result["rankings"],
                    confirmed_initial=result["search"].get("confirmed_initial", []),
                    portrait_strategy=result["search"].get("portrait_strategy"),
                    pareto_comparison=result.get("pareto_comparison"))}
    family_labels = {"SINGLE_SOURCE":"单源", "MULTISOURCE":"多源"}
    def algorithm_name(operation, family):
        if family == "SINGLE_SOURCE":
            single_names = {"spatial.residual_idw": "残差反距离权重校正",
                            "spatial.blend": "同源估计加权组合",
                            "spatial.source": "保留单源"}
            if operation in single_names:
                return single_names[operation]
        return recipe_name([operation])

    for task, search in searches.items():
        if delivery := search.get("group_delivery"):
            from .output_review import delivery_card
            card = delivery_card(task, delivery, "NetCDF")
            lines.extend(["",f"{task} · {card['title']} · {card['source_type']}",
                          f"复核 RMSE {card['metrics']['RMSE']:.4g}。{card['reason']}"])
            continue
        best = search["best"]
        evidence = search["evidence"]
        records = search["selected_graph"]["records"]
        selected = records.get(best["key"],{})
        op = selected.get("operation","未知")
        parameters = selected.get("parameters",{})
        family = family_labels.get(evidence.get("selected_family"),"未确定")
        lines.extend(["",f"{task} · 本次搜索找到的最优方案：{family} / {algorithm_name(op,evidence.get('selected_family'))}",
                      f"选中方案 RMSE：{best['metrics']['RMSE']:.4g}"])
        if best['metrics'].get('objective_name')=='equal_date_region_RMSE':
            lines.append(f"实际选优指标：各日期×区域等权 RMSE {best['metrics']['objective']:.4g}；上列为全部样本汇总RMSE，两者含义不同。")
            for label,report in evidence.get('date_region_validation',{}).items():
                if report:lines.append(f"{family_labels.get(label,label)}：{report['date_count']} 日期、{report['region_count']} 区域；{report['robustness_status']}（不是独立性或显著性证明）")
            paired=evidence.get('paired_date_regions')
            if paired:lines.append(f"多源改善日期×区域块 {paired['improved_blocks']}/{len(paired['blocks'])}；平均RMSE变化 {paired['mean_RMSE_change']:+.4g}。")
        if parameters:
            lines.append("参数："+json.dumps(parameters,ensure_ascii=False))
        for seed in search.get("confirmed_initial", []):
            status = "评分通过" if seed["status"]=="PASS" else "评分未通过"
            lines.append(f"AI 初始候选 · {recipe_name([seed['algorithm']])} · {status} · {seed['key'][:10]}")
        strategy=search.get("portrait_strategy")
        if strategy:
            lines.append(f"模型策略 · {strategy['version']} / {strategy['scenario']} · "
                         f"引导 {strategy['portrait_proposals']} 次变异提议，改变 {strategy['changed_choices']} 次候选选择")
        for label,metrics in evidence["selection_scores"].items():
            if metrics:
                lines.append(f"{family_labels[label]}最佳：RMSE {metrics['RMSE']:.4g} · "
                             f"MAE {metrics['MAE']:.4g} · 样本 {metrics['count']}")
        if evidence.get("reference_basis")=="PRIMARY_GRID_RECONSTRUCTION_PROXY":
            lines.append("评分参考：格点代理。结果用于本次选优，实测精度仍待验证。")
        elif evidence.get('reference_basis')=='REDUCED_SCALE_PRODUCT_RECONSTRUCTION':
            protocol=evidence['evaluation_protocol']
            lines.extend(['评分依据：两个来源都先按面积聚合变粗，再恢复未提供给算法的原细产品；不是对主来源自我打分。',
                '参考来源：'+protocol['reference_source']+'（按原生网格粗细确定，不按误差挑选）；它仍是产品代理，不是独立实测真值。',
                f"评分样本 {protocol['selection_count']}；冻结后复核样本 {protocol['test_count']}；粗尺度误差另列，不与重建误差加权混排。",
                '多源没有额外奖励；目标细网格与质量门仍为共同硬约束。'])
            for item in evidence.get('source_ablations',[]):
                metric=item.get('metrics')
                lines.append('去掉来源 '+item['omitted_source']+'：'+(f"最佳已执行路线 RMSE {metric['RMSE']:.4g} · MAE {metric['MAE']:.4g}" if metric else '未评价'))
            paired=evidence.get('paired_selection')
            if paired:
                change=paired['RMSE_change_percent']
                lines.append(('多源相对最佳单源：RMSE变化 '+f'{change:+.2f}%' if change is not None else '单源误差为0，不计算相对百分比')+
                    f"；改善的空间块 {paired['improved_blocks']}/{len(paired['blocks'])}。负数表示误差下降。")
                lines.append('空间块差异仅作描述；独立日期不足，不能据此声称稳定或显著增益。')
            for label,score in evidence.get('coarse_diagnostics',{}).items():
                if score:
                    lines.append(f"{family_labels.get(label,label)}的粗主产品诊断（不参与选图）：RMSE {score['RMSE']:.4g} · 样本 {score['count']}")
        elif not evidence.get("independence_verified"):
            lines.append("参考数据的独立性未确认。")
        holdout=evidence.get("holdout_scores", {})
        if any(holdout.values()):
            lines.append("xskillscore · 方案冻结后的留出复核")
            for label,key in (("单源","single_source_baseline"),("多源","multisource_candidate")):
                score=holdout.get(key)
                if score:
                    lines.append(f"  {label} · RMSE {score['RMSE']:.4g} · MAE {score['MAE']:.4g} · "
                                 f"偏差 {score['Bias']:.4g} · 样本 {score['count']}")
        comparison=search.get("pareto_comparison") or {}
        if comparison.get("candidates"):
            lines.append("pymoo · 同批选优样本上，无法同时改善两项表现的代表方案")
            representatives={}
            for row in comparison["candidates"]:
                score=row["metrics"]
                representatives.setdefault((row["family"],score["RMSE"],score["MAE"]),row)
            for row in list(representatives.values())[:5]:
                score=row["metrics"]
                lines.append(f"  {family_labels.get(row['family'],row['family'])} · {algorithm_name(row['algorithm'],row['family'])} · "
                             f"RMSE {score['RMSE']:.4g} · MAE {score['MAE']:.4g}")
        lines.append("原版评分排名（前 10 项；完整排名见导出报告）")
        for row in search["rankings"][:10]:
            score=row["metrics"]
            lines.append(f"{row['rank']:>2}. {family_labels.get(row['family'],row['family'])}  "
                         f"{algorithm_name(row['algorithm'],row['family'])} · {row['key'][:10]}  "
                         f"RMSE {score['RMSE']:.4g}  MAE {score['MAE']:.4g}"
                         + ("  ← 原版选中" if row["selected"] else ""))
    lines.extend(["","转换与导出理由",result["local"].get("reason","")])
    if result["mode"].startswith("independent_"):
        lines.append("将降水率积分为共同 UTC 日期的日累计量，按本次已核验的目标网格对齐；分辨率与掩码见产品回读记录。")
    source=" / ".join(dict.fromkeys(result["source_formats"]))
    lines.append(f"格式 · {source} → {result['target_format']} · {len(result['files'])} 个数据文件")
    local=result["local"]
    if not local.get("native_ready"):
        lines.append("模型使用 · 已通过本地读回，可用作数据准备产物。"
                     + (local.get("missing") or "目标模型工程的完整输入和配置仍待核验。"))
    return "\n".join(lines)
