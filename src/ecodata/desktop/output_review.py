"""Result-card data and a bounded, public-schema-only output review."""
from math import isfinite
from pathlib import PurePosixPath


FAMILY_NAMES = {"SINGLE_SOURCE": "单源", "MULTISOURCE": "融合"}
SELECTION_REFERENCES = {
    'OBSERVATION_HOLDOUT': '留出的观测样本',
    'HELD_STATION_OBSERVATIONS': '留出的站点观测',
    'PRIMARY_GRID_RECONSTRUCTION_PROXY': '主产品网格重建（代理评价）',
    'REDUCED_SCALE_PRODUCT_RECONSTRUCTION': '降尺度产品重建（代理评价）',
    'COARSE_PRODUCT_RECONSTRUCTION_ONLY': '粗网格产品重建（代理评价）',
}
METHODS = {
    "spatial.source": ("保留来源场", "直接使用来源场在目标位置上的估计"),
    "spatial.idw": ("反距离权重插值（IDW）", "用邻近位置按距离加权估计目标位置"),
    "spatial.residual_idw": ("残差反距离权重校正", "把参考样本与背景场的差异按距离传播到目标位置"),
    "spatial.blend": ("加权组合", "按候选权重合并输入估计"),
    "spatial.affine": ("线性偏差校正", "按保留样本估计偏移和比例"),
    "spatial.aux_affine": ("辅助变量线性估计", "用辅助变量和保留样本建立线性估计"),
    "spatial.ratio": ("比例校正", "用保留样本估计比例关系"),
}
FORMATS = {
    ".nc": "NetCDF", ".nc4": "NetCDF", ".csv": "CSV", ".tsv": "TSV", ".xlsx": "Excel",
    ".xls": "Excel", ".tif": "GeoTIFF", ".tiff": "GeoTIFF", ".parquet": "Parquet",
    ".wps": "WPS intermediate v5（.wps）",
    ".json": "JSON", ".geojson": "GeoJSON", ".txt": "文本", ".pcp": "SWAT+ 降水文本（.pcp）",
    ".cli": "SWAT+ 气象索引（.cli）", ".dat": "模型数据（具体编码待原生核验）", ".in": "模型配置", ".inp": "模型输入",
}
PUBLIC_AXES = {
    "time": "时间", "tstep": "时间", "lat": "纬度", "lon": "经度",
    "x": "横向坐标", "y": "纵向坐标", "row": "网格行", "col": "网格列",
    "lay": "垂直层", "station": "站点", "record": "记录", "point": "点位",
}


def plan_name(steps, family=None):
    from .recommendations import ALGORITHM_NAMES

    local_names = {"rain.occurrence_gated_blend": "降水干湿判别融合",
                  "pm25.robust": "PM2.5 稳健局部订正",
                  "pm10.robust": "PM10 稳健局部订正",
                  "pm25.robust/spatial_clip": "PM10 空间订正限幅",
                  "pm25.station_transfer": "PM2.5 邻站误差自适应融合",
                  "pm25.donor_consensus": "PM2.5 分时段核验的邻站融合",
                  "pm25.quiet_limit": "平稳时段订正保护",
                  "pm25.robust/supported_idw": "历史偏差与邻站同向的 IDW 订正",
                  "pm25.robust/supported_ratio": "邻站支持的历史比例订正",
                  "pm25.agreement": "同向订正取较小幅度",
                  "source_affine": "历史实测线性偏差订正",
                  "station.source_unverified": "来源待核验",
                  "fusion.idw": "反距离权重插值（IDW）",
                  "rain.disagreement_shrinkage": "降水分歧收缩融合",
                  "rain.common_wet_shrinkage": "共同湿日降水融合"}
    single_names = {
        "spatial.residual_idw": "残差反距离权重校正",
        "spatial.blend": "同源估计加权组合",
    } if family == "SINGLE_SOURCE" else {}
    return " + ".join(local_names.get(step) or single_names.get(step) or ALGORITHM_NAMES.get(step) or METHODS.get(step, (step,))[0]
                      for step in steps)


def collect_steps(key, graphs):
    operations = []
    seen = set()

    def visit(node):
        if node in seen or node not in graphs:
            return
        seen.add(node)
        row = graphs[node]
        for parent in row.get("parents", []):
            visit(parent)
        if row["operation"] not in {"source", "spatial.source", "spatial.observations",
                                    "spatial.auxiliary", "resource.state"}:
            operations.append(row["operation"])

    visit(key)
    # Source nodes are inputs when a numerical operation is present.
    return operations or ["spatial.source"]


def searches(result):
    if result.get("search"):
        return {"本次任务": dict(rankings=result["rankings"], evidence=result["fusion_evidence"],
                                search_folder=result.get("search_folder"),
                                confirmed_initial=result["search"].get("confirmed_initial", []),
                                seed_usage=result.get('seed_usage'))}
    return result.get("grid_searches") or result.get("batch_searches") or {}


def search_alignment(result, search):
    if search.get("alignment_steps"):
        return search["alignment_steps"]
    if result.get("mode") == "independent_grid_search" or search.get("backend") == "independent_grid_search":
        return ("spatial.regrid.conservative",)
    if search.get("backend") == "native_reference_search":
        return ("reference.native_grid_support",)
    return ()


def conversion_reason(result, output, axes):
    if result.get("mode") == "modflow6":
        return result["local"]["reason"]
    if result.get('manifest', {}).get('task_scope') == 'wrf_station_gap':
        return '站点估计以 NetCDF 保存，补缺表以 CSV 保存，检查记录以 JSON 保存；不是 WRF 原生输入写回或模型运行。' if result.get('grid_searches') else '检查记录以 JSON 保存，已生成的站点预测以 CSV 保存。'
    if result.get('manifest',{}).get('native_writeback_verified') and result.get('manifest',{}).get('changes'):
        return f'已将处理结果写回工程副本的{output}；原始文件保留。实际格式和模型试读分别核验。'
    mode = result.get("mode")
    if mode in {"independent_grid_search", "independent_alignment"}:
        return ("将降水率按经核验的 UTC 日区间积分成日累计量，再保守对齐到共同网格。"
                "NetCDF 把时间、经纬度和降水变量存进同一文件，便于逐日、逐格比较和后续提取。")
    if mode == "native_reference_search":
        return ("按原版质量规则筛选卫星 LAI，在 CMAQ 网格尺度上比较单源与融合，"
                "保留 MCIP 的逐小时变化。NetCDF 保留时间、网格坐标和 LAI 单位，便于后续核验。")
    if output == "NetCDF":
        spatial = ({"纬度", "经度"} <= axes or {"网格行", "网格列"} <= axes
                   or {"横向坐标", "纵向坐标"} <= axes)
        if spatial and "时间" in axes:
            if set(result.get("source_formats", [])) & {"CSV", "TSV", "Excel"}:
                return ("将表格中的时间和位置列保存为 NetCDF 的坐标轴，把各观测列保存为变量。"
                        "这样可按时间或区域读取，也便于核对模型网格和单位。")
            return "NetCDF 将时间、空间坐标、变量和单位一起保存，可按时间或区域读取，便于匹配模型网格。"
        if "时间" in axes:
            return "NetCDF 把时间轴、变量和单位随文件保存，便于按时间读取和核对输入。"
        return "NetCDF 把已核验的维度、变量和单位随文件保存，便于后续程序读取。"
    if output in {"CSV", "TSV", "Excel", "Parquet"}:
        return f"{output} 以表格保存结果，便于按列检查、筛选和导入后续工具。"
    if output == "GeoTIFF":
        return "GeoTIFF 将栅格值与地理定位信息随文件保存，便于在 GIS 中定位和使用。"
    return "按目标流程交付已生成的文件，具体可用性见输出包检查。"


def format_conversion(result):
    """Explain actual written products; a ZIP container is not a data encoding."""
    manifest=result.get('manifest',{})
    changes={r['path'] for r in manifest.get('changes',[]) if r.get('path')}
    source=list(dict.fromkeys(f for f in result.get('source_formats',[]) if f not in {'ZIP','TGZ','TAR','JSON','Markdown'}))
    rows=[];seen=set()
    for task in manifest.get('preparation',{}).get('tasks',[]):
        port=task.get('port',{});target=port.get('resource')
        if target not in changes:continue
        for origin in task.get('sources',[]):
            name=origin.get('resource')
            if not name:continue
            before=FORMATS.get(PurePosixPath(name).suffix.lower(),'编码待确认')
            after=FORMATS.get(PurePosixPath(target).suffix.lower(),'编码待确认')
            key=(name,target)
            if key in seen:continue
            seen.add(key)
            rows.append(dict(source=name,source_format=before,target=target,target_format=after,
                status='SAME_FORMAT_CONTENT_UPDATED' if before==after else 'CONVERTED' if '编码待确认' not in (before,after) else 'UNCONFIRMED',
                basis='已写回changes及实际任务来源；格式标签来自文件后缀，精确原生结构另见最终检查'))
    tasks=manifest.get('preparation',{}).get('tasks',[])
    if not rows and manifest.get('component_format_generated') and len(tasks)==1:
        task=tasks[0];origin=task.get('source',{}).get('upload')
        if origin and task.get('validation'):
            before=FORMATS.get(PurePosixPath(origin).suffix.lower(),'编码待确认')
            for output in manifest.get('output_inventory',[]):
                target=output.get('path','');suffix=PurePosixPath(target).suffix.lower()
                if suffix in {'.json','.txt'} or suffix not in FORMATS or not output.get('sha256'):
                    continue
                after=FORMATS[suffix]
                rows.append(dict(source=origin,source_format=before,target=target,target_format=after,
                    status='SAME_FORMAT_CONTENT_UPDATED' if before==after else 'CONVERTED',
                    basis='单组件任务来源、已通过的写出回读、真实产物清单及SHA256；不表示模型已运行'))
    targets=list(dict.fromkeys(FORMATS.get(PurePosixPath(r['name']).suffix.lower(),'编码待确认')
                 for r in result.get('local',{}).get('artifacts',[]) if r.get('name')))
    if not targets:targets=list(dict.fromkeys(r['target_format'] for r in rows))
    if not targets:targets=list(dict.fromkeys(FORMATS.get(PurePosixPath(n).suffix.lower(),'编码待确认') for n in changes))
    if manifest.get('task_scope') == 'wrf_station_gap':
        suffixes = {PurePosixPath(name).suffix.lower() for name in result.get('archive_members', [])}
        targets = [FORMATS[suffix] for suffix in ('.nc', '.csv', '.json') if suffix in suffixes]
    # A validated source format list is preferable to guessing from a ZIP name.
    input_formats=source
    if rows:source=list(dict.fromkeys(r['source_format'] for r in rows))
    explicit=result.get('target_format')
    if result.get("mode") == "modflow6":
        targets = ["MODFLOW 6 原生文本", "NetCDF", "JSON"]
        if result["local"]["native_ready"]:
            targets.extend(["HDS", "CBC", "LST"])
        targets = result["local"].get("formats", targets)
    if not targets and explicit and explicit not in {'ZIP','原版工程交付包','模型专用产物'}:targets=[explicit]
    return dict(schema='ecodata.format-conversion.v1',source_formats=source,input_document_formats=input_formats,target_formats=targets,files=rows,changed_files=sorted(changes),
        scientific_status=manifest.get('final_check',{}).get('scientific_definitions',{}).get('status'),
        written_files_without_source_mapping=sorted(changes-{r['target'] for r in rows}),
        native_writeback_verified=manifest.get('native_writeback_verified'),delivery_container='ZIP',
        scope='说明实际文件编码和写回，不代表模型已读入或融合精度提升')


def conversion_text(report):
    source='、'.join(report['source_formats']) or '未取得足够格式证据'
    target='、'.join(report['target_formats']) or '未确认；不能仅凭ZIP认定原生格式'
    lines=['格式与写回说明',f'原始数据格式：{source}',f'实际输出格式：{target}']
    for before,after in dict.fromkeys((r['source_format'],r['target_format']) for r in report['files']):
        lines.append(f'转换路径：{before} → {after}')
    if report['source_formats'] and report['source_formats']==report['target_formats']:
        lines.append('输入与输出格式相同；数据处理或内容更新不等于编码格式改变。')
    if report['native_writeback_verified']:lines.append('已核验模型原生文件写回；模型实际试读状态另列。')
    if report.get('scientific_status')=='WORKING_ASSUMPTIONS':lines.append('科学边界：采用明确的历史联调假设，不等于原始时间定义已证实或精度提升。')
    if report['changed_files']:
        lines.append(f"实际写回文件：{len(report['changed_files'])}个（完整路径见下载包中的格式转换记录）")
    lines.append('ZIP是下载容器，不是模型数据格式。')
    return '\n'.join(lines)


def describe_output(result, profile):
    from ecodata.models.adaptation import field_requirements

    local = result.get("local", {})
    manifest = result.get("manifest", {})
    artifact_rows = local.get("artifacts", [])
    archive_members = result.get("archive_members", [])
    archive_counts = {}
    for name in archive_members:
        kind = FORMATS.get(PurePosixPath(name).suffix.lower(), "其他成员")
        archive_counts[kind] = archive_counts.get(kind, 0) + 1
    output_files = []
    axes = set()
    for number, row in enumerate(artifact_rows, 1):
        public_axes = sorted({PUBLIC_AXES[k.casefold()] for k in row.get("dimensions", {})
                              if k.casefold() in PUBLIC_AXES})
        axes.update(public_axes)
        output_files.append(dict(id=f"O{number}", format=FORMATS.get(
            PurePosixPath(row["name"]).suffix.lower(), "其他产物"),
            axes=public_axes, variable_count=len(row.get("fields", [])),
            has_ioapi_tflag="TFLAG" in row.get("fields", []), readback=True))
    direct = manifest.get("native_ready") is True or local.get("native_ready") is True
    gate=manifest.get('final_check')
    if gate:
        direct=direct and all(gate.get(k,{}).get('status')=='PASS' for k in ('format','project')) and bool(gate.get('native',{}).get('model_read_confirmed'))
    source = list(dict.fromkeys(result.get("source_formats", [])))
    format_report=format_conversion(result)
    if format_report['source_formats']:source=format_report['source_formats']
    output = result.get("target_format") or (' / '.join(format_report['target_formats']) if format_report['target_formats'] else "模型专用产物" if direct else "原版工程交付包")
    fields = {k.casefold() for row in artifact_rows for k in row.get("fields", [])}
    blocks = []
    profile = profile or {}
    task_scope = manifest.get('task_scope')
    station_gap_only = task_scope == 'wrf_station_gap'
    role_specs = profile.get("preparation_scenario", {}).get("inputs") or profile.get("inputs", [])
    component_only=manifest.get('status')=='COMPONENT_EXPORTED'
    bound_project=bool(gate and gate.get('project',{}).get('status')=='PASS')
    for role in ([] if component_only or bound_project or station_gap_only else role_specs):
        if not role.get("required"):
            continue
        required = [f for f in field_requirements(role) if f.get("required", True)]
        missing = [f["name"] for f in required if not fields.intersection(
            name.casefold() for name in [f["name"], f.get("standard_name") or f["name"],
                                         *(f.get("aliases") or [])])] if artifact_rows else []
        blocks.append(dict(role=role.get("role", role["name"]), title=role["name"],
                           missing=missing, structure_needs_check=not required or not artifact_rows))
    local_notes = [f"{item['task']} 处理失败：{item['reason']}"
                   for item in result.get("failed_tasks",[])]
    if station_gap_only:
        local_notes.extend(f"{row['label']}：{row['reason']}" for row in result.get('research_records', [])
                           if row.get('status') == 'BLOCKED' and row.get('reason'))
    if gate:
        local_notes.extend('最终格式检查：'+str(e) for e in gate.get('format',{}).get('errors',[])[:10])
        local_notes.extend('最终工程检查：'+str(e) for e in gate.get('project',{}).get('validation',{}).get('errors',[])[:10])
    if not direct:
        preparation = manifest.get("preparation", {})
        admission = preparation.get("source_admission", {})
        local_notes.extend(item["message"] for item in admission.get("required_information", [])
                           if item.get("message"))
        local_notes.extend(item["message"] for item in manifest.get("requirements_check", {}).get(
            "missing_or_conflicting", []) if item.get("message"))
        match = local.get("model_input") or {}
        local_notes.extend(map(str, match.get("whole_model_missing", [])))
    return dict(model=(profile or {}).get("id"), native_ready=direct, zip_readable=True,
                automatic_recovery=result.get('automatic_recovery') or manifest.get('automatic_recovery'),
                continuation=result.get('continuation') or manifest.get('continuation'),
                processing_completed=result.get('processing_completed'),
                component_only=component_only, task_scope=task_scope,
                format_conversion=format_report,
                final_check=manifest.get('final_check'),
                files=output_files, archive_formats=archive_counts, source_formats=source, target_format=output,
                requirements=blocks, notes=list(dict.fromkeys(local_notes)),
                conversion_reason=conversion_reason(result, output, axes))


def station_gap_nomination(result):
    from .wrf_station_gap import CATALOG

    record = next((row for row in result.get("research_records", []) if row["tool"] == "wrf_station_gap"), None)
    if not record or not record.get("outcome"):
        failure = (record or {}).get("reason") or "；".join(
            str(row.get("reason", "")) for row in result.get("failed_tasks", []))
        return "站点补缺未完成小样本推荐", failure or "未生成站点补缺推荐记录。"

    data = record["outcome"]
    inputs = data.get("nomination_input", {})
    rounds = data["recommendation_rounds"]
    replies = [row for row in rounds if row["status"] != "API_OR_RESPONSE_ERROR"]
    mode = data.get("recommendation_status")
    status = {
        "SIMULATED": "模拟结果 · 未调用真实 DeepSeek",
        "NO_API_KEY": "未调用 DeepSeek · 缺少密钥",
        "NO_SUPPORTED_NEIGHBORS": "未调用 DeepSeek · 可用邻站不足",
    }.get(mode)
    if status is None:
        status = ("收到 DeepSeek 的小样本分析结果" if replies else "DeepSeek 没有返回完整的推荐结果")
    if data.get("recommended"):
        status += " · 融合通过本批留出评分"
    else:
        status += " · 本批无合格融合推荐"

    lines = []
    if rounds and inputs:
        prefix = "每轮请求" if mode == "SIMULATED" else "每轮 DeepSeek 请求"
        lines.append(f"{prefix}包含 {inputs['sample_count']} 条训练配对小样本、"
                     f"{inputs['training_blocks']} 个训练空间块的汇总；最终留出在本地评分。")
    for row in rounds:
        if row.get("reason"):
            lines.append(f"第 {row['round']} 轮 · {row['reason']}")
        else:
            lines.append(f"第 {row['round']} 轮 · 返回 {len(row.get('proposed_candidates', []))} 个目录内组合。")
    for entry in data.get("development", []):
        if not (nomination := entry.get("nomination")):
            continue
        comparison = entry["comparison"]
        label = CATALOG[entry["method"]][0]
        passed = comparison["overall_ok"] and comparison["local_ok"]
        lines.extend(["", f"第 {nomination['round']} 轮提名 · {label}",
                      station_gap_parameters(entry["parameters"]),
                      f"分析依据 · {nomination['reason']}" if nomination["reason"] else "模型未附提名依据。",
                      f"开发 MAE {entry['metrics']['MAE']:.3f} K，"
                      f"相对单源改善 {comparison['mae_gain_k']:+.3f} K · {'达标' if passed else '未达标'}"])
    card = station_gap_card(record, "CSV / JSON")
    lines.extend(["", f"{card['selection_label']} · {card['title']}" if data["recommended"] else "本地评分结论",
                  card["parameters"] if data["recommended"] else "", card["selection_reason"]])
    return status, "\n".join(lines)


def station_gap_parameters(params):
    labels = {
        "neighbors": ("邻站数", ""), "power": ("距离权重指数", ""),
        "lapse_k_per_km": ("海拔订正系数", " K/km"), "strength": ("残差订正强度", ""),
    }
    return "，".join(f"{label} {params[name]:g}{unit}"
                    for name, (label, unit) in labels.items() if name in params)


def station_gap_card(row, format_line):
    from .wrf_station_gap import CATALOG, SINGLE

    data = row["outcome"]
    state = data["status"]
    candidate = data.get("candidate")
    delivered = data["delivered_recipe"]
    selection = data["recommended"]
    title = CATALOG[delivered["method"]][0]
    baseline = data["best_single"]
    baseline_name = CATALOG[baseline["method"]][0]
    final_scores = {(entry["method"], tuple(sorted(entry["parameters"].items()))): entry["metrics"]
                    for entry in data["final_controls"]}

    def metrics(recipe):
        return final_scores.get((recipe["method"], tuple(sorted(recipe["parameters"].items())))) or {}

    parameters = station_gap_parameters(delivered["parameters"])
    rounds = data["recommendation_rounds"]
    reason = f"本地比较 {len(final_scores)} 套冻结方案。"
    if candidate:
        proposal = any(candidate in entry.get("proposed_candidates", []) for entry in rounds)
        origin = next((entry["origin"] for entry in data.get("development", [])
                       if entry["method"] == candidate["method"] and entry["parameters"] == candidate["parameters"]), None)
        if data.get("recommendation_status") == "SIMULATED" and (proposal or origin == "simulated"):
            reason += "该组合经过模拟提名。"
        elif proposal or origin == "deepseek":
            reason += "该组合由 DeepSeek 提名并经本地评分。"
        elif origin == "fixed_control":
            reason += "该组合来自本地固定候选。"
    if comparison := data.get("final_review"):
        reason += (f"同批留出对照为{baseline_name}（MAE {metrics(baseline)['MAE']:.3f} K）。"
                   f"总体 MAE 改善 {comparison['mae_gain_k']:+.3f} K，"
                   f"最差空间块 MAE 变化 {comparison['worst_block_mae_increase_k']:+.3f} K。")
        if data["policy"]["max_block_mae_increase_k"] is None:
            reason += "本次未设局部退化限度。"
    if state == "BATCH_RECOMMENDED":
        reason += "本批同时段留站评分达标。跨日期适用性待新数据验证。"
    elif not selection:
        outcome = {"NO_FUSION_NOMINATION": "DeepSeek 未提供可评分的融合候选",
                   "DEVELOPMENT_REJECTED": "DeepSeek 提名的融合候选开发评分未达标",
                   "HOLDOUT_REJECTED": "留出评分未达标",
                   "HOLDOUT_COVERAGE_INSUFFICIENT": "留出覆盖不足",
                   "PUBLISHED_REPLAY_ONLY": "旧版历史批次记录，请重新运行以生成融合结果"}.get(state, state)
        reason = f"{outcome}。本批实际输出采用{CATALOG[delivered['method']][0]}。{reason}"
    selection_label = "本批推荐" if state == "BATCH_RECOMMENDED" else "融合通过留出验收"
    family = "单源" if delivered["method"] in SINGLE else "融合"
    return dict(task=row["label"], title=title, selected=selection, source_type=family,
                metrics=metrics(delivered) if selection else {}, methods=[], performed=True,
                parameters=parameters, proxy=False, format_line=format_line, reason=reason,
                selection_reason=reason, selection_label=selection_label, summary_label=selection_label,
                selection_reference="冻结候选后留出的站点实测（同一时段）")


def cards(result, check):
    if result.get("mode") == "modflow6":
        title = "单层地下水流稳态求解" if result["local"]["native_ready"] else "单层地下水流输入生成与回读"
        manifest = result["original_report"][0]
        if "title" in manifest:
            title = manifest["title"] + (" · 已求解" if result["local"]["native_ready"] else " · 已生成工程并回读")
        if "fusion_fields" in manifest:
            title += " · " + ("融合" if manifest["fusion_fields"] else "单源或分字段组装")
        from .modflow6_choices import cards as project_cards
        return [*project_cards(result), dict(task="MODFLOW 6", title=title, selected=False,
                     performed=True, methods=[], parameters="", metrics={}, proxy=False,
                     format_line="NetCDF → " + result["target_format"], reason=result["local"]["reason"])]
    format_line = " / ".join(check["source_formats"])
    format_line = f"{format_line} → {check['target_format']}" if format_line else check["target_format"]
    from .recommendations import recipe_name

    items = []
    for task, search in searches(result).items():
        proxy = search["evidence"].get("reference_basis") in {'PRIMARY_GRID_RECONSTRUCTION_PROXY','REDUCED_SCALE_PRODUCT_RECONSTRUCTION','COARSE_PRODUCT_RECONSTRUCTION_ONLY'}
        alignment = search_alignment(result, search)
        for row in search["rankings"]:
            methods = row.get("steps") or [row["algorithm"]]
            title = plan_name([*alignment, *methods], row["family"])
            benefit = "，再".join(dict.fromkeys(METHODS.get(op, ("", ""))[1] for op in methods
                                               if op in METHODS))
            params = " · ".join(f"{name}={value:g}" for name, value in (row.get("parameters") or {}).items()
                                if name in {"power", "weight"} and isinstance(value, (int, float)))
            audit = []
            review=search['evidence'].get('recommendation_review')
            if review:
                audit.append('统一分块复检：'+('可试用，收益或局部风险未确认' if review['status']=='TRIAL_AVAILABLE' else review['status'])+'；'+review.get('claim',review.get('reason','')))
                if not review['recommended']:audit.append('增强收益尚未通过复检；默认保留可安全执行的基线，或仅供探索查看')
            if row["selected"]:
                evidence=search['evidence'];protocol=evidence.get('evaluation_protocol') or {}
                if protocol.get('mode')=='REDUCED_SCALE_PRODUCT_RECONSTRUCTION':
                    audit.extend(['评价：所有来源先面积聚合变粗，再恢复原细产品；参考只在评价侧使用',
                        '参考 '+protocol['reference_source']+'（按网格粗细选取，不是独立实测真值）',
                        f"选型 {protocol['selection_count']} 样本；方案冻结后复核 {protocol['test_count']} 样本；多源无额外加分"])
                    for omitted in evidence.get('source_ablations',[]):
                        score=omitted.get('metrics')
                        audit.append('去掉 '+omitted['omitted_source']+'：'+(f"RMSE {score['RMSE']:.4g}" if score else '未评价'))
                    for name,score in evidence.get('coarse_diagnostics',{}).items():
                        if score:audit.append(f"{FAMILY_NAMES[name]}粗主产品诊断 RMSE {score['RMSE']:.4g}（不参与选图）")
                    paired=evidence.get('paired_selection')
                    if paired and paired['RMSE_change_percent'] is not None:
                        audit.append(f"多源相对最佳单源RMSE变化 {paired['RMSE_change_percent']:+.2f}%（负数为改善）；改善空间块 {paired['improved_blocks']}/{len(paired['blocks'])}")
                    audit.append('仅为降尺度产品重建试验；跨尺度有效性、独立实测精度及稳定增益未证实')
                elif protocol.get('missing_evidence'):
                    audit.append('细尺度评价条件不足：'+'；'.join(protocol['missing_evidence']))
                for family, score in search["evidence"].get("selection_scores", {}).items():
                    if score:
                        audit.append(f"{FAMILY_NAMES[family]}最佳 RMSE {score['RMSE']:.4g}")
                for group, score in search["evidence"].get("holdout_scores", {}).items():
                    if score:
                        group_name = {"single_source_baseline": "单源", "multisource_candidate": "多源"}[group]
                        audit.append(f"留出复核 {group_name} RMSE {score['RMSE']:.4g}")
                for seed in search.get("confirmed_initial", []):
                    algorithm = METHODS.get(seed["algorithm"], (seed["algorithm"], ""))[0]
                    status = "评分通过" if seed["status"] == "PASS" else "评分未通过"
                    audit.append(f"AI 初始候选 {algorithm}（{status}）")
            reference=SELECTION_REFERENCES.get(search['evidence'].get('reference_basis'))
            alternative=None
            if row['selected']:
                alternative=next((candidate['metrics'] for candidate in search['rankings']
                                  if not candidate['selected'] and candidate.get('metrics')),None)
            items.append(dict(task=task, title=title, source_type=FAMILY_NAMES.get(row["family"], ""),
                              rank=row["rank"], selected=row["selected"], metrics=row["metrics"], audit=audit,
                              methods=methods, parameters=params, proxy=proxy, format_line=format_line,
                              selection_label=('默认保留' if search['evidence'].get('delivery_status')=='BASELINE_RETAINED' else '探索候选' if review and not review['recommended'] else '本次最优'),
                              selection_reason=('增强方案未通过分块复检；按预先冻结的规则保留基线，当前指标不代表增强获益。' if search['evidence'].get('delivery_status')=='BASELINE_RETAINED' else '按日期×区域等权RMSE选优；总体RMSE另列；不奖励多源。' if row['metrics'].get('objective_name')=='equal_date_region_RMSE' else '在通过核验的候选中按 RMSE 选优；误差在容差内时优先步骤更少的方案。'),
                              selection_reference=reference,
                              seed_usage=search.get('seed_usage'),steps=[*alignment,*methods],alternative=alternative,
                              reason=(benefit + "。" if benefit else "") + check["conversion_reason"]))
            frontier=search['evidence'].get('reference_frontier') or {}
            if row['selected'] and frontier.get('tradeoff'):
                items[-1]['selection_label']='默认交付方案；另有多尺度优选'
                items[-1]['selection_reason']+=' 误差、结构或中间尺度存在取舍；已保留相应备选，不能把本方案称为全面最优。'

    for entry in result.get("original_report", []) if result.get("mode")=="selected_operations" else []:
        reports=entry['report']
        if entry.get('backend')=='statistical_preprocessing' and isinstance(reports,dict):
            reports=[reports]
        for report in reports if isinstance(reports,list) else []:
            if gap := report.get("dual_source_gap_trial") or report.get("wrf_gap_trial"):
                gap_status = ("第二源参与恢复" if gap["donor_cells"] else "第二源未参与恢复")
                metrics = {k: gap[k] for k in ("single_rmse", "dual_rmse", "single_coverage", "dual_coverage",
                                               "common_cells", "common_rmse_change", "donor_cells", "interpolated_cells")}
                one_coverage = metrics["single_coverage"]
                two_coverage = metrics["dual_coverage"]
                coverage_note = (f"单源覆盖率 {one_coverage:.1%}，双源覆盖率 {two_coverage:.1%}"
                                 if one_coverage is not None and two_coverage is not None else "没有可用遮点评分样本")
                fused_default = gap.get("fused_default", gap["independent_accuracy_confirmed"])
                items.append(dict(task=entry['task'], title="第二源优先补缺与剩余插值",
                                  source_type="融合" if gap["donor_cells"] else "单源",
                                  rank=1, selected=fused_default,
                                  proxy=not gap["independent_accuracy_confirmed"], metrics={},
                                  audit=[gap_status, f"第二源贡献 {metrics['donor_cells']} 点，后续插值 {metrics['interpolated_cells']} 点",
                                         f"共同评分点 {metrics['common_cells']} 个，双源相对单源 RMSE 变化 {metrics['common_rmse_change']}",
                                         coverage_note, "默认文件 " + gap["default_file"]],
                                  selection_label="默认交付" if fused_default else "候选供试用",
                                  reason=("融合通过独立参考复检" if gap["independent_accuracy_confirmed"] else
                                          "融合通过预留日期的恢复复检") if fused_default else "独立精度待确认"))
                if not fused_default:
                    items.append(dict(task=entry['task'], title="主源插值", source_type="单源", rank=2,
                                      selected=True, proxy=True, metrics={}, audit=["默认文件 " + gap["default_file"]],
                                      selection_label="默认交付", reason="融合候选可单独下载试用"))
            if grid_coverage := report.get('joint_grid_coverage'):
                possible = sum(row['window_cells'] for row in grid_coverage)
                valid = sum(row['joint_cells'] for row in grid_coverage)
                tested = len(report.get('searched_joint_coverage', ()))
                items.append(dict(task=entry['task'],title='双网格共同有效区',selected=False,
                    metrics={},methods=[],parameters='',proxy=False,performed=True,format_line=format_line,
                    reason=f'共同有效格点占 {valid / possible:.2%}（{valid}/{possible} 个格点时次）。'
                           f'在预留范围内使用 {tested} 个切片寻优。逐时次覆盖率见运行报告。'))
                station = report.get('station_comparison') or {}
                if station.get('status') == 'SCORED':
                    errors = '、'.join(f"{name} {station[key]['RMSE']:.4g}" for name,key in
                                     [('双源候选','candidate'),('主网格','primary'),('备网格','backup')])
                    items.append(dict(task=entry['task'],title='双网格与实测站点对照',selected=False,
                        metrics={},methods=[],parameters='',proxy=False,performed=True,format_line=format_line,
                        reason=f"在 {station['station_count']} 个站的 {station['points']} 个相同记录上比较 RMSE。{errors}。"))
            if coverage := report.get("station_score_coverage"):
                search_detail = (f"本轮分配了 {coverage['search_slots']} 个融合寻优名额。"
                                 if coverage.get("search_slots") else "")
                missing_id = (f"另有 {coverage['unidentified_rows']} 条记录缺少站点编号。"
                              if coverage.get("unidentified_rows") else "")
                preflight = (f"拟合与六个评分时间块均有足够时刻的站点 {coverage['ready']} 个，"
                             f"时刻不足仅可试用 {coverage['trial_only']} 个，预检无法完成 {coverage['unavailable']} 个。"
                             if any(coverage.get(k) for k in ('ready', 'trial_only', 'unavailable')) else "")
                diagnostic = (f"其中 {coverage['development_only']} 个站只有开发期背景诊断。"
                              if coverage.get('development_only') else "")
                items.append(dict(task=entry["task"], title="站点背景评分覆盖", selected=False,
                    metrics={}, methods=[], parameters="", proxy=False, performed=True, format_line=format_line,
                    reason=(f"共 {coverage['total']} 个站点，{coverage['scored']} 个有背景评分，"
                            f"{coverage['unscored']} 个未能评分。{diagnostic}{missing_id}{preflight}{search_detail}逐站分数、样本数与原因见 "
                            f"{coverage['score_file']}。")))
                if not report.get("methods") and not report.get("mutation_search"):
                    continue
            if entry.get('backend') in {'statistical_preprocessing','structure_conversion'} and report.get('methods'):
                items.append(dict(task=entry['task'],title=recipe_name(report['methods']),selected=False,
                    metrics={},methods=report['methods'],parameters='',proxy=False,performed=True,
                    format_line=format_line,reason='该处理方案已生成可回读产物，未执行候选评分。'))
                continue
            if entry.get("backend") in {"independent_grid_search", "independent_alignment"} and "alignment" in report:
                alignment = report["alignment"]
                ranked = sorted(alignment.get("candidates", ()), key=lambda grid: (
                    grid["rmse"], grid["mae"], grid["source_grid"] != alignment["selected_source_grid"]))
                for rank, grid in enumerate(ranked, 1):
                    resolution = f"{grid['latitude_step']:g}° × {grid['longitude_step']:g}°"
                    items.append(dict(task=entry["task"], title=f"保守重网格 · {resolution}",
                        family=f"来源 {grid['source_grid']} 网格", rank=rank,
                        selected=grid["source_grid"] == alignment["selected_source_grid"],
                        metrics=dict(RMSE=grid["rmse"], MAE=grid["mae"], count=grid["n"]),
                        methods=["spatial.regrid.conservative"], parameters="", proxy=True, format_line=format_line,
                        selection_reason="按相同参考格点上的重建 RMSE、MAE 选择工作网格。",
                        selection_reference="原生参考格点重建（代理评价）",
                        reason="在共同留出日期和相同原生参考格点上比较对齐结果。"))
                if not alignment.get("candidates"):
                    items.append(dict(task=entry["task"], title="保守重网格", selected=True, metrics={}, performed=True,
                        methods=["spatial.regrid.conservative"], parameters="", proxy=False, format_line=format_line,
                        reason=("已按指定目标网格对齐，本步骤没有网格比较分数。" if alignment["selection_basis"] == "DECLARED_TARGET_GRID"
                                else "可比评分证据不足，按共同覆盖范围选用原生工作网格，本步骤没有网格比较分数。")))
                if gap := report.get("gap_filling"):
                    items.append(dict(task=entry["task"], title="备用源逐缺口补位", selected=True, metrics={}, performed=True,
                        methods=[], parameters="", proxy=False, format_line=format_line,
                        reason=f"补位 {gap['filled']} 个像元记录，剩余缺测 {gap['unresolved']} 个。"))
                continue
            if entry.get("backend")=="station_grid" or report.get("mutation_search") is not None:
                methods=report["methods"]
                title=recipe_name(methods)
                mutation=report.get('mutation_search')
                if mutation is not None:
                    from .result_summary import station_method

                    best=mutation.get('best') or {};metrics=dict(best.get('metrics') or {})
                    if metrics:metrics['count']=metrics.get('count') or metrics['denominator']
                    operations, source_family = station_method(best, paired=bool(mutation.get("paired_protocol")))
                    final=mutation.get('independent_evaluation') or {}
                    baseline=mutation.get('baseline_final') or {}
                    review=mutation.get('recommendation_review')
                    has_product=bool(mutation.get('product'))
                    delivered = (mutation.get("group_delivery") if has_product
                                 and mutation.get("delivery_status") == "GROUP_POLICY_ACCEPTED" else None)
                    if delivered:
                        steps = delivered["steps"]
                        family = delivered["family"]
                        label = {"dynamic":"动态分组", "uniform":"统一方案", "fixed":"固定分层"}[delivered["kind"]]
                        items.append(dict(task=entry["task"], title=f"{label} · {plan_name(steps, family)} · {mutation['station']}",
                            source_type=FAMILY_NAMES.get(family, "来源待核验"), family=label, rank=1,
                            selected=True, metrics=delivered["metrics"], methods=steps, steps=steps,
                            parameters="", proxy=False, format_line=format_line, performed=True,
                            selection_label="默认交付", selection_reference="独立确认期站点观测",
                            selection_reason="分组规则与算法在确认前固定，已通过独立确认和交付复核。",
                            reason="本次默认下载使用该方案。", audit=[f"默认文件 {delivered['default_file']}"]))
                    recommended=not delivered and bool(best) and has_product and (review is None or review['recommended'])
                    retained=has_product and mutation.get('delivery_status')=='BASELINE_RETAINED'
                    confirmation=(f"后段复核 RMSE {final['RMSE']:.4g}；背景对照 {baseline['RMSE']:.4g}；样本 {final['denominator']}（不参与选型）"
                        if 'RMSE' in final and 'RMSE' in baseline else '后段复核未完成')
                    audit=[f"公共搜索：{mutation.get('status')}；实际新变异执行 {mutation.get('mutation_actual_new_executions',0)}；提议/筛选尝试 {mutation.get('attempts',0)}",
                        '真实验证误差反馈选型；后段标签未用于拟合、候选推荐或搜索',
                        confirmation,
                        ('后段尚未证实改善（NOT_CONFIRMED）' if mutation.get('effect_confirmation')=='NOT_CONFIRMED'
                         else '效果核验：'+mutation.get('effect_confirmation','NOT_ASSESSED')),
                        '站点位置时间预测产品；不是整网格原生写回或模型运行']
                    if review is not None:
                        review_label={'TRIAL_AVAILABLE':'可试用；总体收益、局部风险或独立证据尚未确认',
                            'LOCAL_RISK_FAILED':'超过有依据的局部风险限值，保留基线',
                            'EVIDENCE_INSUFFICIENT':'评价样本不足，收益未确认',
                            'CONFIRMATION_FAILED':'后段复检未通过，增强方案不推荐',
                            'NO_STABLE_SELECTION_GAIN':'初筛收益不稳定，增强方案不推荐',
                            'QUALITY_FAILED':'质量检查未通过','SEARCH_INCOMPLETE':'搜索未完成',
                            'RECOMMENDED_WITHIN_OBSERVED_WINDOWS':'已通过当前观测窗口的复检，不保证未来效果'}.get(review['status'],review['status'])
                        audit.append('分块初筛＋一次独立复检：'+review_label+'（'+review['status']+'）；时间块不是独立统计重复')
                        audit.append('搜索目标：各时间块RMSE等权平均；缺块时只作探索诊断，不能推荐')
                    if not has_product:
                        reason='该站点未生成可交付产品。'
                        if detail := mutation.get('baseline_score_reason') or mutation.get('error') or mutation.get('stop_reason') or mutation.get('reason'):
                            reason += ' 停止原因：' + ('搜索预算已用完' if detail=='RESOURCE_BUDGET_EXHAUSTED' else str(detail))
                    elif retained:
                        failure = mutation.get("enhancement_failure")
                        reason = ("增强执行失败，已交付核验后的原始背景。原因：" + failure["error"]
                                  if failure else "增强方案未获推荐，本次交付原始背景。")
                    elif review is not None and not recommended:
                        reason='本次增强候选未获推荐。'
                    else:
                        reason='精度改善以独立复核记录为准。'
                    source_type = FAMILY_NAMES.get(source_family, "来源待核验")
                    algorithm = plan_name(operations, source_family) if operations else "未取得算法记录"
                    items.append(dict(task=entry['task'],title=f"{algorithm} · {mutation.get('station', '')}".strip(' ·'),
                        source_type=source_type if best else "",
                        family='实际数值变异',rank=2 if delivered else 1,selected=recommended,metrics=metrics,methods=operations,steps=operations,
                        parameters='',proxy=False,format_line=format_line,performed=bool(mutation.get('product')),audit=audit,
                        selection_reason='从已注册且契约相容的算法生成图，以真实验证误差选型；不是全局最优保证。',
                        selection_reference='隔离的中段验证观测',reason=reason))
                    if review is not None and not recommended and retained:
                        score=mutation.get('baseline_selection') or {}
                        raw=dict(score,count=score['denominator']) if {'RMSE','MAE','denominator'} <= score.keys() else {}
                        items.append(dict(task=entry['task'],title="保留原始背景",source_type="单源",rank=2,
                            selected=True,metrics=raw,methods=['source'],steps=['source'],parameters='',proxy=False,
                            selection_label='默认保留',selection_reason='增强方案未通过预先固定的分块复检关卡；不重新选图、不重抽样，默认保留背景。',
                            selection_reference='相同队列背景对照',
                            format_line=format_line,performed=bool(mutation.get('product')),audit=['推荐状态：'+review['status'],
                            '原始背景保留，不保证其绝对准确；不是利用复检重新挑选另一算法'],
                            reason='按预定规则保留原始背景。' if raw else '已保留原始背景，本次未记录完整的中段背景评分。'))
                    elif mutation.get('baseline_score_status')=='SCORED':
                        score=mutation['baseline_selection']
                        items.append(dict(task=entry['task'],title='保留原始背景 · '+str(mutation['station']),source_type="单源",
                            selected=False,metrics=dict(score,count=score['denominator']),methods=['source'],
                            parameters='',proxy=False,format_line=format_line,performed=True,
                            reason='在该站点的中段配对观测上计算，用作候选融合方案的对照。'))
                    continue
                score=report.get("heldout_correction")
                baseline=report.get("heldout_baseline")
                if not score:
                    items.append(dict(task=entry["task"],title=title,selected=False,metrics={},methods=methods,
                        parameters="",proxy=False,format_line=format_line,performed=True,
                        reason=f"配对成功，共 {report['matched_records']} 条。"))
                    continue
                selected=report["selected"]
                for rank,(name,metrics) in enumerate(sorted(
                        [("background",baseline),("corrected",score)],key=lambda item:(report['selection_baseline' if item[0]=='background' else 'selection_correction']['rmse'] if report.get('protocol')=='station_grid_chronological_v2' else item[1]['rmse'])),1):
                    items.append(dict(task=entry["task"],title=title if name=="corrected" else "原始格点单源基线",
                        source_type="融合" if name=="corrected" else "单源",rank=rank,selected=name==selected,
                        metrics=dict(RMSE=metrics["rmse"],MAE=metrics["mae"],count=metrics["count"]),
                        audit=([f"中段验证选型：背景RMSE {report['selection_baseline']['rmse']:.4g}，订正RMSE {report['selection_correction']['rmse']:.4g}",
                                '后段复核：'+report.get('effect_confirmation','未确认')+'；不参与选型；不代表区域空间泛化'] if report.get('protocol')=='station_grid_chronological_v2' else []),
                        methods=methods,steps=methods if name=='corrected' else ['spatial.source'],
                        alternative=(dict(RMSE=baseline['rmse'],count=baseline['count']) if name=='corrected'
                                     else dict(RMSE=score['rmse'],count=score['count'])),
                        parameters="",proxy=False,format_line=format_line,
                        selection_reason=('前段拟合、中段验证选型、后段仅复核；显示的后段误差不参与选择，验证未改善时保留背景场。' if report.get('protocol')=='station_grid_chronological_v2' else '比较同一批留出时刻的 RMSE；订正没有降低 RMSE 时保留单源基线。'),
                        selection_reference='已配对站点的时间留出样本',
                        reason="在同一批站点留出时刻比较误差，适用范围为已配对站点。"))
                continue
            weighted = str(report.get("method","")).startswith("fusion.uncertainty_weighted.")
            aligned=entry.get('backend')=='independent_alignment'
            if report.get("operation") not in {"align_time","align_space"} and not weighted and not aligned:
                continue
            if aligned:
                reason='按共同 UTC 日期和目标网格对齐，分别保留两份来源。'
            elif weighted:
                reason = "用原始 uncertainty 降低较不确定来源的权重，输出合成值和合成不确定度；统一关卡只核验覆盖/不确定度，未验证误差改善。"
            elif report.get('operation')=='align_time':
                reason='统一共同覆盖时段的时间间隔，保留时间轴与单位。'
            else:
                reason='统一网格坐标，保留各来源，便于逐格对照。'
            items.append(dict(task=entry["task"],title='保守重网格' if aligned else recipe_name(report["name"]),selected=False,metrics={},performed=True,
                methods=['spatial.regrid.conservative'] if aligned else report['name'],
                parameters="",proxy=False,format_line=format_line,reason=reason))
            if report.get('recommendation_review'):items[-1]['audit']=['统一复检：'+report['recommendation_review']['status'],report['recommendation_review']['reason']]
    for row in result.get("research_records",[]):
        if row.get("tool") == "wrf_station_gap" and row.get("outcome",{}).get('service')=='PlatformSearch':
            continue  # Already rendered above through the common search/candidate cards.
        if row.get("tool") == "wrf_station_gap" and row.get("outcome"):
            items.append(station_gap_card(row, format_line))
            continue
        if trial := row.get("development_scores"):
            baseline = trial.get("baseline")
            comparison = [f"同一开发样本的单源 RMSE {baseline['RMSE']:.5g}"] if baseline and baseline.get("RMSE") is not None else []
            items.append(dict(task=row["label"], title="开发试跑 · 有评分，整幅产物未通过",
                              selected=False, performed=True, metrics=trial["selected"]["metrics"],
                              methods=[], parameters="", proxy=False, format_line=format_line,
                              reason=f"{trial['evaluated']} 条图已试跑，{trial['scored']} 条有评分。独立确认尚未完成。",
                              audit=comparison))
        status = {"PASS":"已执行","PARTIAL":"部分方案完成","BLOCKED":"条件不足"}.get(row["status"],row["status"])
        reason = row.get("reason") or f"原版服务返回 {row['status']}，已读回 {len(row.get('readback',[]))} 份 NetCDF。"
        outcome = row.get("outcome", {})
        deployment = outcome.get("current_input_deployment", {})
        fallback = deployment.get("candidate_background_fallback") or {}
        records = (outcome.get("selected_graph") or {}).get("records", {})
        review = outcome.get("recommendation_review") or {}
        baseline_retained = outcome.get("delivery_status") == "BASELINE_RETAINED"
        candidate = outcome.get("candidate_product")
        if not baseline_retained:
            candidate = candidate or outcome.get("product")
        elif not candidate or candidate == outcome.get("product"):
            # product.nc is the retained baseline, never the missing fusion file.
            candidate = None
            status = "默认交付 · 单源背景"
            reason = "独立验收尚未推荐融合产物，默认交付单源背景 product.nc。"
        best = outcome.get("best") or {}
        all_background = bool(fallback) and fallback["time_count"] == fallback.get("total_time_count")
        if (row.get("tool") == "platform_search" and best.get("source_family") == "MULTISOURCE"
                and candidate and records and not all_background):
            steps = [record["operation"] for record in records.values()]
            methods = [step for step in steps if step not in {"spatial.source", "spatial.observations", "spatial.auxiliary"}]
            file = str(candidate).replace(chr(92), "/").rsplit("/", 1)[-1]
            if review.get("recommended"):
                delivery = "已通过推荐验收，作为默认产物"
            elif review.get("status") == "TRIAL_AVAILABLE":
                delivery = "可试用，独立验收尚未推荐"
            else:
                delivery = "已生成，独立验收尚未推荐"
            detail = f"下载包内 {file}。{delivery}。"
            if fallback:
                count = fallback["time_count"]
                total = fallback.get("total_time_count")
                coverage = f"共 {total} 个时刻，{total - count} 个采用融合计算。" if total else "具备条件的时刻采用融合计算。"
                detail += f" {coverage}{count} 个时刻缺同期站点观测，使用原背景，逐时标记。"
            title = plan_name(methods or steps, "MULTISOURCE")
            if baseline_retained:
                title = "融合产物 · " + title
            items.append(dict(task=row["label"], title=title, source_type="融合",
                              selected=False, performed=True, metrics={}, methods=steps,
                              parameters="", proxy=False, format_line=format_line, reason=detail))
            if baseline_retained:
                reason = "独立验收尚未推荐融合产物，默认交付单源背景 product.nc。融合产物已单独保留。"
                status = "默认交付 · 单源背景"
            else:
                continue
        elif all_background:
            reason += " 所有时刻均保留原背景，未产生有效融合时段。"
        items.append(dict(task=row["label"],title=status,selected=False,metrics={},methods=[],
                          performed=row['status'] in {'PASS','PARTIAL'},
                          parameters="",proxy=False,format_line=format_line,reason=reason))
    if not items:
        title = "保守重网格" if result.get("mode") == "independent_alignment" else "输出格式与转换"
        items.append(dict(task="", title=title, selected=False, metrics={},
                          methods=['spatial.regrid.conservative'] if result.get('mode')=='independent_alignment' else [],parameters="",
                          performed=result.get('mode')=='independent_alignment',
                          proxy=False, format_line=format_line, reason=check["conversion_reason"]))
    return items


def preparation_summaries(result):
    """Describe operations verified by the original handoff, including no-score runs."""
    from .recommendations import recipe_name

    manifest=result.get('manifest') or {}
    preparation=manifest.get('preparation') or {}
    admission=preparation.get('source_admission') or {}
    summaries=[]
    adaptation=preparation.get('adaptation') or admission.get('adaptation') or []
    for row in adaptation:
        if row.get('status')!='ADAPTED_AWAITING_ADMISSION' or not row.get('product'):
            continue
        titles={
            'coordinate_equivalence':'坐标排序与等价整理',
            'strict_time_concatenation':'时间分片顺序拼接',
            'rate_interval_integral':'降水率按时间区间积分',
        }
        operations=[titles[item['operation']] for item in row.get('operations',[]) if item.get('operation') in titles]
        detail=f"已回读 {row.get('time_records','未知数量')} 条时间记录，单位 {row.get('units') or '未注明'}。该预处理没有候选评分。"
        summaries.append(dict(task=row.get('source_id'),title=' → '.join(operations) or '降水适配',
                              reason=detail,performed=True,steps=['engineering.precipitation_adaptation']))
    for task in preparation.get('tasks',[]):
        execution=task.get('result') or (task.get('execution') or {}).get('result') or {}
        if execution.get('status')=='UNCHANGED_COMPLETE_INPUT':
            summaries.append(dict(task=task.get('field'),title='保留完整单源',performed=True,
                reason=execution.get('reason') or '通过数据检查后保留原有数据和分辨率。',steps=['spatial.source']))
        elif task.get('operation') and (manifest.get('component_format_generated') or manifest.get('native_writeback_verified')):
            summaries.append(dict(title=recipe_name([task['operation']]),performed=True,
                reason='原生文件已写出并回读，清单记录的是格式或写回校验。'))
    if manifest.get('status')=='PROJECT_UPDATED' and preparation.get('route')=='bound_multirun_multigrid_meteorology_v1':
        summaries.append(dict(title='同刻观测局部残差校正',performed=True,
            reason='已在有观测支持的区域完成局部校正并回读工程副本。'))
    if manifest.get('status')=='CONVERTED':
        summaries.append(dict(title='模型原生格式转换',performed=True,
            reason='转换器已提供原生输出文件及格式校验记录。',steps=['format.normalize']))
    if manifest.get('status')=='ENGINEERING_INSPECTED':
        blocked=(admission.get('weather') or {}).get('blocked_search') or {}
        reason=blocked.get('reason') or '本次交付记录为工程资料盘点，没有可确认的工程融合或写回成果。'
        summaries.append(dict(task='原版工程',title='工程盘点',performed=True,reason=reason))
    return summaries


def _uniform_summary(regime, routing):
    """The third comparison column holds the frozen policy even without a split."""
    verdict = regime["verdict"]
    delivery = regime.get("group_delivery_status")
    if verdict == "PRUNED_TO_GLOBAL":
        reason = {
            "insufficient_support": "开发样本不足，保留背景。",
            "no_uniform_gain": "统一方案未显示稳定收益，保留背景。",
        }.get(routing.get("reason"), "统一方案未通过开发复核，保留背景。")
    elif verdict == "UNIFORM_VALIDATED":
        reason = f"统一方案通过独立复核（{verdict}）。"
    else:
        reason = f"统一方案未通过独立复核（{verdict}）。"
    if delivery:
        outcome = {
            "RECOMMENDED_WITHIN_OBSERVED_WINDOWS": "默认交付统一方案",
            "TRIAL_AVAILABLE": "统一方案仅供试用",
            "COMPARISON_ONLY": "统一方案仅供对照",
        }.get(delivery, "统一方案未获默认交付")
        reason += f"{outcome}（{delivery}）。"
    scores = regime.get("three_way_confirmation") or {}
    for field, name in (("global_best", "全局"), ("fixed_stratum", "固定分层"),
                        ("dynamic_regime", "冻结方案")):
        rmse = (scores.get(field) or {}).get("RMSE")
        if isinstance(rmse, (int, float)) and isfinite(rmse):
            reason += f"{name} RMSE={rmse:.4g}。"
    return dict(task=regime.get("task", "regime:partition"), title="统一方案复核 · 未启动动态分组",
                performed=True, steps=["regime.uniform_review"], reason=reason)


def _grid_proxy_summary(review, files):
    """A proxy artifact is separate from the default and from observation-based skill."""
    verdict = review["verdict"]
    label = {"UNIFORM_VALIDATED": "统一方案通过网格重建复核",
             "FIXED_VALIDATED": "固定分层方案通过网格重建复核",
             "DYNAMIC_VALIDATED": "动态分组方案通过网格重建复核"}.get(verdict, "网格重建复核未选出增强方案")
    reason = f"{label}（{verdict}）。该复核仅检验网格重建能力，未验证独立实测精度。"
    if files.get("default_product"):
        reason += f"默认文件 {files['default_product']}。"
    if files.get("group_product"):
        reason += f"对照文件 {files['group_product']}。对照文件未替换默认文件。"
    else:
        reason += "未记录网格对照文件。"
    scores = review.get("three_way_confirmation") or {}
    for key, name in (("global_best", "全局"), ("fixed_stratum", "固定分层"),
                      ("dynamic_regime", "冻结方案")):
        rmse = (scores.get(key) or {}).get("RMSE")
        if isinstance(rmse, (int, float)) and isfinite(rmse):
            reason += f"{name} RMSE={rmse:.4g}。"
    direct = (review.get("uniform_routing") or {}).get("launch_groups") is False
    return dict(task=files.get("task") or review.get("task", "windowed_grid_fusion"),
                title="网格重建复核 · 代理评价", reason=reason, performed=True, proxy=True,
                steps=["regime.uniform_review" if direct else "regime.dynamic_partition"])


def selection_summaries(items, failures, recommendations, *, result=None):
    """Summarize recorded outcomes without treating AI recommendations as winners."""
    from .recommendations import recipe_name

    summaries = []
    for row in items:
        if row['selected'] and row['metrics']:
            summaries.append(dict(task=row['task'], title=row['title'], source_type=row.get("source_type"), metrics=row['metrics'],
                reason=row['selection_reason'], reference=row.get('selection_reference'),
                parameters=row['parameters'],seed_usage=row.get('seed_usage'),
                **({'selection_label': row['summary_label']} if 'summary_label' in row else {}),
                steps=row.get('steps',row.get('methods',[])),alternative=row.get('alternative'),proxy=row['proxy']))
        elif row.get('performed'):
            summary=dict(task=row['task'],title=row['title'],source_type=row.get("source_type"),reason=row['reason'],performed=True,
                         steps=row.get('steps',row.get('methods',[])))
            if summary not in summaries:
                summaries.append(summary)
    result=result or {}
    regime=result.get('dynamic_regime_report')
    routing = regime.get('uniform_routing') if isinstance(regime, dict) else None
    grid_rows = []
    for item in result.get("original_report") or ():
        if not isinstance(item, dict):
            continue
        entries = item.get("report", [item])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            review = entry.get("group_review") if isinstance(entry, dict) else None
            if (isinstance(review, dict) and review.get("verdict")
                    and review.get("reference_basis") == "reduced_scale_grid_proxy"):
                grid_rows.append(_grid_proxy_summary(review, entry))
    summaries.extend(grid_rows)
    if (isinstance(regime, dict) and regime.get("verdict")
            and regime.get("reference_basis") == "reduced_scale_grid_proxy"):
        if not grid_rows:
            summaries.append(_grid_proxy_summary(regime, regime))
    elif isinstance(routing, dict) and routing.get("launch_groups") is False and regime.get("verdict"):
        summaries.append(_uniform_summary(regime, routing))
    elif isinstance(regime, dict) and regime.get('verdict'):
        three_way=regime.get('three_way_confirmation') or {}
        g_rmse=(three_way.get('global_best') or {}).get('RMSE')
        f_rmse=(three_way.get('fixed_stratum') or {}).get('RMSE')
        d_rmse=(three_way.get('dynamic_regime') or {}).get('RMSE')
        verdict=regime.get('three_way_verdict', regime.get('verdict'))
        reason=(
            f"判定 {verdict}（规则来源 {regime.get('rule_origin', 'unknown')}）。"
            f"全局 RMSE={g_rmse:.4g}" if isinstance(g_rmse, (int, float)) else f"判定 {verdict}。"
        )
        if isinstance(f_rmse, (int, float)) and isinstance(d_rmse, (int, float)):
            reason += f"，固定分层 RMSE={f_rmse:.4g}，动态条件分群 RMSE={d_rmse:.4g}。"
        if "daily_delivery" in regime:
            verdict_status = regime.get("group_delivery_status", regime.get("verdict"))
            reason += f" 三方比较仅用于对照，独立交付复核结果为 {verdict_status}。"
        wins=three_way.get('dynamic_block_wins_vs_global')
        if wins:
            reason += f" 独立分块胜率（vs全局）{wins}。"
        summaries.append(dict(
            task=regime.get('task', 'regime:partition'),
            title='动态条件分群 · 三方对照结论',
            performed=True,
            steps=['regime.dynamic_partition'],
            reason=reason,
        ))
    for task,search in searches(result).items():
        evidence=search.get('evidence',{})
        frontier=search.get('reference_frontier') or evidence.get('reference_frontier')
        if frontier and frontier.get('keys'):
            has_intermediate='intermediate_RMSE' in frontier.get('metrics',[])
            dimensions='参考误差、梯度结构和中间尺度误差' if has_intermediate else '参考误差和梯度结构'
            reason=(f"按{dimensions}比较，得到 {len(frontier['keys'])} 个互有优势的方案。"
                    if frontier.get('tradeoff') else f'按{dimensions}比较，优选方案一致。')
            summaries.append(dict(task=task,title='空间误差与细节联合筛选',performed=True,
                reason=reason+'结论限于当前参考和评价样本。'))
        middle=search.get('intermediate_scale') or evidence.get('intermediate_scale')
        if middle and middle.get('status')=='PASS':
            single=middle['scores']['SINGLE_SOURCE']['RMSE']
            multi=middle['scores']['MULTISOURCE']['RMSE']
            summaries.append(dict(task=task,title='中间尺度分辨率对比',performed=True,
                reason=f"在同一中间网格的 {middle['count']} 个有效格点样本上，单源 RMSE 为 {single:.5g}，"
                       f"融合 RMSE 为 {multi:.5g}。两者均对照同一份原生细网格参考的面积聚合值。"))
        elif middle and (evidence.get('evaluation_protocol') or {}).get('intermediate_scale'):
            summaries.append(dict(task=task,title='中间尺度分辨率对比',performed=True,
                reason='本次缺少可供单源和融合共同评分的中间尺度证据。'))
        scope=search.get('scope_report') or search.get('evidence',{}).get('scope_report')
        if not scope:continue
        for comparison in scope.get('comparisons',[]):
            if comparison.get('status')!='EVALUATED':continue
            phase='独立复检' if comparison['phase']=='confirmation' else '选优样本'
            name='DS推荐' if comparison['candidate'].startswith('ds_') else '搜索选中方案'
            examples='；'.join(f"{r['block']}："+{'candidate':'候选较好','baseline':'基线较好','equivalent':'相当'}[r['lower_error']]
                for r in comparison['blocks'][:4])
            summaries.append(dict(task=task,title=f'{name}与基线 · {phase}范围对比',performed=True,
                reason=f"候选较好 {comparison['candidate_better']} 块；基线较好 {comparison['baseline_better']} 块；相当 {comparison['equivalent']} 块。{examples}。完整范围见下载包的范围对照记录；不代表未观测区域精度。"))
    for task, row in result.get('other_searches',{}).items():
        reason=('按同一评价条件下的实测目标值排序；误差等价时优先结构更简单的方案。'
                if row.get('validation_best_delivered') is not False else
                '交付方案由后端通过部署核验后选定；可能与评价阶段的第一名不同。')
        summaries.append(dict(task=task,title=recipe_name(row['steps']) if row['steps'] else '保留来源场',
            metrics=row['metrics'],reason=reason,performed=True,steps=row['steps'] or ['spatial.source'],
            search_note='已记录实际变异执行。' if row['mutation_executed'] else '未记录新的变异候选执行。'))
        if row.get('recommendation_review'):
            summaries[-1]['reason']+=' 统一复检：'+row['recommendation_review']['status']+'；未证实环境精度提升。'
    summaries.extend(preparation_summaries(result))
    for failure in failures:
        task = (failure.get('task') if isinstance(failure,dict) else None) or '本次任务'
        recipes = dict.fromkeys(recipe_name(row['steps']) for row in recommendations if row['task'] == task)
        reason = (failure.get('reason') if isinstance(failure,dict) else str(failure)) or '后台未返回具体失败原因。'
        if reason in {"'time_bounds'", '"time_bounds"'}:
            reason = '本地处理时未找到时间区间字段 time_bounds。'
        summaries.append(dict(task=task, title='处理失败 · 未选出算法', reason=reason, failed=True,
            proposed='；'.join(recipes)))
    if not summaries:
        summaries.append(dict(title='未产生算法评分',
            reason='本次结果没有可展示的候选选优记录。实际执行的操作见下方处理记录。'))
    explainable=[row for row in summaries if row.get('steps')]
    for number,row in enumerate(explainable[:8],1):
        row['review_id']=f'P{number}'
    return summaries


def public_plans(summaries):
    """Send only stable operation names and aggregate scores for finished plans."""
    from .recommendations import ALGORITHM_NAMES

    allowlist={**ALGORITHM_NAMES,**{key:label for key,(label,_) in METHODS.items()}}

    def scores(values):
        return {key:values[key] for key in ('RMSE','MAE','count','objective')
                if type(values.get(key)) in (int,float) and isfinite(values[key])}

    plans=[]
    for row in summaries:
        if not row.get('review_id'):
            continue
        steps=row['steps']
        if not all(step in allowlist for step in steps):
            continue
        metrics=scores(row.get('metrics') or {})
        alternative=scores(row.get('alternative') or {})
        plan=dict(id=row['review_id'],steps=[allowlist[step] for step in steps],scores=metrics,
                  grid_proxy=row.get('proxy',False))
        if row.get('reference') in (*SELECTION_REFERENCES.values(),'已配对站点的时间留出样本'):
            plan['evaluation_reference']=row['reference']
        if metrics.get('count') and alternative.get('count')==metrics['count'] and 'RMSE' in alternative:
            plan['alternative_RMSE']=alternative['RMSE']
        plans.append(plan)
    return plans


def review_request(check, items, *, summaries=()):
    """Only fixed format/category labels and bundled model-profile fields can leave the machine."""
    known_formats = set(FORMATS.values()) | {"Text", "原版工程交付包", "模型专用产物", "其他产物"}
    final=check.get('final_check') or {}
    native=final.get('native',{})
    weather=final.get('format',{}).get('weather_files',{})
    format_detail=check.get('format_conversion') or {}
    return dict(stage="output_check", target_model=check["model"], zip_readable=check["zip_readable"],
                task_scope='component_conversion' if check.get('component_only') else 'data_only' if not check['model'] or check.get('task_scope') == 'wrf_station_gap' else 'model_project',
                final_model_check=dict(model_requirements=final.get('model_requirements'),
                    format_status=final.get('format',{}).get('status'),format_errors=final.get('format',{}).get('errors',[])[:10],
                    format_scope=final.get('format',{}).get('scope'),
                    native_files_checked=final.get('format',{}).get('native_files',{}),
                    project_status=final.get('project',{}).get('status'),
                    project_reason=final.get('project',{}).get('reason'),
                    project_errors=final.get('project',{}).get('validation',{}).get('errors',[])[:10],
                    declared_version=final.get('project',{}).get('validation',{}).get('declared_version'),
                    weather_files_checked=len(weather),weather_failures=sum(r['status']=='FAIL' for r in weather.values()),
                    native_resources=final.get('input_dependency_scope',{}).get('resources',[])[:200],
                    omitted_native_resources=max(0,len(final.get('input_dependency_scope',{}).get('resources',[]))-200),
                    active_control_bindings=final.get('input_dependency_scope',{}).get('control_bindings',[])[:200],
                    native={key:native.get(key) for key in ('status','reason','engine_id','program_sha256','returncode','fresh_success_marker','model_read_confirmed','trial_start','trial_end','full_simulation_verified')},
                    native_log_tail=native.get('log_tail','')[-1800:],
                    scientific_status=final.get('scientific_definitions',{}).get('status'),
                    working_assumptions=[{key:a.get(key) for key in ('status','rule','original_model_day_verified')}
                        for a in final.get('scientific_definitions',{}).get('assumptions',[])]),
                local_native_ready=check["native_ready"], files=check["files"][:60],
                omitted_file_count=max(len(check["files"])-60, 0),
                archive_formats=check["archive_formats"],
                source_formats=[f for f in check["source_formats"] if f in known_formats],
                target_format=check["target_format"] if check["target_format"] in known_formats else "其他产物",
                actual_output_formats=[fmt for fmt in format_detail.get('target_formats',[]) if fmt in known_formats],
                model_requirements=[dict(role=r["role"], missing_field_matches=r["missing"],
                                         structure_needs_check=r["structure_needs_check"])
                                    for r in check["requirements"]],
                methods=sorted({op for item in items for op in item["methods"] if op in METHODS}),
                selected_plans=public_plans(summaries),
                physical_reference="grid_proxy" if any(item["proxy"] for item in items) else "unspecified")


def validate_review(output, *, plan_ids=()):
    if not isinstance(output, dict) or not isinstance(output.get("conversion_benefit"), str):
        raise ValueError("输出复核响应缺少转换说明")
    if output.get("verdict") not in {"ready", "needs_inputs", "needs_verification"}:
        raise ValueError("输出复核响应缺少可用性判断")
    clean = {"verdict": output["verdict"], "conversion_benefit": output["conversion_benefit"].strip()[:420]}
    for key in ("missing_data", "missing_information"):
        value = output.get(key)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError("输出复核响应缺少数据或信息检查")
        clean[key] = list(dict.fromkeys(item.strip()[:170] for item in value if item.strip()))[:8]
    explanations={}
    rows=output.get('plan_explanations')
    for row in rows if isinstance(rows,list) else []:
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or row['id'] not in plan_ids:
            continue
        benefit,limits=row.get('benefit'),row.get('limits')
        if isinstance(benefit,str) and benefit.strip() and isinstance(limits,str) and limits.strip():
            explanations.setdefault(row['id'],dict(benefit=benefit.strip()[:420],limits=limits.strip()[:250]))
    if explanations:
        clean['plan_explanations']=explanations
    return clean


def availability_text(check, review=None):
    if check.get('task_scope') == 'wrf_station_gap':
        lines = ['WRF 同时段站点气温补缺 · 本地检查完成']
        lines.extend(check['notes'])
        return '\n'.join(lines)
    model = {"swat_plus":"SWAT+", "wrf":"WRF", "cmaq":"CMAQ", "camx":"CAMx",
             "calpuff":"CALPUFF", "modflow6":"MODFLOW 6"}.get(check["model"], "目标模型")
    if not check["model"]:
        lines = ["本次仅进行数据处理；未请求模型工程转换或运行。"]
    elif check["native_ready"]:
        lines = [f"模型可用性 · 已通过 {model} 本地原生输入校验"]
    else:
        lines = [f"模型可用性 · 尚不能确认可直接供 {model} 使用"]
    gate=check.get('final_check')
    if gate:
        labels={'PASS':'通过','FAIL':'未通过','UNKNOWN':'未确认','ERROR':'检查异常','NOT_RUN':'未运行','NOT_REQUESTED':'本次未请求（仅组件转换）','NOT_RECHECKED':'原流程已有运行记录，本关卡未复核'}
        native=gate.get('native',{})
        lines=[f"原生格式检查 · {labels.get(gate['format']['status'],gate['format']['status'])}",
            f"工程引用检查 · {labels.get(gate['project']['status'],gate['project']['status'])}",
            f"模型实际试读 · {labels.get(native['status'],native['status'])}"]
        if native.get('model_read_confirmed'):
            lines.append('已由匹配版本模型完成短时试运行；原模拟期完整运行和精度未验证。')
        elif native.get('reason'):lines.append('试读说明 · '+native['reason'])
        if gate.get('project',{}).get('reason'):lines.append('工程说明 · '+gate['project']['reason'])
        if gate.get('scientific_definitions',{}).get('status')=='WORKING_ASSUMPTIONS':
            lines.append('科学定义 · 含明确工作假设，不等于作者原始定义已证实。')
    continuation=check.get('continuation') or {}
    from ecodata.core.recovery import descriptions
    for row in descriptions(check.get('automatic_recovery')):
        lines.append('自动补救 · '+row['status']+' · '+row['source']+'：'+row['reason'])
    if continuation:
        completed='、'.join(continuation.get('completed_steps',[])) or '无'
        lines.append('分步处理 · '+continuation['status']+'；已完成：'+completed)
        for row in continuation.get('decisions',[]):
            lines.append(row['target']+' · '+row['action']+'：'+row['reason'])
    if check.get('processing_completed') is False:
        lines.insert(0,'尚未生成数据产品；可下载具体缺项和处置记录，不能当作融合或转换完成。')
    missing = [f"{r['title']}（{', '.join(r['missing'])}）" for r in check["requirements"] if r["missing"]]
    if missing and not check["native_ready"]:
        lines.append("数据待补或待映射 · " + "；".join(missing))
    pending = list(check["notes"])
    unresolved = [r["title"] for r in check["requirements"] if r["structure_needs_check"]]
    trial_passed=bool(gate and gate.get('native',{}).get('model_read_confirmed'))
    if unresolved and not check["native_ready"] and not trial_passed:
        pending.append("需核对的输入结构包括 " + "、".join(unresolved))
    if not check["native_ready"] and check["model"] and not check.get('component_only'):
        pending.append('原模拟期完整运行、未覆盖的条件和科学定义仍需核验' if trial_passed else '目标模型的原生文件、输入绑定和完整工程配置仍需核验')
    if review:
        if review["verdict"]=="ready" and not check["native_ready"]:
            pending.append("完整模型输入仍以本地校验为准")
        if review["verdict"]!="ready" and check["native_ready"]:
            pending.append("输出包复核还有待确认事项")
        if review["missing_data"]:
            lines.append("待核对数据 · " + "；".join(review["missing_data"]))
        pending.extend(review["missing_information"])
    if pending:
        lines.append("待确认信息 · " + "；".join(dict.fromkeys(pending)))
    if not missing and not pending and (not review or not review["missing_data"]):
        lines.append("数据和配置信息 · 当前检查未发现缺项")
    return "\n".join(lines)
