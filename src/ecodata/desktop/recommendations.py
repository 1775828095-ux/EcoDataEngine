"""Build and validate recommendations for the operations released on page one."""
from copy import deepcopy
import json

from ecodata.core.exceptions import EcoDataError

from .scan import assert_current
from .service import ALGORITHMS
from .pair_processing import REGISTERED_SPACE, SPATIAL_SEEDS

ENGINEERING = {
    "engineering.precipitation_adaptation": "原版降水产品适配：核对统计区间、积分为日累计量并保留原始网格",
    "engineering.port_binding": "原版工程端口匹配：核对目标支持与统计日界",
    "engineering.port_search": "原版端口变异寻优：工程端口和验证条件满足后运行",
}
ALIGNMENT = {
    "spatial.regrid.conservative": "原版保守重网格：按覆盖面积将单元均值或通量对齐到目标网格",
    "fusion.series_missing_fallback": "保留主源观测，仅在缺测处用同区间的对齐备用源补位",
    "raster_task.spatial.bilinear": "双线性重采样",
    "raster_task.spatial.nearest": "最近邻重采样",
    "temporal.semantic": "原版 SemanticTimeResampler，按时间统计语义重采样",
    "temporal.semantic.nearest": "原版 SemanticTimeResampler，瞬时值按最近时间重采样",
    "temporal.wide_table_interpolation": "原版宽表时间插值，按站点处理并保留 QC 标识",
    REGISTERED_SPACE: "原版坐标转换与真实位置采样",
    "fusion.uncertainty_weighted.nearest": "投影最近邻对齐后按已声明的不确定度作反方差加权",
    "fusion.uncertainty_weighted.bilinear": "投影双线性对齐后按已声明的不确定度作反方差加权",
    "reference.native_grid_support": "原版卫星 QA 筛选、投影转换与目标尺度面积聚合",
}

from .station_grid import NAMES as STATION_METHODS
from .statistical_preprocessing import METHODS as STATISTICAL_METHODS

PREPARATION = {
    "scale.semantic_stack":"各变量按自身支持域分别对齐，保留单位，不直接融合不同物理量",
    "units.harmonize":"原版物理单位换算",
    "format.normalize":"原版读取器转换为统一结构",
    "format.netcdf":"原版结构转换后导出 NetCDF",
    "format.parquet":"原版结构转换后导出 Parquet",
    "format.hdf5_netcdf":"原版结构转换后导出 HDF5-NetCDF",
    "format.excel":"原版结构转换后导出 Excel",
    "format.geojson":"原版矢量及坐标系转换后导出 GeoJSON",
    **STATION_METHODS,
    **STATISTICAL_METHODS,
}

ALGORITHM_NAMES = {
    "scale.semantic_stack":"跨变量语义尺度对齐",
    "spatial.source": "保留单源",
    **PREPARATION,
    "spatial.regrid.conservative": "保守重网格",
    "spatial.blend": "加权融合",
    "fusion.series_missing_fallback": "备用源逐缺口补位",
    "bias.prior_series_affine": "历史实测线性偏差订正",
    "bias.prior_series_ratio": "历史实测比例订正",
    "bias.prior_series_monthly_ratio": "历史实测分月比例订正",
    "bias.xsdba_scaling": "xsdba 先验均值/比例校准",
    "bias.xsdba_eqm": "xsdba 经验分位数映射 (EQM)",
    "bias.xsdba_dqm": "xsdba 去趋势分位数映射 (DQM)",
    "bias.xsdba_qdm": "xsdba 分位数增量映射 (QDM)",
    "bias.xsdba_extreme": "xsdba 极值尾部订正",
    "quality.robust_spike_mask": "稳健离群尖峰掩膜",
    "constraint.series_nonnegative": "物理非负约束",
    "constraint.declared_range_projection": "声明物理值域投影",
    "spatial.idw": "反距离权重插值（IDW）",
    "spatial.residual_idw": "残差反距离权重融合",
    "raster_task.spatial.bilinear": "双线性重采样",
    "raster_task.spatial.nearest": "最近邻重采样",
    "temporal.semantic": "按时间语义重采样",
    "temporal.semantic.nearest": "时间最近邻重采样",
    "temporal.wide_table_interpolation": "站点表时间线性插值",
    REGISTERED_SPACE: "坐标归一与位置对齐",
    "fusion.uncertainty_weighted.nearest": "最近邻对齐 + 反方差加权",
    "fusion.uncertainty_weighted.bilinear": "双线性对齐 + 反方差加权",
    "reference.native_grid_support": "卫星质量筛选与网格聚合",
    "engineering.precipitation_adaptation": "降水产品适配",
    "engineering.port_binding": "工程端口匹配",
    "engineering.port_search": "工程端口变异寻优",
}

def recipe_name(steps):
    return " + ".join(ALGORITHM_NAMES.get(step,step) for step in steps)


def is_private_fusion_candidate(row):
    return (row.get("task", "").endswith(":fusion")
            and not row.get("field_workflow") and not row.get("station_baseline")
            and row.get("final_verified_recommendation") is not True
            and not row.get("search_admission"))


def display_record(row):
    if is_private_fusion_candidate(row):
        return dict(task=row["task"], status=row.get("execution_release", {}).get("status", "pending"))
    return {key: value for key, value in row.items() if key != "local_recipe_options"}


def attach_samples(scan, pairs):
    from .holdout_plan import export_field
    from .sample_values import RECOMMENDATION_SAMPLE_LIMIT
    from .workflow_resources import protected_metadata

    samples={}
    for pair in pairs:
        for field in pair.get("pair_details",[]):
            fid=field.get("id","")
            if fid not in pair["fields"]:
                continue
            if protected_metadata(field):
                field.update(perturbed_samples=[], recommendation_sample_basis="protected_input")
                continue
            if fid not in samples:
                try:
                    source,variable=fid.split(".")
                    index=int(source[1:])-1
                    offset=int(variable[1:])-1
                    if min(index,offset)<0:
                        raise ValueError("invalid field")
                    row=scan["rows"][index]
                    selected=row["fields"][offset]
                    if any(protected_metadata(item) for item in (row, row.get("metadata", {}), selected)):
                        payload = dict(basis="protected_input", perturbed_samples=[])
                    else:
                        payload=export_field(scan,index,selected,phase="recommendation",limit=RECOMMENDATION_SAMPLE_LIMIT)
                    samples[fid]=(
                        payload.get("perturbed_samples",[]),
                        (payload.get("sampling") or {}).get("basis") or payload.get("basis"),
                    )
                except (EcoDataError,OSError,ValueError,TypeError,KeyError,IndexError,OverflowError,RuntimeError,ImportError):
                    samples[fid]=([], "sample_unavailable")
            field["perturbed_samples"],field["recommendation_sample_basis"]=samples[fid]


def make_request(scan, approved, checked, gated, *, local_checks=(), include_samples=True, sampled_workflow=False,prepared_graph_service=True):
    from .sampling_plan import recommendation_metadata
    from .discovery import engineering_fusion_targets
    from .recipe_trials import BLEND, FILL
    from .station_grid import BIAS
    assert_current(scan)
    pairs={pair["id"]:pair for pair in approved["candidates"] if isinstance(pair,dict) and isinstance(pair.get("id"),str)}
    documents=approved.get("engineering_documents",[])
    documents=documents if isinstance(documents,list) else []
    required = engineering_fusion_targets(approved)
    covered_requirements = set()
    tasks=[]
    for result in checked:
        cid,action=result["candidate"],result["action"]
        original=result.get("next_step")=="original_workbench"
        alignment_plan=result.get("next_step")=="alignment_then_fusion"
        task=gated.get((cid,action),{})
        reference=task.get("route")=="native_reference_search"
        advisory=(alignment_plan and not task) or result.get("next_step")=="recommendation_only"
        if result["status"]!="通过" and not original and not advisory and not reference:
            continue
        pair=deepcopy(result['field_group_context'] if 'field_group_context' in result else pairs[cid])
        if reference:
            from .reference_search import ALIGNMENT as REFERENCE_ALIGNMENT
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.algorithms.spatial_registry_binding import field_operations, operations
            reg_ref = platform_registry()
            ref_ops = ["spatial.blend", "spatial.residual_idw", "spatial.idw"]
            for aid in (*operations(reg_ref), *field_operations(reg_ref)):
                if aid not in ref_ops:
                    ref_ops.append(aid)
            recipes=[[REFERENCE_ALIGNMENT,method] for method in ref_ops]
        elif advisory:
            recipes=[]
        elif task.get("recipe_steps"):
            recipes=task["recipe_steps"]
        elif task.get("route")=="pair_processing":
            recipes=([([time] if time else [])+[method,seed]
                      for time in task.get("time_methods",[None]) for method in task["methods"] for seed in SPATIAL_SEEDS]
                     if action=="fusion" else [[method] for method in task["methods"]])
            recipes.extend([method] for method in task.get("weighted_methods",[]))
            field_rows=[scan["rows"][index] for index,_ in task["fields"]]
            prep=[]
            if result.get("unit_check",{}).get("status")=="convertible":
                prep.append("units.harmonize")
            if len({row["format"] for row in field_rows})>1:
                prep.append("format.normalize")
            recipes=[[*prep,*recipe] for recipe in recipes]
        elif task.get("route")=="observation_gap_search":
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.algorithms.spatial_registry_binding import field_operations, operations
            reg_gap = platform_registry()
            gap_ops = ["spatial.idw", "spatial.residual_idw"]
            for aid in (*operations(reg_gap), *field_operations(reg_gap)):
                if aid not in gap_ops:
                    gap_ops.append(aid)
            recipes=[[seed] for seed in gap_ops]
        elif task.get("route")=="independent_alignment":
            recipes=[["spatial.regrid.conservative"]]
        elif task.get("route")=="independent_grid_search":
            recipes=[["spatial.regrid.conservative","fusion.series_missing_fallback","spatial.blend"],
                     ["spatial.regrid.conservative","fusion.series_missing_fallback"]]
        elif original:
            if approved["target_model"]["id"]=="swat_plus":
                recipes=[["engineering.precipitation_adaptation","engineering.port_binding","engineering.port_search"]] if action=="fusion" else [["engineering.precipitation_adaptation","engineering.port_binding"]]
            else:
                recipes=[["engineering.port_binding"]]
            if action=='fusion':
                # Concrete existing estimators from the full executable registry,
                # not hardcoded 3-seed presets. Applicability is checked after binding.
                from ecodata.algorithms.platform_search import platform_registry
                from ecodata.algorithms.spatial_fusion_task import COMPONENTS, graph_components
                from ecodata.algorithms.spatial_registry_binding import field_operations, operations
                reg = platform_registry()
                prefix=recipes[0][:-1] if recipes[0][-1]=='engineering.port_search' else recipes[0]
                pool = [op for op in ('spatial.blend', 'spatial.residual_idw', 'spatial.idw') if op in COMPONENTS]
                for aid in (*operations(reg), *field_operations(reg), *graph_components(reg)):
                    if aid not in pool and aid not in {'spatial.source', 'spatial.observations', 'spatial.auxiliary'}:
                        pool.append(aid)
                recipes=[[*prefix,op] for op in pool]
        elif action=="fusion":
            recipes=[[algorithm] for algorithm in task["state"]["eligible"]]
        elif action=="align_time":
            recipes=[["temporal.semantic"]]
        else:
            recipes=[[method] for method in task["methods"] if method in ALIGNMENT]
        mandatory = action == "fusion" and cid in required
        if mandatory:
            complete = []
            for steps in recipes:
                if FILL not in steps:
                    continue
                split = steps.index(FILL)
                aligned = any(step.startswith(("temporal.", "spatial.regrid.", "raster_task.spatial.", "station.time."))
                              for step in steps[:split])
                if aligned and {BLEND, BIAS}.intersection(steps[split + 1:]):
                    complete.append(steps)
            recipes = complete
            if not recipes:
                continue
            covered_requirements.add(cid)
        methods={**ALGORITHMS,**ENGINEERING,**ALIGNMENT,**PREPARATION}
        options=[dict(id=f"R{number}",name=recipe_name(steps),steps=steps,description=" → ".join(methods.get(k, ALGORITHM_NAMES.get(k, k)) for k in steps))
                 for number,steps in enumerate(recipes,1)]
        tasks.append(dict(id=f"{cid}:{action}",candidate=cid,operation=action,context=pair,
                          route=task.get("route","original_engineering" if original else "local"),allowed_recipes=options,
                          engineering_note=result["reason"] if alignment_plan or not advisory else result["block_code"],
                          evaluation_plan=(
                              dict(order=["align_resolution","evaluate_fusion"],
                                   alignment="比较适用的网格对齐算法，核对投影、空间支持、质量和有效覆盖",
                                   validation="仅用实际重叠、统计口径可比的样本，比较单源与融合的误差及偏差",
                                   output="按本地评分决定保留单源或采用融合")
                              if alignment_plan else None),
                          verified_checks=[recommendation_metadata(record) for record in local_checks
                                           if record["candidate"] == cid or (
                                               record.get("check") == "numeric_samples"
                                               and record.get("field") == record["candidate"]
                                               and record["field"] in pair["fields"])],
                          advisory_only=advisory, engineering_requires_fusion=mandatory))
    for cid in sorted(required - covered_requirements):
        reasons = [row["reason"] for row in checked if row["candidate"] == cid and row["action"] == "fusion"
                   and row.get("reason") and row["status"] != "通过"]
        note = "；".join(reasons) or "需要核实对应的两份输入、共同覆盖及整套试跑适配器。"
        tasks.append(dict(id=f"{cid}:fusion_requirement", candidate=cid, operation="fusion",
                          context=deepcopy(pairs.get(cid, dict(fields=[]))), allowed_recipes=[],
                          engineering_note=note, advisory_only=True, engineering_fusion_plan=True))
    if not tasks:
        raise ValueError("没有通过首页核验的任务")
    # Samples are added only to the candidate-specific recommendation request.
    if sampled_workflow:
        joint = [task for task in tasks if task["operation"] == "fusion" and not task["advisory_only"]]
        if scan.get("on_demand"):
            from .holdout_plan import reserve_station_fields

            reserve_station_fields(scan, gated, joint)
        if include_samples:
            attach_samples(scan, [task["context"] for task in tasks if not task['context'].get('station_group')
                                  and not task.get("advisory_only")])
        if scan.get("on_demand"):
            from .holdout_plan import freeze
            from .shared_samples import attach_shared_samples, mark_shared_consumers

            mark_shared_consumers(gated, joint)
            freeze(scan, gated, joint)
            attach_shared_samples(scan, gated, joint)
        for task in joint:
            if task['context'].get('station_group'):
                continue  # Only the prepared SpatialTask may expose its retained development cohort.
            task["requires_sample_acceptance"] = True
            sample_counts = dict.fromkeys(task["context"]["fields"], 0)
            for field in task["context"].get("pair_details", ()):
                if field.get("id") in sample_counts:
                    sample_counts[field["id"]] = len(field.get("perturbed_samples", ()))
            task["sample_complete"] = bool(sample_counts) and all(sample_counts.values())
            options = task["allowed_recipes"]
            shared_steps = (set(options[0]["steps"]).intersection(*(option["steps"] for option in options[1:]))
                            if options else set())
            task["pretrial_evidence"] = dict(
                source_sample_counts=sample_counts,
                sample_comparison="unpaired_perturbed_examples",
                shared_steps=[step for step in options[0]["steps"] if step in shared_steps] if options else [],
                distinguishing_steps={option["id"]: [step for step in option["steps"] if step not in shared_steps]
                                      for option in options},
                comparison_baseline="preserve_primary_source",
            )
        # A prerequisite is already included in the fixed recipe for this pair.
        covered = {task["candidate"] for task in joint if task["allowed_recipes"] and task["route"] in {
            "indexed_table_recipe", "windowed_grid_recipe", "station_grid", "independent_grid_search"}}
        tasks = [task for task in tasks if task["candidate"] not in covered or task["operation"] not in {
            "align_space", "align_time", "compare_station_grid"}]
    elif include_samples:
        attach_samples(scan,[task["context"] for task in tasks if not task['context'].get('station_group')])
    for task in tasks:
        bound=gated.get((task['candidate'],task['operation']),{})
        from .recipe_trials import PUBLIC_SEARCH_ROUTES, SEARCH_CONTINUATION_ROUTES
        route = task.get("route")
        if (sampled_workflow and task['operation']=='fusion' and route in SEARCH_CONTINUATION_ROUTES
                and task.get('requires_sample_acceptance')):
            task['bayesian_recipe_gate'] = True
            if route == 'windowed_grid_recipe' and prepared_graph_service:
                from .windowed_grid_recipe import ALIGN
                from secrets import randbits
                if 'window_trial_seed' not in bound:bound['window_trial_seed']=randbits(64)
                from .catalog_decision import local_fields
                originals,_=local_fields(scan,approved)
                fields={originals[fid][0]:fid for fid in task['context']['fields']}
                source_order=bound.get('window_graph_inputs') or list(fields)
                task['graph_protocol']=dict(version='registered_graph_v1',source_count=2,variable=bound['quantity'],
                    sources=[dict(id=f'source:{n}',field=fields[i],role=role) for n,(i,role) in
                             enumerate(zip(source_order,('primary','background'),strict=True))],
                    alignments=list(dict.fromkeys(step for option in task['allowed_recipes'] for step in option['steps'] if step in ALIGN)),
                    node_fields=['id','algorithm','parents','parameters'],output='any connected node or source',
                    execution_context=dict(task='windowed_grid_fusion',grid_gap_recovery=False,
                        support='Two aligned source grids. Score on joint valid cells; preserve missing cells outside support.'),
                    evaluation='Run the proposed graph on locked windows. Reconstruction is proxy evidence only.',
                    legacy_recipes='Compatibility examples only. Bind compatible Registry algorithms using explicit parents.')
        if (prepared_graph_service and not task.get('bayesian_recipe_gate') and task['operation']=='fusion'
                and route in PUBLIC_SEARCH_ROUTES and not task.get('advisory_only')):
            task['prepared_graph_service']=True
        if route in {'station_grid','indexed_table_recipe'} and task['operation']=='fusion' and not task.get('advisory_only'):
            from ecodata.algorithms.paired_station_search import infer_nonnegative
            is_nonneg = infer_nonnegative(bound.get('quantity'), unit=bound.get('unit'), explicit=bound.get('nonnegative'))
            from ecodata.algorithms.paired_station_search import graph_catalogue
            paired_components, paired_audit = graph_catalogue(nonnegative=is_nonneg)
            task['graph_protocol']=dict(version='registered_graph_v1',source_count=1,
                variable=bound.get('quantity'),
                nonnegative=is_nonneg,
                sources=[dict(id='source:0',role='prepared_station_background')],
                components=paired_components, registry_port_audit=paired_audit,
                state='Chronological training state fitted by the public paired adapter (including prior ratios, monthly_ratio when 12 months exist, and split=train training_reference/historical_simulation); never a supplied parameter',
                training_observations='Located retained station labels bind to the observation port when a node requires them. Coordinates, observation and paired times, unit and available QC are checked. Locked scoring observations are excluded.',
                evaluation='Disjoint reference remains local; all proposed graphs require actual execution and final review',
                node_fields=['id','algorithm','parents','parameters'],output='algorithm node id',
                legacy_recipes='Compatibility examples only; not an algorithm whitelist')
        elif (task['operation']=='fusion' and not task.get('advisory_only') and
              (route in {'independent_grid_search','native_reference_search','observation_gap_search'}
               or (route=='pair_processing' and (bound.get('methods') or bound.get('time_methods'))))):
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.algorithms.spatial_fusion_task import graph_components
            n_sources=len(bound.get('fields',()))
            roles=['prepared_primary', *(['prepared_background'] * max(1, n_sources - 1))]
            if route=='observation_gap_search':roles=['prepared_background']
            variable='precipitation' if route=='independent_grid_search' else bound.get('variable') or bound.get('quantity')
            if not variable:continue
            task['graph_protocol']=dict(version='registered_graph_v1',source_count=len(roles),
                variable=variable,
                sources=[dict(id=f'source:{i}',role=role) for i,role in enumerate(roles)],
                resources=['observations'],components=graph_components(platform_registry(),
                    allow_training=route in {'native_reference_search','observation_gap_search'},
                    has_auxiliary=bool(pair.get('auxiliary_inputs') or any(row.get('role')=='auxiliary' for row in scan.get('rows',())))),
                resource_meaning='observations contains only retained training positions in each local fold',
                evaluation='Same fixed spatial/date folds and final independent review; no reference leaves machine',
                legacy_recipes='Examples only; DS proposes explicit parent edges')
        elif (task['operation'] in {'align_space','align_time','convert_units'} and not task.get('advisory_only')
              and route in {'pair_processing','independent_alignment'} and 'temporal.wide_table_interpolation' not in bound.get('methods',())):
            from ecodata.algorithms.platform_search import platform_registry
            variable=bound.get('quantity') or bound.get('variable')
            if not variable:continue
            count=max(1,len(task.get('context',{}).get('fields',())) or 2)
            per_source_time=task['operation']=='align_time'
            if per_source_time:count=1
            src_states = [alignment_source_state(detail) for detail in task.get('context', {}).get('pair_details', ())[:count]]
            task['graph_protocol']=dict(version='registered_graph_v1',mode='alignment_graph',source_count=count,
                variable=variable,
                sources=[dict(id=f'source:{i}',role='prepared_input') for i in range(count)],
                **({'source_states': src_states} if src_states else {}),
                resources=[],components=alignment_graph_components(platform_registry(),per_source_time=per_source_time),
                source_scope='same graph independently on each input' if per_source_time else 'bound sources',
                target_time_frequency=bound.get('target_time_frequency'),
                time_frequency_origin=bound.get('time_frequency_origin'),
                time_frequency_reason=bound.get('time_frequency_reason'),
                evaluation='Executable preprocessing/alignment DAG verified by PortState propagation and Raw/Result quality gates',
                legacy_recipes='Examples only; DS proposes explicit parent edges')
    from ecodata.algorithms.recommendation_contract import review_manifest
    for task in tasks:
        bound_components = (task.get('graph_protocol') or {}).get('components')
        if bound_components:
            task['first_round_catalogue'] = review_manifest(bound_components,
                'Distinct processing ports in the task graph protocol. Data compatibility and numerical quality need separate checks.')
    from .discovery import source_profile
    approved_fields = {field["id"]: field for source in approved.get("sources", ())
                       for field in source.get("fields", ()) if "id" in field}
    from .workflow_alternatives import include_training_resources
    for task in tasks:
        bound = gated.get((task["candidate"], task["operation"]), {})
        task["field_workflow_protocol"] = make_field_workflow_protocol(
            scan, task["context"], bound, approved_fields)
        include_training_resources(scan, task["field_workflow_protocol"], approved_fields)
    selected_ids = {source["field_id"] for task in tasks for source in task["field_workflow_protocol"]["sources"]}
    profiles = {}
    for i, row in enumerate(scan["rows"], 1):
        fields = [field for offset, field in enumerate(row["fields"], 1) if f"D{i}.F{offset}" in selected_ids]
        if fields:
            profiles[f"D{i}"] = source_profile(dict(row, fields=fields))
    request=dict(data_profiles=profiles, stage="recommendation",target_model=approved["target_model"],tasks=recommendation_metadata(tasks),
                 shared_algorithm_catalogue=shared_algorithm_catalogue(),
                 recommendation_scope="full_registry", task_requirements=approved.get('task_requirements',{}),
                 engineering_documents=documents,
                 project_context_document_ids=approved.get("project_context_document_ids",[]),
                 engineering_inventory=approved.get("engineering_inventory",[]))
    assert_current(scan)
    return request

def make_field_workflow_protocol(scan, context, bound, approved_fields, *, task_id=None):
    """Bind only this task's checked fields, preserving their declared order."""
    import re
    from .discovery import source_profile
    from .workflow_resources import WORKFLOW_RESOURCE_ROLES, protected_metadata
    from .workflow_auto_ports import identity, is_measured_station_parent
    from .scan import member_identity

    revisions = {path: stamp for path, *stamp in scan.get("signature", ())}
    sources = []
    seen = set()
    errors = []
    for position, entry in enumerate(context.get("fields", ())):
        fid = entry.get("id") if isinstance(entry, dict) else entry
        match = re.fullmatch(r"D([1-9][0-9]*)\.F([1-9][0-9]*)", fid) if isinstance(fid, str) else None
        if not match or fid in seen:
            errors.append(f"Unrecognized or duplicate task field ID: {fid}")
            continue
        seen.add(fid)
        index, offset = (int(part) - 1 for part in match.groups())
        try:
            row = scan["rows"][index]
            field = row["fields"][offset]
            name = field["name"]
        except (IndexError, KeyError):
            errors.append(f"Scanned field is unavailable: {fid}")
            continue
        declared = approved_fields.get(fid, {})
        if (approved_fields and fid not in approved_fields or not isinstance(name, str) or not name
                or declared.get("variable_name", name) != name
                or declared.get("header", field.get("original_header", name)) != field.get("original_header", name)):
            errors.append(f"Checked field identity differs from scan: {fid}")
            continue
        metadata = row.get("metadata", {})
        roles = [role for role in (field.get("role"), metadata.get("source_role"), row.get("role"),
                                   declared.get("role")) if isinstance(role, str) and role]
        role = next(iter(roles), None)
        if not role and (index == bound.get("table_index") and bound.get("route") in {"station_grid", "indexed_table_recipe"}
                         or context.get("station_group") and row.get("format") == "CSV" and name == "value"):
            role = "observations"
        source = dict(id=f"source:{position}", field_id=fid, variable=name)
        if identifier := identity(metadata.get("source_id")):
            source["application_source_identity"] = identifier
        # Field dimensions describe the variable. File dimensions may also include
        # unrelated axes (e.g. vertical levels on a surface precipitation product).
        header = source_profile(dict(row, fields=[field]))
        profile = {key: header[key] for key in (
            "format", "time_resolution", "spatial_resolution", "coordinate_reference",
            "coverage_window", "spatial_structure") if header.get(key) is not None and header[key] != []}
        for key in ("unit", "type", "dimensions", "shape", "physical_variable", "standard_name",
                    "physical_family", "temporal_semantics", "spatial_semantics", "time_cell_methods", "declared_time_resolution"):
            value = field.get(key)
            if value is None or value == "":
                value = declared.get(key)
            if value is not None and value != "":
                profile[key] = value
        source["field_profile"] = dict(profile, basis="header_and_coordinate_summary",
                                       coverage_continuity="unverified")
        source["field_profile"]["reporting_clock"] = field.get("reporting_clock") or row.get("reporting_clock") or {
            "label_basis": "unknown", "bounds_status": "unknown"}
        if token := member_identity(row, revisions):
            source["member_token"] = token
        if role:
            source.update(role=role, protected=False)
        declared_role = metadata.get("ecodata_resource_role")
        declared_role = "fitted_state" if declared_role == "state" else declared_role
        if declared_role in WORKFLOW_RESOURCE_ROLES:
            source["resource_role"] = declared_role
            if declared_role in {"output_uncertainty", "station_series_target", "calibration_observations",
                                 "gp_independent_station_observations", "edk_independent_station_observations",
                                 "rf_background_independent_station_observations"}:
                source["binding_use"] = "supporting_resource_only"
            for attr in ("ecodata_resource_for", "ecodata_resource_variable", "ecodata_resource_provenance"):
                if isinstance(metadata.get(attr), str):
                    source[attr] = metadata[attr]
        from .holdout_plan import field_key
        if any(protected_metadata(item) for item in (field, metadata, row, declared)):
            source["protected"] = True
        elif field_key(index, field) in scan.get("station_reserved_fields", ()):
            source.update(protected=True, reservation="station_split")
        if is_measured_station_parent(source):
            from ecodata.algorithms.station_grid_fusion import STATION_GRID_ALGORITHMS
            source["allowed_numerical_observation_ports"] = {"fusion.residual": "second_parent"}
            if (profile.get("physical_variable") == "precipitation_amount"
                    and profile.get("spatial_semantics") == "point"):
                source["allowed_numerical_observation_ports"].update(
                    {algorithm:"second_parent" for algorithm in sorted(STATION_GRID_ALGORITHMS)})
        sources.append(source)
    if not sources and not errors:
        errors.append("No checked numerical field has been bound to this task")
    from .workflow_authority import public_permission
    approval = public_permission(scan, task_id, sources)
    return dict(version="registered_graph_v1", sources=sources, source_count=len(sources),
                **({"model_preprocessing": approval} if approval else {}),
                binding_status="unavailable" if errors else "bound", binding_issues=errors,
                output_requirements={k: bound[src] for k, src in (("unit", "target_unit"), ("frequency", "target_time_frequency"))
                                     if isinstance(bound.get(src), str) and bound[src].strip()},
                resource_roles=list(WORKFLOW_RESOURCE_ROLES))


def field_workflow_option(entry, task):
    """Normalize catalogue and source identifiers before handing the graph to execution."""
    import re

    protocol = task["field_workflow_protocol"]
    if protocol["binding_status"] != "bound":
        raise ValueError("; ".join(protocol["binding_issues"]))
    sources = protocol["sources"]
    aliases = {source["field_id"]: source["id"] for source in sources}
    graph = deepcopy(entry.get("graph"))
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not graph["nodes"]:
        raise ValueError("Field workflow needs at least one registered algorithm node")
    metadata = {key: entry[key] for key in ("resource_bindings", "variable", "acceptance_reference") if key in entry}
    for key in ("resource_bindings", "variable", "acceptance_reference"):
        if key in graph:
            nested_value = graph.pop(key)
            if key in metadata and metadata[key] != nested_value:
                raise ValueError(f"Conflicting {key} inside and outside graph")
            metadata[key] = nested_value
    extra = set(graph) - {"nodes", "output"}
    if extra:
        raise ValueError("Unrecognized field workflow graph keys: " + ", ".join(sorted(map(str, extra))))
    for node in graph["nodes"]:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str):
            raise ValueError("Missing field workflow node ID")
        if re.fullmatch(r"D[0-9]+\.F[0-9]+|source:[0-9]+", node["id"]):
            raise ValueError("A workflow node shadows a reserved source or field ID: " + node["id"])
        parents = node.get("parents")
        if isinstance(parents, dict) and all(isinstance(parent, str) for parent in parents.values()):
            node["parents"] = {port: aliases.get(parent, parent) for port, parent in parents.items()}
        elif isinstance(parents, list) and all(isinstance(parent, str) for parent in parents):
            node["parents"] = [aliases.get(parent, parent) for parent in parents]
        else:
            raise ValueError("Field workflow needs explicit parent IDs")
    if not isinstance(graph.get("output"), str):
        raise ValueError("Missing field workflow output ID")
    graph["output"] = aliases.get(graph["output"], graph["output"])
    resources = metadata.get("resource_bindings", {})
    if not isinstance(resources, dict) or set(resources) - set(protocol["resource_roles"]):
        raise ValueError("Unrecognized workflow resource role")
    from .workflow_auto_ports import complete, is_measured_station_parent
    graph, resources, automatic = complete(graph, sources, resources)
    option = validate_graph_option(dict(graph=graph), protocol, for_recommendation=True)
    from .workflow_authority import check_model_nodes
    approval = protocol.get("model_preprocessing")
    check_model_nodes(option["graph"], sources, approval, task["id"])
    roots = {parent for node in option["graph"]["nodes"] for parent in node["parents"]}
    referenced = [src for src in sources if src["id"] in roots]
    if not referenced:
        raise ValueError("Workflow must consume a task field")
    for src in referenced:
        if src.get("binding_use") != "supporting_resource_only":
            continue
        consumers = [(node["algorithm"], pos) for node in option["graph"]["nodes"]
                     for pos, parent in enumerate(node["parents"]) if parent == src["id"]]
        from ecodata.algorithms import station_snapshot_fallback as exact_fallback
        from .workflow_auto_ports import _linked,_variable_matches

        modeled_fallback=exact_fallback.public_roots(option["graph"])
        if (modeled_fallback and modeled_fallback[2]==src["id"] and len(consumers)==1
                and consumers[0][0]==exact_fallback.B and src.get("resource_role")==exact_fallback.ROLE
                and src.get("ecodata_resource_provenance")=="model_estimate"):
            original=next((x for x in sources if x["id"]==modeled_fallback[1]),None)
            if original and _linked(src,(original,)) and _variable_matches(src,(original,)):
                continue  # The local binder verifies the actual original physical extent and role.
        from ecodata.algorithms import fallback_snapshot_affine as modeled_affine

        actual_gap=modeled_affine.public_pair(option["graph"])
        if (actual_gap is not None and actual_gap[1]==src["id"]
                and consumers==[(modeled_affine.FALLBACK,actual_gap[2])]
                and src.get("resource_role")==modeled_affine.DONOR
                and src.get("ecodata_resource_provenance") in {"forecast","simulation","model","model_estimate"}):
            primary=next((x for x in sources if x["id"]==actual_gap[0]),None)
            if primary and _linked(src,(primary,)) and _variable_matches(src,(primary,)):
                continue  # The exact native binder verifies identity, actual instants, support and fills.
        from ecodata.algorithms.station_affine_measured_fallback import public_pair as affine_backup_pair
        if ((backup:=affine_backup_pair(option["graph"])) is not None and backup[2]==src["id"]
                and len(consumers)==1 and is_measured_station_parent(src)
                and src.get("resource_role")=="observations"):
            continue  # The exact local affine backup binder checks independent raw source, target, UTC, and QC.
        from ecodata.algorithms.station_grid_fusion import STATION_GRID_ALGORITHMS
        station_consumers = {"fusion.residual"} | STATION_GRID_ALGORITHMS
        verified_station_edge = any(algorithm in STATION_GRID_ALGORITHMS and pos == 1
                                    for algorithm,pos in consumers)
        if not is_measured_station_parent(src) or not consumers or any(
                pos != 1 or (algorithm not in station_consumers and not (
                    algorithm == "bridge.grid_to_points" and verified_station_edge))
                for algorithm,pos in consumers):
            raise ValueError("Bind additional training fields through resource_bindings; a measured station field "
                             "can only be the explicit second parent of fusion.residual")
    from ecodata.algorithms.registered_graph import named_products
    from ecodata.algorithms.platform_search import platform_registry
    products = named_products(option["graph"], platform_registry())
    terminal = products.get(option["graph"]["output"])
    variable = metadata.get("variable", terminal or referenced[0]["variable"])
    if terminal and variable != terminal or variable not in {s["variable"] for s in referenced} | set(products.values()):
        raise ValueError("Workflow variable must match the exact scanned field name or a declared output product")
    if any(not isinstance(ref, str) or ref not in aliases for ref in resources.values()):
        raise ValueError("Each workflow resource must refer to a checked field ID on this task")
    by_field = {src["field_id"]: src for src in sources}
    if any(node["parameters"].get("replay_training_prefix") is True for node in option["graph"]["nodes"]):
        if not {"training_reference", "historical_simulation"} <= resources.keys() or "fitted_state" in resources:
            raise ValueError("历史上游重放需要分别绑定先期实测参考与先期原始模拟，不能直接沿用拟合系数")
        ids = [resources["training_reference"], resources["historical_simulation"]]
        if len(set(ids)) != 2 or any(by_field[fid].get("protected") for fid in ids):
            raise ValueError("历史实测和历史模拟必须是不同的训练资料，不能使用受保护评分字段")
    from .workflow_sampling import REFERENCE_ROLES
    reserved = [item["field_id"] for item in sources if item.get("protected") and not item.get("training_view")
                and str(item.get("role", "")).casefold() in REFERENCE_ROLES]
    reference = metadata.get("acceptance_reference", reserved[0] if len(reserved) == 1 else None)
    if reference is not None and (not isinstance(reference, str) or reference not in by_field
            or not by_field[reference].get("protected") or reference in resources.values()
            or reference in {src["field_id"] for src in referenced}):
        raise ValueError("正式评分参考必须是已声明的独立字段，不能同时作为算法输入")
    if any(by_field[fid].get("binding_use") == "supporting_resource_only"
           and by_field[fid].get("resource_role") != role for role, fid in resources.items()):
        raise ValueError("Additional training field does not declare the requested resource role")
    return dict(option, id="field_workflow", task=task["id"], field_workflow=True,
                scope=dict(variable=variable), field_bindings=deepcopy(sources), resource_bindings=dict(resources),
                automatic_connections=automatic,
                **({"acceptance_reference": reference} if reference else {}),
                output_requirements=dict(protocol.get("output_requirements", {})),
                **({"model_preprocessing_approval": approval["approval_id"]} if approval else {}),
                reason=str(entry.get("reason", ""))[:600], advisory_only=True,
                name=recipe_name(option["steps"]), description="已登记算法图，等待绑定真实字段并验证输出")


def algorithm_registry():
    return {key: ALGORITHM_NAMES.get(key,value) for key,value in
            {**ALGORITHMS,**ENGINEERING,**ALIGNMENT,**PREPARATION}.items()}


def paired_station_graph_components(*, nonnegative=False):
    from ecodata.algorithms.paired_station_search import graph_catalogue
    return graph_catalogue(nonnegative=nonnegative)[0]


def alignment_graph_components(registry, *, per_source_time=False):
    """Expose registered processing contracts; execution verifies actual parents."""
    from ecodata.algorithms.port_contracts import contract_for_spec

    out = {}
    for spec in registry.specs():
        identifier=spec.id
        plugin=registry.get(identifier)
        if spec.category=='validation' or spec.status!='available' or spec.requires_training:
            continue
        if per_source_time and spec.category not in {
            'temporal_scale',
            'temporal_reconstruction',
            'temporal_statistics',
            'unit_conversion',
            'quality_control',
            'raster_constraint',
            'bias_correction',
        }:
            continue
        c = contract_for_spec(plugin.spec, plugin)
        if not c.executable:
            continue
        out[identifier] = dict(
            source_arity=c.source_arity,
            min_sources=c.min_sources,
            parameter_domains=dict(c.parameter_domains),
            requires_parameters=list(c.requires_parameters),
            input_ports={k: v.model_dump() for k, v in c.input_ports.items()},
            output_port=c.output_port.model_dump(),
        )
    return out


def shared_algorithm_catalogue():
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.registered_graph import binding_contract, catalogue

    from ecodata.algorithms.spatial_fusion_task import COMPONENTS, graph_components

    registry=platform_registry()
    entries=catalogue(registry)
    for identifier, contract in graph_components(registry).items():
        if identifier in COMPONENTS and identifier not in entries:
            requirements=dict(adapter='spatial_estimation')
            if identifier in {'spatial.affine','spatial.ratio','spatial.aux_affine'}:
                requirements['allow_training']=True
            if identifier=='spatial.aux_affine':
                requirements['auxiliary']=True
            entries[identifier]=dict(id=identifier,name=identifier,executable=True,
                candidate_role='processing',input_contract=contract,backend=COMPONENTS[identifier]['backend'],
                input_ports=contract['input_ports'],output_port=contract['output_port'],
                parent_bindings=binding_contract(contract, contract['input_ports']),
                task_prerequisites=requirements)
    for identifier,entry in entries.items():entry['name']=ALGORITHM_NAMES.get(identifier,entry['name'])
    for identifier, entry in entries.items():
        if identifier.startswith('reconstruction.grid_gap_'):
            entry['task_prerequisites'] = dict(grid_gap_recovery=True,
                parent='one continuous time/lat/lon grid',
                note='Explicit gap recovery task required; not a node parameter or an automatic part of grid fusion.')
    if "fusion.residual" in entries:
        entries["fusion.residual"]["station_fit_variants"] = ["linear", "rf"]
    return entries


def requested_evidence(scan, plan, requests, *, max_samples=None):
    from .holdout_plan import exposures, export_field
    from .sample_values import RECOMMENDATION_SAMPLE_LIMIT, RECOMMENDATION_SAMPLE_POOL

    tasks = {task["id"]: task for task in plan["tasks"]}
    documents = {doc["id"]: doc for doc in plan.get("engineering_documents", ()) if doc.get("id")}
    results, seen = [], set()
    assert_current(scan)
    for request in requests[:4]:
        if not isinstance(request, dict):
            continue
        task_id, kind, target = (request.get(key) for key in ("task", "kind", "target"))
        if not all(isinstance(item, str) and len(item) <= 80 for item in (task_id, kind, target)):
            continue
        profile = request.get('sample_profile')
        if profile is not None and (not isinstance(profile, str) or kind != 'numeric_samples'
                                    or profile not in {'spatial_variation', 'temporal_sequence', 'distribution',
                                                       'paired_station_grid_history'}):
            results.append(dict(task=task_id, kind=kind, target=target, status='outside_scope',
                                basis='unknown_sample_profile'))
            continue
        scope = (task_id, kind, target, profile)
        if scope in seen:
            continue
        seen.add(scope)
        task = tasks.get(task_id)
        if not task:
            results.append(dict(status="outside_scope", basis="unknown_task"))
            continue
        base = dict(task=task_id, kind=kind, target=target)
        if kind == "document_excerpt":
            document = documents.get(target, {})
            text = document.get("text")
            if isinstance(text, str) and text.strip():
                results.append(dict(base, status="available", excerpt=text[:1000]))
            else:
                results.append(dict(base, status="unavailable", basis="no_approved_document_text"))
            continue
        fields = task.get("context", {}).get("fields", ())
        if target not in fields or kind not in {"field_metadata", "numeric_samples"}:
            results.append(dict(base, status="outside_scope", basis="not_an_approved_task_field"))
            continue
        try:
            source_id, field_id = target.split(".")
            index, offset = int(source_id[1:])-1, int(field_id[1:])-1
            if min(index, offset) < 0:
                raise ValueError("invalid field")
            row = scan["rows"][index]
            field = row["fields"][offset]
            if kind == "field_metadata":
                keys = ("name", "unit", "type", "standard_name", "long_name", "temporal_semantics")
                metadata = {key: field[key][:160] for key in keys if isinstance(field.get(key), str)}
                results.append(dict(base, status="available", format=row["format"], metadata=metadata,
                                    dimensions=[str(name)[:80] for name in field.get("dimensions", ())[:8]]))
                continue
            # Initial sampling records the whole authorized recommendation partition.
            # A follow-up may use more values from that same partition, never open a new one.
            from .shared_samples import additional_samples, paired_station_followup, station_followup

            if profile == 'paired_station_grid_history':
                results.append(dict(base, **paired_station_followup(scan, task, index, field['name'])))
                continue
            if profile or scan.get('_station_evidence_trials', {}).get(task_id) and not scan.get(
                    'shared_sample_registry', {}).get(target):
                options = {} if max_samples is None else dict(max_samples=max_samples)
                targeted = station_followup(scan, index, field, task_id, profile or 'distribution', **options)
                if targeted is not None or profile in {'spatial_variation', 'temporal_sequence'}:
                    results.append(dict(base, **(targeted or dict(status='unavailable',
                                        basis='no_verified_partition_for_requested_profile'))))
                    continue
            shared = additional_samples(scan, index, field, task_id)
            if shared is not None:
                results.append(dict(base, **shared))
                continue
            events = exposures(scan, index, field)
            if "recommendation" in events and "recommendation_followup" not in events:
                payload = export_field(scan, index, field, phase="recommendation_followup",
                                       limit=RECOMMENDATION_SAMPLE_POOL)
                extra = payload.get("perturbed_samples", ())[RECOMMENDATION_SAMPLE_LIMIT:]
                if extra:
                    results.append(dict(base, status="available", perturbed_samples=extra))
                    continue
            results.append(dict(base, status="unavailable", basis="no_additional_permitted_samples"))
        except (EcoDataError,OSError,ValueError,TypeError,KeyError,IndexError,OverflowError,RuntimeError,ImportError):
            results.append(dict(base, status="unavailable", basis="local_reader_or_metadata_unavailable"))
    assert_current(scan)
    return results or [dict(status="outside_scope", basis="no_valid_evidence_requests")]


def recommend_plan(plan, decisions, *, mock=False, api_key=None, progress=None, on_request=None, scan=None, gated=None):
    rows, receipt = _recommend_plan(plan, decisions, mock=mock, api_key=api_key, progress=progress,
                                    on_request=on_request, scan=scan, gated=gated)
    if scan is not None and any(row.get("field_workflow") for row in rows):
        from .field_workflows import verify
        from .service import prepared_graph_provider
        provider = None if mock else prepared_graph_provider(api_key, progress)
        verify(scan, rows, provider=provider, progress=progress)
    return rows, receipt


def _recommend_plan(plan, decisions, *, mock=False, api_key=None, progress=None, on_request=None, scan=None, gated=None):
    """One online protocol over the full registry and task-scoped evidence."""
    from . import service
    station_tasks = [task for task in plan["tasks"] if task.get("route") == "station_grid"
                     and task["operation"] == "fusion" and task.get("requires_sample_acceptance")
                     and gated and (task["candidate"], task["operation"]) in gated]
    if scan is not None and station_tasks:
        from . import station_recommendation

        station_ids = {task["id"] for task in station_tasks}
        execution = {task["id"]: gated[(task["candidate"], task["operation"])] for task in station_tasks}
        rows, receipt = station_recommendation.recommend(
            scan, dict(plan, tasks=station_tasks), execution, mock=mock, api_key=api_key,
            progress=progress, on_request=on_request)
        other_tasks = [task for task in plan["tasks"] if task["id"] not in station_ids]
        if not other_tasks:
            return rows, receipt
        other_rows, other_receipt = _recommend_plan(
            dict(plan, tasks=other_tasks), decisions, mock=mock, api_key=api_key, progress=progress,
            on_request=on_request, scan=scan)
        receipt["other_recommendation"] = {key: value for key, value in other_receipt.items() if key != "api_receipts"}
        receipt["api_receipts"].extend(other_receipt["api_receipts"])
        if other_receipt["status"] != "PLATFORM_FALLBACK":
            receipt["status"] = other_receipt["status"]
        return [*rows, *other_rows], receipt
    receipts=[]
    followup = {}
    try:
        if progress:progress('DeepSeek 正在根据完整算法目录和任务证据构图，候选由平台本地试跑')
        may_request = bool(scan and scan.get("on_demand") and not plan.get("final_verified_recommendation"))
        outbound = dict(plan, can_request_recommendation_evidence=True) if may_request else plan
        approved=service.preview(outbound)
        if on_request is not None:
            on_request(approved)
        can_repair = (not mock and not plan.get('final_verified_recommendation')
                      and not plan.get('station_trial_selection')
                      and any(t.get('graph_protocol') or t.get('field_workflow_protocol') for t in plan.get('tasks', ())))
        failed_rows = []
        reply = None
        try:
            reply=service.send(approved,approved.digest,mock,api_key=api_key,
                on_progress=progress,on_receipt=receipts.append)
            if may_request and reply.get("evidence_requests"):
                if progress:progress('DeepSeek 请求进一步证据，正在按任务范围补充已授权资料…')
                evidence = requested_evidence(scan, plan, reply["evidence_requests"])
                next_request = service.preview(dict(plan, recommendation_evidence=evidence))
                followup = dict(evidence_followup_sha256=next_request.digest,
                                evidence_followup=json.loads(next_request.summary)["recommendation_evidence"])
                if on_request is not None:
                    on_request(next_request)
                reply=service.send(next_request,next_request.digest,mock,api_key=api_key,
                    on_progress=progress,on_receipt=receipts.append)
        except ValueError as err:
            msg = str(err)
            if not can_repair or msg.startswith(('请在首页', 'DeepSeek HTTP ')):
                raise
            failed_rows = [dict(task='graph', reason=msg)]
        rows = (reply or {}).get('recommendations') or []
        if not rows and not failed_rows:
            raise ValueError('线上未返回目录内的可执行组合')
        has_raw_recipes = any(isinstance(r, dict) and 'recipe' in r for r in rows)
        if not failed_rows and not mock and not plan.get('final_verified_recommendation') and not plan.get('station_trial_selection'):
            if has_raw_recipes:
                try:
                    rows = validate({'recommendations': rows}, plan)
                except ValueError as err:
                    failed_rows = [dict(task='graph', reason=str(err))]
            if not failed_rows:
                failed_rows = [r for r in rows if isinstance(r, dict) and r.get('graph_contract_failed')]
        if failed_rows:
            if progress:progress('检测到图契约偏差，正在把诊断原因回传 DeepSeek 自动修复…')
            repair_payload = dict(plan,
                repair_feedback=dict(
                    errors=[dict(task=r.get('task'), reason=r.get('reason')) for r in failed_rows],
                    instruction='请根据 errors 中的具体端口/参数域/算子原因修正对应的 generated_graph 节点并重新返回 recommendations。',
                ))
            try:
                repair_draft = service.preview(repair_payload)
                if on_request is not None:
                    on_request(repair_draft)
                repaired_reply = service.send(repair_draft, repair_draft.digest, mock, api_key=api_key,
                    on_progress=progress, on_receipt=receipts.append)
                if may_request and isinstance(repaired_reply, dict) and repaired_reply.get("evidence_requests"):
                    evidence = requested_evidence(scan, plan, repaired_reply["evidence_requests"])
                    repaired_ev_draft = service.preview(dict(repair_payload, recommendation_evidence=evidence,
                                                             can_request_recommendation_evidence=False))
                    if on_request is not None:
                        on_request(repaired_ev_draft)
                    repaired_reply = service.send(repaired_ev_draft, repaired_ev_draft.digest, mock, api_key=api_key,
                        on_progress=progress, on_receipt=receipts.append)
                repaired_rows = repaired_reply.get('recommendations') if isinstance(repaired_reply, dict) else None
                if repaired_rows:
                    if any(isinstance(r, dict) and 'recipe' in r for r in repaired_rows):
                        repaired_rows = validate({'recommendations': repaired_rows}, plan)
                    rows = repaired_rows
                    followup['graph_repair_attempted'] = True
            except (StopIteration, ValueError, OSError, TimeoutError):
                if not rows:
                    raise ValueError('；'.join(str(r.get('reason') or '') for r in failed_rows) or '线上未返回目录内的可执行组合')
        if not rows:
            raise ValueError('线上未返回目录内的可执行组合')
        for row in rows:row['recommendation_origin']='deepseek' if not mock else 'simulated'
        return rows,dict(status='SIMULATED' if mock else 'COMPLETED',api_receipts=receipts,
                         request_sha256=approved.digest, **followup)
    except (ValueError,OSError,TimeoutError) as exc:
        # Recommendation is advisory: existing checked fallback is allowed,
        # but must never be presented as an online algorithm choice.
        rows=from_decisions(plan,decisions)
        for row in rows:
            row['recommendation_origin']='platform_fallback'
            row['reason']='线上具体算法推荐未完成，以下为平台已有候选补充，不是DS已验证方案。'+row['reason']
        if progress:progress('线上算法推荐未完成；保留平台可核验候选：'+str(exc))
        return rows,dict(status='PLATFORM_FALLBACK',error=str(exc),api_receipts=receipts, **followup)


def review_holdouts(scan, approved, plan, recommendations, gated):
    from .catalog_decision import local_fields
    from .sampling_plan import recommendation_review
    from .release_gate import assess
    from .sampling_risk import attach
    from . import recipe_trials

    originals, _ = local_fields(scan, approved)
    tasks = {task["id"]: task for task in plan["tasks"]}
    cache = {}
    assert_current(scan)
    for recommendation in recommendations:
        if recommendation.get("field_workflow") or recommendation.get("id") == "registry_advice" or recommendation.get('graph_contract_failed'):
            continue
        task = tasks.get(recommendation["task"])
        if not task or task.get("engineering_fusion_plan"):
            continue
        refs = [originals[fid] for fid in task["context"]["fields"] if fid in originals]
        execution = gated.get((task["candidate"], task["operation"]))
        if recommendation.get('autonomous_recommendation') and task.get('prepared_graph_service'):
            recommendation.update(requires_final_confirmation=False,local_holdout_review=[],
                execution_release=dict(status='search_only',checks=[],blockers=[]),
                search_admission=dict(protocol='prepared-registry-search-v2',route=execution.get('route','local'),status='SEARCH_ONLY'),
                execution_fields=[(index,field['name'],fid) for index,fid,field in refs],local_recipe_options=[])
            continue
        if recommendation.get('graph') is not None and not recommendation.get('station_two_stage'):
            # Alignment/unit conversion graphs execute via QualityGate without fusion holdout search;
            # fusion graphs enter registered-graph-search-v1 as SEARCH_ONLY until numerically confirmed.
            if task.get('graph_protocol') and not task.get('bayesian_recipe_gate'):
                is_alignment_graph = (task.get('operation') in {'align_space', 'align_time', 'convert_units'}
                                      or task['graph_protocol'].get('mode') == 'alignment_graph')
                if is_alignment_graph:
                    recommendation.update(requires_final_confirmation=False,
                        local_holdout_review=[],
                        execution_release=dict(status='released',
                            checks=[dict(check='registered_graph_contract', status='PASS',
                                         detail='Alignment/conversion graph verified; numerical quality gates enforced on execution')],
                            blockers=[]),
                        execution_fields=[(index,field['name'],fid) for index,fid,field in refs],
                        local_recipe_options=[])
                else:
                    recommendation.update(requires_final_confirmation=False,
                        local_holdout_review=[],execution_release=dict(status='search_only',checks=[],blockers=[]),
                        search_admission=dict(protocol='registered-graph-search-v1',route=execution['route'],
                            status='SEARCH_ONLY',reason='Explicit graph requires public numerical and final acceptance'),
                        execution_fields=[(index,field['name'],fid) for index,fid,field in refs],
                        local_recipe_options=[])
                continue
            if not task.get('bayesian_recipe_gate'):
                raise ValueError('Explicit Registry graph has no prepared execution binding for this route')
        missing_input = None
        if task.get("requires_sample_acceptance"):
            recommendation["requires_final_confirmation"] = True
            if not task["sample_complete"]:
                missing_input = "insufficient_sample_coverage"
            elif recommendation.get("recommendation_origin") == "platform_fallback":
                missing_input = "initial_recommendation_unavailable"
        if recommendation.get("station_two_stage"):
            report = [dict(recommendation["station_report"], field=fid) for _, fid, _ in refs]
            recommendation["requires_final_confirmation"] = True
        elif recipe_trials.required(execution) or task["operation"] == "fusion":
            key = ("joint_holdout", task["id"], tuple(recommendation["steps"]))
            graph = recommendation.get('requested_graph', recommendation.get('graph'))
            trial_steps = recommendation["steps"]
            if graph is not None:
                from ecodata.algorithms.registered_graph import graph_signature
                trial_steps=[recommendation['alignment']] if recommendation.get('alignment') else recommendation['steps']
                key=('registered_graph',task['id'],graph_signature(graph),recommendation.get('alignment'))
            if missing_input and (
                (execution or {}).get('route') == 'station_grid'
                or (missing_input == 'insufficient_sample_coverage'
                    and (execution or {}).get('locked_holdout')
                    and (execution or {}).get('route') in {
                        'windowed_grid_recipe', 'indexed_table_recipe', 'independent_grid_search'})
                or (
                    missing_input == 'initial_recommendation_unavailable'
                    and (execution or {}).get('route') in {
                        'windowed_grid_recipe', 'indexed_table_recipe', 'independent_grid_search'
                    }
                )
            ):
                # Missing outbound recommendation samples or DS fallback are not proof that
                # the registered local holdout reader cannot score the candidate directly.
                recommendation['automatic_recovery']=dict(action='registered_local_trial',
                    original_issue=missing_input,reason='Use actual station/native-grid reader; no fabricated samples')
                missing_input=None
            if missing_input:
                cache[key] = dict(status="pending", basis=missing_input, count=0, checks=[])
            elif key not in cache:
                trial_execution = (dict(execution, bayesian_mask_phase=0)
                                   if execution and task.get("bayesian_recipe_gate") else execution)
                if graph is not None:trial_execution=dict(trial_execution,trial_graph=graph)
                reviewed = recipe_trials.review(scan, task["id"], trial_execution, trial_steps,
                                                model=plan["target_model"]["id"])
                cache[key] = recipe_trials.require_external_reference(reviewed)
            report = [dict(cache[key], field=fid) for _, fid, _ in refs]
        else:
            report = recommendation_review(scan, recommendation, execution, refs, cache)
            for (index, _, field), item in zip(refs, report):
                attach(scan, index, field, item, cache)
        recommendation["local_holdout_review"] = report
        recommendation["execution_release"] = assess(scan, recommendation, execution, refs)
        recommendation["execution_fields"] = [(index, field["name"], fid) for index, fid, field in refs]
        if (recommendation.get('graph') is not None and report and
                all(r.get('basis')=='external_accuracy_reference_required' and r.get('graph_execution')
                    and r.get('diagnostic_sampling',{}).get('status')=='checked' for r in report)):
            recommendation.update(requires_final_confirmation=False,
                execution_release=dict(status='search_only',checks=['locked_window_graph_proxy'],blockers=[]),
                search_admission=dict(protocol='registered-graph-search-v1',route=execution['route'],
                    status='SEARCH_ONLY',reason='Reconstruction proxy passed; final public acceptance still required'))
        if recommendation.get("station_two_stage"):
            if recommendation["execution_release"]["status"] == "released":
                recommendation["final_verified_recommendation"] = True
                recommendation["final_recommendation_origin"] = recommendation["recommendation_origin"]
                execution["station_two_stage"] = True
                execution["station_baseline"] = bool(recommendation.get("station_baseline"))
        else:
            recommendation["local_recipe_options"] = [dict(option) for option in task["allowed_recipes"]]
    continue_rejected_search(recommendations, gated)
    assert_current(scan)


def continue_rejected_search(rows, gated, *, after_revision=False):
    """A failed recipe is not a failed task; admit exploration, never that recipe."""
    from .release_gate import allowed
    from .recipe_trials import continuation_steps,UNSCORED
    from .paired_risk import RULE as PAIRED_RULE
    from .sampling_risk import BAYESIAN_RULE

    for task_id in dict.fromkeys(row.get("task") for row in rows):
        if not task_id or any(allowed(row) or row.get("search_admission")
                              for row in rows if row.get("task") == task_id):
            continue
        task = gated.get(tuple(task_id.split(":", 1)), {})
        if task.get('route') == 'station_grid':
            reserved = next((row for row in rows if row.get('task') == task_id
                             and row.get('station_report', {}).get('basis') == 'station_formal_minimum'
                             and (row['station_report'].get('stations_with_separate_reserve')
                                  or row['station_report'].get('stations_with_partial_reserve'))), None)
            if reserved is not None:
                admission = dict(protocol="rejected-recipe-search-v1", route="station_grid", status="SEARCH_ONLY",
                                 reason="separate_station_confirmation_reserved")
                task['search_after_rejection'] = admission
                rows.append(dict(task=task_id, id="station_reserved_search", steps=[],
                                 name="在已预留的站点时段上比较本地方案", description=reserved['reason'],
                                 reason=reserved['reason'], search_admission=admission,
                                 recommendation_origin="platform_search_continuation",
                                 execution_fields=reserved.get('execution_fields', []),
                                 execution_release=dict(status="search_only", checks=[], blockers=[])))
                continue
        rejected = [row for row in rows if row.get("task") == task_id
                    and not row.get("station_two_stage") and not row.get("field_workflow")
                    and row.get("execution_release", {}).get("status") in {"failed","pending"}]
        numeric = []
        for row in rejected:
            reports = row.get("local_holdout_review", ())
            if (after_revision and row.get('graph') is not None and reports and
                    all(report.get('diagnostic_basis')=='recipe_numeric_rejected'
                        or report.get('basis')=='joint_grid_holdout_unavailable' for report in reports)):
                numeric.append(row)
                continue
            if any(report.get("acceptance_sampling", {}).get("acceptance_rule") in {BAYESIAN_RULE, PAIRED_RULE} for report in reports):
                continue
            failures = [failure for report in reports
                        for failure in report.get("acceptance_sampling", {}).get("failures", ())]
            if (row.get('execution_release',{}).get('status')=='failed' and reports and failures and all(report.get("basis") == "recipe_numeric_rejected" for report in reports)
                    and all(failure.get("rule") == "recipe_score_below_single_source"
                            and not failure.get("unscored") for failure in failures)):
                numeric.append(row)
            elif reports and all(report.get('basis')=='recipe_scoring_reference_insufficient' for report in reports):
                unscored=[unit for report in reports for unit in report.get('acceptance_sampling',{}).get('unscored_units',())]
                if unscored and all(unit.get('rule') in UNSCORED for unit in unscored):
                    numeric.append(row)
        if not numeric:
            continue
        preparation = continuation_steps(task, numeric[0])
        if preparation is None:
            continue
        insufficient=any(r.get('execution_release',{}).get('status')=='pending' and
                         not any(rep.get('diagnostic_basis')=='recipe_numeric_rejected'
                                 for rep in r.get('local_holdout_review',())) for r in numeric)
        admission = dict(protocol="rejected-recipe-search-v1", route=task["route"],
                         rejected_ids=[row["id"] for row in numeric],
                         status="SEARCH_ONLY", reason="insufficient_reference_exploration_only" if insufficient else "numeric_recipe_failure_not_task_incompatibility")
        task["search_after_rejection"] = admission
        rows.append(dict(task=task_id, id="legal_candidate_search", steps=preparation,
                         name="合法候选变异寻优（推荐未通过）",
                         description="原推荐未通过或评分证据不足，记录保留；从其他合法候选搜索，真实数值目标和最终复核仍须满足契约，不保证融合胜出。",
                         reason="允许继续搜索不等于放行原推荐；拒绝推荐不作为搜索种子或偏好。",
                         recommendation_origin="platform_search_continuation", search_admission=admission,
                         execution_release=dict(status="search_only", checks=[], blockers=[]),
                         execution_fields=numeric[0].get("execution_fields", [])))


def supplementary_search_continuation(previous, gated):
    """Continue an already admitted task without reusing exposed confirmation.

    A new DS reply is not numerical evidence. The old failed recipe remains
    rejected, while other legal graphs can still be explored and exported.
    """
    from copy import deepcopy

    rows=[deepcopy(previous)]
    continue_rejected_search(rows,gated)
    if len(rows)==1:
        return None
    row=rows[-1]
    task=gated[tuple(previous['task'].split(':',1))]
    task['mutation_reservation']=dict(status='INSUFFICIENT',
        reason='Supplementary recommendation exposed task material; no new independent confirmation supplied')
    task['mutation_confirmation_times']=[]
    row['supplementary_evidence_exposed']=True
    row['previous_recommendation_review']=deepcopy(previous)
    return row


def retry_bayesian_reviews(scan, approved, plan, rows, gated, *, mock, api_key, progress):
    from . import recipe_trials, service

    tasks = {task["id"]: task for task in plan["tasks"] if task.get("bayesian_recipe_gate")}
    receipts = []

    def send(payload):
        task = tasks[payload["task"]]
        scoped_ids = {item["field_id"] for item in task.get("field_workflow_protocol", {}).get("sources", ())}
        scopes = {item.split(".", 1)[0] for item in scoped_ids}
        context = task.get("context", {})
        preview = service.preview(dict(payload, context=context,
                                       data_profiles={key: value for key, value in plan.get("data_profiles", {}).items()
                                                      if key in scopes}))
        return service.send(preview, preview.digest, mock, api_key=api_key, on_progress=progress,
                            on_receipt=receipts.append)

    for index, first in enumerate(rows):
        task = tasks.get(first["task"])
        if not task or first.get("station_two_stage") or first.get("field_workflow"):
            continue
        key = task["candidate"], task["operation"]
        protocol=task.get('graph_protocol')
        def revision_report(row):
            report=next(iter(row.get("local_holdout_review", ())), {})
            # Bias feedback may use proxy diagnostics, never as formal accuracy acceptance.
            if protocol and report.get('diagnostic_sampling'):
                audit=report['diagnostic_sampling']
                return dict(report,acceptance_sampling=audit,status=audit['status'],basis=report['diagnostic_basis'])
            if protocol and row.get('graph') is not None and report.get('basis') == 'joint_grid_holdout_unavailable':
                return dict(report, status='failed', basis='graph_execution_contract_failed')
            return report
        report = revision_report(first)
        if first.get("execution_release", {}).get("status") not in {"failed", "pending"} or not recipe_trials.needs_revision(report):
            continue
        final_row = {}

        def evaluate(option, scope):
            execution = dict(gated[key], bayesian_review_scope=scope)
            steps=option['steps']
            if option.get('graph') is not None:
                execution['trial_graph']=option.get('requested_graph', option['graph'])
                if option.get('alignment'):steps=[option['alignment']]
            if scope and scope["mode"] == "development":
                return recipe_trials.review(scan, task["id"], execution, steps,
                                            model=plan["target_model"]["id"])
            final_row.clear()
            final_row.update(option, recommendation_origin="simulated" if mock else "deepseek")
            final_row.setdefault('name',recipe_name(option['steps']) or '保留来源')
            final_row.setdefault('description','根据上一轮实际抽检结果修改后复核')
            review_holdouts(scan, approved, dict(plan, tasks=[task]), [final_row], {key: execution})
            return revision_report(final_row)

        _, _, history, status = recipe_trials.tune_recipe(
            first, report, task["allowed_recipes"], evaluate, send, progress,
            (ValueError, OSError, TimeoutError, RuntimeError),protocol=protocol)
        candidate = final_row or first
        candidate.update(bayesian_revision_status=status, bayesian_revision_history=history)
        if status == "passed" and candidate["execution_release"]["status"] == "released":
            candidate.update(final_verified_recommendation=True,
                             final_recommendation_origin=candidate["recommendation_origin"])
        rows[index] = candidate
    # Review can replace a previously refused graph. Rebuild only its provisional
    # search admissions, never the independent station or prepared-search rows.
    revised = {row["task"] for row in rows if row.get("bayesian_revision_status")}
    if revised:
        rows[:] = [row for row in rows if not (
            row["task"] in revised and row.get("id") == "legal_candidate_search"
            and row.get("recommendation_origin") == "platform_search_continuation"
            and not row.get("supplementary_evidence_exposed"))]
        for task_id in revised:
            execution = gated.get(tuple(task_id.split(":", 1)), {})
            if execution.get("search_after_rejection", {}).get("protocol") == "rejected-recipe-search-v1":
                execution.pop("search_after_rejection")
    continue_rejected_search(rows, gated, after_revision=True)
    return receipts


def finalize_recipes(plan, rows, *, mock, api_key, progress):
    """Ask DeepSeek to confirm only full recipes that passed local acceptance."""
    passed = {}
    for row in rows:
        if row.get("field_workflow") or row.get("station_two_stage") or row.get("bayesian_revision_status") == "passed" and row.get("final_verified_recommendation"):
            continue
        row.pop("final_verified_recommendation", None)
        row.pop("final_recommendation_origin", None)
        release = row.get("execution_release", {})
        reports = row.get("local_holdout_review", ())
        if release.get("status") == "released" and any(
                report.get("basis") == "joint_recipe_acceptance_passed" for report in reports):
            passed[(row["task"], row["id"])] = row
    if not passed:
        return None
    tasks = []
    for task in plan["tasks"]:
        recipes = []
        for option in task["allowed_recipes"]:
            row = passed.get((task["id"], option["id"]))
            if row:
                audit = row["local_holdout_review"][0]["acceptance_sampling"]
                from .sampling_risk import recipe_summary
                if audit.get("strata") and "risk" not in audit:
                    evidence = "方案已通过本地正式分层回检。"
                elif "sample_size" not in audit:
                    evidence = f"验收 {audit['inspected']} 组，其中 {audit['failed']} 组不适配。"
                else:
                    evidence = recipe_summary(audit)
                text = f"{option['description']}。{evidence}"
                recipes.append(dict(option, description=text))
        if recipes:
            tasks.append(dict(id=task["id"], candidate=task["id"], operation=task["operation"],
                              context={}, allowed_recipes=recipes,
                              engineering_note="仅确认通过本地验收的结果"))
    reviewed = dict(stage="recommendation", target_model=plan["target_model"], tasks=tasks,
                    final_verified_recommendation=True)
    selected, receipt = recommend_plan(reviewed, [], mock=mock, api_key=api_key, progress=progress)
    if receipt["status"] == "PLATFORM_FALLBACK":
        return receipt
    for choice in selected:
        row = passed[(choice["task"], choice["id"])]
        row["final_verified_recommendation"] = True
        row["final_recommendation_origin"] = choice["recommendation_origin"]
        row["reason"] = choice["reason"]
        if "explanation" in row:
            row["explanation"]["reason"] = choice["reason"]
    return receipt


def reviewed_standalone_alignment(scan, approved, checked, gated, rows):
    """Offer the separately verified alignment when the joint recipe was rejected."""
    from .discovery import engineering_fusion_targets
    from .release_gate import allowed

    rejected = {row["task"].split(":", 1)[0] for row in rows if row["task"].endswith(":fusion")
                and (row.get("execution_release", {}).get("status") == "failed"
                     or any(report.get("basis") == "external_accuracy_reference_required"
                            for report in row.get("local_holdout_review", ())))}
    rejected.difference_update(engineering_fusion_targets(approved))
    independent = [check for check in checked if check["candidate"] in rejected and check["action"] == "align_space"
                   and check["status"] == "通过"
                   and gated.get((check["candidate"], "align_space"), {}).get("route") == "independent_alignment"]
    if not independent:
        return []
    plan = make_request(scan, approved, independent, gated, include_samples=False)
    alternatives = from_decisions(plan, [])
    for row in alternatives:
        row.update(recommendation_origin="platform_fallback", standalone_alignment=True,
                   reason="融合精度尚未获验收。可以单独运行单位与网格对齐，输出两份对齐后的来源。")
    review_holdouts(scan, approved, plan, alternatives, gated)
    return [row for row in alternatives if allowed(row)]


def from_decisions(summary,decisions):
    from collections import defaultdict

    by_candidate=defaultdict(list)
    for row in decisions:
        by_candidate[row["candidate"]].append(row)
    entries=[]
    for task in summary["tasks"]:
        related=by_candidate[task["candidate"]]
        direct=[item for item in related if item["action"]==task["operation"]]
        preferred=direct or [item for item in related if item["action"] not in {"reject","direct"}]
        ai=next(iter(preferred),{})
        options=task["allowed_recipes"]
        if options:
            groups=[group for item in preferred for group in item.get("algorithm_steps",[])]
            matches=[option for option in options if any(option["steps"]==group for group in groups)]
            if not matches and groups:
                proposed={step for group in groups for step in group if not step.startswith('engineering.')}
                matches=[option for option in options if proposed.intersection(option["steps"])]
            chosen=matches[:4] or options[:1]
            for option in chosen:
                if option in matches and ai.get("reason"):
                    reason=ai["reason"]
                    if not any(option["steps"]==group for group in groups):
                        reason="按 AI 提议匹配原版可执行步骤。"+reason
                else:
                    reason="平台按本地核验结果补充可执行组合。"+task.get("engineering_note","")
                entries.append(dict(task=task["id"],recipe=option["id"],reason=reason))
        else:
            entries.append(dict(task=task["id"],recipe="advisory",name=ai.get("algorithm_name") or "处理方案待核验",
                                reason=ai.get("reason") or task.get("engineering_note",""),
                                alignment="按已核验的时间与空间支持对齐",
                                fusion_trial="条件满足后比较单源和多源的留出评分"))
    return validate({"recommendations":entries},summary)


def explanation(task,reason):
    """Display inspectable input facts separately from the model's suggestion."""
    facts=[];unknown=[]
    for field in task.get('context',{}).get('pair_details',[]):
        source=field.get('id') or field.get('source') or '未绑定来源'
        variable=field.get('variable_name') or field.get('header') or '未知变量'
        facts.append(f"{source} · {variable} · 单位 {field.get('unit') or 'UNKNOWN'}")
        timing=field.get('temporal_semantics')
        if not timing and field.get('time_cell_methods'):
            timing='原始 cell_methods='+','.join(field['time_cell_methods'])
        facts.append(f"  时间：{timing or 'UNKNOWN'}；采样：{field.get('time_resolution_class') or 'UNKNOWN'}")
        if field.get('grid_interval'):
            grid=[]
            for axis,spacing in field['grid_interval'].items():
                if isinstance(spacing,dict):
                    unit={'degrees_east':'度（经度）','degrees_north':'度（纬度）'}.get(spacing.get('unit'),spacing.get('unit') or '单位未知')
                    grid.append(f"{ {'x':'横向','y':'纵向'}.get(axis,axis)}间距 {spacing.get('step','UNKNOWN')} {unit}")
            facts.append('  网格：'+'；'.join(grid))
        if not field.get('unit'):unknown.append(source+' 的单位未确认')
        if not timing:unknown.append(source+' 的时间统计含义需核实')
    return dict(facts=facts,reason=reason,checks=task.get('engineering_note') or '执行前仍需通过公共契约与质量检查',
        unknowns=unknown,boundary='这是适用性建议，不是效果保证；是否保留由同一评价队列上的真实执行决定。')


def explanation_text(row):
    detail=row.get('explanation') or {}
    if row.get("station_two_stage"):
        lines = [*detail.get("facts", ()), "", "小样本试跑"]
        names = {item["id"]: item["name"] for item in row.get("proposal_options", ())}
        def show_blocks(assessment):
            for block in assessment.get("range_comparison", {}).get("blocks", ()):
                if block["status"] != "EVALUATED":
                    lines.append(f"  {block['block']} · 缺少配对参考")
                    continue
                label = {"candidate": "改善", "baseline": "退化", "equivalent": "持平"}[block["lower_error"]]
                lines.append(f"  {block['block']} · {block['candidate']['count']} 点，"
                             f"RMSE 变化 {block['RMSE_change']:+.4g}（{label}）")

        for trial in row.get("development_trials", ()):
            label = names.get(trial["recipe"], trial["recipe"])
            if "candidate" in trial:
                label += (f" · {trial['count']} 点，RMSE {trial['candidate']['RMSE']:.4g}，"
                          f"原网格 RMSE {trial['baseline']['RMSE']:.4g}")
            if trial.get("failure_reason"):
                reasons = {"recipe_score_below_single_source": "试跑劣于原网格",
                           "ratio_training_unavailable": "拟合组数据不满足比例订正条件",
                           "recipe_output_missing_on_reference": "留出点处缺少有效的方案输出",
                           "insufficient_score_support": "可比较的实测参考不足"}
                label += " · " + reasons.get(trial["failure_reason"], "试跑评分未完成")
            lines.append(label)
            show_blocks(trial.get("blocked_comparison", {}))
        report = row["station_report"]
        lines.extend(["", "正式初筛"])
        if report.get("sampled_scores"):
            score = report["sampled_scores"][0]
            label = "分层复核实测" if report.get("acceptance_sampling", {}).get("strata") else "留出实测"
            lines.append(f"{label} {report['count']} 点，RMSE {score['candidate']['RMSE']:.4g}，"
                         f"原网格 RMSE {score['baseline']['RMSE']:.4g}。")
        show_blocks(report.get("blocked_comparison", {}))
        audit = report.get("acceptance_sampling", {})
        from .sampling_risk import BAYESIAN_RULE, recipe_summary
        if audit.get("acceptance_rule") == BAYESIAN_RULE or "risk" in audit:
            lines.append(recipe_summary(audit))
        if report.get("reason"):
            lines.append(report["reason"])
        return "\n".join(lines)
    report = next((item["acceptance_sampling"] for item in row.get("local_holdout_review", ())
                   if "allowed_failures" in item.get("acceptance_sampling", {})), None)
    acceptance = []
    diagnostic = any(item.get("basis") == "external_accuracy_reference_required"
                     for item in row.get("local_holdout_review", ()))
    if diagnostic:
        acceptance.append("已完成输入产品重建诊断。正式精度验收需要独立参考，代理结果不计入整批放行概率。")
    if len(row.get("local_recipe_options", ())) == 1:
        acceptance.append("当前契约下只有一项可推荐配方；这是待验方案，不代表已完成多算法效果选优。")
    if report:
        from .sampling_risk import recipe_summary
        acceptance.append(recipe_summary(report))
        status = row.get("bayesian_revision_status")
        if status == "insufficient_untouched_evidence":
            acceptance.append("剩余未参与前轮反馈的单元不足以支持整批验收，暂不放行。")
        elif status == "no_new_recipe":
            acceptance.append("当前评分契约中没有尚未验证的可执行方案，暂不放行。")
        elif status == "no_valid_new_recipe":
            acceptance.append("DeepSeek 重荐未返回合法的新方案，暂不放行。")
        elif status == "recommendation_unavailable":
            acceptance.append("DeepSeek 重荐请求未完成，暂不放行。")
        if report.get("acceptance_rule") == "zero_failures":
            acceptance.append(f"真实不合格占比达到 {report['acceptable_share']:.0%} 时，"
                              f"计划把全漏掉的概率控制在 {report['false_accept_limit']:.0%} 以内。")
    if report or diagnostic:
        scores = next((item["sampled_scores"] for item in row.get("local_holdout_review", ())
                       if item.get("sampled_scores")), ())
        if scores:
            groups = {}
            for score in scores:
                groups.setdefault(score.get("assessment"), []).append(score)
            for stage, group in groups.items():
                title = {"gap_fill": "补齐评分", "fusion": "融合评分"}.get(stage, "留出组评分")
                if diagnostic:
                    title = "重建诊断 · " + title
                acceptance.append(f"{title}（方案与单源基线使用相同参考）")
                for label, key in (("固定方案", "candidate"), ("单源基线", "baseline")):
                    errors = [score[key]["RMSE"] for score in group]
                    acceptance.append(f"{label} · 各组 RMSE 范围 {min(errors):.4g} 至 {max(errors):.4g}")
            if not diagnostic and any("proxy" in str(score.get("reference", "")).lower() for score in scores):
                acceptance.append("此处是产品重建代理初筛，不是独立实测精度检验；未通过只表示该方案未通过此代理标准，不能证明融合无价值。")
        acceptance.append("此处抽检不代替变异后冻结方案的独立分块复核；缺少未暴露的复核数据时不能确认提升。")
    return '\n'.join(['数据依据',*(detail.get('facts') or ['尚无结构化数据依据，不能由推荐文字推断已核实。']),
        '', '推荐理由',row.get('reason') or '未提供', '', '平台检查与前提',detail.get('checks') or '等待契约核验',
        *acceptance,
        '', '仍需核实',*(detail.get('unknowns') or ['未列出的信息不代表全部已确认；以执行检查记录为准。']),
        '',detail.get('boundary') or '推荐不代表精度提升，必须经过真实评价。'])


def alignment_source_state(detail):
    from ecodata.algorithms.port_contracts import PortState, field_geometry

    dims = tuple(detail.get('dimensions') or ())
    kind, _ = field_geometry(dims)
    unit = detail.get('unit')
    crs = detail.get('coordinate_reference')
    if isinstance(crs, dict):
        crs = crs.get('authority') if crs.get('status') == 'declared' else None
    return PortState(kind=kind, dims=dims, unit=unit if unit not in {None, 'unknown', 'UNKNOWN'} else None,
                     crs=crs, has_time='time' in dims if dims else None).model_dump()


def validate_graph_option(entry, protocol, *, for_recommendation=False):
    # Expose the APE preview alongside the original request for the numerical trial.
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.port_contracts import PortState, contract_for_spec, propagate_graph_states
    from ecodata.algorithms.registered_graph import validate as validate_graph
    registry=platform_registry()
    graph=validate_graph(entry.get('graph'),registry,protocol['source_count'],
                         components=protocol.get('components'),resources=protocol.get('resources',()),
                         for_recommendation=for_recommendation)
    alignments = set(protocol.get('alignments') or ())
    if not for_recommendation and alignments and any(node['algorithm'] in alignments for node in graph['nodes']):
        bad = next(node['algorithm'] for node in graph['nodes'] if node['algorithm'] in alignments)
        raise ValueError('Alignment algorithm belongs in alignment, not inside graph.nodes: ' + bad)
    repaired = False
    planning_issue = None
    original_graph = graph
    if protocol.get('source_states'):
        from ecodata.algorithms.ape_planner import ApePlanningError
        from ecodata.algorithms.registered_graph import plan_port_adapters

        states = [PortState(**s) if isinstance(s, dict) else s for s in protocol['source_states']]
        components = protocol.get('components')
        _, diagnostics = propagate_graph_states(graph, registry, source_states=states,
                resources=tuple(protocol.get('resources', ())), components=components)
        choices = {(d['node'], d['parent']): d['suggested_bridges'] for d in diagnostics if d.get('suggested_bridges')}
        if choices:
            try:
                preview = plan_port_adapters(graph, choices)
            except ApePlanningError as error:
                planning_issue = str(error)
            else:
                if preview != graph and len(preview['nodes']) <= 8:
                    graph = validate_graph(preview, registry, protocol['source_count'], components=components,
                                           resources=protocol.get('resources', ()), for_recommendation=for_recommendation)
                    repaired = True
    for node in graph['nodes']:
        comp = (protocol.get('components') or {}).get(node['algorithm']) or {}
        try:
            plugin = registry.get(node['algorithm'])
            contract = contract_for_spec(plugin.spec, plugin)
            req_params = set(comp.get('requires_parameters') or contract.requires_parameters or ())
            domains = dict(contract.parameter_domains)
        except KeyError:
            req_params = set(comp.get('requires_parameters') or ())
            domains = {}
        domains.update(comp.get('parameter_domains') or {})
        if req_params - set(node['parameters']):
            raise ValueError('Explicit graph requires declared node parameters: '+node['algorithm'])
        for key,domain in domains.items():
            if key not in node['parameters']:
                continue
            from ecodata.algorithms.recommendation_contract import parameter_value
            node['parameters'][key] = parameter_value(key, node['parameters'][key], domain)
    option=dict(id='generated_graph',graph=graph,steps=[node['algorithm'] for node in graph['nodes']])
    if repaired:
        option.update(auto_repaired=True, preview_planner='APE', requested_graph=original_graph)
    if planning_issue:
        option['preview_planning_issue'] = planning_issue
    if protocol.get('variable'):option['scope']=dict(variable=protocol['variable'])
    if 'alignments' in protocol:
        choices=protocol['alignments']
        alignment=entry.get('alignment') or (choices[0] if choices else None)
        if alignment not in choices:raise ValueError('Grid alignment not supported by the bound inputs')
        option.update(alignment=alignment,scope=dict(variable=protocol['variable']))
    return option


def validate(raw, summary):
    entries=raw.get("recommendations")
    if not isinstance(entries,list):
        raise ValueError("DeepSeek 未返回算法推荐列表")
    tasks = {task["id"]: task for task in summary["tasks"]}
    options={(task["id"],recipe["id"]):recipe for task in tasks.values() for recipe in task.get("allowed_recipes", ())}
    advisory_tasks={task["id"]:task for task in summary["tasks"] if task.get("advisory_only")}
    catalogue = summary.get("shared_algorithm_catalogue", {})
    recommendations=[]
    seen=set()
    final = summary.get("final_verified_recommendation")
    station_selection = summary.get("station_trial_selection")
    confirmed = set()
    graph_keys=set()
    graph_errors={}
    for entry in entries:
        if not isinstance(entry,dict):
            continue
        key=(entry.get("task"),entry.get("recipe"))
        if not all(isinstance(k,str) for k in key) or key in seen:
            continue
        task = tasks.get(key[0], {})
        # Older clients may return just a sequence of operations. Only a single
        # task source gives such a response an unambiguous starting edge.
        fields = task.get("field_workflow_protocol", {}).get("sources", ())
        legacy_ids = entry.get("algorithms")
        if (not (final or station_selection) and key[1] == "registry_advice" and len(fields) == 1
                and isinstance(legacy_ids, list) and 1 <= len(legacy_ids) <= 8
                and all(isinstance(aid, str) and aid in catalogue for aid in legacy_ids)):
            parent = fields[0]["id"]
            nodes = []
            for i, aid in enumerate(legacy_ids):
                nodes.append(dict(id=f"step{i}", algorithm=aid, parents=[parent], parameters={}))
                parent = nodes[-1]["id"]
            entry = dict(entry, graph=dict(nodes=nodes, output=parent))
            try:
                field_workflow_option(entry, task)
            except (ValueError, KeyError, TypeError) as exc:
                graph_errors.setdefault(key[0], []).append("Explicit bindings or parameters required: " + str(exc))
            else:
                key = (key[0], "field_workflow")
        field_trial = (key[1] == "field_workflow" or
                       key[1] == "generated_graph" and not task.get("graph_protocol"))
        if field_trial and task.get("field_workflow_protocol") and not (final or station_selection):
            try:
                option = field_workflow_option(entry, task)
            except (ValueError, KeyError, TypeError) as exc:
                graph_errors.setdefault(key[0], []).append(str(exc))
                continue
            from ecodata.algorithms.registered_graph import graph_signature
            identity = (key[0], "field_workflow", graph_signature(option["graph"]),
                        option["scope"]["variable"], tuple(sorted(option["resource_bindings"].items())))
            if identity not in graph_keys:
                number = 1 + sum(row.get("field_workflow", False) for row in recommendations if row["task"] == key[0])
                if number > 1:
                    option["id"] = f"field_workflow_{number}"
                graph_keys.add(identity)
                recommendations.append(option)
            continue
        if task.get("engineering_fusion_plan"):
            continue
        revision = {}
        if station_selection:
            from .station_recommendation import RETAIN

            task = tasks.get(key[0])
            if not task or key[0] in confirmed:
                continue
            proposed = entry.get("revision")
            if task.get("revision_components") and isinstance(proposed, dict):
                revision = {"revision": {field: proposed[field][:limit]
                            for field, limit in (("time_matching", 100), ("correction", 100), ("reason", 600))
                            if isinstance(proposed.get(field), str)}}
                if isinstance(proposed.get('graph'),dict) and task.get('graph_protocol'):
                    # Keep graph edges for the same station proposal validator and numerical runner.
                    revision['revision']['graph'] = proposed['graph']
            if key[1] == RETAIN:
                recommendations.append(dict(task=key[0], id=RETAIN, steps=[], reason=str(entry.get("reason", ""))[:600],
                                            **revision))
                confirmed.add(key[0])
                continue
            if not any(score["recipe"] == key[1] and score["status"] == "scored"
                       for score in task["development_trials"]):
                continue
        if final and (key not in options or key[0] in confirmed):
            continue
        if key[0] in tasks and key[1]=='generated_graph' and tasks[key[0]].get('graph_protocol') and not final:
            task=tasks[key[0]]
            try:
                option=validate_graph_option(entry,task['graph_protocol'],for_recommendation=True)
            except (ValueError,KeyError,TypeError) as error:
                graph_errors.setdefault(key[0],[]).append(str(error))
                continue
            from .recipe_trials import revision_key
            identity=(key[0],revision_key(option))
            if identity in graph_keys:continue
            if any(len(item)==2 and item[0]==key[0] for item in graph_keys):
                option['id']=f"generated_graph_{len(graph_keys)+1}"
            graph_keys.add(identity)
            quantities={f.get('physical_family') for f in task['context'].get('pair_details',[])}-{None,'UNKNOWN'}
            variable=task['graph_protocol'].get('variable')
            if not variable and len(quantities)!=1:raise ValueError('Generated graph needs one confirmed physical variable scope')
            steps=option['steps']
            reason=str(entry.get('reason',''))[:600]
            recommendations.append(dict(option,task=key[0],
                name=recipe_name(steps) or '保留已满足要求的输入来源',
                description='DS自主构图 · 尚需真实执行与最终复核',scope=dict(variable=variable or next(iter(quantities))),
                reason=reason,explanation=explanation(task,reason)))
            if task.get('first_round_catalogue'):
                from ecodata.algorithms.recommendation_contract import review_receipt
                reports = raw.get('task_algorithm_reviews')
                recommendations[-1]['catalogue_review'] = review_receipt(task['first_round_catalogue'],
                    reports.get(key[0]) if isinstance(reports,dict) else None)
            if task.get('prepared_graph_service'):
                recommendations[-1]['autonomous_recommendation']=True
            confirmed.add(key[0])
        elif key in options:
            if tasks[key[0]].get("operation") == "fusion" and key[0] in confirmed:
                continue
            seen.add(key)
            confirmed.add(key[0])
            task=tasks[key[0]]
            quantities={f.get('physical_family') for f in task['context'].get('pair_details',[])}-{None,'UNKNOWN'}
            scope=dict(variable=next(iter(quantities))) if len(quantities)==1 else {}
            if task['context'].get('station_group'):
                scope=dict(variable=task['context']['variable'])
            reason=str(entry.get('reason',''))[:600]
            scope=options[key].get('scope') or scope
            recommendation = dict(options[key],task=key[0],scope=scope,reason=reason,explanation=explanation(task,reason),
                                  **revision)
            if task.get('prepared_graph_service'):
                recommendation.update(autonomous_recommendation=True,
                    description='确认前处理条件；准备完成后由DS根据真实输入自主构图，经数值验收后再变异，不固定使用此处示例融合算法。')
            assessment = entry.get("pretrial_assessment")
            if (not final and isinstance(assessment, str)
                    and assessment in {"likely_gain", "uncertain", "prefer_baseline"}):
                recommendation["pretrial_assessment"] = dict(outlook=assessment, reason=reason)
            recommendations.append(recommendation)
        elif key[0] in tasks and key[1] == "registry_advice":
            ids = entry.get("algorithms")
            if not isinstance(ids, list) or not 1 <= len(ids) <= 8:
                continue
            if any(not isinstance(algorithm, str) or algorithm not in catalogue for algorithm in ids):
                continue
            seen.add(key)
            methods = [catalogue[algorithm]["name"] for algorithm in dict.fromkeys(ids)]
            reason = str(entry.get("reason", ""))[:600]
            recommendations.append(dict(task=key[0], id=key[1], name=" → ".join(methods), steps=[],
                                        catalogue_algorithms=list(dict.fromkeys(ids)), advisory_only=True,
                                        description="仓库算法建议 · 供方案参考", reason=reason,
                                        explanation=explanation(tasks[key[0]], reason)))
        elif key[0] in advisory_tasks and key[1]=="advisory":
            name=str(entry.get("name","")).strip()[:100]
            if not name:
                continue
            plan=advisory_tasks[key[0]].get("evaluation_plan")
            alignment=entry.get("alignment")
            fusion=entry.get("fusion_trial")
            if plan and not all(isinstance(part,str) and part.strip() for part in (alignment,fusion)):
                continue
            seen.add(key)
            description=(f"分辨率对齐 · {alignment.strip()[:240]}\n融合试跑 · {fusion.strip()[:240]}"
                         if plan else "条件性方案 · 本地执行条件待核验")
            recommendations.append(dict(task=key[0],id=key[1],name=name,steps=[],
                description=description,advisory_only=True,alignment_plan=bool(plan),
                reason=str(entry.get("reason",""))[:600]))
    for task in tasks.values():
        if task.get("engineering_fusion_plan"):
            recommendations.append(dict(task=task["id"], id="advisory", name="工程要求融合 · 方案待核验",
                steps=[], advisory_only=True, alignment_plan=True,
                description="对齐：统一时间窗口，网格用保守重网格，表格按站点和时间键配对。补齐：以对齐的备用源逐缺口补位。"
                            "融合：共同有效范围内比较加权融合与单源基线。",
                reason=task["engineering_note"]))
    for task_id,reasons in graph_errors.items():
        accepted=[row for row in recommendations if row['task']==task_id]
        if accepted:
            for row in accepted:row['rejected_graph_reasons']=reasons
        elif recommendations:
            recommendations.append(dict(task=task_id,id='graph_contract_failed',graph_contract_failed=True,
                name='推荐图未通过契约',reason='；'.join(reasons),steps=[],advisory_only=True,
                execution_release=dict(status='failed',checks=[],blockers=[dict(reason=why) for why in reasons])))
            confirmed.add(task_id)
        else:raise ValueError('；'.join(reasons))
    missing={t["id"] for t in summary["tasks"]}-{r["task"] for r in recommendations}
    catalogue_proposals = ({row["task"] for row in recommendations if row["id"] == "registry_advice" or row.get("field_workflow")}
                           if not (final or station_selection) else set())
    missing.update(task["id"] for task in tasks.values()
                   if (task.get("requires_sample_acceptance") or task.get("engineering_requires_fusion"))
                   and task["id"] not in confirmed and task["id"] not in catalogue_proposals)
    if missing:
        raise ValueError("以下任务未收到有效推荐，请重试："+", ".join(sorted(missing)))
    return recommendations


def classify_development_sample(features, blocks, task, send, *, request_evidence=None, spatial_evidence=None):
    """Initial classification before algorithm proposals, using authorized development rows."""
    import numpy as np
    from ecodata.algorithms.dynamic_regime_selection import (
        UnobservableConditionError, assign_tree_candidates, representative_rows,
        resolve_scale_budget, rules_to_tree, summarize_observable_features)
    from .sample_values import export_sample
    blocks = np.asarray(blocks)
    budget = resolve_scale_budget(len(features), blocks)
    all_rows = np.ones(len(features), dtype=bool)
    sample = representative_rows(all_rows, blocks, budget, 11, features=features)
    if len(np.unique(blocks[sample])) < budget.min_independent_units:
        raise ValueError("分类开发样本缺少独立分块")
    payload = dict(stage="regime_partition", phase="classify_inputs", task=task["id"],
        objective=task.get("engineering_note") or task.get("operation","fusion"),
        observable_features=list(features), data_scale=budget.model_dump(),
        feature_summaries=summarize_observable_features(features.iloc[sample]))
    def _parse_classification(reply):
        rules = reply.get("groups")
        if not isinstance(rules, list):
            raise ValueError("初次分类需要提供可用输入特征上的分组条件")
        return rules_to_tree([dict(rule, candidate_id="pending") for rule in rules],
            default_candidate="pending", observable_features=list(features),
            candidate_ids=["pending"], max_depth=budget.max_depth)
    if spatial_evidence is not None:
        payload['spatial_development_evidence'] = spatial_evidence()
    if request_evidence is not None:
        payload.update(can_request_recommendation_evidence=True,
                       evidence_fields=task.get('context', {}).get('fields', ()))
    reply = send("classify_inputs", payload)
    payload.pop('can_request_recommendation_evidence', None)
    if request_evidence is not None and isinstance(reply.get('evidence_requests'), list):
        reply = send("classify_inputs_evidence", dict(payload,
                     recommendation_evidence=request_evidence(reply['evidence_requests'])))
    try:
        tree = _parse_classification(reply)
    except (UnobservableConditionError, ValueError, KeyError, TypeError) as exc:
        repair = dict(payload, repair_feedback=dict(
            error=str(exc),
            instruction="只引用 observable_features 中的字段，每项含 name 和 when={feature,op,threshold}（op 仅限 <,<=,>,>=,==,!=）。"))
        tree = _parse_classification(send("classify_inputs_repair", repair))
    _, classes = assign_tree_candidates(tree, features)
    profiles = {}
    for label in sorted(set(classes)):
        ix = representative_rows(classes == label, blocks, budget, 11, features=features)
        profiles[label] = dict(count=int((classes == label).sum()), sampled_units=len(np.unique(blocks[ix])),
            field_samples={col:export_sample(features.iloc[ix][col], limit=4)["perturbed_samples"]
                           for col in features})
    return dict(classification=tree.model_dump(), group_profiles=profiles)


def recommend_regime_plan(
    X_obs,
    predictions,
    y_true,
    block_ids,
    *,
    task_id="regime:partition",
    variable="precipitation",
    observable_features=None,
    fixed_strata=None,
    baseline_id=None,
    scale_tier=None,
    confirmation_mask=None,
    ledger=None,
    allow_adjustment_reuse=False,
    mock=False,
    api_key=None,
    progress=None,
    on_request=None,
    respect_explicit_leaves=False,
    min_relative_gain=0.01,
    min_block_win_fraction=0.5,
    max_boundary_jump_ratio=2.0,
    refine_groups=False,
    task_goal=None,
    candidate_descriptions=None,
    initial_classification=None,
    review_unit=None,
    rain_local_search=None,
    rain_state=None,
    graph_trials=None,
    allow_verified_root=True,
    station_controls=None,
    station_repairs=None,
    station_calibration=None,
    sampling_absolute_tolerance=None,
    seed=20261205,
):
    """Joint DeepSeek + honest open-source regime partitioning and 3-way confirmation."""
    from ecodata.algorithms.dynamic_regime_selection import (
        RegimeNode, split_honest_blocks, development_panel, refine_proposed_groups,
        UnobservableConditionError,
        resolve_scale_budget,
        rules_to_tree,
        run_dynamic_regime_workflow,
        summarize_observable_features,
        validate_observable_feature,
        validate_regime_tree,
    )
    from . import service

    obs_cols = list(observable_features) if observable_features is not None else list(X_obs.columns)
    for col in obs_cols:
        validate_observable_feature(str(col), obs_cols)
    candidate_ids = list(predictions.keys())
    base = baseline_id or candidate_ids[0]
    budget = resolve_scale_budget(len(X_obs), block_ids, scale_tier=scale_tier)
    import numpy as np
    blocks = np.asarray(block_ids)
    splits = split_honest_blocks(blocks, seed=seed, confirmation_mask=confirmation_mask)
    allocation_state = None
    if (task_id == "paired_fusion" and refine_groups and rain_local_search is not None
            and rain_state is not None and budget.max_depth >= 2 and initial_classification is None
            and not api_key and not mock and on_request is None and confirmation_mask is not None):
        from ecodata.algorithms.rain_regimes import balance_daily_split
        allocation_state = rain_state
        splits = balance_daily_split(allocation_state, X_obs[obs_cols], blocks, splits, budget, seed)
    discover = splits["discovery"]
    from ecodata.algorithms.environment_features import is_pm25
    pm_panel = (station_controls is not None and task_id == "paired_fusion" and refine_groups
                and is_pm25(variable) and "pm25_source_delta" in obs_cols
                and initial_classification is None and not respect_explicit_leaves)
    specialists = pm_panel and "pm25_source_gap" in obs_cols and bool(station_repairs)
    had_abs_diff = "abs_diff" in obs_cols
    if specialists and had_abs_diff:
        obs_cols.remove("abs_diff")  # Same absolute contrast; do not double its weight.
    if pm_panel and "month" in obs_cols:
        # A single seasonal traversal supplies no repeated calendar regimes.
        months = X_obs.loc[discover, "month"]
        if months.nunique() < 12:
            obs_cols.remove("month")
    from ecodata.algorithms.group_racing import WindowPrediction
    reserve = None
    station_panel = task_id == "paired_fusion" and not any(
        isinstance(p, WindowPrediction) for p in predictions.values())
    panel_method = "full_discovery"
    if refine_groups:
        planned, sample, profile, panel_method = development_panel(
            discover, blocks, budget, seed, X_obs[obs_cols], paired=station_panel)
        reserve = np.zeros(len(discover), dtype=bool)
        reserve[planned] = True
    else:
        sample = profile = np.flatnonzero(discover)
    # Check all automatic searches before accepting a suggested partition,
    # including a classification previously supplied by the assistant.
    # An explicit diagnostic comparison remains available on demand.
    invalid_windows = {}
    if graph_trials is not None and any(isinstance(v, WindowPrediction) for v in predictions.values()):
        from .group_graph_trials import check_window_candidates
        predictions = dict(predictions)
        invalid_windows = check_window_candidates(predictions, base, sample)
        candidate_ids = list(predictions)
    routing = None
    # A tree supplied explicitly to the offline comparison API is a
    # diagnostic input. A suggestion from an online run is never a waiver.
    diagnostic = (task_id == "regime:partition" or
                  (initial_classification is not None and not (api_key or mock or on_request)))
    if refine_groups and not respect_explicit_leaves and not diagnostic:
        from ecodata.algorithms.uniform_routing import uniform_first
        from .paired_risk import PEAK_LIMIT
        axes = None
        if station_panel and station_controls is not None and is_pm25(variable) and "pollutant_level" in obs_cols:
            from ecodata.algorithms.pm25_routing import AXES
            axes = AXES

        def screen_uniform():
            # Slice before converting lazy predictions. No validation or
            # confirmation frame can cause a graph request or suggest a rule.
            panel = {k: (v[sample] if isinstance(v, WindowPrediction) else np.asarray(v)[sample])
                     for k, v in predictions.items()}
            return uniform_first(X_obs[obs_cols].iloc[sample], panel, np.asarray(y_true)[sample],
                                 blocks[sample], base, budget, min_relative_gain,
                                 min_block_win_fraction, PEAK_LIMIT,
                                 rain_local_search=rain_local_search, axes=axes)

        routing = screen_uniform()

    feedback = None
    if graph_trials is not None and (routing is None or routing["candidate"] == base):
        from .group_graph_trials import development_feedback
        # Global retries can add complete candidates. Leaf-only trials remain
        # scoped to their own search and never compete as global candidates.
        predictions = dict(predictions)
        feedback = development_feedback(
            X_obs[obs_cols], predictions, y_true, base, sample, budget, graph_trials,
            allow_local=routing is None or routing["launch_groups"])
        if invalid_windows:
            feedback["invalid_candidates"] = invalid_windows
        candidate_ids = list(predictions)
        if routing is not None and feedback.get("added"):
            routing = screen_uniform()
    direct = routing is not None and not routing["launch_groups"]
    if routing is not None and progress:
        progress({"local_degradation": "统一方案存在局部退化风险，启动动态分组。",
                  "uniform_first": "统一方案在开发样本中表现稳定，进入独立复核。",
                  "no_uniform_gain": "统一方案未显示稳定收益，未发现可分组改善的局部风险。",
                  "insufficient_support": "开发样本不足，保留背景。"}[routing["reason"]])
    screen = None
    leaf_offers = None
    if specialists and direct:
        from ecodata.algorithms.pm25_local import PREFIX
        # Composite specialist recipes are scoped to actual group trials.
        station_repairs = {k: v for k, v in station_repairs.items() if k.startswith(PREFIX)}
    if specialists and not direct:
        from ecodata.algorithms.pm25_local import propose_split, PREFIX
        from .paired_risk import PEAK_LIMIT
        # Challenge the original policy on the discovery panel only. Without
        # evidence for a repeatable split, a new fit must not silently replace
        # the entire station. Retain its historical fits for local repairs.
        if predictions.keys() & (station_repairs or {}).keys():
            raise ValueError("Duplicate PM2.5 specialist")
        expanded = {**predictions, **(station_repairs or {})}
        screen = {"promoted": False, "rows": len(sample)}
        proposed_split = propose_split(
            X_obs[obs_cols].iloc[sample], {k: np.asarray(v)[sample] for k, v in expanded.items()},
            np.asarray(y_true)[sample], blocks[sample], budget,
            gates=(min_relative_gain, min_block_win_fraction, PEAK_LIMIT), diagnostics=screen)
        if proposed_split is not None:
            predictions = expanded
            candidate_ids = list(predictions)
            station_repairs = None
            screen["promoted"] = True
        else:
            leaf_offers = station_repairs
            station_repairs = {k: v for k, v in (station_repairs or {}).items() if k.startswith(PREFIX)}
            obs_cols.remove("pm25_source_gap")
            obs_cols.remove("pm25_source_delta")
            if had_abs_diff:
                obs_cols.append("abs_diff")
        candidate_descriptions = {k:v for k,v in (candidate_descriptions or {}).items() if k in predictions}
    summaries = summarize_observable_features(X_obs[obs_cols].iloc[profile])
    if refine_groups and (len(predictions) < 2 or
            any(not np.isfinite(np.asarray(p)).all() for p in predictions.values()
                if not isinstance(p, WindowPrediction))
            or not np.isfinite(np.asarray(y_true)).all()):
        raise ValueError("Group comparison requires two complete predictions on the same finite cohort")
    group_log = []

    payload = {
        "stage": "regime_partition",
        "task": task_id,
        "objective": task_goal or "Minimize RMSE on comparable observations",
        "variable": variable,
        "data_scale": budget.model_dump(),
        "observable_features": obs_cols,
        "feature_summaries": summaries,
        "candidate_algorithms": candidate_ids,
        "candidate_descriptions": candidate_descriptions or {},
        "baseline_id": base,
    }
    receipts = []
    proposed_tree = None
    rule_origin = "sklearn_fallback"
    rule_error = None
    ds_reason = ""
    repair_attempted = False

    def _repeatable_split():
        if specialists:
            return RegimeNode(**proposed_split) if proposed_split is not None else None
        # Keep the exact same discovery rows for offline and failed online
        # partitioning. Never use the final block to rescue a proposal.
        from ecodata.algorithms.pm25_local import propose_split
        split = propose_split(X_obs[obs_cols].iloc[sample],
                              {k: np.asarray(v)[sample] for k, v in predictions.items()},
                              np.asarray(y_true)[sample], blocks[sample], budget)
        return RegimeNode(**split) if split is not None else None

    def _parse_reply(reply):
        if not isinstance(reply, dict):
            raise ValueError("DeepSeek 动态分区返回格式错误")
        if reply.get("tree"):
            node = RegimeNode(**reply["tree"])
            return validate_regime_tree(
                node,
                observable_features=obs_cols,
                candidate_ids=candidate_ids,
                max_depth=budget.max_depth,
            )
        groups = reply.get("groups") or []
        default_cand = reply.get("default_candidate") or base
        return rules_to_tree(
            groups,
            default_candidate=default_cand if default_cand in candidate_ids else base,
            observable_features=obs_cols,
            candidate_ids=candidate_ids,
            max_depth=budget.max_depth,
        )

    if direct:
        rule_origin = routing["reason"]
        proposed_tree = RegimeNode(node_id="root", candidate_id=routing["candidate"], reason=rule_origin)
    elif initial_classification is not None:
        def bind(node):
            return node.model_copy(update={"candidate_id":base,
                "left":bind(node.left) if node.left else None,
                "right":bind(node.right) if node.right else None})
        proposed_tree = validate_regime_tree(bind(RegimeNode(**initial_classification)),
            observable_features=obs_cols,candidate_ids=candidate_ids,max_depth=budget.max_depth)
        rule_origin = "explicit_partition" if diagnostic else "deepseek_initial_classification"
    elif refine_groups and not api_key and not mock and on_request is None:
        rule_origin = "local_observable_tree"
        if rain_state is not None and rain_local_search is not None and budget.max_depth >= 2:
            from ecodata.algorithms import rain_regimes
            panel = np.zeros(len(discover), dtype=bool)
            panel[sample] = True
            proposed_tree = rain_regimes.propose(
                rain_state, X_obs[obs_cols], panel, min_leaf_samples=budget.min_leaf_samples)
            if proposed_tree is not None:
                rule_origin = "rain_occurrence_intensity"
        if pm_panel and proposed_tree is None:
            proposed_tree = _repeatable_split()
            if proposed_tree is not None:
                rule_origin = "repeatable_pm25_split"
        if review_unit is not None and proposed_tree is None:
            from .paired_risk import propose
            split = propose(X_obs[obs_cols].iloc[sample],
                            {k:(v if isinstance(v, WindowPrediction) else np.asarray(v))[sample]
                             for k,v in predictions.items()},
                            np.asarray(y_true)[sample], blocks[sample], base,
                            budget.min_leaf_samples, budget.min_independent_units)
            if split is not None:
                proposed_tree = RegimeNode(**split)
                rule_origin = "sliceline_discovery"
    else:
        try:
            if progress:
                progress("DeepSeek 正在基于可算特征提出动态分群条件与候选算法…")
            draft = service.preview(payload)
            if on_request is not None:
                on_request(draft)
            reply = service.send(
                draft, draft.digest, mock, api_key=api_key, on_progress=progress, on_receipt=receipts.append
            )
            ds_reason = str(reply.get("reason", ""))[:600]
            try:
                proposed_tree = _parse_reply(reply)
                rule_origin = "simulated_regime" if mock else "deepseek_regime"
            except (UnobservableConditionError, ValueError, KeyError, TypeError) as err:
                rule_error = str(err)
                if not mock:
                    if progress:
                        progress("检测到分群条件不可在线计算或不符合契约，正在请求 DeepSeek 自动修正…")
                    repair_payload = dict(
                        payload,
                        repair_feedback=dict(
                            error=rule_error,
                            instruction="只能引用 observable_features 中的可算输入特征和 candidate_algorithms 中的候选 ID，禁止使用误差/真值/留出字段。",
                        ),
                    )
                    repair_draft = service.preview(repair_payload)
                    if on_request is not None:
                        on_request(repair_draft)
                    repaired = service.send(
                        repair_draft, repair_draft.digest, mock, api_key=api_key,
                        on_progress=progress, on_receipt=receipts.append,
                    )
                    repair_attempted = True
                    ds_reason = str(repaired.get("reason", ds_reason))[:600]
                    proposed_tree = _parse_reply(repaired)
                    rule_origin = "deepseek_regime_repaired"
                    rule_error = None
        except (ValueError, OSError, TimeoutError, StopIteration) as exc:
            rule_error = rule_error or str(exc)
            proposed_tree = None
            rule_origin = "sklearn_fallback"

    sampled_fit = None
    if refine_groups:
        sampled_fit = np.zeros(len(discover), dtype=bool)
        sampled_fit[sample] = True
    if refine_groups and not direct and proposed_tree is not None and (api_key or mock or on_request is not None):
        def ask(evidence):
            followup = dict(payload, phase="group_recommendation",
                            group_evidence=evidence,
                            instruction="Choose a default_candidate for this group. Return at most one binary split "
                                        "only when can_split and repeatable differences suggest different winners. "
                                        "Use groups=[] to keep one candidate.")
            draft = service.preview(followup)
            if on_request is not None:
                on_request(draft)
            reply = service.send(draft, draft.digest, mock, api_key=api_key,
                                 on_progress=progress, on_receipt=receipts.append)
            try:
                return _parse_reply(reply)
            except (UnobservableConditionError, ValueError, KeyError, TypeError) as err:
                if mock:
                    raise
                repair_req = dict(followup, repair_feedback=dict(
                    error=str(err),
                    instruction="只能引用 observable_features 中的可算字段（如 background/month/hour/abs_diff/pair_mean）和 candidate_algorithms 中的候选 ID，禁止使用未声明字段或非法运算符。",
                ))
                repair_draft = service.preview(repair_req)
                if on_request is not None:
                    on_request(repair_draft)
                repaired = service.send(repair_draft, repair_draft.digest, mock, api_key=api_key,
                                        on_progress=progress, on_receipt=receipts.append)
                return _parse_reply(repaired)
        from ecodata.algorithms.dynamic_regime_selection import assign_tree_candidates
        _, labels = assign_tree_candidates(proposed_tree, X_obs[obs_cols], mask=discover)
        for leaf in set(labels[discover]):
            planned, leaf_sample, _, _ = development_panel(
                discover & (labels == leaf), blocks, budget, seed, X_obs[obs_cols], paired=station_panel)
            reserve[planned] = True
            sampled_fit[leaf_sample] = True
        proposed_tree, group_log = refine_proposed_groups(
            proposed_tree, X_obs[obs_cols], predictions, np.asarray(y_true), blocks, sampled_fit,
            budget, ask, seed=seed, baseline=base)

    if pm_panel and proposed_tree is None and rule_origin == "sklearn_fallback":
        # A failed request leaves no proposed split. Do not re-enter the
        # remote refinement loop or override valid remote/explicit decisions.
        proposed_tree = _repeatable_split()
        if proposed_tree is not None:
            rule_origin = "repeatable_pm25_split_after_request_failure"

    from .paired_risk import PEAK_LIMIT
    from ecodata.algorithms.environment_features import is_particulate
    def audit_station(values, scope):
        from . import recipe_trials
        dates = np.unique(blocks[scope])
        def check_date(i):
            mask = scope & (blocks == dates[i])
            background = predictions[base][mask]
            scores, reason = recipe_trials.score(
                values[mask], background, np.asarray(y_true)[mask], "sealed_group_review",
                retained=background, request=dict(variable=variable, unit=review_unit))
            return str(dates[i]), scores, reason
        from .paired_risk import station_net_review
        result = recipe_trials.audit(len(dates), "independent_date", check_date, seed=seed, paired=True)
        result = station_net_review(result, pooled=str(variable).strip().casefold() == "pm10")
        return result

    report = run_dynamic_regime_workflow(
        X_obs[obs_cols],
        predictions,
        y_true,
        block_ids,
        proposed_tree=proposed_tree,
        observable_features=obs_cols,
        fixed_strata=fixed_strata,
        baseline_id=base,
        scale_tier=scale_tier,
        confirmation_mask=confirmation_mask,
        ledger=ledger,
        allow_adjustment_reuse=allow_adjustment_reuse,
        min_relative_gain=min_relative_gain,
        min_block_win_fraction=min_block_win_fraction,
        max_boundary_jump_ratio=max_boundary_jump_ratio,
        respect_explicit_leaves=respect_explicit_leaves,
        fallback_to_honest_sklearn_on_collapse=not respect_explicit_leaves,
        discovery_reserve=reserve,
        discovery_sample=sampled_fit, adaptive_sampling=refine_groups, seed=seed,
        independent_groups=refine_groups and task_id in {"paired_fusion","windowed_grid_fusion"},
        local_peak_limit=PEAK_LIMIT if review_unit is not None else None,
        protect_station_groups=task_id == "paired_fusion" and is_particulate(variable),
        uniform_only=direct, automatic_routing=routing,
        station_controls=station_controls, station_repairs=station_repairs, station_specialists=leaf_offers,
        station_calibration=station_calibration if specialists else None,
        screened_station_pair=bool(specialists and rule_origin in {
            "repeatable_pm25_split", "repeatable_pm25_split_after_request_failure"}),
        station_audit=(audit_station if allow_verified_root and review_unit is not None
                       and confirmation_mask is not None and task_id == "paired_fusion"
                       and is_particulate(variable) and station_controls is not None else None),
        discovery_probes=np.setdiff1d(profile, sample),
        rain_local_search=rain_local_search,
        rain_allocation_state=allocation_state,
        graph_trials=graph_trials,
    )
    if routing is not None:
        report["uniform_routing"] = routing
    if screen is not None:
        screen["consensus_available"] = "pm25.spatial_consensus" in predictions
        report["specialist_screen"] = screen
    if graph_trials is not None:
        receipts.extend(graph_trials.receipts)
        if feedback is None and invalid_windows:
            feedback = dict(action="keep", invalid_candidates=invalid_windows)
        report.update(group_recommendation_calls=graph_trials.calls, development_feedback=feedback)
    # A verified root leaf was frozen on development and validation. A losing
    # multi-leaf policy cannot switch to a different model after confirmation.
    paired_root = (allow_verified_root and task_id == "paired_fusion" and refine_groups
                   and not respect_explicit_leaves and rain_local_search is None and review_unit is not None)
    # Both workflows verify the single surviving leaf on development and
    # validation before opening confirmation. Never select a new leaf here.
    grid_root = (allow_verified_root and task_id == "windowed_grid_fusion" and refine_groups
                 and not respect_explicit_leaves and rain_local_search is None
                 and station_controls is None and review_unit is not None)
    if paired_root or grid_root:
        report["frozen_uniform_candidate"] = report["freeze_review"].get("verified_root")
    uniform = ((rain_local_search is not None or paired_root or grid_root) and report["verdict"] == "PRUNED_TO_GLOBAL"
               and report.get("frozen_uniform_candidate") not in (None, base)
               and report["frozen_tree"]["candidate_id"] == report["frozen_uniform_candidate"]
               and report["frozen_tree"].get("condition") is None)
    daily = report.get("daily_delivery")
    selected = None
    if daily is not None:
        # The comparative research verdict cannot veto the operational winner.
        report["three_way_verdict"] = report["verdict"]
        selected = daily["selected"]
        report["verdict"] = "DAILY_NO_ELIGIBLE_POLICY"
        if selected:
            report["delivery_policy"] = selected
    # A station audit can veto a winner, never reverse the three-way comparison.
    if paired_root and station_controls is not None and is_particulate(variable):
        report["three_way_verdict"] = report["verdict"]
    eligible_review = (selected is not None if daily is not None else
                       report["verdict"] == "DYNAMIC_VALIDATED" or uniform)
    if eligible_review and review_unit is not None:
        # One final audit of the frozen mapping. The sealed outcomes never
        # return to a search or a recommendation prompt.
        from . import recipe_trials
        from ecodata.algorithms.dynamic_regime_selection import _policy_predictions
        from ecodata.algorithms.group_optimization import Blend
        frozen = dict(predictions)
        frozen.update(station_repairs or {})
        boundary_features = X_obs
        transfer = report.get("freeze_review", {}).get("transfer", {})
        if transfer.get("result") == "frozen":
            live = np.asarray(station_calibration["series"], float)
            if "models" in transfer:
                from ecodata.algorithms.pm25_station_transfer import add_axes
                X_obs = add_axes(X_obs, frozen[base], live, transfer["models"])
            else:
                delta = live - frozen[base]
                X_obs = X_obs.assign(pm25_source_delta=delta, pm25_source_gap=np.abs(delta))
            X_obs = X_obs[transfer["columns"]]
        if station_calibration:
            frozen.update(station_calibration["anchors"])
            if station_calibration.get("live"):
                frozen[station_calibration["live"]] = station_calibration["series"]
        if graph_trials is not None:
            frozen.update({k: v[0] for k, v in graph_trials.cache.items()})
        for key, spec in report["group_optimization"]["recipes"].items():
            if spec.get("operation") == "pm25.quiet_limit":
                from ecodata.algorithms.pm25_local import limit_shift
                a, b, *live = spec["parents"]
                frozen[key] = limit_shift(frozen[a], frozen[b][:], spec, *(frozen[k] for k in live))
                continue
            if spec.get("operation") in ("pm25.agreement", "pm25.donor_consensus", "pm25.station_transfer"):
                from ecodata.algorithms.group_optimization import materialize
                materialize(frozen, {key: spec}, [key])
                continue
            a,b = spec["parents"]
            frozen[key] = Blend(frozen[a],frozen[b],spec["weight"])
        sealed = splits["confirmation"]
        repair = report.get("station_repair")
        if repair is not None and np.any(sealed & np.isin(blocks.astype(str), repair["diagnostic_dates"])):
            raise ValueError("Diagnostics overlap the sealed panel")
        dates = np.unique(blocks[sealed])
        if selected:
            from ecodata.algorithms.rain_delivery import assign_policy, audit_boundary_jumps
            output, keys = assign_policy(selected, X_obs, frozen, fixed_strata, sealed)
            daily["boundary"] = audit_boundary_jumps(
                X_obs, output, keys, frozen[base], sealed, max_boundary_jump_ratio=max_boundary_jump_ratio)
        else:
            output,_,leaves = _policy_predictions(RegimeNode(**report["frozen_tree"]), X_obs, frozen, sealed)
        review_request = dict(variable=variable, unit=review_unit)
        if rain_local_search is not None:
            review_request.update(temporal_semantics="accumulation",
                                  sampling_absolute_tolerance=sampling_absolute_tolerance)
            report["rain_review"] = dict(policy="rain_daily_v1",
                                         sampling_absolute_tolerance=sampling_absolute_tolerance)
        def check(i):
            mask = sealed & (blocks==dates[i])
            background = predictions[base][mask]
            scores, reason = recipe_trials.score(
                output[mask],background,np.asarray(y_true)[mask],"sealed_group_review",
                retained=background,request=review_request)
            return str(dates[i]), scores, reason
        if paired_root and station_controls is not None and is_particulate(variable):
            audit = audit_station(output, sealed)
        else:
            audit = recipe_trials.audit(len(dates),"independent_date",check,seed=seed,paired=True)
        report["batch_review"] = audit["acceptance_sampling"]
        if audit["status"]!="checked":
            report["verdict"] = "GROUP_AUDIT_FAILED"
        elif selected:
            y = np.asarray(y_true)[sealed]
            improved = np.mean((output[sealed] - y)**2) < np.mean((predictions[base][sealed] - y)**2)
            if daily["boundary"]["excessive"]:
                report["verdict"] = "GROUP_BOUNDARY_FAILED"
            elif not improved:
                report["verdict"] = "GROUP_NOT_IMPROVED"
            else:
                report["verdict"] = selected["kind"].upper() + "_VALIDATED"
        elif uniform:
            y = np.asarray(y_true)[sealed]
            improved = np.mean((output[sealed] - y)**2) < np.mean((predictions[base][sealed] - y)**2)
            report["verdict"] = "UNIFORM_VALIDATED" if improved else "UNIFORM_NOT_IMPROVED"
        if (paired_root and station_controls is not None and is_particulate(variable)
                and report["verdict"] in ("DYNAMIC_VALIDATED", "UNIFORM_VALIDATED")):
            # The station-wide error scale must not hide a severe loss in a
            # quieter region. The last dates can veto, never train a new rule.
            from ecodata.algorithms.group_optimization import _local_risk
            report["confirmed_severe_blocks"] = {}
            for path in sorted(set(leaves[sealed])):
                region = sealed & (leaves == path)
                risk = _local_risk(output[region], frozen[base][region], np.asarray(y_true)[region],
                                   blocks[region], PEAK_LIMIT)
                report["confirmed_severe_blocks"][path] = risk["severe_blocks"]
            if any(report["confirmed_severe_blocks"].values()):
                report["verdict"] = "GROUP_LOCAL_PEAK_FAILED"
        if repair is not None and report["verdict"] in ("DYNAMIC_VALIDATED", "UNIFORM_VALIDATED"):
            from ecodata.algorithms.dynamic_regime_selection import audit_boundary_jumps, _discovery_leaves
            from ecodata.algorithms.pm25_local import review_correction
            repair["boundary"] = audit_boundary_jumps(
                boundary_features, output, leaves, frozen[base], sealed, max_boundary_jump_ratio=max_boundary_jump_ratio)
            # A changed algorithm may not be shipped for an unconfirmed leaf.
            regions = list(_discovery_leaves(RegimeNode(**report["frozen_tree"]), X_obs, sealed))
            repair["unsupported"] = [item["leaf"] for item in repair["changes"]
                                     if item["selected"] != base and
                                     (regions[item["leaf"]][1].sum() < budget.min_leaf_samples or
                                      np.unique(blocks[regions[item["leaf"]][1]]).size < budget.min_independent_units)]
            repair["local_checks"] = {}
            for path in sorted(set(leaves[sealed])):
                region = sealed & (leaves == path)
                repair["local_checks"][path] = _local_risk(
                    output[region], frozen[base][region], np.asarray(y_true)[region], blocks[region], PEAK_LIMIT)
            if uniform:
                repair["full_shift"] = review_correction(
                    frozen[base][sealed], output[sealed], np.asarray(y_true)[sealed], blocks[sealed], PEAK_LIMIT)
            if (repair["unsupported"] or repair["boundary"]["excessive"]
                    or any(not v["safe"] for v in repair["local_checks"].values())
                    or not repair.get("full_shift", {}).get("passed", True)
                    or (repair["changes"] and not all(
                        x["passed"] for x in report["freeze_review"]["station_gain"].values()))):
                report["verdict"] = "GROUP_REPAIR_FAILED"
    report.update(
        group_trials=group_log, discovery_profile_rows=len(profile),
        discovery_panel=dict(method=panel_method, available=int(discover.sum()),
                             pilot=len(sample), minimum_for_split=2*budget.min_leaf_samples,
                             additional_profile_rows=len(profile)-len(sample),
                             eligible_blocks=int(len(np.unique(blocks[discover]))),
                             pilot_blocks=int(len(np.unique(blocks[sample])))),
        discovery_coverage={col: dict(eligible_max=float(X_obs[col].to_numpy()[discover].max()),
                                      pilot_max=float(X_obs[col].to_numpy()[sample].max()),
                                      profile_max=float(X_obs[col].to_numpy()[profile].max()))
                            for col in obs_cols if col in ("rain_level", "pollutant_level",
                                "pollutant_peak", "spatial_gradient", "temporal_change")},
        task=task_id,
        variable=variable,
        rule_origin=rule_origin,
        rule_repair_attempted=repair_attempted,
        rule_error=rule_error,
        deepseek_reason=ds_reason,
        api_receipts=receipts,
    )
    return report
