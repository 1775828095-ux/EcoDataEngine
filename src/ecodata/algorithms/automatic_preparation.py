"""Upload + reviewed model contract -> existing public numerical processing."""
from pathlib import Path
import json


def prepare_uploads(uploads, model_id, folder, progress=None, *, task=None, request_builder=None, admission=None):
    from ecodata.core.recovery import session,attach,failed
    with session(progress=progress) as recovery:
        try:result=_prepare_with_context(uploads,model_id,folder,progress,task=task,request_builder=request_builder,admission=admission)
        except Exception as exc:
            failed(exc,folder,recovery);raise
        return attach(result,folder,recovery)


def _prepare_with_context(uploads, model_id, folder, progress=None, *, task=None, request_builder=None,admission=None):
    """Shared input roles apply to page, toolkit and research callers alike."""
    from ecodata.models.source_catalog import partition_uploads
    import hashlib,zipfile
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    from ecodata.models.input_context import augment
    uploads,saved_context=augment(uploads,model_id,progress)
    active,roles=partition_uploads(uploads,folder)
    from ecodata.models.archive_inputs import normalized_archive_scope
    from ecodata.algorithms.uploaded_resources import resource_scope
    keep=[]
    with normalized_archive_scope(active,folder,keep=keep,progress=progress) as (active,intake,cleanup):
        with resource_scope(active) as (sources, resource_bindings):
            try:
                if not sources and resource_bindings:
                    raise ValueError("已上传算法资源，但缺少对应的主数据文件")
                result=_prepare_uploads(sources,model_id,folder,progress,task=task,request_builder=request_builder,
                                        **({'admission':admission} if admission is not None else {}))
            finally:
                if resource_bindings:
                    (folder/'uploaded_algorithm_resources.json').write_text(
                        json.dumps(resource_bindings,ensure_ascii=False,indent=2),encoding='utf8')
        if saved_context:
            result['manifest']['saved_input_context']=saved_context
            with zipfile.ZipFile(result['archive'],'a',zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('_ecodata/saved_input_context.json',json.dumps(saved_context,ensure_ascii=False,indent=2))
        if intake:
            result['archive_intake']=intake
        if roles['references']:
            raw=json.dumps(roles,ensure_ascii=False,indent=2).encode('utf8')
            name='_ecodata/input_roles_'+hashlib.sha256(raw).hexdigest()[:16]+'.json'
            with zipfile.ZipFile(result['archive'],'a',zipfile.ZIP_DEFLATED) as archive:
                if name in archive.namelist():raise ValueError('输入角色核验路径冲突，未覆盖已有产物')
                archive.writestr(name,raw)
            result['input_roles']=roles
        keep.append(result['archive'])
    result['temporary_cleanup']=cleanup
    result['manifest']['temporary_cleanup']=cleanup
    with zipfile.ZipFile(result['archive'],'a',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('_ecodata/temporary_cleanup.json',json.dumps(cleanup,ensure_ascii=False,indent=2))
        if intake:archive.writestr('_ecodata/archive_intake.json',json.dumps(intake,ensure_ascii=False,indent=2))
        if resource_bindings:
            result['uploaded_algorithm_resources']=resource_bindings
            result['manifest']['uploaded_algorithm_resources']=resource_bindings
            archive.writestr('_ecodata/uploaded_algorithm_resources.json',
                             json.dumps(resource_bindings,ensure_ascii=False,indent=2))
    from ecodata.models.final_check import attach_final_check
    if progress:progress('最终检查：核对原生格式、工程引用与版本，调用已登记程序进行有界试读')
    final=attach_final_check(result,model_id,folder/'final_check')
    if progress:progress('最终检查已记录；格式 '+final['format']['status']+'，工程 '+final['project']['status']+'，模型试读 '+final['native']['status'])
    return result


def _prepare_uploads(uploads, model_id, folder, progress=None, *, task=None, request_builder=None,admission=None):
    # Lazy scientific imports keep the input screen responsive.
    import numpy as np
    from ecodata.recognition import recognise_file
    from ecodata.interface.engineering_upload import scan_model_uploads
    from ecodata.models.scientific_schema import match_fields,scoped_spatial_input
    from ecodata.core.recovery import coordinate_conflicts,coordinate_value
    from ecodata.engines.units import UnitEngine
    from ecodata.evaluation.quality_gates import RawInputQualityGate, ResultQualityGate
    from ecodata.models.conversion_bridge import finish_preparation
    from ecodata.models.converter_contract import preparation_table, coordinate_references

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if admission is not None:
        # Unscoped legacy dispatchers can rediscover a rejected field. Only
        # readers which verify the actual executing dependencies are eligible.
        from ecodata.models.engineering.preparation import prepare_engineering_inputs
        from ecodata.models.component_service import prepare_components
        if task is None and admission['accepted']:
            prepared=prepare_engineering_inputs(uploads,model_id,folder,progress,request_builder=request_builder,admission=admission)
            if prepared is not None:return prepared
        component=prepare_components(uploads,model_id,folder,progress=progress,task=task,admission=admission)
        if component is not None:return component
        raise ValueError('未找到与未通过复检的资料相互独立、且已绑定的工程端口或原生组件')
    from ecodata.models.selective_resources import current_index
    bound_schedule=False
    if task is None and model_id=='camx' and current_index(uploads) is None:
        from ecodata.models.project_binding import bind_project
        binding=bind_project(uploads,model_id)
        bound_schedule=bool(binding and (binding.get('runs') or sum(b['parameter']=='met2d_grid' for b in binding['bindings'])>1))
    if task is None and (current_index(uploads) is not None or bound_schedule):
        from ecodata.models.project_binding import prepare_project_binding
        bound=prepare_project_binding(uploads,model_id,folder,progress)
        if bound is not None:return bound
    from ecodata.models.converter_contract import load_converter
    converter = load_converter(model_id)
    from ecodata.models.archive_preflight import inspect_upload_archives
    archive_probe = inspect_upload_archives(uploads,converter,folder,native_required=False)
    if model_id=='wrf':
        from ecodata.models.wrfda_inputs import prepare_wrfda_inputs
        wrfda=prepare_wrfda_inputs(uploads,folder,progress=progress)
        if wrfda is not None:return wrfda
    if task is None:
        from ecodata.models.engineering.preparation import prepare_engineering_inputs
        prepared = prepare_engineering_inputs(uploads, model_id, folder, progress=progress, request_builder=request_builder)
        if prepared is not None:
            return prepared
    from ecodata.models.component_service import prepare_components
    component = prepare_components(uploads, model_id, folder, progress=progress, task=task)
    if component is not None:
        return component
    from ecodata.models.task_dispatch import dispatch_preparation
    dispatched = dispatch_preparation(uploads, model_id, folder, progress=progress, task=task, request_builder=request_builder)
    if dispatched is not None:
        return dispatched
    from ecodata.models.swat_editor_project import prepare_editor_project
    edited = prepare_editor_project(uploads, model_id, folder, progress=progress)
    if edited is not None:
        return edited
    # A collection of inner project ZIPs is not the project they contain. Do
    # not let a legacy converter substitute a machine-local default case.
    for archive in archive_probe['archives']:
        members = [m['file'].lower() for m in archive['members']]
        if any(n.endswith('.zip') for n in members) and all(
                n.endswith(('.zip', '.csv', '.txt', '.md', '.json')) for n in members):
            raise ValueError('尚未展开嵌套工程ZIP：请分别上传内层工程ZIP及其观测文件；'
                             '不会使用本机默认工程替代。来源：'+str(archive['file']))
    # Native-format claims still require native checks; data-only tasks above
    # cannot execute unknown scripts or claim a complete native engineering run.
    from ecodata.models.project_inventory import prepare_project_inventory
    # The old converter probe rejects all C-shell syntax. The public bounded
    # binder validates supported declarations before that legacy fallback.
    if model_id=='cmaq':
        from ecodata.models.project_binding import prepare_project_binding
        bound=prepare_project_binding(uploads,model_id,folder,progress=progress)
        if bound is not None:return bound
    try:
        inspect_upload_archives(uploads,converter,folder,native_required=True)
    except ValueError:
        # A read-only dependency report is allowed even when native delivery
        # cannot be certified. It never becomes CONVERTED/native_ready.
        inspected = prepare_project_inventory(uploads, model_id, folder)
        if inspected is not None:
            return inspected
        raise
    from ecodata.models.project_binding import prepare_project_binding
    bound = prepare_project_binding(uploads, model_id, folder, progress=progress)
    if bound is not None:
        return bound
    prepare_bundle = getattr(converter, 'prepare_uploads', None)
    if prepare_bundle:
        prepared = prepare_bundle(uploads, folder, progress=progress)
        if prepared is not None:
            return prepared
    inspected = prepare_project_inventory(uploads, model_id, folder)
    if inspected is not None:
        return inspected
    from ecodata.algorithms.profile_matching import model_table
    from ecodata.algorithms.platform_search import SearchInput, process_current_input
    table = preparation_table(model_id, model_table(model_id))
    contract = table.get("converter_contract")
    scan = scan_model_uploads(uploads, include_all=True)
    if scan.ignored:
        raise ValueError('存在无法读取或不安全的上传资料，未跳过：'+'；'.join(i['file']+'：'+i['reason'] for i in scan.ignored))
    if not scan.files:
        raise ValueError("未找到可读取的数据，请上传 NetCDF、GeoTIFF、CSV 等数据文件或数据 ZIP。")
    from ecodata.models.source_catalog import build_catalog, write_catalog, single_source_action
    catalog=build_catalog(scan.files,model_id,converter)
    write_catalog(folder,catalog)
    from ecodata.core.continuation import decision
    from ecodata.core.exceptions import EcoDataError
    dispositions=[]
    critical=[i for i in catalog['issues'] if i.get('code') not in {'UNASSIGNED_RESOURCE','FIELD_GRID_MAPPING'}]
    if critical:
        raise ValueError('资料识别发现缺项：'+'；'.join(i['file']+'：'+i['message'] for i in critical))
    for issue in catalog['issues']:
        if issue.get('code')=='FIELD_GRID_MAPPING':
            dispositions.append(decision('空间定位',issue['file']+' / '+issue['field'],issue['message']))
        else:dispositions.append(decision('文件匹配',issue['file'],issue['message'],required=False))
    source_roles={r['file']:r['role'] for r in catalog['files']}
    if any(role=='engineering_configuration' for role in source_roles.values()):
        # Recognising a project is not permission to substitute the configured
        # watershed/grid. Until a writer supports uploaded-project binding,
        # accept only an exact copy of its existing, pinned dependency.
        import hashlib
        supplied={hashlib.sha256(u.getvalue()).hexdigest() for u in uploads}
        supplied.update(r['sha256'] for r in catalog['files'])
        pinned={d.get('sha256') for d in (contract or {}).get('dependencies',[]) if d.get('name')=='engineering'}-{None}
        if not supplied.intersection(pinned):
            raise ValueError('已识别用户上传的工程，但它不是当前转换器绑定的工程；该写出器尚未支持自动绑定此工程。不会换用其他流域或网格。详见source_catalog.json。')
    groups, inventory = {}, []
    if progress:
        progress("识别变量、单位、时间与空间关系")
    for filename, content in scan.files:
        if source_roles[filename]!='data_candidate':
            inventory.append(dict(filename=filename,role=source_roles[filename],processing='保留工程/参考资料证据，不作为独立融合来源'))
            continue
        try:
            ds, info = recognise_file(filename, content)
            ds = coordinate_references(ds, contract)
        except (ValueError,EcoDataError) as exc:
            dispositions.append(decision('读取与坐标识别',filename,str(exc)))
            inventory.append(dict(filename=filename,source_sha256=__import__("hashlib").sha256(content).hexdigest(),
                                  processing='该来源未用于计算',reason=str(exc)))
            continue
        inventory.append(dict(filename=filename, source_sha256=__import__("hashlib").sha256(content).hexdigest(), descriptor=info.as_dict()))
        role_mappings = []
        match_reports = []
        for role in table['roles']:
            if role['record_only']:
                continue
            mapping, reports = match_fields(ds, role['fields'])
            role_mappings.append((role, mapping))
            match_reports.extend(dict(role=role['role'], **r) for r in reports)
        inventory[-1]['field_matching'] = match_reports
        (folder/'field_matching.json').write_text(json.dumps(inventory, ensure_ascii=False,
            indent=2, default=str), encoding='utf8')
        for report in match_reports:
            for candidate in report['rejected']:
                dispositions.append(decision('单位匹配',filename+' / '+candidate['source'],
                    '单位不兼容：'+candidate['reason'],evidence=[candidate]))
            if report['status']=='AMBIGUOUS':
                dispositions.append(decision('字段匹配',filename+' / '+report['target'],
                    '存在多个同义字段，未猜选',evidence=report['candidates']))
        matched = False
        for name in info.variables:
            if name not in ds.data_vars or ds[name].dtype.kind not in "iuf":
                continue
            choices = []
            for role, mapping in role_mappings:
                for field in role["fields"]:
                    if mapping.get(field['name']) == name:
                        choices.append((role, field))
            if not choices:
                continue
            declared = ds.attrs.get("model_role")
            if declared:
                choices = [(r, f) for r, f in choices if r["role"] == declared]
            if len(choices) != 1:
                dispositions.append(decision('用途匹配',filename+' / '+name,'数据与模型用途无法唯一绑定，请注明 model_role'))
                continue
            role, field = choices[0]
            if field.get("data_type", "continuous") != "continuous":
                dispositions.append(decision('字段准备',filename+' / '+name,'当前重建路径需要连续变量；分类字段保留原状'))
                continue
            spatial_gate=not contract or contract.get("spatial_gate",True)
            conflicts=[k for k in coordinate_conflicts(ds,name) if k!='crs' or spatial_gate]
            if conflicts:
                dispositions.append(decision('坐标或时间定义',filename+' / '+name,'字段绑定存在冲突或无法核验：'+'、'.join(conflicts)))
                continue
            field_crs=coordinate_value(ds,name,'crs') if spatial_gate else None
            selected = (scoped_spatial_input(ds,name,field_only=True) if spatial_gate else ds).copy(deep=False)
            from ecodata.recognition import inspect_dataset
            axes=inspect_dataset(filename,selected) if spatial_gate else info
            if spatial_gate and (not field_crs or axes.x_coordinate not in selected or axes.y_coordinate not in selected):
                missing = []
                if not field_crs:
                    missing.append("坐标系未声明，不能仅凭经纬度猜测")
                if axes.x_coordinate not in selected or axes.y_coordinate not in selected:
                    location = info.location_metadata or {}
                    if location.get("complete"):
                        missing.append("已读取资料属性中的经纬度，但未明确这些位置适用于哪些数据；不能自动套用到所有变量")
                    else:
                        missing.append("缺少可确定的数据坐标")
                dispositions.append(decision('空间定位',filename+' / '+name,'；'.join(missing)))
                continue
            converted = UnitEngine().convert(ds[name], field["unit"])
            selected[name] = converted
            # Preserve time bounds and source evidence, never manufacture them.
            if name != field["name"]:
                selected = selected.rename({name: field["name"]})
            key = (role["role"], field["name"])
            groups.setdefault(key, []).append((filename, selected, field))
            matched = True
        if not matched:
            dispositions.append(decision('文件匹配',filename,'未找到可用的模型字段绑定，保留来源记录',required=False))
    if not groups:
        raise ValueError("数据中未识别到绑定转换场景的输入变量。需要：" + "、".join(f["name"] for r in table["roles"] for f in r["fields"])
                         +'；'+'；'.join(d['target']+' '+d['reason'] for d in dispositions))
    conversion_blockers=[]
    if contract:
        from ecodata.models.preparation_bridge import inventory_report
        plan=inventory_report(model_id,groups)
        (folder/'automatic_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        conversion_blockers=plan['missing']
    products, tasks = [], []
    def prepare_field(index,role,variable,sources):
        task_folder = folder / f"field-{index + 1}"
        task_folder.mkdir()
        field = sources[0][2]
        # Stable source order; no primary choice depends on browser upload order.
        sources.sort(key=lambda s: (str(s[1].attrs.get("source_id", "")), s[0]))
        request = dict(task="multisource" if len(sources) > 1 else "spatial",
                       variable=variable, unit=field["unit"], semantic_type="continuous",
                       model_profile=dict(id=model_id, role=role, field=variable),
                       soft_guidance=False, mutation_control="random", allow_training=True)
        if len(sources) > 1:
            request["processing_goal"] = "spatial_fusion"
        if contract:
            from ecodata.models.preparation_bridge import build_request, source_report
            request, target = build_request(model_id, role, variable, len(sources))
            report = source_report([(name, ds) for name,ds,_ in sources], variable, target)
            (task_folder/'automatic_plan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf8')
        search_inputs = []
        for source_index, (filename, ds, _) in enumerate(sources):
            local = task_folder / f"source-{source_index + 1}.nc"
            checks = RawInputQualityGate().validate(ds, variable=variable, requires_spatial=not contract or contract.get("spatial_gate", True), expected_unit=field["unit"])
            if not checks["passed"]:
                raise ValueError(f"{filename} 未通过输入质量检查：" + "; ".join(c["message"] for c in checks["checks"] if c["status"] == "BLOCK"))
            ds.to_netcdf(local, engine="h5netcdf")
            search_inputs.append(SearchInput(local.name, "primary" if source_index == 0 else "background", local.read_bytes()))
        if progress:
            progress(f"自动处理 {variable} · 检查质量并搜索可执行组合")
        single = sources[0][1]
        from ecodata.models.alignment_bridge import can_keep_unchanged
        action=single_source_action(single,variable,request,contract) if len(sources)==1 else dict(status='ALIGN_AND_SEARCH',algorithm_search_executed=False)
        if action['status']=='PRESERVE_SINGLE_SOURCE':
            # Complete inputs need no invented fusion or degradation.
            product = task_folder / "product.nc"
            single.to_netcdf(product, engine="h5netcdf")
            result = dict(status="UNCHANGED_COMPLETE_INPUT", product=str(product),
                          reason="单源数据完整，保留观测及原有分辨率", test_used_for_selection=False)
            result["quality"] = checks
            output_checks = ResultQualityGate().validate(single, single, variable=variable, expected_output_unit=field["unit"])
            if not output_checks["passed"]:
                raise ValueError(f"{variable} 未通过输出质量检查")
            result["output_quality"] = output_checks
        else:
            if contract and not contract.get("spatial_gate", True):
                raise ValueError("原生索引网格/专用坐标的多源或缺失重建需要明确的空间处理契约；不会把行列编号当物理距离融合。")
            from ecodata.models.alignment_bridge import align_inputs
            search_inputs, alignment = align_inputs(search_inputs, request, task_folder/'alignment')
            request=dict(request,observation_crs=alignment['observation_crs'])
            if request_builder is not None:
                request = request_builder(request)
            result = process_current_input(search_inputs, request, task_folder / "search", progress=progress)
            result['alignment']=alignment
            action['algorithm_search_executed']=bool(result.get('counts',{}).get('evaluated',0))
            if not result.get("product"):
                raise ValueError(f"{variable} 暂未生成合格结果：{result.get('reason', result.get('status'))}")
        products.append(Path(result["product"]))
        result['source_decision']=action
        tasks.append(dict(role=role, field=variable, unit=field["unit"], result=result))
    for index, ((role, variable), sources) in enumerate(groups.items()):
        try:
            prepare_field(index,role,variable,sources)
        except (ValueError,EcoDataError) as exc:
            dispositions.append(decision('数值处理',role+' / '+variable,str(exc)))
            if progress:progress(variable+' 暂不能处理；继续其他字段。'+str(exc))
    if not products:
        raise ValueError('；'.join(d['target']+' '+d['reason'] for d in dispositions))
    receipt = dict(inventory=inventory, source_catalog=catalog, tasks=tasks, ignored=scan.ignored,
                   duplicates=scan.duplicates, full_model_ready=False,step_decisions=dispositions,
                   conversion_blockers=conversion_blockers,
                   scope="已识别字段的数据准备；完整工程依赖及原生格式由转换器校验")
    receipt['fusion_decision']=dict(
        status='PRESERVE_SINGLE_SOURCE' if all(t['result']['source_decision']['status']=='PRESERVE_SINGLE_SOURCE' for t in tasks) else 'PLATFORM_ENGINE_RETURNED',
        algorithm_search_executed=any(t['result']['source_decision'].get('algorithm_search_executed') for t in tasks))
    (folder / "preparation.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if progress:
        progress("数据处理完成，检查模型格式转化模块")
    return finish_preparation(folder, model_id, products, receipt)
