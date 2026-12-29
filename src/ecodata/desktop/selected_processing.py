"""Execute each approved operation through its original scoped backend."""
from .scan import assert_current
from .service import ALGORITHMS, bundle, run_original_workbench, run_station_batch


def run(scan, tasks, folder, progress=None, *, model_id=None,api_key=None,mock=False,runtime_exclusions=()):
    from ecodata.core.recovery import session,attach
    from contextlib import nullcontext
    from ecodata.algorithms.registered_graph import recommendation_session
    from .service import prepared_graph_provider
    graph_tasks = any(task.get('autonomous_recommendation') or task.get('dual_source_gap_recovery') or
                      (api_key and task.get('route') == 'pair_processing' and task.get('recommended_graphs')
                       and task.get('action') in {'align_time', 'align_space', 'convert_units'})
                      for _, task in tasks)
    provider = prepared_graph_provider(api_key, progress) if not mock and graph_tasks else None
    variables={v for _,task in tasks for v in task.get('autonomous_variables',[]) if v}
    variables.update(task["quantity"] for _, task in tasks
                     if task.get("dual_source_gap_recovery") and task.get("quantity"))
    with session(api_key=api_key,progress=progress) as recovery, (recommendation_session(provider,variables=variables) if provider else nullcontext()):
        result=_run(scan,tasks,folder,progress,model_id=model_id,api_key=api_key,mock=mock,
                    runtime_exclusions=runtime_exclusions)
        result=attach(result,folder,recovery)
        assert_current(scan, exclude=folder)
        return result


def _run(scan, tasks, folder, progress=None, *, model_id=None,api_key=None,mock=False,runtime_exclusions=()):
    from ecodata.core.exceptions import EcoDataError
    from ecodata.core.continuation import decision,receipt
    from . import gap_search, independent_alignment, pair_processing, reference_search, station_grid

    assert_current(scan, exclude=folder)
    files, artifacts, reports, formats, outputs, notes = [], [], [], [], [], []
    grid_products = {}
    searches, failures, score_only_tasks = {}, [], set()
    native_updates=[]
    regime_options = {"regime_key": api_key} if api_key and not mock else {}
    excluded=list(runtime_exclusions)
    for index,(task_id,task) in enumerate(tasks,1):
        stage = folder/f"group-{index}"
        seeds = list(dict.fromkeys(step for recipe in task["recipes"] for step in recipe if step in ALGORITHMS))
        route = task.get("route")
        if task.get("search_after_rejection"):
            seeds = []
        if progress:
            progress(f"正在处理 {index}/{len(tasks)} · {task_id}")
        rejected=[]
        try:
            if task.get("search_after_rejection"):
                from .recipe_trials import SEARCH_CONTINUATION_ROUTES
                if route not in SEARCH_CONTINUATION_ROUTES:
                    raise ValueError("推荐失败后的搜索尚未绑定此执行路线")
            runtime_report = []
            if task.get("runtime_fields") and route not in {"windowed_grid_recipe", "indexed_table_recipe"}:
                from .release_gate import runtime_selection
                steps = [step for recipe in task["recipes"] for step in recipe]
                target = (task.get("target_unit") if route == "structure_conversion" and
                          all("units.harmonize" in recipe for recipe in task["recipes"]) else None)
                contract=dict(task=task_id,execution_fields=task["runtime_fields"],steps=steps,
                              segmented_table_target=target)
                _,runtime_report,rejected,_=runtime_selection(scan,[contract],folder)
                if rejected:
                    raise ValueError(rejected[0]['reason'])
            # None permits offline evaluation. False explicitly disables grouping.
            task_regime_options = ({"regime_key": False} if task.get("enable_dynamic_regime") is False
                                   else regime_options)
            if route == "field_workflow":
                from .field_workflows import selected_result
                from .service import prepared_graph_provider
                field_provider = prepared_graph_provider(api_key, progress) if api_key and not mock else None
                result = selected_result(scan, task["workflow"], provider=field_provider, progress=progress)
            elif route == "station_grid":
                result = station_grid.run(scan,task_id,task,stage,model_id,progress, **task_regime_options)
            elif route == "windowed_grid_recipe":
                from .windowed_grid_recipe import run as run_grid_recipe
                grids = set(map(tuple, task['fields']))
                station_tasks = [other for _, other in tasks
                                 if other.get('route') == 'station_grid' and other.get('action') == 'fusion'
                                 and (other['grid_index'], other['grid_name']) in grids and other['quantity'] == task['quantity']]
                result = run_grid_recipe(scan, task_id, dict(task, validation_station_tasks=station_tasks),
                                         stage, model_id, progress, **task_regime_options)
            elif route == "indexed_table_recipe":
                from .indexed_table_recipe import run as run_table_recipe
                result = run_table_recipe(scan, task_id, task, stage, model_id, progress, **task_regime_options)
            elif route == "structure_conversion":
                result = pair_processing.run_conversion(scan,task_id,task,stage,model_id,progress)
            elif route == "statistical_preprocessing":
                from .statistical_preprocessing import run as run_statistics
                result=run_statistics(scan,task_id,task,stage,model_id,progress)
            elif route == "cross_variable_alignment":
                result = pair_processing.run_cross_variable(scan,task_id,task,stage,model_id,progress)
            elif route == "pair_processing":
                result = pair_processing.run(scan,task_id,task,stage,model_id,progress)
            elif route == "observation_gap_search":
                result = gap_search.run(scan,task_id,task,stage,model_id,progress)
            elif route in {"independent_grid_search","independent_alignment","native_reference_search"}:
                backend = reference_search if route == "native_reference_search" else independent_alignment
                result = backend.run(scan,[(task_id,dict(task,seeds=seeds))],stage,progress,model_id=model_id)
            elif task.get("action") == "fusion" and "state" in task:
                result = run_station_batch([(task_id,task["state"],seeds)],stage,model_id,progress)
            else:
                raise ValueError("该任务未绑定可执行入口")
        except Exception as exc:
            from .issues import exception
            assert_current(scan, exclude=folder)
            excluded.extend(rejected or [dict(task_ids=[task_id],execution_fields=task.get('runtime_fields',()),
                                              reason=str(exc))])
            failures.append(dict(task=task_id,reason=str(exc),issues=exception(exc),
                                 **({"workflow_trials": exc.workflow_trials} if getattr(exc, "workflow_trials", None) else {})))
            continue
        if result.get("score_only"):
            score_only_tasks.add(task_id)
            summary = result["station_score_coverage"]
            failures.append(dict(task=task_id, stage="station_products",
                                 reason=f"已记录 {summary['scored']}/{summary['total']} 个站点的背景评分，本次未产出可交付的融合产品。详见逐站评分表。"))
        elif task.get("target_format"):
            from .format_export import convert_result_outputs
            try:
                result = convert_result_outputs(result, task["target_format"], task.get("quantity"))
                if route == "field_workflow" and result["target_format"] != task["target_format"]:
                    raise ValueError("未能生成已选算法链要求的目标格式")
            except (EcoDataError, ValueError, TypeError, OSError, KeyError) as fmt_exc:
                if route == "field_workflow":
                    failures.append(dict(task=task_id, stage="target_format", reason=str(fmt_exc),
                                         numerical_report=result["original_report"]))
                    continue
                # Preserve the validated native product instead of aborting the run batch.
                result = dict(result)
                local_meta = dict(result.get("local", {}))
                local_meta["reason"] = f"{local_meta.get('reason', '')} 目标格式 {task['target_format']} 转换跳过（保留原格式）：{fmt_exc}".strip()
                result["local"] = local_meta
                notes.append(f"{task_id} 格式转换回退原格式：{fmt_exc}")
        formats.extend(result["source_formats"])
        native_updates.extend(result.get('native_updates',[]))
        outputs.append(result["target_format"])
        notes.append(result["local"]["reason"])
        prefix = f"group-{index}-"
        report = result["original_report"]
        if isinstance(report, list):
            from .gap_comparison import rename_default_file

            report = rename_default_file(report, lambda name: prefix + name)
        if isinstance(report, list) and result.get("station_score_coverage"):
            report = [dict(item, station_score_coverage=dict(item["station_score_coverage"],
                          score_file=prefix + item["station_score_coverage"]["score_file"]))
                      if isinstance(item, dict) and "station_score_coverage" in item else item for item in report]
        reports.append(dict(task=task_id,backend=route or "station_search",report=report,
                            input_runtime_checks=runtime_report))
        for key, value in (result.get("grid_searches") or result.get("batch_searches") or {}).items():
            searches[key] = dict(value,backend=route or "station_search")
        from .gap_comparison import prefix_delivery_files
        files.extend(prefix_delivery_files(result["files"], prefix))
        if "grid_product" in result:
            product = result["grid_product"]
            grid_products[prefix + product.name] = product
        artifacts.extend(dict(row,name=prefix+row["name"]) for row in result["local"]["artifacts"])
    research = None
    research_tasks = scan.get("research_tasks",{}).get(model_id,[])
    only_field_workflows = bool(tasks) and all(task.get("route") == "field_workflow" for _, task in tasks)
    manual_only = only_field_workflows and all(task_id.startswith("manual:") for task_id, _ in tasks)
    research_completed = []
    if research_tasks and not manual_only:
        from .research_dispatch import run as run_research
        try:
            research = run_research(scan,research_tasks,folder/"research",progress,api_key=api_key,mock=mock)
        except (EcoDataError,ValueError,OSError,RuntimeError,KeyError) as exc:
            failures.append(dict(task='研究附加步骤',reason=str(exc)))
        else:
            for record in research.get("research_records", ()):
                task_name = f"科研任务 {record['task']} · {record['label']}"
                if record["status"] in {"BLOCKED", "FAILED"}:
                    failures.append(dict(task=task_name, reason=record["reason"]))
                elif record["status"] in {"PASS", "PARTIAL"} or record.get("readback"):
                    research_completed.append(task_name)
    original = None
    native = scan.get("native_model_probes",{}).get(model_id,{})
    if native.get("status")=="declared" and not only_field_workflows:
        try:
            if progress:
                progress("正在执行已声明的原版模型组件")
            original = run_original_workbench(scan,model_id,folder/"declared-component",progress,
                                              declared_only=True,**({'runtime_exclusions':excluded} if excluded else {}))
            if not original.get('original_archive'):
                raise ValueError(original['local']['reason'])
        except (EcoDataError, ValueError, OSError, RuntimeError, KeyError) as exc:
            original=None
            failures.append(dict(task="原版模型组件",reason=str(exc)))
        else:
            formats.extend(original["source_formats"])
            reports.append(dict(task="原版模型组件",report=original["manifest"]))
            if not files:
                original["failed_tasks"] = failures
                prior=original.get('manifest',{}).get('continuation',{})
                original['continuation']=receipt([*prior.get('decisions',[]),
                    *[decision('operation',f['task'],f['reason']) for f in failures]],
                    [*prior.get('completed_steps',[]),'原版模型组件',*research_completed])
                if research:
                    original["research_archive"] = research["original_archive"]
                    original["research_records"] = research["research_records"]
                return original
    assert_current(scan, exclude=folder)
    if not files and research:
        research["failed_tasks"] = failures
        research['continuation']=receipt([decision('operation',f['task'],f['reason']) for f in failures], research_completed)
        return research
    continuation=receipt([decision('operation',f['task'],f['reason']) for f in failures],
        [r['task'] for r in reports if r['task'] not in score_only_tasks] + research_completed)
    if not files and not failures:
        continuation=receipt([decision('operation','processing','未找到满足契约的可执行步骤；未制造数据产品')])
    notes.extend(f"{item['task']} 处理失败：{item['reason']}" for item in failures)
    result = dict(mode="selected_operations",files=files,grid_searches=searches,search=None,
        source_formats=list(dict.fromkeys(formats)),target_format=" / ".join(dict.fromkeys(outputs)),
        original_report=reports,failed_tasks=failures,continuation=continuation,
        processing_completed=bool(files) and bool(continuation.get("completed_steps")),local=dict(artifacts=artifacts,native_ready=False,
            reason=" ".join(dict.fromkeys(notes)),
            model_input=dict(whole_model_missing=notes if model_id and model_id!='data_only' else [])))
    if grid_products:
        result["grid_products"] = grid_products
    import json
    for rpt in reports:
        raw_rep = rpt.get("report")
        if isinstance(raw_rep, list):
            for entry in raw_rep:
                if isinstance(entry, dict) and isinstance(entry.get("group_review"), dict) and entry["group_review"].get("three_way_confirmation"):
                    review = entry["group_review"]
                    if review.get("reference_basis") == "reduced_scale_grid_proxy":
                        # Names are final only after conversion and task prefixes.
                        review = dict(review, group_product=entry.get("group_product"),
                                      default_product=entry.get("default_product"))
                    result["dynamic_regime_report"] = review
                    break
        if "dynamic_regime_report" in result:
            break
    if "dynamic_regime_report" not in result:
        for name, raw_bytes in files:
            if name.endswith("-group-review.json"):
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, dict) and parsed.get("three_way_confirmation"):
                        result["dynamic_regime_report"] = parsed
                        break
                except Exception:
                    pass
    if original:
        result["component_archive"] = original["original_archive"]
        result["archive_members"] = original["archive_members"]
    if research:
        result["research_archive"] = research["original_archive"]
        result["research_records"] = research["research_records"]
    if native_updates and model_id and model_id!='data_only':
        from ecodata.interface.engineering_upload import LocalUpload
        from ecodata.models.engineering.native import prepare_indexed_products
        root=scan['path']
        uploads=[LocalUpload(path.relative_to(root).as_posix() if root.is_dir() else path.name,path)
                 for path,*_ in scan['signature']]
        try:
            native=prepare_indexed_products(uploads,model_id,folder/'native_products',native_updates,progress)
        except (EcoDataError,ValueError,OSError,RuntimeError,KeyError) as exc:
            failures.append(dict(task='原生产品写回',reason=str(exc)))
        else:
            if len(native)==1:
                result.update(component_archive=native[0]['archive'],archive=native[0]['archive'],
                    manifest=native[0]['manifest'],final_check_folder=native[0]['final_check_folder'])
            elif native:
                import zipfile
                combined=folder/'native_projects.zip'
                with zipfile.ZipFile(combined,'w',zipfile.ZIP_STORED) as archive:
                    for i,item in enumerate(native):archive.write(item['archive'],f'project_{i}.zip')
                result['component_archive']=str(combined)
                result['native_projects']=[item['manifest'] for item in native]
        result['continuation']=receipt([*continuation.get('decisions',[]),
            *[decision('operation',f['task'],f['reason']) for f in failures if f['task']=='原生产品写回']],
            [*continuation.get('completed_steps',[]),*(['原生写回与回读'] if result.get('component_archive') else [])])
    bundle(result)
    return result
