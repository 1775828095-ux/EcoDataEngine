"""One numerical Registry entry for workflows attached to a desktop task."""
from contextlib import ExitStack
from dataclasses import replace
from copy import deepcopy

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import failure_feedback, graph_signature
from ecodata.core.exceptions import EcoDataError
from .scan import assert_current
from .workflow_inputs import bind_workflow_inputs
from .workflow_authority import public_permission, resolve_model_preprocessing
from .workflow_resources import WORKFLOW_RESOURCE_ROLES
from . import workflow_sampling as sampling

TRIAL_ERRORS = (EcoDataError, ValueError, TypeError, KeyError, IndexError, ImportError, OSError, RuntimeError)
_NO_NEW_INFORMATION = {"no_new_information", "no_op"}


def _retains_steps(original, revised):
    """Original nodes may acquire intermediates, but their dependencies remain."""
    original_ops = {n["id"]: n["algorithm"] for n in original["nodes"]}
    ancestors, ops = {}, {}
    for node in revised["nodes"]:
        lineage = set(node["parents"])
        for parent in node["parents"]:
            lineage.update(ancestors.get(parent, ()))
        ancestors[node["id"]] = lineage
        ops[node["id"]] = node["algorithm"]
    return (all(ops.get(key) == algorithm for key, algorithm in original_ops.items())
            and all(set(node["parents"]) <= ancestors[node["id"]] for node in original["nodes"])
            and (original["output"] == revised["output"] or original["output"] in ancestors.get(revised["output"], ())))


def _check_target(field, requirements):
    """Match the requested product, including unit scale and every visible time interval."""
    from ecodata.engines.units import UnitEngine
    if unit := requirements.get("unit"):
        actual = field.attrs.get("units")
        if not actual or UnitEngine().affine(actual, unit) != (1, 0):
            raise ValueError(f"Output unit {actual!r} does not match requested unit {unit!r}")
    if frequency := requirements.get("frequency"):
        import pandas as pd
        if "time" not in field.dims or "time" not in field.coords or field.sizes["time"] < 2:
            raise ValueError("At least two time labels are needed to verify the requested output cadence")
        labels = field.indexes["time"]
        if isinstance(labels, pd.DatetimeIndex):
            expected = pd.date_range(labels[0], periods=len(labels), freq=frequency)
        elif getattr(labels, "calendar", None):
            import xarray as xr
            expected = xr.date_range(labels[0], periods=len(labels), freq=frequency,
                                     calendar=labels.calendar, use_cftime=True)
        else:
            raise ValueError("Verifying output cadence requires a decoded calendar axis")
        if not expected.equals(labels):
            raise ValueError(f"Output time labels do not match the requested frequency {frequency!r}")


def execute(scan, row, *, full=False, registry=None, plan=None, window=None, frozen_graph=None):
    from .pair_processing import artifact
    import numpy as np

    registry = registry or platform_registry()
    task_parameters = resolve_model_preprocessing(scan, row)
    if (row.get("field_workflow") and len(row["graph"]["nodes"]) == 1
            and registry.get(row["graph"]["nodes"][0]["algorithm"]).spec.input_contract.get(
                "training_resource_profile") == "prior_labeled_grid_cells"):
        task_parameters["grid_gap_recovery"] = True
    phase = "acceptance" if plan and plan.lock and window == plan.lock.window else "full" if full else "development"
    with ExitStack() as stack:
        context, graph, bindings = bind_workflow_inputs(
            scan, row["field_bindings"], frozen_graph or row["graph"], stack, full=full,
            resources=row.get("resource_bindings"), variable=row.get("scope", {}).get("variable"), registry=registry,
            task_parameters=task_parameters, task_id=row.get("task"),
            sample_window=window, sample_phase=phase if window else None)
        # The approved physical output unit also governs the registered quality gate.
        # Never suppress the unit gate or infer it from a result.
        if expected_unit := row.get("output_requirements", {}).get("unit"):
            context = replace(context, model_constraints=dict(context.model_constraints, output_unit=expected_unit))
        result = UnifiedAlgorithmPipeline(registry).run_graph(context, graph, auto_bridge=frozen_graph is None,
                                                               prebridged=frozen_graph is not None,
                                                               allow_method_replanning=False)
        product = result.data.dataset
        values = product[context.variable]
        if values.dtype.kind not in "iuf" or not bool(np.isfinite(values).any()):
            raise ValueError("算法链没有产出有效数值")
        mapping = {item["execution_source"]: item["public_source"] for item in bindings}
        resolved = deepcopy(result.report["graph"])
        for node in resolved["nodes"]:
            node["parents"] = [mapping.get(parent, parent) for parent in node["parents"]]
        resolved["output"] = mapping.get(resolved["output"], resolved["output"])
        if not _retains_steps(row["graph"], resolved):
            raise ValueError("执行结果丢失了原算法图的步骤或依赖")
        if frozen_graph and graph_signature(resolved) != graph_signature(frozen_graph):
            raise ValueError("冻结后不得更换正式验收算法或连接")
        if result.report["connection"]["status"] != "QUALITY_ACCEPTED":
            raise ValueError("Registered workflow output did not pass the numerical quality checks")
        requirements = row.get("output_requirements", {})
        _check_target(product[context.variable], requirements)
        formal = sampling.score(scan, row, plan.lock, product,
                                resources=result.report.get("resource_preparation")) if phase == "acceptance" else None
        name = "field-workflow.nc" if full else "field-workflow-acceptance.nc" if formal else "field-workflow-sample.nc"
        file, meta = artifact(product, name, context.variable)
        report = dict(scope="selected_fields" if full else "locked_acceptance" if formal else "development_sample",
                      quality=result.report["connection"]["status"], bindings=bindings, output_requirements_checked=requirements,
                      requested_graph=row["graph"], executed_graph=result.report["graph"], public_executed_graph=resolved,
                      resource_bindings=dict(row.get("resource_bindings", {})),
                      automatic_connections=deepcopy(row.get("automatic_connections", [])),
                      resources=result.report.get("resource_preparation", {}), connection=result.report["connection"],
                      trace=result.report["trace"], output_variable=context.variable,
                      output_unit=product[context.variable].attrs.get("units"), output_sizes=dict(product[context.variable].sizes),
                      output_read_back=True)
        if plan is not None:
            report["sample_preparation"] = dict(requirements=plan.requirements["backward"], status="locked" if plan.lock else "native_trial_only",
                                                 reason=plan.reason, window=window.receipt() if window else None,
                                                 acceptance=plan.lock.receipt() if plan.lock else None)
        if formal is not None:
            report["acceptance_score"] = formal
    return file, meta, report


def _validated_run(scan, row, registry, provider, progress, trials, *, selected=False):
    from .recommendations import field_workflow_option, shared_algorithm_catalogue
    original = deepcopy(row["graph"])
    fixed_params = {node["id"]: node["parameters"] for node in original["nodes"]}
    fixed_resources = dict(row.get("resource_bindings", {}))
    seen = set()
    lock_key = (row["task"], row["scope"]["variable"])
    locks = scan.setdefault("_workflow_sample_locks", {})
    for attempt in range(4):
        graph = row["graph"]
        key = (graph_signature(graph), tuple(sorted(row.get("resource_bindings", {}).items())))
        if key in seen:
            trials.append(dict(status="REPEATED_PROPOSAL"))
            break
        seen.add(key)
        phase = "full" if selected else "sample_preflight"
        failed_window = None
        try:
            if selected:
                if attempt:
                    phase = "repair_development"
                    execute(scan, row, registry=registry)
                phase = "full"
                product = execute(scan, row, registry=registry, full=True)
            else:
                if progress:
                    progress("正在从最终产物倒查每一步的输入和开发／验收数据覆盖…")
                plan = sampling.prepare(scan, row, registry, locked=locks.get(lock_key))
                row["sample_plan"] = dict(status="locked" if plan.lock else "native_trial_only", reason=plan.reason,
                                          acceptance=plan.lock.receipt() if plan.lock else None)
                if plan.lock is None:
                    phase = "development"
                    if plan.native_fields:
                        # Count exposure before execution, including failed attempts.
                        scan.setdefault("_workflow_native_trial_fields", set()).update(plan.native_fields)
                    product = execute(scan, row, registry=registry, plan=plan)
                    from .workflow_inputs import residual_observation_sources
                    from .workflow_station_grid import station_grid_observation_sources
                    from .workflow_gp_station_roles import EDK_RESOURCE, RF_RESOURCE, RF_AFFINE_RESOURCE, scoped_route
                    two_fit = scoped_route(row["graph"])
                    station_fit_snapshot = two_fit is not None and bool({EDK_RESOURCE,RF_RESOURCE,RF_AFFINE_RESOURCE}.intersection(two_fit[2]))
                    from .workflow_metpy_daily import eqm_ordinary as is_native_eqm_ordinary
                    from ecodata.algorithms.metpy_measured_residual import ORDINARY_RESOURCE,ORDINARY_TARGET
                    eqm_snapshot=(is_native_eqm_ordinary(row["graph"]) is not None and
                                  {ORDINARY_RESOURCE,ORDINARY_TARGET}<=row.get("resource_bindings",{}).keys())
                    from .workflow_train010 import hourly_shape

                    explicit_hourly=hourly_shape(row["graph"]) and {"target_grid","observations"}<=row.get("resource_bindings",{}).keys()
                    if (residual_observation_sources(row["graph"]) or station_grid_observation_sources(row["graph"])
                            or station_fit_snapshot or eqm_snapshot or explicit_hourly) and not any(
                            item["scope"] == "frozen_station_training" for item in product[2]["bindings"]):
                        row["_workflow_snapshot_graph"] = dict(
                            original_graph=deepcopy(row["graph"]), resources=deepcopy(row.get("resource_bindings", {})),
                            graph=deepcopy(product[2]["public_executed_graph"]))
                else:
                    # Additional fields can join this receipt, but the held dates and identity cannot move.
                    fields = {item["field_id"]: item.get("member_token") or "" for item in plan.requirements["fields"]}
                    lock = replace(plan.lock, sources=tuple(sorted({**dict(plan.lock.sources), **fields}.items())))
                    locks[lock_key] = lock
                    plan = replace(plan, lock=lock)
                    if progress:
                        progress(f"已锁定 {len(lock.days)} 个 UTC 验收日；从开发窗口实际试跑全部步骤…")
                    phase = "development"
                    for window in plan.windows:
                        sampling.mark_development(scan, plan, window)
                        try:
                            product = execute(scan, row, registry=registry, plan=plan, window=window)
                        except TRIAL_ERRORS as error:
                            diagnostic = failure_feedback(error)
                            if diagnostic["category"] in _NO_NEW_INFORMATION:
                                raise
                            # Expand only for plausible data shortages, not a quality or science mismatch.
                            reason = str(error).casefold()
                            shortage = ("insufficient", "too few", "at least", "no overlap", "does not overlap",
                                        "no usable", "not enough", "time labels", "样本", "数据量")
                            if window == plan.windows[-1] or not any(item in reason for item in shortage):
                                failed_window = window.receipt()
                                raise
                            trials.append(dict(status="FAILED", phase=phase, graph=graph, window=window.receipt(),
                                               failure=diagnostic))
                        else:
                            resolved = product[2]["public_executed_graph"]
                            variant = (graph_signature(resolved), tuple(sorted(row.get("resource_bindings", {}).items())))
                            eligible = scan.setdefault("_workflow_development_passes", {}).setdefault(lock.signature, set())
                            if lock.signature in scan.get("_workflow_acceptance_started", ()) and variant not in eligible:
                                raise sampling.SamplePlanError("此验收集已启用；新候选需要独立验收批次")
                            eligible.add(variant)
                            row["_workflow_frozen"] = dict(lock_id=lock.signature, graph=deepcopy(resolved),
                                                           resources=deepcopy(row.get("resource_bindings", {})),
                                                           original_graph=deepcopy(row["graph"]))
                            break
        except TRIAL_ERRORS as error:
            failure = failure_feedback(error)
            if isinstance(error, sampling.SamplePlanError):
                failure["category"] = "sample_preparation"
            if failure["category"] in _NO_NEW_INFORMATION:
                trials.append(dict(status="SKIPPED_NO_NEW_INFORMATION", phase=phase, graph=graph, failure=failure))
                return None
            trials.append(dict(status="FAILED", phase=phase, graph=graph, failure=failure,
                               **({"window": failed_window} if failed_window is not None else {})))
        else:
            trials.append(dict(status="PASS", phase=phase, **product[2]))
            return product
        if provider is None or attempt == 3:
            break
        if progress:
            progress("正在将算法链的具体失败步骤和输入要求返回 DeepSeek…")
        message = dict(stage="registered_graph", task=row["task"], algorithms=shared_algorithm_catalogue(),
                       sources=[item for item in row["field_bindings"] if not item.get("protected") or item.get("training_view")],
                       previous_feedback=dict(failure, phase=phase), previous_graph=graph,
                       required_graph=original, required_output=row.get("output_requirements", {}),
                       resources=row.get("resource_bindings", {}), resource_roles=list(WORKFLOW_RESOURCE_ROLES),
                       repair_instruction="保留原节点 ID、算法和先后依赖，可插入中间步骤；使用 source:N 及目录内算法 ID。"
                       "可返回 resource_bindings 将已声明的资源角色绑定至本任务字段。"
                       + (" 用户已确认的参数和资源绑定须保留。" if selected else ""))
        approval = public_permission(scan, row["task"], row["field_bindings"])
        if approval and approval["approval_id"] == row.get("model_preprocessing_approval"):
            message["model_preprocessing"] = approval
        try:
            reply = provider(message)
            if not isinstance(reply, dict):
                raise ValueError("修复建议缺少图对象")
            if reply.get("action") == "stop":
                trials.append(dict(status="MODEL_STOPPED", reason=str(reply.get("reason", ""))[:600]))
                break
            protocol = dict(binding_status="bound", sources=row["field_bindings"],
                            source_count=len(row["field_bindings"]), resource_roles=list(WORKFLOW_RESOURCE_ROLES))
            if "model_preprocessing" in message:
                protocol["model_preprocessing"] = message["model_preprocessing"]
            entry = dict(reply)
            if "resource_bindings" not in entry and "resource_bindings" not in (entry.get("graph") or {}):
                entry["resource_bindings"] = row.get("resource_bindings", {})
            entry.setdefault("variable", row["scope"]["variable"])
            normalized = field_workflow_option(entry, dict(id=row["task"], field_workflow_protocol=protocol))
            if normalized["scope"]["variable"] != row["scope"]["variable"]:
                raise ValueError("Revised graph changed the requested physical variable")
            repaired = normalized["graph"]
            if not _retains_steps(original, repaired):
                raise ValueError("Revised graph discarded a required algorithm, source edge or ordering")
            if selected and (any(node["parameters"] != fixed_params[node["id"]] for node in repaired["nodes"]
                                 if node["id"] in fixed_params) or any(normalized["resource_bindings"].get(k) != v
                                                                      for k, v in fixed_resources.items())):
                raise ValueError("Revised graph changed user-confirmed parameters or resources")
            row.update(graph=repaired, resource_bindings=normalized["resource_bindings"], steps=normalized["steps"],
                       automatic_connections=normalized.get("automatic_connections", []))
        except TRIAL_ERRORS as error:
            trials.append(dict(status="REPAIR_FAILED", reason=str(error)))
            break
    return None


def _reason(trials):
    return next((t["failure"]["reason"] for t in reversed(trials) if "failure" in t), "无可验证的接法")


def verify(scan, rows, *, provider=None, progress=None):
    """Release an individual graph only after execution on actual development records."""
    from .workflow_alternatives import replace_protected_resources
    from .workflow_inputs import residual_observation_sources
    from .workflow_station_grid import station_grid_observation_sources
    pending = [row for row in rows if row.get("field_workflow")]
    if not pending:
        return
    assert_current(scan)
    registry = platform_registry()
    for row in pending:
        trials = []
        row.pop("_workflow_frozen", None)
        row.pop("_workflow_snapshot_graph", None)
        row.update(field_trial_passed=False, advisory_only=True, field_trials=trials)
        if row.get("resource_bindings"):
            for change in replace_protected_resources(scan, row):
                trials.append(dict(status="RESOURCE_REBOUND", **change))
        product = _validated_run(scan, row, registry, provider, progress, trials)
        if product and (any(b["scope"] == "frozen_station_training" for b in product[2]["bindings"])
                        or row.get("_workflow_frozen") and (residual_observation_sources(row["graph"])
                                                             or station_grid_observation_sources(row["graph"]))):
            message = "算法链已用冻结训练窗口执行并回读。完整应用与正式验收仍需独立的应用期条件，不能把留出观测送进融合节点。"
            row.update(field_trial_passed=True, advisory_only=True, description=message,
                       execution_release=dict(status="training_only", checks=[], blockers=[dict(reason=message)]))
        elif product:
            row.update(advisory_only=False, field_trial_passed=True,
                       name="算法链试跑 · " + " → ".join(n["algorithm"] for n in row["graph"]["nodes"]),
                       description=("整条链已在开发样本实跑并回读；验收窗口已锁定，选择后按同一条链验收。"
                                    if row.get("_workflow_frozen") else
                                    "整条链已在原生开发入口实跑并回读；未证明通用验收分区。"),
                       execution_release=dict(status="workflow_trial", checks=[], blockers=[]))
        else:
            skip = next((trial["failure"] for trial in reversed(trials)
                         if trial["status"] == "SKIPPED_NO_NEW_INFORMATION"), None)
            if skip:
                reason = skip.get("skip_reason") or skip["reason"]
                row.update(description=f"无需再跑：{reason}",
                           execution_release=dict(status="no_operation_needed", checks=[skip], blockers=[]))
            else:
                reason = _reason(trials)
                row.update(description=reason, execution_release=dict(status="failed", checks=[], blockers=[dict(reason=reason)]))
        for change in row.get("resource_substitutions", ()):
            row["description"] += f" {change['role']} 已尝试训练字段 {change['training_field']}，原字段 {change['original_field']} 受保护。"
    assert_current(scan)


def selected_result(scan, row, *, provider=None, progress=None):
    if not row.get("field_trial_passed"):
        if row.get("execution_release", {}).get("status") == "no_operation_needed":
            raise ValueError(row.get("description", "无需再跑；未生成新的产物"))
        raise ValueError("Field workflow has not passed a local development trial")
    trials = []
    registry = platform_registry()
    frozen = row.get("_workflow_frozen")
    if frozen:
        from .workflow_inputs import residual_observation_sources
        from .workflow_station_grid import station_grid_observation_sources
        if residual_observation_sources(row["graph"]) or station_grid_observation_sources(row["graph"]):
            raise ValueError("站点留出观测不能作为正式验收中的算法输入；需另行绑定独立应用期条件")
        if frozen["original_graph"] != row["graph"] or frozen["resources"] != row.get("resource_bindings", {}):
            raise ValueError("所选算法图或训练资源已变化，请先重新做开发试跑")
        lock = scan.get("_workflow_sample_locks", {}).get((row["task"], row["scope"]["variable"]))
        if lock is None or lock.signature != frozen["lock_id"]:
            raise ValueError("找不到本次试跑冻结的验收窗口，请先重新试跑")
        plan = sampling.prepare(scan, row, registry, locked=lock)
        if progress:
            progress("正在执行已锁定的整链验收；不改样本和算法图…")
        scan.setdefault("_workflow_acceptance_started", set()).add(lock.signature)
        phase = "acceptance"
        try:
            _, _, formal = execute(scan, row, registry=registry, plan=plan, window=lock.window, frozen_graph=frozen["graph"])
            trials.append(dict(status="PASS", phase=phase, graph=formal["public_executed_graph"]))
            phase = "full"
            product = execute(scan, row, registry=registry, full=True, frozen_graph=frozen["graph"])
        except TRIAL_ERRORS as cause:
            # Keep the frozen graph and held data local, even if production fails.
            trials.append(dict(status="FAILED", phase=phase, graph=frozen["graph"], failure=failure_feedback(cause)))
            if isinstance(cause, sampling.SamplePlanError):
                cause.workflow_trials = trials
                raise
            error = ValueError(_reason(trials))
            error.workflow_trials = trials
            raise error from cause
        product[2]["formal_acceptance"] = dict(lock=lock.receipt(), score=formal["acceptance_score"],
                                               graph=formal["public_executed_graph"])
    elif snapshot := row.get("_workflow_snapshot_graph"):
        if snapshot["original_graph"] != row["graph"] or snapshot["resources"] != row.get("resource_bindings", {}):
            raise ValueError("站点快照的算法图或资源已变化，请先重新试跑")
        from .workflow_gp_station_roles import EDK_RESOURCE, RF_RESOURCE, RF_AFFINE_RESOURCE, scoped_route
        station_fit = scoped_route(row["graph"])
        immutable_fit_sources = station_fit is not None and bool({EDK_RESOURCE,RF_RESOURCE,RF_AFFINE_RESOURCE}.intersection(station_fit[2]))
        if immutable_fit_sources:
            assert_current(scan)
        product = execute(scan, row, registry=registry, full=True, frozen_graph=snapshot["graph"])
        if immutable_fit_sources:
            assert_current(scan)
        trials.append(dict(status="PASS", phase="field_snapshot_replay", graph=product[2]["public_executed_graph"]))
    else:
        product = _validated_run(scan, deepcopy(row), registry, provider, progress, trials, selected=True)
    if product is None:
        error = ValueError(_reason(trials))
        error.workflow_trials = trials
        raise error
    file, meta, report = product
    report["selected_graph"] = row["graph"]
    if row.get("resource_substitutions"):
        report["resource_substitutions"] = row["resource_substitutions"]
    report["execution_attempts"] = [{key: item[key] for key in ("phase", "status", "failure", "reason", "graph")
                                     if key in item} for item in trials]
    return dict(files=[file], source_formats=["registered fields"], target_format="NetCDF",
                local=dict(artifacts=[meta], native_ready=False,
                           reason=("所选算法链已执行并回读；正式评分及其范围见验收记录。"
                                   if report.get("formal_acceptance", {}).get("score", {}).get("status") == "scored"
                                   else "所选算法链已执行并回读；未完成独立融合精度评分。")),
                original_report=[report], grid_searches={})
