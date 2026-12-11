"""One numerical Registry entry for workflows attached to a desktop task."""
from contextlib import ExitStack
from copy import deepcopy

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import failure_feedback, graph_signature
from ecodata.core.exceptions import EcoDataError
from .scan import assert_current
from .workflow_inputs import bind_workflow_inputs
from .workflow_authority import public_permission, resolve_model_preprocessing
from .workflow_resources import WORKFLOW_RESOURCE_ROLES

TRIAL_ERRORS = (EcoDataError, ValueError, TypeError, KeyError, IndexError, ImportError, OSError, RuntimeError)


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


def execute(scan, row, *, full=False, registry=None):
    from .pair_processing import artifact
    registry = registry or platform_registry()
    task_parameters = resolve_model_preprocessing(scan, row)
    if (row.get("field_workflow") and len(row["graph"]["nodes"]) == 1
            and registry.get(row["graph"]["nodes"][0]["algorithm"]).spec.input_contract.get(
                "training_resource_profile") == "prior_labeled_grid_cells"):
        task_parameters["grid_gap_recovery"] = True
    with ExitStack() as stack:
        context, graph, bindings = bind_workflow_inputs(
            scan, row["field_bindings"], row["graph"], stack, full=full,
            resources=row.get("resource_bindings"), variable=row.get("scope", {}).get("variable"), registry=registry,
            task_parameters=task_parameters, task_id=row.get("task"))
        result = UnifiedAlgorithmPipeline(registry).run_graph(context, graph, auto_bridge=True,
                                                               allow_method_replanning=False)
        product = result.data.dataset
        if result.report["connection"]["status"] != "QUALITY_ACCEPTED":
            raise ValueError("Registered workflow output did not pass the numerical quality checks")
        requirements = row.get("output_requirements", {})
        _check_target(product[context.variable], requirements)
        name = "field-workflow.nc" if full else "field-workflow-sample.nc"
        file, meta = artifact(product, name, context.variable)
        report = dict(scope="selected_fields" if full else "development_sample",
                      quality=result.report["connection"]["status"], bindings=bindings, output_requirements_checked=requirements,
                      requested_graph=row["graph"], executed_graph=result.report["graph"],
                      resource_bindings=dict(row.get("resource_bindings", {})),
                      resources=result.report.get("resource_preparation", {}), connection=result.report["connection"],
                      trace=result.report["trace"], output_variable=context.variable,
                      output_unit=product[context.variable].attrs.get("units"), output_sizes=dict(product[context.variable].sizes),
                      output_read_back=True)
    return file, meta, report


def _validated_run(scan, row, registry, provider, progress, trials, *, selected=False):
    from .recommendations import field_workflow_option, shared_algorithm_catalogue
    original = deepcopy(row["graph"])
    fixed_params = {node["id"]: node["parameters"] for node in original["nodes"]}
    fixed_resources = dict(row.get("resource_bindings", {}))
    seen = set()
    for attempt in range(4):
        graph = row["graph"]
        key = (graph_signature(graph), tuple(sorted(row.get("resource_bindings", {}).items())))
        if key in seen:
            trials.append(dict(status="REPEATED_PROPOSAL"))
            break
        seen.add(key)
        phase = "full" if selected else "development"
        try:
            if selected and attempt:
                phase = "repair_development"
                execute(scan, row, registry=registry)
                phase = "full"
            product = execute(scan, row, registry=registry, full=selected)
        except TRIAL_ERRORS as error:
            failure = failure_feedback(error)
            trials.append(dict(status="FAILED", phase=phase, graph=graph, failure=failure))
        else:
            trials.append(dict(status="PASS", phase=phase, **product[2]))
            return product
        if provider is None or attempt == 3:
            break
        if progress:
            progress("正在将算法链的具体失败步骤和输入要求返回 DeepSeek…")
        message = dict(stage="registered_graph", task=row["task"], algorithms=shared_algorithm_catalogue(),
                       sources=row["field_bindings"], previous_feedback=dict(failure, phase=phase), previous_graph=graph,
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
            row.update(graph=repaired, resource_bindings=normalized["resource_bindings"], steps=normalized["steps"])
        except TRIAL_ERRORS as error:
            trials.append(dict(status="REPAIR_FAILED", reason=str(error)))
            break
    return None


def _reason(trials):
    return next((t["failure"]["reason"] for t in reversed(trials) if "failure" in t), "无可验证的接法")


def verify(scan, rows, *, provider=None, progress=None):
    """Release an individual graph only after execution on actual development records."""
    from .workflow_alternatives import replace_protected_resources
    pending = [row for row in rows if row.get("field_workflow")]
    if not pending:
        return
    assert_current(scan)
    registry = platform_registry()
    for row in pending:
        trials = []
        row.update(field_trial_passed=False, advisory_only=True, field_trials=trials)
        if row.get("resource_bindings"):
            for change in replace_protected_resources(scan, row):
                trials.append(dict(status="RESOURCE_REBOUND", **change))
        product = _validated_run(scan, row, registry, provider, progress, trials)
        if product and any(b["scope"] == "frozen_station_training" for b in product[2]["bindings"]):
            message = "算法链已用冻结训练窗口执行并回读。完整应用仍需绑定独立应用期数据。"
            row.update(field_trial_passed=True, advisory_only=True, description=message,
                       execution_release=dict(status="training_only", checks=[], blockers=[dict(reason=message)]))
        elif product:
            row.update(advisory_only=False, field_trial_passed=True,
                       name="算法链试跑 · " + " → ".join(n["algorithm"] for n in row["graph"]["nodes"]),
                       description="已用本任务的开发样本执行全部节点并回读产品；选择后将按原字段重新执行。",
                       execution_release=dict(status="workflow_trial", checks=[], blockers=[]))
        else:
            reason = _reason(trials)
            row.update(description=reason, execution_release=dict(status="failed", checks=[], blockers=[dict(reason=reason)]))
        for change in row.get("resource_substitutions", ()):
            row["description"] += f" {change['role']} 已尝试训练字段 {change['training_field']}，原字段 {change['original_field']} 受保护。"
    assert_current(scan)


def selected_result(scan, row, *, provider=None, progress=None):
    if not row.get("field_trial_passed"):
        raise ValueError("Field workflow has not passed a local development trial")
    trials = []
    product = _validated_run(scan, deepcopy(row), platform_registry(), provider, progress, trials, selected=True)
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
                           reason="所选算法链已执行并回读；融合精度和原生模型验收另行评定。"),
                original_report=[report], grid_searches={})
