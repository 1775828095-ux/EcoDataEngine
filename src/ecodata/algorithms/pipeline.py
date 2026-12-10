from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.exceptions import ValidationError


def _input_quality(context, variable, expected_unit):
    """Check geometry required by the input field and target, regardless of source count."""
    from ecodata.evaluation.quality_gates import RawInputQualityGate

    source = context.sources[0].dataset
    if context.input_quality:
        return context.input_quality
    field = source[variable] if variable else source
    dims = set(field.dims)
    grid_axes = {"lat", "lon", "latitude", "longitude", "x", "y"}
    spatial = (context.target_lat is not None or context.target_lon is not None
               or bool(grid_axes & dims))
    if not spatial:
        coordinates = next(((field.coords[a], field.coords[b]) for a, b in
                            (("lat", "lon"), ("latitude", "longitude"), ("y", "x"))
                            if a in field.coords and b in field.coords), ())
        spatial = bool(coordinates and any(set(coord.dims) - {"time"} for coord in coordinates))
    return RawInputQualityGate().validate(
        source, variable=variable, expected_unit=expected_unit,
        intended_operation="spatial" if spatial else "temporal" if "time" in field.coords else "conversion",
        requires_spatial=spatial,
    )


class AlgorithmQualityGate:
    def validate(self, context: AlgorithmContext, result: AlgorithmResult) -> dict:
        from ecodata.evaluation.quality_gates import ResultQualityGate
        report = ResultQualityGate().validate(
            context.sources[0].dataset, result.data.dataset, variable=context.variable,
            semantic_type=context.semantic_type, nonnegative=bool(context.model_constraints.get("nonnegative")),
            model_check=context.parameters.get("model_compatibility_check"),
            reference=context.validation_reference, validation_role=context.validation_role,
            expected_output_unit=context.model_constraints.get("output_unit"),
        )
        report["metrics"]["independent_accuracy_available"] = report["accuracy_assessed"]
        report["resolution_claim"] = "输出网格更密不代表真实精度提高"
        return report


class UnifiedAlgorithmPipeline:
    def __init__(self, registry: AlgorithmRegistry):
        self.registry = registry
        self.quality = AlgorithmQualityGate()
        self._dag_executors = {}

    def run_dag(self, graph, *, task_id: str, external: dict, version: str, decision=None, factory=None):
        """Execute registered task ports through the existing numerical engine."""
        from ecodata.algorithms.dag import NumericalDAGExecutor, DAGError
        if (decision is None)!=(factory is None):
            raise DAGError("Task requirement acceptance needs both decision and typed factory")
        acceptance=decision.require_graph(factory,graph) if decision is not None else {"acceptance_status":"NOT_REQUESTED"}
        key = (task_id, version)
        if key not in self._dag_executors:
            self._dag_executors[key] = NumericalDAGExecutor(self.registry.task_adapters(task_id), version=version)
        engine = self._dag_executors[key]
        nodes, sink = engine.from_golem(graph)
        if not any(port.kind == "validated_field" for port in engine.adapter(next(n for n in nodes if n.id == sink)).outputs.values()):
            raise DAGError("Final task port must be quality-validated, not an unchecked prediction")
        result = engine.run(nodes, sink, external=external)
        result["task_id"] = task_id
        result["task_acceptance"] = acceptance
        return result

    def run(self, context: AlgorithmContext, plan: AlgorithmPlan) -> AlgorithmResult:
        started = perf_counter()
        if context.validation_reference is not None and context.validation_role not in {"validation", "independent_validation"}:
            raise ValidationError("精度选型只允许明确 validation 数据；最终 test 继续封存")
        from ecodata.engines.units import UnitEngine
        from ecodata.algorithms.registered_graph import suggest_bridges

        graph_probe = build_composition_graph(self.registry, context, plan.steps)
        if suggest_bridges(graph_probe, self.registry, context):
            bridged = self.compose(context, plan.steps, auto_bridge=True)
            rep = dict(bridged.report)
            rep["plan"] = plan.id
            rep["steps"] = [{"algorithm": s, "compatibility": {"eligible": True}, "report": rep.get("trace")} for s in plan.steps]
            rep["selection_reasons"] = list(plan.reasons)
            rep["warnings"] = list(plan.warnings)
            return AlgorithmResult(bridged.data, plan.id, rep, bridged.metrics)

        input_variable = context.variable if context.variable in context.sources[0].dataset else None
        expected_unit = context.model_constraints.get("unit")
        src_unit = context.sources[0].dataset[input_variable].attrs.get("units") if input_variable else None
        can_harmonize = False
        if expected_unit and src_unit and src_unit != expected_unit:
            try:
                UnitEngine().affine(src_unit, expected_unit)
                can_harmonize = True
            except Exception:
                can_harmonize = False
        steps = tuple(plan.steps)
        if can_harmonize and "units.harmonize" not in steps:
            steps = ("units.harmonize", *steps)
        raw_expected_unit = None if (can_harmonize or "units.harmonize" in steps) else expected_unit
        input_quality = _input_quality(context, input_variable, raw_expected_unit)
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        current = replace(context, input_quality=input_quality)
        step_reports = []
        final = None
        for algorithm_id in steps:
            plugin = self.registry.get(algorithm_id)
            step_ctx = current
            if algorithm_id == "units.harmonize" and expected_unit and not step_ctx.parameters.get("target_unit"):
                step_ctx = replace(step_ctx, parameters=dict(step_ctx.parameters, target_unit=expected_unit))
            compatibility = plugin.compatibility(step_ctx)
            if not compatibility.eligible:
                raise ValidationError(f"{algorithm_id} 不可执行：{'；'.join(compatibility.reasons)}")
            final = plugin.run(step_ctx)
            step_reports.append({"algorithm": algorithm_id, "compatibility": asdict(compatibility), "report": final.report})
            current = replace(current, sources=(final.data,) + current.sources[1:],
                semantic_type=plugin.spec.output_contract.get("semantic_type", current.semantic_type))
        gate_context = replace(context, semantic_type=current.semantic_type)
        if "units.harmonize" in steps and expected_unit:
            gate_context = replace(gate_context, model_constraints=dict(gate_context.model_constraints, output_unit=expected_unit))
        quality = self.quality.validate(gate_context, final)
        if quality["status"] == "BLOCK":
            raise ValidationError(f"算法结果质量检查阻止交付：{[c['message'] for c in quality['checks'] if c['status'] == 'BLOCK']}")
        report = {"status": quality["status"], "plan": plan.id, "steps": step_reports,
                  "selection_reasons": list(plan.reasons), "warnings": list(plan.warnings),
                  "quality": quality, "quality_control": {"input": input_quality, "output": quality,
                  "decisions": [{"stage": "input", "decision": input_quality["decision"]}, {"stage": "output", "decision": quality["decision"]}]},
                  "runtime_seconds": perf_counter() - started}
        return AlgorithmResult(final.data, plan.id, report, quality["metrics"])

    def run_graph(self, context: AlgorithmContext, graph: dict, *, auto_bridge: bool = False,
                  resource_acquisition: dict | None = None, allow_method_replanning: bool | None = None) -> AlgorithmResult:
        """Execute an arbitrary multi-branch registered_graph DAG with quality gates."""
        from ecodata.algorithms.port_contracts import _units_convertible
        from ecodata.algorithms.registered_graph import execute_field_graph
        from ecodata.algorithms.uploaded_resources import configured_acquisition
        from ecodata.core import recovery
        from ecodata.core.schemas import EcoDataBundle

        started = perf_counter()
        if context.validation_reference is not None and context.validation_role not in {"validation", "independent_validation"}:
            raise ValidationError("精度选型只允许明确 validation 数据；最终 test 继续封存")
        # Preserve automatic metadata/CRS/unit recovery on caller-owned source copies.
        recovered_sources = []
        recovery_reports = []
        for idx, src in enumerate(context.sources):
            ds_rec, rec_rep = recovery.recover(src.dataset, f"source_{idx}", role="source", fill=False)
            recovered_sources.append(replace(src, dataset=ds_rec))
            recovery_reports.append(rec_rep)
        recovered_context = replace(context, sources=tuple(recovered_sources)) if recovered_sources else context
        if allow_method_replanning is not None:
            recovered_context = replace(recovered_context,
                parameters=dict(recovered_context.parameters, allow_method_replanning=allow_method_replanning))
        primary = recovered_context.sources[0].dataset
        input_variable = recovered_context.variable if recovered_context.variable in primary else None
        required_unit = recovered_context.model_constraints.get("unit")
        source_unit = primary[input_variable].attrs.get("units") if input_variable else None
        declared_conversion = any(node.get("algorithm") == "units.harmonize" for node in graph.get("nodes", ()))
        can_adapt_unit = bool(auto_bridge and required_unit and source_unit and required_unit != source_unit
                              and _units_convertible(source_unit, required_unit))
        raw_expected_unit = None if declared_conversion or can_adapt_unit else required_unit
        input_quality = _input_quality(recovered_context, input_variable, raw_expected_unit)
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        active_context = replace(recovered_context, input_quality=input_quality)
        def validate_product(dataset, executed):
            sink = executed["output"]
            terminal = next((node for node in executed["nodes"] if node["id"] == sink), {})
            terminal_algorithm = terminal.get("algorithm", sink)
            target_unit = active_context.model_constraints.get("output_unit")
            if target_unit is None and terminal_algorithm == "units.harmonize":
                target_unit = terminal["parameters"].get("target_unit") or required_unit
            if target_unit is None and (can_adapt_unit or any(
                    node["algorithm"] == "units.harmonize" for node in executed["nodes"])):
                target_unit = required_unit
            gate_context = replace(active_context, model_constraints=dict(
                active_context.model_constraints, output_unit=target_unit))
            result = AlgorithmResult(EcoDataBundle(dataset), terminal_algorithm, {"graph": executed})
            quality = self.quality.validate(gate_context, result)
            if quality["status"] == "BLOCK":
                reasons = [check["message"] for check in quality["checks"] if check["status"] == "BLOCK"]
                raise ValidationError(f"算法结果质量检查阻止交付：{reasons}", report=quality)
            return quality

        output_data, trace = execute_field_graph(graph, self.registry, active_context, auto_bridge=auto_bridge,
            resource_acquisition=configured_acquisition(resource_acquisition) or {}, output_check=validate_product)
        resolved = trace[-1].get("resolved_graph", graph)
        output_bundle = EcoDataBundle(output_data)
        sink_id = resolved["output"]
        sink_algo = next((node["algorithm"] for node in resolved["nodes"] if node["id"] == sink_id), sink_id)
        quality = trace[-1]["connection"]["quality"]
        resources = dict(active_context.parameters.get("resource_preparation", {}))
        for node in trace:
            resources.update(node.get("outputs", {}).get("field", {}).get("metadata", {}).get("task_resources", {}))
        report = {
            "status": quality["status"],
            "plan": "registered_graph",
            "graph": resolved,
            "trace": trace,
            "connection": trace[-1]["connection"],
            "resource_preparation": resources,
            "quality": quality,
            "quality_control": {
                "input": input_quality,
                "output": quality,
                "decisions": [{"stage": "input", "decision": input_quality["decision"]}, {"stage": "output", "decision": quality["decision"]}],
            },
            "runtime_seconds": perf_counter() - started,
        }
        return AlgorithmResult(output_bundle, sink_algo, report, quality["metrics"])

    def compose(self, context: AlgorithmContext, steps_or_graph, *, auto_bridge: bool = True,
                resource_acquisition: dict | None = None) -> AlgorithmResult:
        """Execute the selected algorithms, allowing adapters between them."""
        graph = build_composition_graph(self.registry, context, steps_or_graph)
        return self.run_graph(context, graph, auto_bridge=auto_bridge, resource_acquisition=resource_acquisition,
                              allow_method_replanning=False)


def build_composition_graph(registry: AlgorithmRegistry, context: AlgorithmContext, steps_or_graph) -> dict:
    """Normalize a DAG dict, step sequence, or arrow string into an executable registered_graph."""
    if isinstance(steps_or_graph, dict) and {"nodes", "output"} <= set(steps_or_graph):
        return steps_or_graph
    if isinstance(steps_or_graph, str):
        raw_steps = [s.strip() for s in steps_or_graph.replace("→", "->").split("->") if s.strip()]
    else:
        raw_steps = list(steps_or_graph)
    if not raw_steps:
        return {"nodes": [], "output": "source:0"}

    from ecodata.algorithms.port_contracts import contract_for_spec

    nodes = []
    current = "source:0"
    next_source = 1
    for idx, entry in enumerate(raw_steps):
        if isinstance(entry, str):
            algo_id, params = entry, {}
        elif isinstance(entry, dict):
            if "id" in entry and "parents" in entry:
                nodes.append(dict(entry))
                current = entry["id"]
                continue
            algo_id = entry["algorithm"]
            params = dict(entry.get("parameters") or {})
        else:
            algo_id, params = entry[0], dict(entry[1] or {})
        plugin = registry.get(algo_id)
        contract = contract_for_spec(plugin.spec, plugin)
        arity = contract.source_arity or contract.min_sources or 1
        if algo_id == "units.harmonize" and "target_unit" not in params:
            inferred_unit = context.model_constraints.get("output_unit") or context.model_constraints.get("unit")
            if inferred_unit:
                params["target_unit"] = inferred_unit
        parents = [current]
        while len(parents) < arity and next_source < len(context.sources):
            parents.append(f"source:{next_source}")
            next_source += 1
        while len(parents) < arity and len(context.sources) > 1:
            parents.append("source:1")
        nid = f"step_{idx}"
        nodes.append({"id": nid, "algorithm": algo_id, "parents": parents, "parameters": params})
        current = nid
    return {"nodes": nodes, "output": current}


def compose_pipeline(context: AlgorithmContext, steps_or_graph, *, registry: AlgorithmRegistry | None = None,
                     auto_bridge: bool = True, resource_acquisition: dict | None = None) -> AlgorithmResult:
    """Public one-call entry to freely compose any registered algorithms with quality gates."""
    if registry is None:
        from ecodata.algorithms.platform_search import platform_registry
        registry = platform_registry()
    return UnifiedAlgorithmPipeline(registry).compose(context, steps_or_graph, auto_bridge=auto_bridge,
                                                      resource_acquisition=resource_acquisition)

