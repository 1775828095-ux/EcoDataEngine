from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.exceptions import ValidationError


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
        from ecodata.evaluation.quality_gates import RawInputQualityGate
        input_variable = context.variable if context.variable in context.sources[0].dataset else None
        input_quality = context.input_quality or RawInputQualityGate().validate(
            context.sources[0].dataset, variable=input_variable, intended_operation="fusion" if len(context.sources) > 1 else "reconstruction",
            expected_unit=context.model_constraints.get("unit"), requires_spatial=context.target_lat is not None or len(context.sources) > 1,
        )
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        current = replace(context, input_quality=input_quality)
        step_reports = []
        final = None
        for algorithm_id in plan.steps:
            plugin = self.registry.get(algorithm_id)
            compatibility = plugin.compatibility(current)
            if not compatibility.eligible:
                raise ValidationError(f"{algorithm_id} 不可执行：{'；'.join(compatibility.reasons)}")
            final = plugin.run(current)
            step_reports.append({"algorithm": algorithm_id, "compatibility": asdict(compatibility), "report": final.report})
            current = replace(current, sources=(final.data,) + current.sources[1:],
                semantic_type=plugin.spec.output_contract.get("semantic_type", current.semantic_type))
        quality = self.quality.validate(replace(context, semantic_type=current.semantic_type), final)
        if quality["status"] == "BLOCK":
            raise ValidationError(f"算法结果质量检查阻止交付：{[c['message'] for c in quality['checks'] if c['status'] == 'BLOCK']}")
        report = {"status": quality["status"], "plan": plan.id, "steps": step_reports,
                  "selection_reasons": list(plan.reasons), "warnings": list(plan.warnings),
                  "quality": quality, "quality_control": {"input": input_quality, "output": quality,
                  "decisions": [{"stage": "input", "decision": input_quality["decision"]}, {"stage": "output", "decision": quality["decision"]}]},
                  "runtime_seconds": perf_counter() - started}
        return AlgorithmResult(final.data, plan.id, report, quality["metrics"])

    def run_graph(self, context: AlgorithmContext, graph: dict, *, auto_bridge: bool = False) -> AlgorithmResult:
        """Execute an arbitrary multi-branch registered_graph DAG with quality gates."""
        from ecodata.algorithms.registered_graph import execute_field_graph, resolve_bridges
        from ecodata.core import recovery
        from ecodata.core.schemas import EcoDataBundle
        from ecodata.evaluation.quality_gates import RawInputQualityGate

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
        resolved = resolve_bridges(graph, self.registry, recovered_context) if auto_bridge else graph
        harmonizes_unit = any(n.get("algorithm") == "units.harmonize" for n in resolved.get("nodes", ()))
        input_variable = recovered_context.variable if recovered_context.sources and recovered_context.variable in recovered_context.sources[0].dataset else None
        raw_expected_unit = None if harmonizes_unit else recovered_context.model_constraints.get("unit")
        input_quality = recovered_context.input_quality or RawInputQualityGate().validate(
            recovered_context.sources[0].dataset, variable=input_variable, intended_operation="fusion" if len(recovered_context.sources) > 1 else "reconstruction",
            expected_unit=raw_expected_unit, requires_spatial=recovered_context.target_lat is not None or len(recovered_context.sources) > 1,
        )
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        active_context = replace(recovered_context, input_quality=input_quality)
        output_data, trace = execute_field_graph(resolved, self.registry, active_context)
        output_bundle = output_data if isinstance(output_data, EcoDataBundle) else EcoDataBundle(output_data)
        sink_id = resolved["output"]
        sink_algo = sink_id if sink_id.startswith("source:") else next((n["algorithm"] for n in resolved["nodes"] if n["id"] == sink_id), "graph")
        result_obj = AlgorithmResult(output_bundle, sink_algo, {"trace": trace, "graph": resolved})
        gate_context = active_context
        if harmonizes_unit:
            target_units = [n.get("parameters", {}).get("target_unit") for n in resolved.get("nodes", ()) if n.get("algorithm") == "units.harmonize" and n.get("parameters", {}).get("target_unit")]
            out_u = target_units[-1] if target_units else context.model_constraints.get("output_unit") or context.model_constraints.get("unit")
            if out_u:
                gate_context = replace(active_context, model_constraints=dict(active_context.model_constraints, output_unit=out_u))
        quality = self.quality.validate(gate_context, result_obj)
        if quality["status"] == "BLOCK":
            raise ValidationError(f"算法结果质量检查阻止交付：{[c['message'] for c in quality['checks'] if c['status'] == 'BLOCK']}")
        report = {
            "status": quality["status"],
            "plan": "registered_graph",
            "graph": resolved,
            "trace": trace,
            "quality": quality,
            "quality_control": {
                "input": input_quality,
                "output": quality,
                "decisions": [{"stage": "input", "decision": input_quality["decision"]}, {"stage": "output", "decision": quality["decision"]}],
            },
            "runtime_seconds": perf_counter() - started,
        }
        return AlgorithmResult(output_bundle, sink_algo, report, quality["metrics"])

    def compose(self, context: AlgorithmContext, steps_or_graph, *, auto_bridge: bool = True) -> AlgorithmResult:
        """Compose any sequence or explicit DAG of registered algorithms with auto-bridging."""
        graph = build_composition_graph(self.registry, context, steps_or_graph)
        return self.run_graph(context, graph, auto_bridge=auto_bridge)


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


def compose_pipeline(context: AlgorithmContext, steps_or_graph, *, registry: AlgorithmRegistry | None = None, auto_bridge: bool = True) -> AlgorithmResult:
    """Public one-call entry to freely compose any registered algorithms with quality gates."""
    if registry is None:
        from ecodata.algorithms.platform_search import platform_registry
        registry = platform_registry()
    return UnifiedAlgorithmPipeline(registry).compose(context, steps_or_graph, auto_bridge=auto_bridge)

