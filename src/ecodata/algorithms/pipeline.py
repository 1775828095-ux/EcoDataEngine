from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.exceptions import ValidationError


def _input_quality(context, variable, expected_unit, *, units_only=False):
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
    # Unit arithmetic preserves site/grid positions. A missing datum still
    # blocks spatial operators and any explicitly requested target geometry.
    if units_only and context.target_lat is None and context.target_lon is None:
        spatial = False
    return RawInputQualityGate().validate(
        source, variable=variable, expected_unit=expected_unit,
        intended_operation="spatial" if spatial else "temporal" if "time" in field.coords else "conversion",
        requires_spatial=spatial,
    )


def _declared_graph_output_unit(registry, context, graph, default_unit):
    """Trace trusted source/typed transform units, never use the actual result as its contract."""
    from ecodata.engines.units import UnitEngine

    def field_unit(source):
        field = source.dataset.get(context.variable)
        if field is None and (source_field := source.dataset.attrs.get("workflow_field_name")):
            field = source.dataset.get(source_field)
        return field.attrs.get("units") if field is not None else None

    def same_scale(left, right):
        if left == right:
            return True
        return UnitEngine().equivalent(left, right)

    units = {f"source:{i}": (field_unit(source), False) for i, source in enumerate(context.sources)}
    for node in graph["nodes"]:
        spec = registry.get(node["algorithm"]).spec
        parents = [units[key] for key in node["parents"]]
        inherited, transformed = parents[0]
        explicit = spec.output_contract.get("fixed_unit")
        if node["algorithm"] == "units.harmonize":
            explicit = (node["parameters"].get("target_unit") or context.parameters.get("target_unit")
                        or default_unit)
        if not explicit and spec.category == "multi_source_fusion" and len(parents) > 1 and any(flag for _, flag in parents):
            # This applies to like-quantity fusion, not geometry-only bridges or
            # named multi-quantity feature stacks with different physical inputs.
            declared = sorted({unit for unit, _ in parents if unit})
            if declared and not all(same_scale(declared[0], unit) for unit in declared[1:]):
                raise ValidationError(f"融合分支的单位口径不一致：{', '.join(declared)}；请在融合前显式统一单位")
        if explicit:
            units[node["id"]] = (explicit, True)
        elif spec.output_contract.get("variable"):
            # A named different quantity has no inherited physical unit unless
            # the plugin declares a fixed output unit.
            units[node["id"]] = (None, False)
        else:
            units[node["id"]] = (inherited, transformed)
    return units[graph["output"]]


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

        if plan.graph is not None:
            return self._run_plan_graph(context, plan, plan.graph)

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
        graph = build_composition_graph(self.registry, context, steps, legacy_sources=True)
        # A derived parent can change geometry, units or coverage at execution time
        # even when the input metadata predicts a valid connection.
        if len(steps) != 1 or len(graph["nodes"][0]["parents"]) > 1 or suggest_bridges(graph, self.registry, context):
            return self._run_plan_graph(context, plan, graph)
        raw_expected_unit = None if (can_harmonize or "units.harmonize" in steps) else expected_unit
        units_only = bool(steps) and all(self.registry.get(aid).spec.category == "unit_conversion" for aid in steps)
        input_quality = _input_quality(context, input_variable, raw_expected_unit, units_only=units_only)
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        algorithm_id = steps[0]
        plugin = self.registry.get(algorithm_id)
        step_ctx = replace(context, input_quality=input_quality)
        if algorithm_id == "units.harmonize" and expected_unit and not step_ctx.parameters.get("target_unit"):
            step_ctx = replace(step_ctx, parameters=dict(step_ctx.parameters, target_unit=expected_unit))
        compatibility = plugin.compatibility(step_ctx)
        if not compatibility.eligible:
            return self._run_plan_graph(context, plan, graph)
        final = plugin.run(step_ctx)
        step_reports = [{"algorithm": algorithm_id, "compatibility": asdict(compatibility), "report": final.report}]
        gate_context = replace(context, semantic_type=plugin.spec.output_contract.get("semantic_type", context.semantic_type))
        if algorithm_id == "units.harmonize" and expected_unit and not gate_context.model_constraints.get("output_unit"):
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

    def _run_plan_graph(self, context, plan, graph):
        # Preserve the public source bindings even when the chosen first input
        # isn't source:0. Only selected inputs should drive quality checks.
        public_ids = list(dict.fromkeys(parent for node in graph["nodes"] for parent in node["parents"]
                                        if parent.startswith("source:")))
        if not public_ids and graph["output"].startswith("source:"):
            public_ids = [graph["output"]]
        mapping = {source: f"source:{i}" for i, source in enumerate(public_ids)}
        selected = replace(context, sources=tuple(context.sources[int(source.split(":")[1])] for source in public_ids))
        bound_graph = {**graph, "output": mapping.get(graph["output"], graph["output"]), "nodes": [
            {**node, "parents": [mapping.get(parent, parent) for parent in node["parents"]]}
            for node in graph["nodes"]]}
        result = self.compose(selected, bound_graph)
        report = dict(result.report)
        if plan.graph is not None:
            # Existing explicitly bound plans expose the full branch trace per
            # requested step; individual execution reports remain in that trace.
            steps = [{"algorithm": identifier, "compatibility": {"eligible": True}, "report": report["trace"]}
                     for identifier in plan.steps]
        else:
            steps = []
            for entry in report["trace"]:
                metadata = entry.get("outputs", {}).get("field", {}).get("metadata", {})
                if "report" in metadata:
                    steps.append({"algorithm": entry["operation"], "compatibility": {"eligible": True},
                                  "report": metadata["report"]})
        report.update(plan=plan.id, source_bindings=mapping, steps=steps,
                      selection_reasons=list(plan.reasons), warnings=list(plan.warnings))
        return AlgorithmResult(result.data, plan.id, report, result.metrics)

    def run_graph(self, context: AlgorithmContext, graph: dict, *, auto_bridge: bool = True,
                  resource_acquisition: dict | None = None, allow_method_replanning: bool | None = None,
                  prebridged: bool = False) -> AlgorithmResult:
        """Execute an arbitrary multi-branch registered_graph DAG with quality gates."""
        from ecodata.algorithms.port_contracts import _units_convertible
        from ecodata.algorithms.registered_graph import execute_field_graph
        from ecodata.algorithms.uploaded_resources import configured_acquisition
        from ecodata.core import recovery
        from ecodata.core.schemas import EcoDataBundle

        started = perf_counter()
        if context.validation_reference is not None and context.validation_role not in {"validation", "independent_validation"}:
            raise ValidationError("精度选型只允许明确 validation 数据；最终 test 继续封存")
        from .projected_timed_area_mean import check_requested_raw_pair
        from ecodata.core.exceptions import SchemaError

        try:
            check_requested_raw_pair(context, graph)
        except SchemaError as exc:
            raise ValidationError(str(exc)) from exc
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
        units_only = bool(graph["nodes"]) and all(
            self.registry.get(node["algorithm"]).spec.category == "unit_conversion" for node in graph["nodes"])
        input_quality = _input_quality(recovered_context, input_variable, raw_expected_unit, units_only=units_only)
        if input_quality["status"] == "BLOCK":
            raise ValidationError(f"原始数据质量检查阻止执行：{[c['message'] for c in input_quality['checks'] if c['status'] == 'BLOCK']}")
        active_context = replace(recovered_context, input_quality=input_quality)
        def validate_product(dataset, executed):
            sink = executed["output"]
            terminal = next((node for node in executed["nodes"] if node["id"] == sink), {})
            terminal_algorithm = terminal.get("algorithm", sink)
            target_unit = active_context.model_constraints.get("output_unit")
            declared_unit, has_declared_change = _declared_graph_output_unit(
                self.registry, active_context, executed, required_unit)
            if target_unit is None:
                target_unit = declared_unit if has_declared_change else required_unit if can_adapt_unit else None
            semantics = {f"source:{i}": active_context.semantic_type for i in range(len(active_context.sources))}
            for node in executed["nodes"]:
                declared = self.registry.get(node["algorithm"]).spec.output_contract
                semantics[node["id"]] = declared.get("semantic_type", semantics[node["parents"][0]])
            constraints=dict(active_context.model_constraints,output_unit=target_unit)
            feature_physical_guard=None
            if (terminal_algorithm=="scale.semantic_stack" and active_context.variable=="feature_stack"
                    and constraints.get("nonnegative") is True):
                # Registered terminal normalization is dimensionless. The
                # approved physical sign applies to a named retained channel,
                # never to a z-score (which can legitimately be negative).
                field=dataset.get("feature_stack")
                primary=active_context.sources[0].dataset
                name=primary.attrs.get("workflow_field_name")
                raw=dataset.get(name) if isinstance(name,str) else None
                bound=primary.get(name) if isinstance(name,str) else None
                if (field is None or field.dims!=("feature","lat","lon") or field.attrs.get("units")!="1"
                        or dataset.attrs.get("processing_stage")!="semantic_cross_scale_feature_preparation"
                        or not name or name=="feature_stack" or raw is None or bound is None
                        or name not in field.feature.values or raw.dims!=("lat","lon")
                        or not bound.attrs.get("physical_variable")
                        or raw.attrs.get("physical_variable")!=bound.attrs.get("physical_variable")
                        or not bound.attrs.get("units") or raw.attrs.get("units")!=bound.attrs["units"]
                        or not np.isfinite(raw).all()):
                    raise ValidationError("标准化特征的物理非负约束须绑定一个已核验的原值通道")
                if bool((raw<0).any()):
                    raise ValidationError("已绑定的原值通道出现物理上不允许的负值")
                constraints.pop("nonnegative")
                feature_physical_guard=dict(variable=name,raw_physical_nonnegative=True,standardized_sign_not_physical=True)
            terrain_sign_scope = None
            if terminal_algorithm=="features.galileo_nano" and constraints.get("nonnegative") is True:
                from .galileo_terrain_projection import quality_scope

                terrain_sign_scope=quality_scope(dataset,executed,terminal,active_context.variable)
                if terrain_sign_scope is not None:
                    constraints.pop("nonnegative")
            gate_context = replace(active_context, semantic_type=semantics[sink], model_constraints=constraints)
            result = AlgorithmResult(EcoDataBundle(dataset), terminal_algorithm, {"graph": executed})
            quality = self.quality.validate(gate_context, result)
            if feature_physical_guard is not None:
                quality["feature_stack_raw_physical_sign_check"]=feature_physical_guard
            if terrain_sign_scope is not None:
                quality["scoped_terrain_slope_sign_check"]=terrain_sign_scope
            if quality["status"] == "BLOCK":
                reasons = [check["message"] for check in quality["checks"] if check["status"] == "BLOCK"]
                raise ValidationError(f"算法结果质量检查阻止交付：{reasons}", report=quality)
            return quality

        output_data, trace = execute_field_graph(graph, self.registry, active_context, auto_bridge=auto_bridge,
            prebridged=prebridged, resource_acquisition=configured_acquisition(resource_acquisition) or {}, output_check=validate_product)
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


def build_composition_graph(registry: AlgorithmRegistry, context: AlgorithmContext, steps_or_graph, *, legacy_sources=False) -> dict:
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
        if legacy_sources:
            # Legacy sequence calls retain the original companion sources for
            # each consumer. Variadic fusion steps receive every selected source.
            next_source = 1
            if contract.source_arity is None and contract.min_sources > 1:
                arity = min(len(context.sources), contract.max_sources or len(context.sources))
        if algo_id == "units.harmonize" and "target_unit" not in params:
            inferred_unit = context.model_constraints.get("output_unit") or context.model_constraints.get("unit")
            if legacy_sources:
                inferred_unit = context.parameters.get("target_unit") or inferred_unit
            if inferred_unit:
                params["target_unit"] = inferred_unit
        parents = [current]
        while len(parents) < arity and next_source < len(context.sources):
            parents.append(f"source:{next_source}")
            next_source += 1
        for source in range(1, len(context.sources)):
            if len(parents) >= arity:
                break
            candidate = f"source:{source}"
            if candidate not in parents:
                parents.append(candidate)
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

