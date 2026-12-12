"""Plan existing adapters against the actual fields on the failing graph edges."""
from dataclasses import replace

import numpy as np

from ecodata.algorithms.port_contracts import (
    GRID_KINDS, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE, KIND_STATION_TABLE, PortState,
    contract_for_spec, propagate_graph_states,
)


_BRIDGES = {"bridge.select_time", "units.harmonize", "bridge.reproject_crs", "bridge.grid_to_points",
            "bridge.points_to_grid", "temporal.semantic", "temporal.semantic_resample"}
_ALIGNED_FUSION = {"fusion.primary_weighted_mean", "fusion.quality_aware", "fusion.uncertainty_weighted"}


def parent_bridge_steps(registry, context, algorithm, parameters, *, rejected=None, deferred_resources=False):
    """Return bounded recipes by input position. Context sources are actual parent products."""
    from ecodata.algorithms.bridges import _point_coords
    from ecodata.algorithms.registered_graph import _context_obs_unit

    if not context.sources:
        return {}
    consumer = registry.get(algorithm)
    required_support = consumer.spec.input_contract.get("required_spatial_support")
    ports = tuple(contract_for_spec(consumer.spec, consumer).input_ports.values()) if algorithm in _BRIDGES else ()
    sources = [source.dataset for source in context.sources]
    states = PortState.from_context(context)
    parent_ids = [f"source:{i}" for i in range(len(sources))]
    graph = {"nodes": [{"id": "consumer", "algorithm": algorithm, "parents": parent_ids,
                        "parameters": parameters}]}
    _, diagnostics = propagate_graph_states(graph, registry, source_states=states,
        target_unit=context.model_constraints.get("unit"), obs_unit=_context_obs_unit(context))
    steps = {int(row["parent"].split(":")[1]): list(row["suggested_bridges"]) for row in diagnostics}

    def unavailable(position, bridge, reason):
        if rejected is not None:
            rejected.append(dict(parent=parent_ids[position], bridge=bridge, reason=reason))
    target_grid = context.target_lat is not None and context.target_lon is not None
    observations = context.observations
    observations_located = observations is not None and not observations.empty and (
        {"lat", "lon"} <= set(observations) or {"latitude", "longitude"} <= set(observations))
    explicit_points = all(context.parameters.get(key) is not None for key in ("points_lat", "points_lon"))
    for i, (dataset, state) in enumerate(zip(sources, states)):
        planned = steps.setdefault(i, [])
        reference = next((j for j, other in enumerate(states) if j != i and other.kind in GRID_KINDS and
                          {"lat", "lon"} <= set(sources[j].coords)), None)
        if state.kind == KIND_POINT_TABLE and reference is not None and algorithm in _ALIGNED_FUSION:
            if not any(step["algorithm"] == "bridge.points_to_grid" for step in planned):
                planned.append({"algorithm": "bridge.points_to_grid", "parameters": {}})
        safe = []
        extensive = state.spatial_semantics in {"cell_total", "flux"} or state.semantic_type in {"cell_total", "integer_count"}
        for step in planned:
            step = dict(step)
            bridge = step["algorithm"]
            if bridge == algorithm:
                continue
            if ports and i < len(ports) and ports[i].role == "target_geometry":
                unavailable(i, bridge, "target coordinates must come from declared geometry")
                continue
            try:
                plugin = registry.get(bridge)
            except KeyError:
                unavailable(i, bridge, "adapter is not registered")
                continue
            if plugin.spec.status != "available" or not getattr(plugin, "implements_execution", True):
                unavailable(i, bridge, "adapter is not executable")
                continue
            if required_support == "cell_mean" and bridge.startswith("bridge."):
                unavailable(i, bridge, "requires original cell-mean support")
                continue
            if bridge == "bridge.points_to_grid":
                if extensive or state.semantic_type == "categorical" or not state.crs or _point_coords(dataset) is None:
                    unavailable(i, bridge, "needs continuous located points and a declared CRS; cannot synthesize categorical or extensive support")
                    continue
                if reference is not None:
                    if not states[reference].crs:
                        unavailable(i, bridge, "target geometry is missing CRS")
                        continue
                    step["parents_extra"] = [parent_ids[reference]]
                elif not target_grid:
                    if not deferred_resources:
                        unavailable(i, bridge, "requires an explicit target grid or a grid parent")
                        continue
                    step["requires_resource"] = "target_grid"
            elif bridge == "bridge.grid_to_points":
                point_reference = next((j for j, other in enumerate(states) if j != i and other.crs and
                                        other.kind in {KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE, KIND_STATION_TABLE}
                                        and _point_coords(sources[j]) is not None), None)
                if (extensive or not state.crs or not {"lat", "lon"} <= set(state.dims)
                        or not (point_reference is not None or explicit_points
                                or (observations_located and context.parameters.get("observation_crs")))):
                    unavailable(i, bridge, "needs intensive grid data with declared CRS and located target points with CRS")
                    continue
                if point_reference is not None:
                    step["parents_extra"] = [parent_ids[point_reference]]
            elif bridge == "bridge.reproject_crs":
                if extensive or not state.crs or not ({"lat", "lon"} <= set(dataset.coords) or {"y", "x"} <= set(dataset.coords)):
                    unavailable(i, bridge, "needs declared CRS and rectilinear coordinates; extensive quantities require a conservative operator")
                    continue
                step["parameters"] = {**step["parameters"], "resampling": "nearest" if state.semantic_type == "categorical" else "bilinear"}
            safe.append(step)
        # Shape and cell size alone miss identical-resolution grids with shifted coordinates.
        if i and not extensive and algorithm in _ALIGNED_FUSION and state.kind in GRID_KINDS and states[0].kind in GRID_KINDS and (
                state.crs and states[0].crs and {"lat", "lon"} <= set(dataset.coords) & set(sources[0].coords)
                and any(not np.array_equal(dataset[axis], sources[0][axis]) for axis in ("lat", "lon"))
                and not any(step["algorithm"] == "bridge.reproject_crs" for step in safe)):
            safe.append({"algorithm": "bridge.reproject_crs", "parameters": {
                "resampling": "nearest" if state.semantic_type == "categorical" else "bilinear"},
                "parents_extra": ["source:0"]})
        steps[i] = safe

    time_bases = {ds.attrs.get("time_basis") for ds in sources if ds.attrs.get("time_basis")}
    interval_frequency_mismatch = (
        any(state.temporal_semantics in {"mean", "interval_mean", "accumulation"} for state in states)
        and len({state.time_frequency for state in states}) > 1
    )
    if algorithm in _ALIGNED_FUSION and len(time_bases) <= 1 and len(states) >= 2 and all(state.has_time for state in states) and not interval_frequency_mismatch:
        import pandas as pd
        from ecodata.algorithms.bridges import ExactTimeWindowBridge

        requested = context.parameters.get("raster_target_times")
        desired = list(requested) if requested is not None and len(requested) else list(sources[0].time.values)
        try:
            labels = pd.DatetimeIndex(desired)
            timestamps = [str(label) for label in labels]
            selector = ExactTimeWindowBridge()
            options = [
                selector.compatibility(replace(context, sources=(source,), parameters={"timestamps":timestamps}))
                for source in context.sources
            ]
            if all(option.eligible for option in options):
                for i, ds in enumerate(sources):
                    if not pd.DatetimeIndex(ds.time.values).equals(labels):
                        steps[i].append({"algorithm":"bridge.select_time","parameters":{"timestamps":timestamps}})
                if any(step["algorithm"] == "bridge.select_time" for plan in steps.values() for step in plan):
                    return {i: plan for i, plan in steps.items() if plan}
        except (ValueError, TypeError):
            pass
    frequency = context.parameters.get("target_time_frequency")
    if frequency and len(time_bases) <= 1 and algorithm in _ALIGNED_FUSION and all(state.has_time and not state.has_uncertainty for state in states) and (
            any(not sources[0].time.equals(ds.time) for ds in sources[1:])):
        try:
            temporal = registry.get("temporal.semantic")
        except KeyError:
            temporal = None
            unavailable(0, "temporal.semantic", "adapter is not registered")
        if temporal is not None and all(temporal.compatibility(replace(context, sources=(source,))).eligible for source in context.sources):
            for plan in steps.values():
                plan.append({"algorithm": "temporal.semantic", "parameters": {"target_time_frequency": str(frequency)}})
    return {i: plan for i, plan in steps.items() if plan}


# Relative distortion, followed by execution work. Values express ordering, not measured error.
_BRIDGE_COST = {
    "units.harmonize": (0, 1), "bridge.select_time": (0, 1),
    "bridge.reproject_crs": (2, 3), "bridge.grid_to_points": (2, 2),
    "bridge.points_to_grid": (3, 4), "temporal.semantic": (2, 3),
    "temporal.semantic_resample": (2, 3),
}


def needs_aligned_parents(algorithm):
    return algorithm in _ALIGNED_FUSION


def bridge_cost(operations):
    scores = [_BRIDGE_COST.get(algorithm, (5, 5)) for algorithm in operations]
    return sum(score[0] for score in scores), sum(score[1] for score in scores)


def materialize_parent_bridges(node, steps, used_ids):
    """Return explicit bridge nodes followed by the rewritten consumer."""
    original = node["parents"]
    parents = list(original)
    inserted = []
    for position, plan in sorted(steps.items()):
        for step in plan:
            identifier = f"bridge_{node['id']}_{len(inserted)}"
            while identifier in used_ids:
                identifier += "_"
            used_ids.add(identifier)
            extra = [original[int(ref.split(":")[1])] for ref in step.get("parents_extra", ())]
            inserted.append({"id": identifier, "algorithm": step["algorithm"],
                             "parents": [parents[position], *extra], "parameters": step["parameters"]})
            parents[position] = identifier
    return [*inserted, {**node, "parents": parents}]


def planned_record_bindings(registry, context, algorithm, parameters, parents, intern, rejected):
    """Yield real APE plans in the caller's immutable graph representation."""
    from .ape_capabilities import plan_connection

    paths = plan_connection(registry, context, algorithm, parameters, rejected=rejected)
    consumer = dict(id='consumer', algorithm=algorithm, parents=parents, parameters=parameters)
    for path in paths:
        nodes = materialize_parent_bridges(consumer, path, set(parents))
        if len(nodes) == 1:
            continue
        bindings = {parent: parent for parent in parents}
        for node in nodes[:-1]:
            inputs = [bindings[parent] for parent in node['parents']]
            bindings[node['id']] = intern(node['algorithm'], inputs, node['parameters'])
        yield [bindings[p] for p in nodes[-1]['parents']], [n['algorithm'] for n in nodes[:-1]]
