"""Bind real semantic effects to executable field operations for APE."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .graph_bridges import _BRIDGES, needs_aligned_parents, parent_bridge_steps
from .port_contracts import contract_for_spec
from .task_resources import required_resources


# These names describe effects implemented and checked by the corresponding
# plugins. The rest of the catalogue is inventoried without inferring effects
# from algorithm names, broad output kinds, or capability labels alone.
_EFFECTS = {
    **{name: ("converter", name) for name in _BRIDGES},
    "bridge.select_time": ("auxiliary", "exact_time_labels"),
    "temporal.xclim_statistics": ("processor", "complete_period_aggregation"),
    "vertical.metpy": ("processor", "declared_vertical_levels"),
    "spatial.xarray_mean": ("processor", "declared_cell_mean_coarsening"),
}


def capability_inventory(registry):
    """Export the source of truth for runtime availability, ports and APE admission."""
    items = []
    for spec in registry.specs():
        plugin = registry.get(spec.id)
        contract = contract_for_spec(spec, plugin)
        effect = _EFFECTS.get(spec.id)
        if spec.output_contract.get("ape_effect") and callable(getattr(plugin, "bind_ape_adapter", None)):
            effect = ("processor", spec.output_contract["ape_effect"])
        runnable = (contract.executable and callable(getattr(plugin, "run", None))
                    and callable(getattr(plugin, "compatibility", None)))
        items.append(dict(algorithm=spec.id, name=spec.name, status=spec.status, executable=runnable,
                          capability=effect[0] if effect else None, effect=effect[1] if effect else None,
                          ape_registered=bool(effect and runnable), contract=contract.model_dump(mode="json"),
                          runtime_requirements=spec.runtime_requirements,
                          resources=sorted(required_resources(spec)), definition=spec.as_dict(),
                          entry_point=f"{type(plugin).__module__}.{type(plugin).__qualname__}.run"))
    return items


def _runnable(registry, name):
    try:
        plugin = registry.get(name)
    except (KeyError, ValueError):
        return None
    if contract_for_spec(plugin.spec, plugin).executable and callable(getattr(plugin, "run", None)):
        return plugin
    return None


def complete_daily_periods(ds, field, frequency):
    """Return complete left-labelled periods of verified daily interval data."""
    from pandas.tseries.frequencies import to_offset
    from pandas.tseries.offsets import Day, MonthBegin

    if "time_bounds" not in ds or "time" not in field.dims:
        raise ValueError("Complete calendar aggregation requires explicit daily time_bounds")
    offset = to_offset(frequency)
    if not isinstance(offset, (Day, MonthBegin)) or offset.n <= 0:
        raise ValueError("Verified APE calendar periods are positive days or calendar months")
    times = pd.DatetimeIndex(field.time.values)
    values = np.asarray(ds.time_bounds)
    if ds.time_bounds.dims[0:1] != ("time",) or values.shape != (len(times), 2):
        raise ValueError("Expected a pair of time bounds per daily sample")
    if not len(times) or not np.array_equal(values[:, 0], times.values) or not np.array_equal(
            values[:, 1], (times + pd.Timedelta(days=1)).values):
        raise ValueError("Expected daily intervals labelled at their start")
    sample = pd.Series(np.ones(len(times), dtype=int), index=times)
    if times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Daily intervals must be unique and ordered")
    counts = sample.resample(offset).sum()
    starts = counts.index
    ends = starts + offset
    expected = np.asarray((ends - starts) / pd.Timedelta(days=1), dtype=int)
    if (counts.to_numpy() != expected).any():
        raise ValueError("Daily intervals do not cover every requested period")
    return starts, ends, expected


def _calendar_steps(registry, context, states, consumer, rejected):
    """Bind real calendar windows and the ordinary daily statistics kernel."""
    from pandas.tseries.offsets import Day, MonthBegin

    from .daily_resources import CPC_CLOCK, is_native_cpc

    plugin = _runnable(registry, "temporal.xclim_statistics")
    selector = _runnable(registry, "bridge.select_time")
    frequency = context.parameters.get("target_time_frequency")
    if not (plugin and frequency and needs_aligned_parents(consumer)):
        return {}
    choices = {}
    variable = context.variable
    for i, source in enumerate(context.sources):
        ds = source.dataset
        if variable not in ds or not states[i].has_time or states[i].has_uncertainty:
            continue
        field = ds[variable]
        meaning = field.attrs.get("temporal_semantics")
        op = {"interval_mean": "mean", "interval_total": "sum"}.get(meaning)
        actual_clock = ds.attrs.get("time_basis")
        if not op and meaning == "accumulation" and is_native_cpc(ds.attrs):
            meaning, op = "interval_total", "sum"
        if not op:
            continue
        for j, peer in enumerate(context.sources):
            other = peer.dataset
            if (i == j or variable not in other or "time" not in other[variable].coords or "time_bounds" not in other
                    or not other.attrs.get("time_basis")
                    or (actual_clock and other.attrs["time_basis"] != actual_clock)
                    or (not actual_clock and is_native_cpc(ds.attrs) and other.attrs["time_basis"] != CPC_CLOCK)
                    or other[variable].attrs.get("temporal_semantics") != meaning):
                continue
            peer_bounds = np.asarray(other.time_bounds)
            if (peer_bounds.ndim != 2 or peer_bounds.shape[1] != 2 or not len(peer_bounds)
                    or peer_bounds.dtype.kind != "M" or not np.all(peer_bounds[:, 1] > peer_bounds[:, 0])):
                continue
            first = pd.Timestamp(peer_bounds[0, 0])
            last = pd.Timestamp(peer_bounds[-1, 1])
            try:
                offset = pd.tseries.frequencies.to_offset(frequency)
                if not isinstance(offset, (Day, MonthBegin)) or not 0 < (last - first).days <= 3660:
                    continue
                calendar = pd.date_range(first, last, freq=offset, inclusive="left")
            except (TypeError, ValueError):
                continue
            if (not len(calendar) or not np.array_equal(other.time.values, calendar.values)
                    or not np.array_equal(peer_bounds, np.stack([calendar.values, (calendar + offset).values], axis=1))):
                continue
            try:
                valid = (field.time.values >= first.to_datetime64()) & (field.time.values < last.to_datetime64())
                selected = ds.isel(time=np.flatnonzero(valid))
                starts, ends, _ = complete_daily_periods(selected, selected[variable], frequency)
                if not actual_clock or not np.array_equal(peer_bounds, np.stack([starts.values, ends.values], axis=1)):
                    raise ValueError("Daily input needs the original time basis and coverage of every requested period")
            except (TypeError, ValueError) as error:
                rejected.append(dict(parent=f"source:{i}", bridge=plugin.spec.id, reason=str(error)))
                if other[variable].sizes.get("time", 0) == field.sizes.get("time"):
                    continue
                window = dict(start=first.isoformat(), end=last.isoformat(), clock=other.attrs["time_basis"])
                choices[i] = [dict(algorithm=plugin.spec.id, requires_resource="daily_archive_or_time_basis",
                    parameters=dict(statistic=op, target_frequency=str(frequency), temporal_semantics=meaning,
                                    ape_complete_periods=True, ape_daily_window=window))]
                break
            if len(starts) == selected.sizes["time"]:
                continue
            actions = []
            if not valid.all():
                parameters = {"timestamps": [str(label) for label in selected.time.values]}
                if not selector or not selector.compatibility(
                        replace(context, sources=(source,), parameters=parameters)).eligible:
                    continue
                actions.append(dict(algorithm="bridge.select_time", effect="calendar_window", parameters=parameters))
            parameters = dict(statistic=op, target_frequency=str(frequency), temporal_semantics=meaning,
                              ape_complete_periods=True)
            actions.append(dict(algorithm=plugin.spec.id, parameters=parameters))
            choices[i] = actions
            break
    return choices


def _vertical_steps(registry, context, states, consumer, rejected):
    """Bind a declared vertical transform to the real target pressure levels."""
    plugin = _runnable(registry, "vertical.metpy")
    policy = {key: context.parameters[key] for key in
              ("vertical_coordinate", "target_levels", "target_vertical_unit", "log_vertical")
              if key in context.parameters}
    if not (plugin and "target_levels" in policy and needs_aligned_parents(consumer)):
        return {}
    choices = {}
    for i, source in enumerate(context.sources):
        if states[i].has_uncertainty:
            continue
        local = replace(context, sources=(source,), parameters=policy)
        check = plugin.compatibility(local)
        if not check.eligible:
            rejected.append(dict(parent=f"source:{i}", bridge=plugin.spec.id, reason="; ".join(check.reasons)))
            continue
        axis, values, levels, unit = plugin._levels(local)
        if np.array_equal(values, levels) and source.dataset[axis].attrs.get("units") == unit:
            continue
        if any(axis in peer.dataset.coords and peer.dataset[axis].attrs.get("units") == unit
               and np.array_equal(peer.dataset[axis].values, levels)
               for j, peer in enumerate(context.sources) if i != j):
            choices[i] = dict(algorithm=plugin.spec.id, parameters=policy)
    return choices


def _spatial_mean_steps(registry, context, states, consumer, rejected):
    """Propose arithmetic cell averaging only with declared equal-area support."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError
    from ecodata.core.exceptions import SchemaError

    plugin = _runnable(registry, "spatial.xarray_mean")
    if (not plugin or not needs_aligned_parents(consumer)
            or context.parameters.get("spatial_statistic") != "mean"
            or context.target_lat is None or context.target_lon is None):
        return {}
    choices = {}
    axes = ("lat", "lon")
    target = tuple(np.asarray(labels, dtype=float) for labels in (context.target_lat, context.target_lon))
    for i, source in enumerate(context.sources):
        ds = source.dataset
        state = states[i]
        if (not state.crs or state.spatial_semantics != "cell_mean" or state.has_uncertainty
                or state.semantic_type != "continuous" or not set(axes) <= set(ds.coords)):
            continue
        try:
            crs = CRS.from_user_input(state.crs)
            projection = crs.coordinate_operation
            if not crs.is_projected or projection is None or "equal area" not in projection.method_name.lower():
                continue
            source_axes = tuple(np.asarray(ds[axis], dtype=float) for axis in axes)
            if not all(_complete_cell_lattice(fine, coarse) for fine, coarse in zip(source_axes, target)):
                continue
            if not any(CRS.from_user_input(other.crs) == crs
                       and all(axis in peer.dataset.coords and np.array_equal(peer.dataset[axis], wanted)
                               for axis, wanted in zip(axes, target))
                       for j, (peer, other) in enumerate(zip(context.sources, states)) if j != i and other.crs):
                continue
            if not bool(np.isfinite(ds[context.variable]).all()):
                raise SchemaError("Complete cell averaging requires finite source cells")
            candidate = replace(context, sources=(source,))
            check = plugin.compatibility(candidate)
            if not check.eligible:
                raise SchemaError("; ".join(check.reasons))
        except (SchemaError, ValueError, CRSError) as error:
            rejected.append(dict(parent=f"source:{i}", bridge=plugin.spec.id, reason=str(error)))
            continue
        choices[i] = dict(algorithm=plugin.spec.id, parameters={"ape_complete_cells": True})
    return choices


def _complete_cell_lattice(fine, coarse):
    if len(fine) < 2 or len(coarse) < 2:
        return False
    gaps, bands = np.diff(fine), np.diff(coarse)
    step, width = gaps[0], bands[0]
    if step <= 0 or width <= step or not np.allclose(gaps, step) or not np.allclose(bands, width):
        return False
    edges = (coarse[0] - width / 2, coarse[-1] + width / 2)
    offsets = (np.asarray(edges) - (fine[0] - step / 2)) / step
    return (np.isclose(width / step, round(width / step))
            and np.allclose(offsets, np.rint(offsets))
            and offsets[0] >= -1e-7 and offsets[1] <= len(fine) + 1e-7)


def _registered_grid_adapters(registry, context, states):
    """Bind independently registered kernels only when a peer supplies the same target."""
    if not context.parameters.get("resampling"):
        return
    target = context.parameters.get("target_grid")
    if target is None and context.target_lat is not None and context.target_lon is not None:
        axes = (context.target_lat, context.target_lon)
    elif hasattr(target, "coords") and all(axis in target.coords for axis in ("lat", "lon")):
        axes = (target.lat, target.lon)
    else:
        return
    for i, (source, state) in enumerate(zip(context.sources, states)):
        if not any(j != i and other.crs == state.crs and all(axis in peer.dataset.coords
                   and np.array_equal(peer.dataset[axis], labels) for axis, labels in zip(("lat", "lon"), axes))
                   for j, (peer, other) in enumerate(zip(context.sources, states))):
            continue
        local = replace(context, sources=(source,))
        for spec in registry.specs():
            if spec.status != "available" or spec.output_contract.get("ape_effect") != "curvilinear_to_declared_grid":
                continue
            binder = getattr(registry.get(spec.id), "bind_ape_adapter", None)
            if callable(binder) and (atom := binder(local, state)):
                yield i, atom


def plan_connection(registry, context, algorithm, parameters, *, rejected, resource_only=False):
    """Compile independently bound atomic capabilities and let APE synthesize."""
    from .ape_planner import plan_operations

    steps = parent_bridge_steps(registry, context, algorithm, parameters,
                                rejected=rejected, deferred_resources=True)
    if algorithm == "spatial.xarray_cubic" and len(context.sources) == 1 \
            and parameters.get("cubic_gap_policy") == "linear_interior":
        from .raster_gap_prediction import isolated_interior_grid_gaps

        if (_runnable(registry, "reconstruction.grid_gap_linear") is not None
                and isolated_interior_grid_gaps(context.sources[0].dataset, context.variable)):
            steps.setdefault(0, []).append({
                "algorithm": "reconstruction.grid_gap_linear",
                "parameters": {"grid_gap_recovery": True, "grid_gap_interior_only": True},
                "effect": "authorized_interior_grid_gap_recovery",
            })
    daily = {"reconstruction.daily_linear", "reconstruction.daily_nearest", "reconstruction.daily_ffill"}
    from .station_series import (HOURLY_BASELINES, SAMPLED_HOURLY_BASELINES,
                                 verified_hourly_station_grid_edge)

    recent = context.sources[0].history if len(context.sources) == 1 else ()
    sampled_hourly = (algorithm in SAMPLED_HOURLY_BASELINES and recent
                      and recent[-1].method == "bridge.grid_to_points")
    verified_hourly_grid = recent and verified_hourly_station_grid_edge(context, algorithm)
    if ((algorithm in daily | HOURLY_BASELINES or sampled_hourly or verified_hourly_grid) and len(context.sources) == 1
            and context.parameters.get("verified_station_target") is not None):
        candidate = _runnable(registry, "bridge.station_series")
        hint = {"series_kind": "daily_precipitation" if algorithm in daily else "hourly"}
        if candidate is not None:
            local = replace(context, parameters={**context.parameters, **hint})
            compatible = candidate.compatibility(local)
            if compatible.eligible:
                steps.setdefault(0, []).append({"algorithm": "bridge.station_series", "parameters": hint,
                                               "effect": "verified_one_station_series"})
            else:
                rejected.append({"parent":"source:0", "bridge":"bridge.station_series",
                                 "reason":"; ".join(compatible.reasons)})
    if needs_aligned_parents(algorithm):
        local = replace(context, parameters={**context.parameters, **parameters})
        from .port_contracts import PortState

        states = PortState.from_context(local)
        alternatives = {}
        ordinary = _calendar_steps(registry, local, states, algorithm, rejected)
        if ordinary:
            # Both methods are admissible candidates where callable; the
            # execution contract verifies the emitted clock and sample counts.
            temporal = {"temporal.semantic", "temporal.semantic_resample"}
            existing = {i for i, actions in steps.items()
                        if any(step["algorithm"] in temporal for step in actions)}
            if (existing == set(ordinary) and all(len(actions) == 1 for actions in ordinary.values())
                    and len({step["algorithm"] for i in existing
                             for step in steps[i] if step["algorithm"] in temporal}) == 1):
                effect = next(step["algorithm"] for i in sorted(existing) for step in steps[i]
                              if step["algorithm"] in temporal)
                alternatives[effect] = [ordinary]
            else:
                for i, calendar in ordinary.items():
                    actions = steps.setdefault(i, [])
                    # Never resample a period once more after statistical aggregation.
                    actions[:] = [action for action in actions if action["algorithm"] not in temporal]
                    actions.extend(calendar)
        spatial = _spatial_mean_steps(registry, local, states, algorithm, rejected)
        if spatial:
            for i, source in enumerate(local.sources):
                ds = source.dataset
                at_target = all(axis in ds.coords and np.array_equal(ds[axis], coordinates)
                                for axis, coordinates in (("lat", local.target_lat), ("lon", local.target_lon)))
                if i in spatial or at_target:
                    actions = steps.setdefault(i, [])
                    actions[:] = [action for action in actions if action["algorithm"] != "bridge.reproject_crs"]
                    if i in spatial:
                        actions.insert(0, spatial[i])
        grid_options = {}
        for i, adapter in _registered_grid_adapters(registry, local, states):
            grid_options.setdefault(i, []).append(dict(adapter, effect="curvilinear_to_declared_grid"))
        if grid_options:
            from itertools import islice, product
            for i, options in grid_options.items():
                actions = steps.setdefault(i, [])
                actions[:] = [a for a in actions if a["algorithm"] != "bridge.reproject_crs"]
                actions.append(options[0])
            # Each choice supplies the same declared effect once per affected port.
            choices = product(*grid_options.values())
            alternatives["curvilinear_to_declared_grid"] = [
                {port: [atom] for port, atom in zip(grid_options, selection)}
                for selection in islice(choices, 1, 12)]
        vertical = _vertical_steps(registry, local, states, algorithm, rejected)
        for i, step in vertical.items():
            steps.setdefault(i, []).append(step)
    else:
        alternatives = {}
    plans = plan_operations(steps, alternatives, resource_only=resource_only)
    runnable = {}
    accepted = []
    for plan in plans:
        missing = []
        for port, actions in plan.items():
            for action in actions:
                name = action['algorithm']
                if name not in runnable:
                    runnable[name] = _runnable(registry, name) is not None
                if not runnable[name]:
                    missing.append(dict(parent=f'source:{port}', bridge=name,
                                        reason='adapter is absent or not executable in this registry'))
        if missing:
            rejected.extend(item for item in missing if item not in rejected)
        else:
            accepted.append(plan)
    return tuple(accepted)
