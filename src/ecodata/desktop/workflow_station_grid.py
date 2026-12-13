"""Desktop binding for checked daily station + actual background graph branches."""
from dataclasses import replace
from pathlib import Path
from math import prod

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.station_grid_fusion import canonical_daily_bounds
from ecodata.algorithms.station_grid_workflow import (
    NONNEGATIVE_PROJECTION, RASTER_NONNEGATIVE_PROJECTION, SCOPE, check_projection_grid,
    check_daily_raster_projection, projection_binding, public_station_grid_roles,
)
from .scan import local_member
from .workflow_resources import reject_protected

_NATIVE = {"NetCDF", "HDF5", "HDF5-NetCDF"}
_MAX_CELLS = 2_000_000


def station_grid_observation_sources(graph):
    """Raw measured gauge roots, including behind a verified upstream fill."""
    return {gauge for _, _, gauge in public_station_grid_roles(graph).values()}


def _roots(ref, nodes, *, numeric=False, seen=()):
    if ref.startswith("source:"):
        return {ref}
    if ref not in nodes or ref in seen:
        raise ValueError("Station-grid workflow references a missing original input or a cycle")
    item = nodes[ref]
    parents = item["parents"][:1] if numeric and item["algorithm"] == "bridge.grid_to_points" else item["parents"]
    return {leaf for parent in parents for leaf in _roots(parent, nodes, numeric=numeric, seen=(*seen, ref))}


def station_grid_sources(graph):
    roles = public_station_grid_roles(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    daily = {root for _, _, gauge in roles.values() for root in (gauge,)} | {
        root for background, point, _ in roles.values() for parent in (background, point) for root in _roots(parent, nodes)}
    for node in graph['nodes']:
        if len(node['parents']) != 2:
            continue
        if (node['algorithm'] == 'fusion.series_missing_fallback' and any(p in roles for p in node['parents'])
                or node['algorithm'] == 'fusion.primary_weighted_mean'
                and any(p in roles and nodes[p]['algorithm'] in {'fusion.station_grid_ratio','fusion.station_grid_affine','fusion.station_grid_monthly_ratio'}
                        for p in node['parents'])):
            # Compare the original peer over the same native development
            # day block as the station fit; never blend a generic sparse preview.
            daily.update(p for p in node['parents'] if p.startswith('source:'))
    return daily


def _open(row, stack):
    if row["format"] not in _NATIVE:
        raise ValueError("Daily station-grid inputs must retain decoded daily bounds and local NetCDF provenance")
    if row["ref"][1] or row.get("containers"):
        from .sampling_plan import member_available

        if not member_available(row):
            raise ValueError("Daily station/grid input needs a seekable local NetCDF member")
    return stack.enter_context(xr.open_dataset(stack.enter_context(local_member(row)), cache=False))


def _crop(ds, name, start=None, stop=None, *, subset):
    data = ds[name]
    if (data.dims not in {("time", "lat", "lon"), ("time", "y", "x")}
            or "time" not in ds.coords or ds.time.dtype.kind != "M"):
        raise ValueError("Daily station-grid input needs a labelled time × spatial axes NetCDF field")
    eligible = np.ones(data.sizes["time"], dtype=bool)
    if start is not None:
        eligible &= ds.time.values >= np.datetime64(start)
    if stop is not None:
        eligible &= ds.time.values < np.datetime64(stop)
    take = np.flatnonzero(eligible)
    if not len(take) or len(take) * prod(data.sizes[d] for d in data.dims[1:]) > _MAX_CELLS:
        raise ValueError("Daily station-grid development block exceeds the local trial budget or has no eligible days")
    return subset(ds, {"time": take})


def read_station_grid_trial(row, field, stack, *, area_quantile=False):
    """Use a bounded native block, not a strided preview of a different day axis."""
    from .workflow_inputs import _subset

    ds = _open(row, stack)
    if area_quantile:
        from ecodata.algorithms.station_grid_areal_quantile import reject_role

        reject_role(ds,field["name"])
    if row.get("recommendation_cutoff"):
        stop = pd.Timestamp(row["recommendation_cutoff"])
        if stop.tzinfo is not None:
            stop = stop.tz_convert("UTC").tz_localize(None)
    else:
        stop = None
    return canonical_daily_bounds(_crop(ds, field["name"], stop=stop,
                                        subset=lambda d, ix: _subset(d, field, ix))).load()


def _first_interval(ds):
    ds = canonical_daily_bounds(ds)
    if "time_bounds" not in ds or ds.time_bounds.dtype.kind != "M" or not ds.sizes.get("time"):
        raise ValueError("Cannot prove earlier station-grid resources do not overlap original application")
    value = pd.Timestamp(ds.time_bounds.isel(time=0).values[0])
    if pd.isna(value):
        raise ValueError("Invalid original application start interval")
    return value


def _member(row):
    archive, *internal = row["ref"]
    return (str(Path(archive).resolve()), *internal), repr(row.get("containers", ()))


def _history(binding, role, grid_or_station, ref, variable, original_member, scan, stack, full, *, check_native_clock=None):
    from .workflow_inputs import _field, _subset

    row, field = _field(scan, binding)
    if _member(row) == original_member:
        raise ValueError("Prior station-grid input must be an independent earlier source member")
    ds = _open(row, stack)
    if check_native_clock=="Areal quantile":
        from ecodata.algorithms.station_grid_areal_quantile import reject_role

        reject_role(ds,field["name"])
    elif check_native_clock:
        from ecodata.algorithms.station_grid_native_cubic import reject_protected_clock

        reject_protected_clock(ds,method=check_native_clock)
    reject_protected(ds[[field["name"]]])
    if ds.attrs.get("ecodata_resource_role") != role or ds.attrs.get("ecodata_resource_for") != grid_or_station:
        raise ValueError("Persisted prior station-grid role or source link disagrees with the catalogue")
    if ds.attrs.get("ecodata_resource_variable") not in (None, variable):
        raise ValueError("The earlier file belongs to a different physical variable")
    data = ds[field["name"]]
    if "split" in ds:
        if ds.split.ndim > 1 or not set(np.asarray(ds.split.values).astype(str).ravel()) <= {
                "train", "training", "development"}:
            raise ValueError("A station-grid history file cannot include reserved or non-training rows")
    if not full and data.size > _MAX_CELLS:
        raise ValueError("Each station-grid history source must fit the bounded local replay budget")
    selected = canonical_daily_bounds(_subset(ds, field, {}))
    if field["name"] != variable:
        selected = selected.rename({field["name"]: variable})
    return dict(dataset=selected, field_id=binding["field_id"], member=_member(row), source=ref)


def prepare_station_grid_workflow(context, graph, scan, bindings, mapped, stack, *,
                                  full, sample_phase=None, resource_bindings=None):
    """Bind separately checked earlier fields per real source; never use a held score field."""
    from .workflow_inputs import _field

    roles = public_station_grid_roles(graph)
    if not roles:
        return context
    if sample_phase == "acceptance":
        # A station branch is made of live measured values; using it within a
        # held window is not proof those target labels are independent.
        raise ValueError("正式验收不能把保留期的站点实测作为补缺输入；需单独的冻结应用及评分工位")
    inv = {value: key for key, value in mapped.items()}
    catalogue = {b["id"]: b for b in bindings}
    variable = context.variable
    scope = dict(station={}, historical={}, start={}, issues={})
    used_members = {}
    gauges = {gauge for _, _, gauge in roles.values()}
    nodes = {node["id"]: node for node in graph["nodes"]}
    from ecodata.algorithms.station_grid_semantic_day import approved_edge, check_budget
    from ecodata.algorithms.station_grid_cubic_gap import CUBIC_GAP, LINEAR_GAP, PARAMETERS, check_native
    from ecodata.algorithms.station_grid_nearest_gap import NEAREST_GAP
    from ecodata.algorithms import station_grid_spike_replay as spike
    from ecodata.algorithms import station_grid_nearest_day as nearest_day

    from ecodata.algorithms import station_grid_range_replay as declared_range

    scoped_ranges = []
    scoped_projections = []
    scoped_raster_projections = []
    for key, (background, _, _) in roles.items():
        node = nodes.get(background)
        if (node and approved_edge(node['algorithm'], nodes[key]['algorithm'])
                and len(node['parents']) == 1 and node['parents'][0].startswith('source:')):
            # Bound the direct native temporal kernel on its original numerical
            # input, not on a smaller downstream result it has yet to compute.
            source = context.sources[int(node['parents'][0].split(':')[1])].dataset
            check_budget(source[variable])
        if (node and len(node['parents']) == 1 and node['parents'][0].startswith('source:')
                and nodes[key]['parameters'].get('sampling','nearest') == 'nearest'):
            algorithm, settings = node['algorithm'], node['parameters']
            consumer = nodes[key]['algorithm']
            native = {CUBIC_GAP: 'cubic', LINEAR_GAP: 'linear'}
            if ((algorithm in native and settings == PARAMETERS
                    and (consumer in {'fusion.station_grid_affine', 'fusion.station_grid_ratio'}
                         or (algorithm in (CUBIC_GAP, LINEAR_GAP) and consumer == 'fusion.station_grid_monthly_ratio')))
                    or (algorithm == NEAREST_GAP and settings == {'grid_gap_recovery': True}
                        and consumer in {'fusion.station_grid_affine', 'fusion.station_grid_monthly_ratio'})):
                source = context.sources[int(node['parents'][0].split(':')[1])].dataset
                check_native(source, variable, method=native.get(algorithm, 'nearest'))
        if node and node['algorithm'] == spike.OPERATION and nodes[key]['algorithm'] in spike.CONSUMERS:
            if len(node['parents']) != 1 or not node['parents'][0].startswith('source:'):
                raise ValueError('Station prior spike screening needs one original model member')
            spike.checked_settings(node['parameters'], nodes[key]['parameters'].get('sampling', 'nearest'))
            source = context.sources[int(node['parents'][0].split(':')[1])].dataset
            spike.validate_native(source, variable)
        if node and node['algorithm'] == nearest_day.OPERATION and nodes[key]['algorithm'] == nearest_day.CONSUMER:
            if len(node['parents']) != 1 or not node['parents'][0].startswith('source:'):
                raise ValueError('Daily nearest station replay needs one approved original model member')
            source = context.sources[int(node['parents'][0].split(':')[1])].dataset
            nearest_day.original(source, variable)
        if (node and node["algorithm"] == NONNEGATIVE_PROJECTION and len(node["parents"]) == 1
                and node["parents"][0].startswith("source:")):
            source = context.sources[int(node["parents"][0].split(":")[1])].dataset
            checked = check_projection_grid(source, variable)
            binding = projection_binding(checked)
            if not all(binding):
                raise ValueError("Nonnegative projection needs one approved original model field and member identity")
            scoped_projections.append(binding)
        if (node and node['algorithm']==declared_range.OPERATION and nodes[key]['algorithm'] in declared_range.CONSUMERS):
            if (len(node['parents'])!=1 or not node['parents'][0].startswith('source:')
                    or nodes[key]['parameters'].get('sampling','nearest')!='nearest'):
                raise ValueError('Declared station range projection needs one original model member and native nearest site')
            bounds=declared_range.settings(node['parameters'])
            source=context.sources[int(node['parents'][0].split(':')[1])].dataset
            binding=projection_binding(declared_range.verified_original(source,variable,bounds))
            if not all(binding):
                raise ValueError('Declared station projection needs one approved original model member identity')
            scoped_ranges.append((binding,bounds))
        if (node and node['algorithm'] == RASTER_NONNEGATIVE_PROJECTION
                and nodes[key]['algorithm'] in {'fusion.station_grid_ratio', 'fusion.station_grid_affine',
                                                'fusion.station_grid_monthly_ratio'}
                and len(node['parents']) == 1 and node['parents'][0].startswith('source:')
                and not node['parameters'] and nodes[key]['parameters'].get('sampling','nearest') == 'nearest'):
            source = context.sources[int(node['parents'][0].split(':')[1])].dataset
            checked = check_daily_raster_projection(source, variable)
            binding = projection_binding(checked)
            if not all(binding):
                raise ValueError('Daily raster clipping needs one checked original modeled field/member')
            scoped_raster_projections.append(binding)
    if scoped_raster_projections and (len(scoped_raster_projections) != 1 or
            sum(node['algorithm'] == RASTER_NONNEGATIVE_PROJECTION for node in graph['nodes']) != 1):
        raise ValueError('Scope daily raster clipping to one checked original model operation')
    if scoped_ranges and (len(scoped_ranges)!=1 or
            sum(node['algorithm']==declared_range.OPERATION for node in graph['nodes'])!=1):
        raise ValueError('Only one checked original station range projection can be replayed')
    scope[declared_range.BINDING]=tuple(scoped_ranges)
    scope['reviewed_raster_model_projection'] = tuple(scoped_raster_projections)
    if scoped_projections and (len(scoped_projections) != 1 or
            sum(node["algorithm"] == NONNEGATIVE_PROJECTION for node in graph["nodes"]) != 1):
        raise ValueError("Scope the station-grid workflow to a single verified original model clipping operation")
    scope["reviewed_model_projection"] = tuple(scoped_projections)
    from ecodata.algorithms.station_grid_native_cubic import A as CUBIC, B as CUBIC_CONSUMERS

    from ecodata.algorithms.station_grid_workflow import MEDIAN_COVARIATE, WEIGHTED_BACKGROUND
    from ecodata.algorithms.station_grid_fusion import _MEDIAN_STATION_CONSUMERS

    checked_clock_roots = {}
    for key,(background,_,_) in roles.items():
        if background not in nodes:
            continue
        stage=nodes[background]
        if (nodes[key]["algorithm"]=="fusion.station_grid_affine" and stage["algorithm"]==WEIGHTED_BACKGROUND
                and len(stage["parents"])==2 and all(r.startswith("source:") for r in stage["parents"])):
            for r in stage["parents"]:
                checked_clock_roots.setdefault(r,"Weighted")
        if len(stage["parents"])!=1:
            continue
        root=stage["parents"][0]
        if not root.startswith("source:"):
            continue
        if nodes[key]["algorithm"] in CUBIC_CONSUMERS and stage["algorithm"]==CUBIC:
            checked_clock_roots[root]="Cubic"
        elif nodes[key]["algorithm"] in _MEDIAN_STATION_CONSUMERS and stage["algorithm"]==MEDIAN_COVARIATE:
            checked_clock_roots.setdefault(root,"Median")
    from ecodata.algorithms import station_grid_areal_quantile as distinct_area

    if distinct_route:=distinct_area.public(graph):
        model_ref=distinct_route[0]
        if context.sources[int(model_ref.split(":")[1])].dataset[variable].attrs.get("spatial_semantics")=="cell_mean":
            for root in distinct_route:
                checked_clock_roots[root]="Areal quantile"
    grid_value_roots = {leaf for background, _, _ in roles.values()
                        for leaf in _roots(background, nodes, numeric=True)}
    fixed = {role: fid for role, fid in (resource_bindings or {}).items()
             if role in {"training_reference", "historical_simulation"}}
    matched = set()
    for ref in sorted(gauges | grid_value_roots):
        if ref not in inv or inv[ref] not in catalogue:
            raise ValueError("Missing original approved station-grid field")
        current = catalogue[inv[ref]]
        row, field = _field(scan, current)
        i = int(ref.split(":")[1])
        values = context.sources[i].dataset
        try:
            scope["start"][i] = _first_interval(_open(row, stack))
        except (ValueError, KeyError):
            scope["start"][i] = None
        member = used_members[i] = _member(row)
        identity = values.attrs.get("source_id")
        role = "training_reference" if ref in gauges else "historical_simulation"
        chosen = fixed.get(role)
        options = [b for b in bindings if b.get("resource_role") == role and not b.get("protected")
                   and not b.get("training_view") and b.get("ecodata_resource_for") == identity
                   and (b.get("variable") == variable or b.get("ecodata_resource_variable") == variable)]
        if chosen and any(b["field_id"] == chosen for b in options):
            options = [b for b in options if b["field_id"] == chosen]
            matched.add(role)
        if len(options) > 1:
            scope["issues"][i] = f"找到多份与已核验输入 {current['field_id']} 匹配的先期资料（{role}），未自动选用"
        if len(options) == 1:
            try:
                entry = _history(options[0], role, identity, ref, variable, member, scan, stack, full,
                                 check_native_clock=checked_clock_roots.get(ref))
            except (ValueError, KeyError) as error:
                scope["issues"][i] = str(error)
            else:
                scope["station" if ref in gauges else "historical"][i] = entry
    if set(fixed) - matched:
        raise ValueError("Explicit station-grid history does not bind any actual application source: " +
                         ", ".join(sorted(set(fixed) - matched)))
    histories = list(scope["station"].values()) + list(scope["historical"].values())
    for entry in histories:
        if entry["member"] in used_members.values():
            raise ValueError("A prior station-grid file cannot also serve as a current application source")
    if len({entry["member"] for entry in histories}) != len(histories):
        raise ValueError("Each history role requires its own checked retained file; roles cannot alias")
    if route:=distinct_area.public(graph):
        mi=int(route[0].split(":")[1])
        original=context.sources[mi].dataset
        if original[variable].attrs.get("spatial_semantics")=="cell_mean":
            identity=original.attrs.get("source_id")
            oldest={}
            for kind in (distinct_area.MODEL,distinct_area.MEASURED):
                items=[b for b in bindings if b.get("resource_role")==kind
                      and b.get("ecodata_resource_for")==identity and b.get("variable")==variable
                      and b.get("ecodata_resource_variable")==variable and not b.get("protected")]
                if len(items)!=1:
                    raise ValueError("Area-to-point calibration needs a unique approved earliest original model and independently measured area file")
                item=items[0]
                oldest[kind]=_history(item,kind,identity,route[0],variable,used_members[mi],scan,stack,full,
                                      check_native_clock="Areal quantile")
            members=[x["member"] for x in oldest.values()]+[x["member"] for x in histories]+list(used_members.values())
            if len(members)!=len(set(members)):
                raise ValueError("Area-to-point calibration cannot reuse source files across its three windows")
            scope[distinct_area.STORAGE]=oldest
    return replace(context, parameters=dict(context.parameters, **{SCOPE: scope}))
