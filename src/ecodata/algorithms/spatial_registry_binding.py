"""Bind existing station plugins to the spatial evaluator's retained-data port.

No held observations enter these contexts. Existing plugins receive ordinary
rectilinear target geometry; only the requested paired locations are returned.
"""
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle


def operations(registry):
    from ecodata.algorithms.port_contracts import is_executable_plugin
    return {spec.id:spec for spec in registry.specs()
            if is_executable_plugin(spec,registry.get(spec.id)) and spec.category=='observation_interpolation'
            and spec.requires_observations}


def field_operations(registry):
    """Discover all executable unary/binary registry field operators dynamically without ID whitelists."""
    from ecodata.algorithms.port_contracts import is_executable_plugin

    excluded_categories = {
        "validation",
        "model_preprocessing",
        "observation_interpolation",
    }
    out = {}
    for spec in registry.specs():
        if spec.category in excluded_categories:
            continue
        if "continuous" not in tuple(spec.semantic_types or ()):
            continue
        if spec.input_contract.get("requires_fitted_state"):
            continue
        plugin = registry.get(spec.id)
        if not is_executable_plugin(spec, plugin):
            continue
        arity = spec.input_contract.get("source_arity") or spec.input_contract.get("min_sources") or 1
        if not isinstance(arity, int) or arity not in (1, 2):
            continue
        out[spec.id] = spec
    return out


def _paired_field_context(plugin, parent_arrays, cohort, request, *, parameters=None):
    variable = request['variable']
    unit = request['unit']
    xy = cohort['allxy']
    n_times = parent_arrays[0].shape[0]
    times = cohort.get('times')
    if times is not None:
        times = pd.DatetimeIndex(times)
        if len(times) != n_times or times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError('Paired field time coordinates are invalid')
    if plugin.spec.category in {'temporal_scale', 'temporal_statistics', 'irregular_time', 'temporal_reconstruction'}:
        if times is None or request.get('temporal_semantics') != 'instantaneous':
            raise ValueError('Paired temporal processing needs actual timestamps and explicit instantaneous support; interval data need their bound adapter')

    expects_obs_edge = bool(plugin.spec.requires_observations and len(parent_arrays) >= 2 and parent_arrays[-1].shape == (n_times, len(cohort.get('sxy', ()))))
    field_arrays = parent_arrays[:-1] if expects_obs_edge else parent_arrays

    sources = []
    for idx, arr in enumerate(field_arrays):
        reported = cohort['source_attrs'][idx] if idx < len(cohort.get('source_attrs', ())) else {}
        attrs = dict(units=unit, physical_variable=_task_quantity(request,cohort), data_kind='continuous')
        if request.get('temporal_semantics'):
            attrs['temporal_semantics'] = request['temporal_semantics']
        attrs.update(reported)
        if attrs.get('spatial_semantics') not in {'cell_mean','cell_total','flux'}:
            attrs['spatial_semantics'] = 'point'
        ds = xr.Dataset(
            {variable: (('time', 'point'), np.asarray(arr, dtype=float), attrs)},
            coords=dict(**({'time': times} if times is not None else {}), point=np.arange(len(xy)), lat=('point', xy[:, 1]), lon=('point', xy[:, 0])),
            attrs=dict(crs='EPSG:4326', source_id=f'paired-{idx}'),
        )
        sources.append(EcoDataBundle(ds))

    observations = None
    if plugin.spec.requires_observations and 'sxy' in cohort and (expects_obs_edge or 'y' in cohort):
        sxy = cohort['sxy']
        y_mat = parent_arrays[-1] if expects_obs_edge else cohort['y']
        mean_y = np.nanmean(np.asarray(y_mat, dtype=float), axis=0)
        splits = ['train'] * len(mean_y)
        if plugin.spec.id == 'fusion.quality_aware' and len(mean_y) >= 6:
            cut = max(3, int(0.7 * len(mean_y)))
            splits = ['train' if i < cut else 'validation' for i in range(len(mean_y))]
        observations = pd.DataFrame({
            'longitude': sxy[:, 0],
            'latitude': sxy[:, 1],
            'value': mean_y,
            'unit': unit,
            'split': splits,
            'qc_flag': 'VALID',
        })

    constraints = dict(unit=unit, nonnegative=bool(request.get('nonnegative', True)))
    params = dict(observation_crs='EPSG:4326', paired_target=True, unit=unit)
    if parameters:
        params.update(parameters)
    if plugin.spec.id == 'fusion.primary_weighted_mean':
        params.setdefault('primary_index', 0)
        params.setdefault('primary_share', 0.75)
    elif plugin.spec.id == 'fusion.series_missing_fallback':
        params.setdefault('primary_index', 0)
    elif plugin.spec.id == 'units.harmonize':
        params.setdefault('target_unit', unit)
    elif plugin.spec.id == 'constraint.declared_range_projection':
        # A model may use declared physical bounds, never manufacture its own.
        bounds = (request.get('parameters') or {}).get('target_valid_range')
        if (not isinstance(bounds, (list,tuple)) or len(bounds) != 2
                or any(type(x) not in (int,float) or not np.isfinite(x) for x in bounds)
                or bounds[0] >= bounds[1]):
            raise ValueError('Range projection requires declared finite physical bounds')
        if 'target_valid_range' in params and list(params['target_valid_range']) != list(bounds):
            raise ValueError('Graph bounds differ from the declared physical bounds')
        params['target_valid_range'] = list(bounds)
    elif plugin.spec.id in {'temporal.semantic', 'temporal.semantic_resample'}:
        if not request.get('target_time_frequency'):
            raise ValueError('Temporal aggregation needs a declared target frequency')
        params.setdefault('target_time_frequency', request['target_time_frequency'])

    return AlgorithmContext(
        tuple(sources), variable, 'continuous', observations=observations, parameters=params, model_constraints=constraints
    )


def compatible_field_operations(registry, cohort, request, *, bridge_candidates=None, bridge_rejections=None):
    """Keep direct seeds separate from field mutations with a registered input bridge."""
    from dataclasses import replace
    from .graph_bridges import parent_bridge_steps

    fops = field_operations(registry)
    src_cnt = len(cohort.get('sources') or ())
    if not src_cnt:
        return {}
    s0 = cohort['sources'][0]
    s1 = cohort['sources'][1] if src_cnt >= 2 else s0
    compatible = {}
    for fid, spec in fops.items():
        from ecodata.algorithms.port_contracts import contract_for_spec, GRID_KINDS, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE
        contract = contract_for_spec(spec, registry.get(fid))
        paired_kind = contract.output_transform.get('kind') in {None, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE}
        if not paired_kind and bridge_candidates is None:
            continue
        if spec.requires_training and not request.get('allow_training'):
            if bridge_rejections is not None:
                bridge_rejections[fid] = ['Training permission required']
            continue
        arity = spec.input_contract.get('source_arity') or spec.input_contract.get('min_sources') or 1
        if arity == 2 and src_cnt < 2 and not spec.requires_observations:
            if bridge_rejections is not None:
                bridge_rejections[fid] = ['Two independent field parents required']
            continue
        if spec.requires_observations and (cohort.get('conditioning_role') == 'degraded_product' or 'y' not in cohort):
            if bridge_rejections is not None:
                bridge_rejections[fid] = ['Measured station observations missing on this cohort']
            continue
        parents = [s0, cohort['y']] if (spec.requires_observations and arity == 1 and 'y' in cohort) else ([s0, s1] if arity == 2 else [s0])
        plugin = registry.get(fid)
        try:
            ctx = _paired_field_context(plugin, parents, cohort, request)
            check = plugin.compatibility(ctx) if paired_kind else None
            if check is not None and check.eligible:
                compatible[fid] = spec
            elif bridge_candidates is not None:
                # Inspect only bindings with real geometry and available operators. A mutation is a
                # proposal until its own parent output, APE route and held-cohort scores are tested.
                ctx = replace(ctx, target_lat=cohort.get('target_lat',request.get('target_lat')),
                              target_lon=cohort.get('target_lon',request.get('target_lon')),
                              parameters={**ctx.parameters,'points_lat':cohort['allxy'][:,1],
                                          'points_lon':cohort['allxy'][:,0]})
                rejected = []
                if parent_bridge_steps(registry,ctx,fid,{},rejected=rejected):
                    bridge_candidates[fid] = spec
                elif (contract.output_transform.get('kind') in GRID_KINDS and ctx.target_lat is not None
                      and ctx.target_lon is not None and plugin.compatibility(ctx).eligible
                      and all(source.dataset[ctx.variable].attrs.get('spatial_semantics') == 'point' for source in ctx.sources)
                      and 'bridge.grid_to_points' in fops):
                    bridge_candidates[fid] = spec
                elif bridge_rejections is not None:
                    bridge_rejections[fid] = [*(check.reasons if check is not None else ()),
                        *(r['reason'] for r in rejected)] or ['No registered input bridge identified on this cohort']
        except Exception as exc:
            if bridge_rejections is not None:
                bridge_rejections[fid] = [str(exc)]
            continue
    return compatible


def execute(plugin, values, cohort, request, *, parameters=None, timeout=None):
    if timeout is None:return _execute(plugin,values,cohort,request,parameters=parameters)
    import json,subprocess,sys
    from pathlib import Path
    from ecodata.core.temporary import TemporaryDirectory
    if not np.isfinite(timeout) or timeout<=0:raise ValueError('Positive station-kernel deadline required')
    with TemporaryDirectory(prefix='ecodata-station-call-') as temporary:
        folder=Path(temporary)
        np.savez(folder/'input.npz',values=values,allxy=cohort['allxy'],sxy=cohort['sxy'])
        (folder/'request.json').write_text(json.dumps(dict(algorithm=plugin.spec.id,request=request,parameters=dict(parameters or {}))),encoding='utf8')
        with subprocess.Popen([sys.executable,'-m',__name__,str(folder)],stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,encoding='utf8',errors='replace') as process:
            try:
                _,stderr=process.communicate(timeout=float(timeout))
            except subprocess.TimeoutExpired as exc:
                import psutil
                try:children=psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:children=[]
                for child in reversed(children):
                    try:child.kill()
                    except psutil.NoSuchProcess:pass
                process.kill();process.communicate()
                psutil.wait_procs(children,timeout=5)
                raise ValueError(f'Station kernel exceeded declared {timeout:.3g}s deadline; worker stopped') from exc
        if process.returncode:
            raise ValueError('Isolated station kernel failed: '+stderr[-1500:])
        with np.load(folder/'output.npz',allow_pickle=False) as output:result=output['values'].copy()
        return result,json.loads((folder/'report.json').read_text(encoding='utf8'))


def _station_template(cohort,request):
    xy=cohort['allxy']
    # Paired queries must never expand into an N-by-N grid.
    template=xr.Dataset({request['variable']:('point',np.full(len(xy),np.nan))},
        coords=dict(point=np.arange(len(xy)),lat=('point',xy[:,1]),lon=('point',xy[:,0])),attrs=dict(crs='EPSG:4326'))
    template[request['variable']].attrs=dict(units=request['unit'],data_kind='continuous',spatial_semantics='point')
    return template


def _station_context(template,cohort,request,frame_index,row,parameters):
    station=cohort['sxy']
    observations=pd.DataFrame(dict(longitude=station[:,0],latitude=station[:,1],value=row,
            unit=request['unit'],split='train'))
    return AlgorithmContext((EcoDataBundle(template),),request['variable'],'continuous',
            auxiliaries=tuple(ds.sel(time=cohort['times'][frame_index]) if 'time' in ds.coords else ds
                              for ds in cohort.get('auxiliary_fields', ())),
            observations=observations,parameters=parameters,
            model_constraints=dict(unit=request['unit']))



def compatible_station_operations(registry,cohort,request,operations):
    """Compatibility on the first retained frame, not a promised score or finite output."""
    template=_station_template(cohort,request)
    context=_station_context(template,cohort,request,0,cohort['y'][0],dict(observation_crs='EPSG:4326',paired_target=True))
    result=set()
    for identifier in operations:
        try:
            plugin=registry.get(identifier)
            if not plugin.compatibility(context).eligible:
                continue
            if (plugin.spec.output_contract or {}).get('outside_hull')=='missing':
                from .open_source_stations import station_inputs
                outside=station_inputs(context)[6]
                if outside[:cohort['query_count']].any():
                    continue
            result.add(identifier)
        except (ValueError,KeyError,TypeError,RuntimeError,ImportError):
            continue  # Still conditional; do not blacklist alternative bindings.
    return result


def _execute(plugin, values, cohort, request, *, parameters=None):
    xy=cohort['allxy']
    template=_station_template(cohort,request)
    merged_params = dict(observation_crs='EPSG:4326', paired_target=True)
    if parameters:
        for k, v in parameters.items():
            if v is not None:
                merged_params[k] = v
    result=[];reports=[]
    for frame_index, row in enumerate(values):
        context = _station_context(template,cohort,request,frame_index,row,merged_params)
        check=plugin.compatibility(context)
        if not check.eligible:raise ValueError('Actual retained station contract: '+str(check.reasons))
        product=plugin.run(context)
        output=product.data.dataset[request['variable']].transpose('point')
        if not np.array_equal(output.lat,xy[:,1]) or not np.array_equal(output.lon,xy[:,0]):
            raise ValueError('Station plugin changed query coordinates')
        result.append(output.values);reports.append(product.report)
    return np.asarray(result),dict(algorithm=plugin.spec.id,frame_calls=len(result),reports=reports,
        observation_role='actual retained-observation parent only',reference_used=False)


def execute_registry_field(registry, algorithm, fields, cohort, request, *, parameters, retained=None,
                           frozen_graph=None, allow_planning=True, native_binding=False, account=None, phase='search'):
    """Run a registered consumer on actual parent datasets using the common bridge engine."""
    from .registered_graph import execute_field_graph
    from .uploaded_resources import configured_acquisition
    from .dag import DAGError

    if retained is not None and cohort.get('conditioning_role') == 'degraded_product':
        raise DAGError('A degraded product cannot supply registered measured station observations',
                       details={'kind':'missing_resource','requirements':['measured station observations']})

    variable, unit = request['variable'], request['unit']
    xy = np.asarray(cohort['allxy'])
    labels = pd.DatetimeIndex(cohort['times']) if cohort.get('times') is not None else None
    if labels is not None and (not len(labels) or labels.hasnans or not labels.is_unique or not labels.is_monotonic_increasing):
        raise ValueError('Registered proposal needs actual ordered dates on the paired cohort')
    if labels is None and (not native_binding or registry.get(algorithm).spec.category in
            {'temporal_scale','temporal_statistics','irregular_time','temporal_reconstruction'} or algorithm == 'bridge.select_time'):
        raise ValueError('Registered proposal needs actual ordered dates on the paired cohort')
    n_times = len(labels) if labels is not None else (cohort.get('sources') or [cohort['y']])[0].shape[0]
    shape = (n_times, len(xy))
    meaning = request.get('temporal_semantics')
    coordinates = dict(point=np.arange(len(xy)), lat=('point', xy[:, 1]), lon=('point', xy[:, 0]))
    if labels is not None:
        coordinates['time'] = labels
    attrs = dict(units=unit, data_kind='continuous', spatial_semantics='point',
                 physical_variable=_task_quantity(request, cohort))
    if meaning:
        attrs['temporal_semantics'] = meaning
    sources = []
    for field, metadata in fields:
        if isinstance(field, xr.Dataset):
            sources.append(EcoDataBundle(field))
            continue
        if np.shape(field) != shape:
            raise ValueError('Registered proposal needs actual time-by-point field inputs')
        field_attrs = {**attrs, **metadata.get('source_attrs', {})}
        # An exact lookup at the center of a cell retains its area support.
        if field_attrs.get('spatial_semantics') not in {'cell_mean','cell_total','flux'}:
            field_attrs['spatial_semantics'] = 'point'
        ds = xr.Dataset({variable: (('time', 'point'), field, field_attrs)}, coords=coordinates,
                        attrs={'crs': 'EPSG:4326', 'source_id': metadata.get('source_id', 'paired')})
        if metadata.get('source_index') is not None:
            bounds = cohort.get('source_bounds', {}).get(metadata['source_index'])
            if bounds is not None:
                ds['time_bounds'] = bounds
        sources.append(EcoDataBundle(ds))
    station_table = None
    if retained is not None:
        stations = np.asarray(cohort['sxy'])
        if np.shape(retained) != (n_times, len(stations)):
            raise ValueError('Retained observations do not match the paired dates and station coordinates')
        if native_binding:
            # This established binding fits spatial relations to station means of the retained frames.
            splits = np.full(len(stations), 'train', dtype=object)
            if algorithm == 'fusion.quality_aware' and len(stations) >= 6:
                splits[max(3, int(0.7 * len(stations))):] = 'validation'
            station_table = pd.DataFrame(dict(longitude=stations[:,0], latitude=stations[:,1],
                value=np.nanmean(retained, axis=0), unit=unit, split=splits, qc_flag='VALID'))
        else:
            station_table = pd.DataFrame(dict(
                time=np.repeat(labels, len(stations)), station_id=np.tile(np.arange(len(stations)).astype(str), len(labels)),
                longitude=np.tile(stations[:, 0], len(labels)), latitude=np.tile(stations[:, 1], len(labels)),
                value=np.asarray(retained).ravel(), unit=unit, split='train', qc_flag='VALID'))
    params = dict(request.get('parameters', {}), observation_crs='EPSG:4326', paired_target=True,
                  points_lat=xy[:, 1].tolist(), points_lon=xy[:, 0].tolist(),
                  unit=unit, allow_training=bool(request.get('allow_training')), allow_method_replanning=False)
    params.setdefault('target_unit', unit)
    if request.get('target_time_frequency'):
        params.setdefault('target_time_frequency', request['target_time_frequency'])
    if algorithm == 'fusion.primary_weighted_mean':
        params.setdefault('primary_share', 0.75)
        params.setdefault('primary_index', 0)
    elif algorithm == 'fusion.series_missing_fallback':
        params.setdefault('primary_index', 0)
    elif algorithm == 'constraint.declared_range_projection':
        params.setdefault('target_valid_range', [0.0 if request.get('nonnegative', True) else -1e6, 1e6])
    context = AlgorithmContext(tuple(sources), variable, 'continuous', observations=station_table,
        target_lat=cohort.get('target_lat', request.get('target_lat')),
        target_lon=cohort.get('target_lon', request.get('target_lon')),
        auxiliaries=tuple(cohort.get('auxiliary_fields', ())),
        parameters=params, model_constraints={'unit': unit, 'nonnegative': bool(request.get('nonnegative', native_binding))})
    direct = dict(nodes=[dict(id='consumer', algorithm=algorithm, parameters=parameters,
                              parents=[f'source:{i}' for i in range(len(sources))])], output='consumer')
    graph = frozen_graph if frozen_graph is not None else direct
    if graph.get('output') != 'consumer' or not any(node['id'] == 'consumer' and
            node['algorithm'] == algorithm and node['parameters'] == parameters for node in graph['nodes']):
        raise ValueError('Frozen bridge graph disagrees with the selected consumer or its parameters')
    if frozen_graph is not None:
        origins = {f'source:{i}': f'source:{i}' for i in range(len(sources))}
        for node in graph['nodes']:
            if node['id'] == 'consumer' and [origins.get(parent) for parent in node['parents']] != direct['nodes'][0]['parents']:
                raise ValueError('Frozen bridge graph changed the ordered field bindings')
            origins[node['id']] = origins.get(node['parents'][0])
    acquisition = configured_acquisition(request.get('resource_acquisition'))
    missing_observation_times = []
    if native_binding and retained is not None and 'auxiliary_drift_fusion' in registry.get(algorithm).spec.capabilities:
        # Spatial drift kriging returns one field per call. Fit each retained frame separately;
        # assigning the same time-mean estimate to every date would change the experiment.
        from dataclasses import replace

        slices = []
        fitted_frames = []
        frame_labels = labels if labels is not None else pd.RangeIndex(n_times)
        for i in range(n_times):
            if not np.isfinite(retained[i]).any():
                missing_observation_times.append(frame_labels[i])
                continue
            if labels is None and any('time' in ds.dims for ds in context.auxiliaries):
                raise ValueError('A time-dependent auxiliary needs actual dates on the retained frames')
            snapshot = replace(context,
                sources=tuple(EcoDataBundle(s.dataset.isel(time=i,drop=True)) for s in sources),
                observations=station_table.assign(value=retained[i]),target_lat=None,target_lon=None,
                auxiliaries=tuple(ds.sel(time=labels[i],drop=True) if 'time' in ds.dims else ds
                                  for ds in context.auxiliaries))
            output, trace = execute_field_graph(graph, registry, snapshot,
                auto_bridge=allow_planning and frozen_graph is None and not fitted_frames,
                prebridged=frozen_graph is not None or bool(fitted_frames),
                resource_acquisition=acquisition, account=account, phase=phase)
            graph = trace[-1].get('resolved_graph', graph)
            slices.append(output)
            fitted_frames.append(i)
        if not slices:
            raise DAGError('No valid retained station observations at any target time',
                           details={'kind': 'missing_resource', 'requirements': ['measured station observations']})
        # Keep empty frames on their original times. They are still missing if the
        # scorer has labels there; deployment may retain verified original background.
        output = xr.concat(slices, dim=pd.Index(frame_labels.take(fitted_frames),name='time'),
                           coords='minimal', compat='equals', join='exact')
        output = output.reindex(time=frame_labels)
        if labels is None:
            output = output.drop_vars('time')
    else:
        output, trace = execute_field_graph(graph, registry, context, auto_bridge=allow_planning and frozen_graph is None,
            prebridged=frozen_graph is not None, resource_acquisition=acquisition, account=account, phase=phase)
    resolved = trace[-1].get('resolved_graph', graph)
    detail = dict(resolved_field_graph=resolved, registry_trace=trace, reference_used=False)
    if missing_observation_times:
        detail['no_retained_observations_at'] = [str(time) for time in missing_observation_times]
    return output, detail


def _task_quantity(request, cohort):
    quantities = {a['physical_variable'] for a in cohort.get('source_attrs', ()) if a.get('physical_variable')}
    if 'physical_variable' not in request and len(quantities) > 1:
        raise ValueError('Task fields have conflicting physical quantities')
    return request.get('physical_variable') or next(iter(quantities), request['variable'])


def paired_output(dataset, cohort, request):
    """Check the native scorer's real target geometry, units and time support at its boundary."""
    from pyproj import CRS

    variable, unit = request['variable'], request['unit']
    xy = np.asarray(cohort['allxy'])
    expected = dict(point=np.arange(len(xy)), lat=xy[:, 1], lon=xy[:, 0])
    if cohort.get('times') is not None:
        expected['time'] = pd.DatetimeIndex(cohort['times']).values
    field = dataset.get(variable)
    if field is None or set(field.dims) != {'time', 'point'} or field.attrs.get('units') != unit:
        raise ValueError('Output needs an adapter back to the paired time/point field and task unit')
    if 'time' not in expected and ('time' in field.coords or
            field.sizes['time'] != (cohort.get('sources') or [cohort['y']])[0].shape[0]):
        raise ValueError('Output changed the unlabeled frame axis')
    if not dataset.attrs.get('crs') or not CRS.from_user_input(dataset.attrs['crs']).equals(CRS.from_epsg(4326)):
        raise ValueError('Output CRS differs from the paired target')
    if any(name not in field.coords or not np.array_equal(field[name].values, values) for name, values in expected.items()):
        raise ValueError('Output changed the target dates or locations')
    meaning = request.get('temporal_semantics')
    quantity = _task_quantity(request, cohort)
    source_support = {a.get('spatial_semantics') for a in cohort.get('source_attrs', ())}
    supported = {'point'} | (source_support & {'cell_mean','cell_total','flux'})
    if (meaning and field.attrs.get('temporal_semantics') != meaning
            or field.attrs.get('spatial_semantics') not in supported
            or field.attrs.get('physical_variable') != quantity):
        raise ValueError('Output changed the paired physical or temporal support')
    return np.asarray(field.transpose('time', 'point'), dtype=float)


def adapt_paired_output(registry, dataset, cohort, request, *, frozen_graph=None, allow_planning=True, account=None, phase='search'):
    """Adapt the registered dataset to the native scorer's declared point and unit contract."""
    from .ape_planner import plan_operations
    from .graph_bridges import materialize_parent_bridges
    from .port_contracts import KIND_POINT_TABLE, PortSpec, PortState, suggest_bridge_sequence
    from .registered_graph import execute_field_graph

    direct = dict(nodes=[], output='source:0')
    graph = frozen_graph if frozen_graph is not None else direct
    if graph == direct:
        try:
            return paired_output(dataset, cohort, request), dict(resolved_paired_graph=direct)
        except ValueError as exc:
            if frozen_graph is not None or not allow_planning:
                raise
            boundary_error = str(exc)
    else:
        boundary_error = 'Frozen output adaptation does not match the current spatial field'
    state = PortState.from_dataset(dataset, request['variable'])
    steps = suggest_bridge_sequence(state, PortSpec(name='paired', accepted_kinds=(KIND_POINT_TABLE,)),
                                    target_unit=request['unit'])
    if not steps or any(s['algorithm'] == 'bridge.grid_to_points' for s in steps) and (
            state.spatial_semantics != 'grid_estimate' or state.semantic_type != 'continuous'
            or not state.crs or not {'lat','lon'} <= set(state.dims)):
        raise ValueError(boundary_error)
    if frozen_graph is None:
        plans = plan_operations({0:steps}, {})
        if not plans:
            raise ValueError(boundary_error)
        nodes = materialize_parent_bridges(dict(id='paired', parents=['source:0']), plans[0], {'source:0'})[:-1]
        graph = dict(nodes=nodes, output=nodes[-1]['id'])
    else:
        allowed = [(step['algorithm'],step['parameters']) for step in steps]
        actual = [(node['algorithm'],node['parameters']) for node in graph['nodes']]
        if actual != allowed:
            raise ValueError(boundary_error)
    xy = np.asarray(cohort['allxy'])
    context = AlgorithmContext((EcoDataBundle(dataset),), request['variable'], 'continuous',
        parameters=dict(points_lat=xy[:,1].tolist(), points_lon=xy[:,0].tolist(), observation_crs='EPSG:4326'),
        model_constraints=dict(unit=request['unit']))
    output, trace = execute_field_graph(graph, registry, context, prebridged=True, account=account, phase=phase)
    return paired_output(output, cohort, request), dict(resolved_paired_graph=graph,
        paired_adaptation=dict(planner='APE', replayed=frozen_graph is not None, trace=trace))


if __name__=='__main__':
    import json,sys
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from ecodata.algorithms.platform_search import platform_registry
    folder=Path(sys.argv[1]);declaration=json.loads((folder/'request.json').read_text(encoding='utf8'))
    plugin=platform_registry().get(declaration['algorithm'])
    with np.load(folder/'input.npz',allow_pickle=False) as data,threadpool_limits(limits=1):
        result,report=_execute(plugin,data['values'],dict(allxy=data['allxy'],sxy=data['sxy']),declaration['request'],parameters=declaration.get('parameters'))
    np.savez(folder/'output.npz',values=result)
    (folder/'report.json').write_text(json.dumps(report,default=str),encoding='utf8')
