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
        ds = xr.Dataset(
            {variable: (('time', 'point'), np.asarray(arr, dtype=float),
                        dict(units=unit, physical_variable=request.get('physical_variable') or variable,
                             data_kind='continuous', spatial_semantics='point', temporal_semantics='instantaneous'))},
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


def compatible_field_operations(registry, cohort, request):
    """Return subset of field_operations whose real plugin.compatibility() passes on this cohort."""
    fops = field_operations(registry)
    src_cnt = len(cohort.get('sources') or ())
    if not src_cnt:
        return {}
    s0 = cohort['sources'][0]
    s1 = cohort['sources'][1] if src_cnt >= 2 else s0
    compatible = {}
    for fid, spec in fops.items():
        from ecodata.algorithms.port_contracts import contract_for_spec, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE
        contract = contract_for_spec(spec, registry.get(fid))
        if contract.output_transform.get('kind') not in {None, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE}:
            # A paired evaluator cannot consume a grid-shaped output. That
            # operator remains discoverable in the general grid graph service.
            continue
        if spec.requires_training and not request.get('allow_training'):
            continue
        arity = spec.input_contract.get('source_arity') or spec.input_contract.get('min_sources') or 1
        if arity == 2 and src_cnt < 2 and not spec.requires_observations:
            continue
        parents = [s0, cohort['y']] if (spec.requires_observations and arity == 1 and 'y' in cohort) else ([s0, s1] if arity == 2 else [s0])
        plugin = registry.get(fid)
        try:
            ctx = _paired_field_context(plugin, parents, cohort, request)
            if plugin.compatibility(ctx).eligible:
                compatible[fid] = spec
        except Exception:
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
            if registry.get(identifier).compatibility(context).eligible:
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


def execute_field_op(plugin, parent_arrays, cohort, request, *, parameters=None):
    """Execute any unary or binary registry field plugin over paired (time, point) matrices."""
    variable = request['variable']
    xy = cohort['allxy']
    n_times = parent_arrays[0].shape[0]
    context = _paired_field_context(plugin, parent_arrays, cohort, request, parameters=parameters)
    check = plugin.compatibility(context)
    if not check.eligible:
        raise ValueError(f"Actual paired field contract rejected {plugin.spec.id}: {check.reasons}")
    product = plugin.run(context)
    out_arr = product.data.dataset[variable]
    if 'time' in out_arr.dims:
        out_arr = out_arr.transpose('time', 'point').values
    else:
        row = np.asarray(out_arr.transpose('point').values, dtype=float)
        out_arr = np.broadcast_to(row[None, :], (n_times, len(xy))).copy()
    return np.asarray(out_arr, dtype=float), dict(algorithm=plugin.spec.id, report=product.report, reference_used=False)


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
