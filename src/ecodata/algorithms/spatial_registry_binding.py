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
    return {spec.id:spec for spec in registry.specs()
            if spec.status=='available' and spec.category=='observation_interpolation'
            and spec.requires_observations}


def field_operations(registry):
    """Discover all compatible unary/binary registry field operators dynamically."""
    from ecodata.algorithms.port_contracts import is_executable_plugin

    excluded_categories = {
        "validation",
        "model_preprocessing",
        "observation_interpolation",
        "multi_source_feature_extraction",
        "multi_source_feature_preparation",
        "learned_reconstruction",
        "learned_climate_downscaling",
        "morphology_bridge",
        "vertical_interpolation",
    }
    excluded_ids = {
        # Requires externally pre-fitted chronological state dictionary.
        "bias.prior_series_affine",
        "bias.prior_series_ratio",
        "bias.prior_series_monthly_ratio",
        # Explicitly bound grid+station or auxiliary-named adapters handled elsewhere.
        "fusion.station_grid_affine",
        "fusion.station_grid_ratio",
        "fusion.station_grid_monthly_ratio",
        "fusion.station_rf_background",
        "fusion.station_rf_weather",
        "fusion.station_rf_joint",
        "fusion.residual",
        "fusion.spatiotemporal_detail",
        "fusion.visible_anchor_residual",
        "fusion.starfm",
        "downscale.qp",
    }
    out = {}
    for spec in registry.specs():
        if spec.category in excluded_categories or spec.id in excluded_ids:
            continue
        if "continuous" not in tuple(spec.semantic_types or ()):
            continue
        plugin = registry.get(spec.id)
        if not is_executable_plugin(spec, plugin):
            continue
        arity = spec.input_contract.get("source_arity") or spec.input_contract.get("min_sources") or 1
        if not isinstance(arity, int) or arity not in (1, 2):
            continue
        # Only admit operators executable on paired (time, point) or bridgeable grid streams.
        if spec.category in {
            "quality_control",
            "raster_constraint",
            "unit_conversion",
            "bias_correction",
            "multi_source_fusion",
            "temporal_scale",
            "temporal_reconstruction",
            "spatial_filter",
        }:
            out[spec.id] = spec
    return out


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


def _execute(plugin, values, cohort, request, *, parameters=None):
    xy=cohort['allxy'];station=cohort['sxy']
    # Upstream station kernels already evaluate points. Do not expand N paired
    # queries into an N x N rectangular grid containing unrequested locations.
    template=xr.Dataset({request['variable']:('point',np.full(len(xy),np.nan))},
        coords=dict(point=np.arange(len(xy)),lat=('point',xy[:,1]),lon=('point',xy[:,0])),attrs=dict(crs='EPSG:4326'))
    template[request['variable']].attrs=dict(units=request['unit'],data_kind='continuous',spatial_semantics='point')
    merged_params = dict(observation_crs='EPSG:4326', paired_target=True)
    if parameters:
        for k, v in parameters.items():
            if v is not None:
                merged_params[k] = v
    result=[];reports=[]
    for row in values:
        observations=pd.DataFrame(dict(longitude=station[:,0],latitude=station[:,1],value=row,
            unit=request['unit'],split='train'))
        context=AlgorithmContext((EcoDataBundle(template),),request['variable'],'continuous',
            observations=observations,parameters=merged_params,
            model_constraints=dict(unit=request['unit']))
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
    unit = request['unit']
    xy = cohort['allxy']
    n_times = parent_arrays[0].shape[0]
    times = pd.date_range('2000-01-01', periods=n_times, freq='D')

    # Separate field inputs vs optional trailing retained observation matrix.
    expects_obs_edge = bool(plugin.spec.requires_observations and len(parent_arrays) >= 2 and parent_arrays[-1].shape == (n_times, len(cohort.get('sxy', ()))))
    field_arrays = parent_arrays[:-1] if expects_obs_edge else parent_arrays

    sources = []
    for idx, arr in enumerate(field_arrays):
        ds = xr.Dataset(
            {variable: (('time', 'point'), np.asarray(arr, dtype=float),
                        dict(units=unit, physical_variable=request.get('physical_variable') or variable,
                             data_kind='continuous', spatial_semantics='point', temporal_semantics='instantaneous'))},
            coords=dict(time=times, point=np.arange(len(xy)), lat=('point', xy[:, 1]), lon=('point', xy[:, 0])),
            attrs=dict(crs='EPSG:4326', source_id=f'paired-{idx}'),
        )
        sources.append(EcoDataBundle(ds))

    observations = None
    if plugin.spec.requires_observations and 'sxy' in cohort and (expects_obs_edge or 'y' in cohort):
        sxy = cohort['sxy']
        y_mat = parent_arrays[-1] if expects_obs_edge else cohort['y']
        mean_y = np.nanmean(np.asarray(y_mat, dtype=float), axis=0)
        observations = pd.DataFrame({
            'longitude': sxy[:, 0],
            'latitude': sxy[:, 1],
            'value': mean_y,
            'unit': unit,
            'split': 'train',
            'qc_flag': 'VALID',
        })

    constraints = dict(unit=unit, nonnegative=bool(request.get('nonnegative', True)))
    params = dict(parameters or {})
    if plugin.spec.id == 'fusion.primary_weighted_mean':
        params.setdefault('primary_index', 0)
        params.setdefault('primary_share', 0.75)
    elif plugin.spec.id == 'fusion.series_missing_fallback':
        params.setdefault('primary_index', 0)
    elif plugin.spec.id == 'units.harmonize':
        params.setdefault('target_unit', unit)
    elif plugin.spec.id == 'constraint.declared_range_projection':
        lo = 0.0 if constraints['nonnegative'] else -1e6
        params.setdefault('target_valid_range', [lo, 1e6])
    elif plugin.spec.id in {'temporal.semantic', 'temporal.semantic_resample'}:
        params.setdefault('target_time_frequency', '1D')

    context = AlgorithmContext(
        tuple(sources), variable, 'continuous', observations=observations, parameters=params, model_constraints=constraints
    )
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
