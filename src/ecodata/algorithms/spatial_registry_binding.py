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
    """Compatible unary/binary field operators that can compose over paired spatial matrices."""
    candidates = (
        "constraint.series_nonnegative",
        "constraint.declared_range_projection",
        "fusion.primary_weighted_mean",
        "fusion.series_missing_fallback",
        "units.harmonize",
    )
    out = {}
    for identifier in candidates:
        try:
            spec = registry.get(identifier).spec
            if spec.status == "available":
                out[identifier] = spec
        except KeyError:
            pass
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
    """Execute a unary or binary registry field plugin over paired (time, point) matrices."""
    variable = request['variable']
    unit = request['unit']
    xy = cohort['allxy']
    n_times = parent_arrays[0].shape[0]
    times = pd.date_range('2000-01-01', periods=n_times, freq='D')
    sources = []
    for idx, arr in enumerate(parent_arrays):
        ds = xr.Dataset(
            {variable: (('time', 'point'), np.asarray(arr, dtype=float),
                        dict(units=unit, physical_variable=request.get('physical_variable') or variable,
                             data_kind='continuous', spatial_semantics='point', temporal_semantics='instantaneous'))},
            coords=dict(time=times, point=np.arange(len(xy)), lat=('point', xy[:, 1]), lon=('point', xy[:, 0])),
            attrs=dict(crs='EPSG:4326', source_id=f'paired-{idx}'),
        )
        sources.append(EcoDataBundle(ds))
    constraints = dict(unit=unit, nonnegative=bool(request.get('nonnegative', True)))
    params = dict(parameters or {})
    if plugin.spec.id == 'fusion.primary_weighted_mean':
        params.setdefault('primary_index', 0)
        params.setdefault('primary_share', 0.75)
    elif plugin.spec.id == 'fusion.series_missing_fallback':
        params.setdefault('primary_index', 0)
    context = AlgorithmContext(tuple(sources), variable, 'continuous', parameters=params, model_constraints=constraints)
    check = plugin.compatibility(context)
    if not check.eligible:
        raise ValueError(f"Actual paired field contract rejected {plugin.spec.id}: {check.reasons}")
    product = plugin.run(context)
    out_arr = product.data.dataset[variable].transpose('time', 'point').values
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
