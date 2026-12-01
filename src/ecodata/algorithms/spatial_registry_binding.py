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


def execute(plugin, values, cohort, request, *, timeout=None):
    if timeout is None:return _execute(plugin,values,cohort,request)
    import json,subprocess,sys
    from pathlib import Path
    from ecodata.core.temporary import TemporaryDirectory
    if not np.isfinite(timeout) or timeout<=0:raise ValueError('Positive station-kernel deadline required')
    with TemporaryDirectory(prefix='ecodata-station-call-') as temporary:
        folder=Path(temporary)
        np.savez(folder/'input.npz',values=values,allxy=cohort['allxy'],sxy=cohort['sxy'])
        (folder/'request.json').write_text(json.dumps(dict(algorithm=plugin.spec.id,request=request)),encoding='utf8')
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


def _execute(plugin, values, cohort, request):
    xy=cohort['allxy'];station=cohort['sxy']
    # Upstream station kernels already evaluate points. Do not expand N paired
    # queries into an N x N rectangular grid containing unrequested locations.
    template=xr.Dataset({request['variable']:('point',np.full(len(xy),np.nan))},
        coords=dict(point=np.arange(len(xy)),lat=('point',xy[:,1]),lon=('point',xy[:,0])),attrs=dict(crs='EPSG:4326'))
    template[request['variable']].attrs=dict(units=request['unit'],data_kind='continuous',spatial_semantics='point')
    result=[];reports=[]
    for row in values:
        observations=pd.DataFrame(dict(longitude=station[:,0],latitude=station[:,1],value=row,
            unit=request['unit'],split='train'))
        context=AlgorithmContext((EcoDataBundle(template),),request['variable'],'continuous',
            observations=observations,parameters=dict(observation_crs='EPSG:4326',paired_target=True),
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


if __name__=='__main__':
    import json,sys
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from ecodata.algorithms.platform_search import platform_registry
    folder=Path(sys.argv[1]);declaration=json.loads((folder/'request.json').read_text(encoding='utf8'))
    plugin=platform_registry().get(declaration['algorithm'])
    with np.load(folder/'input.npz',allow_pickle=False) as data,threadpool_limits(limits=1):
        result,report=_execute(plugin,data['values'],dict(allxy=data['allxy'],sxy=data['sxy']),declaration['request'])
    np.savez(folder/'output.npz',values=result)
    (folder/'report.json').write_text(json.dumps(report,default=str),encoding='utf8')
