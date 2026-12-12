"""One genuine live UTC MetPy pressure plane, bounded nearest native gap only."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer
from ecodata.algorithms.dag import DAGError
from ecodata.desktop.pair_processing import artifact
from test_batch029_single_pressure_timed_linear_gap import scene,graph as pressure_graph,execute,VAR

def run_graph(*,levels=(875.,),detached=False):
    r=pressure_graph(targets=levels,detached=detached)
    r['nodes'][-1]['algorithm']='reconstruction.grid_gap_nearest'
    r['nodes'][-1]['parameters']={'grid_gap_recovery':True}
    return r

def original():
    d=scene()
    return d.assign_attrs(source_id='independent native model K pressure grid',source_role='model_estimate')

def test_093_actual_nearest_at_same_verified_level_and_time_with_readback():
    d=original()
    a=execute(d,pressure_graph(full=False)).data.dataset
    y=a[VAR].isel(pressure=0).values
    mask=np.isnan(y)
    assert np.argwhere(mask).tolist()==[[1,3,3]]
    o=execute(d,run_graph()).data.dataset
    np.testing.assert_array_equal(o.grid_gap_recovered,mask)
    np.testing.assert_array_equal(o[VAR].values[~mask],y[~mask])
    p,q=Transformer.from_crs('EPSG:4326','EPSG:32649',always_xy=True).transform(*np.meshgrid(d.lon,d.lat))
    coords=np.column_stack([p.ravel(),q.ravel()]);ans=coords.reshape(6,6,2)[3,3]
    dist=np.sum((coords-ans)**2,axis=1)
    dist[mask[1].ravel()]=np.inf
    i,j=np.unravel_index(int(np.argmin(dist)),(6,6))
    assert o[VAR].values[1,3,3]==pytest.approx(y[1,i,j],abs=1e-10)
    pert=d.copy(deep=True);pert[VAR].values[1,1,i,j]+=1.76
    new=execute(pert,run_graph()).data.dataset
    assert new[VAR].values[1,3,3]-o[VAR].values[1,3,3]==pytest.approx(1.32,abs=1e-9)
    assert o.pressure.ndim==0 and o.pressure.item()==875. and o.pressure.attrs['units']=='hPa'
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    f,_=artifact(o,'actual-isolated-physical-pressure-gap-nearest.nc',VAR)
    with xr.open_dataset(BytesIO(f[1])) as ds:
        xr.testing.assert_equal(ds[VAR],o[VAR]);xr.testing.assert_equal(ds.time_bounds,o.time_bounds)
        assert ds.pressure.item()==875.

def test_093_wrong_clock_layer_detached_or_edge_never_runs_pressure_nearest():
    raw=original()
    outside=raw.copy(deep=True);outside[VAR].values[1,1,0,0]=np.nan
    with pytest.raises(DAGError,match='isolated real interior'):
        execute(outside,run_graph())
    multi=run_graph(levels=(875.,925.))
    with pytest.raises(DAGError,match='one explicitly selected physical pressure'):
        execute(raw,multi)
    wrong=raw.copy(deep=True);wrong.time.attrs['timezone']='Asia/Shanghai'
    with pytest.raises(DAGError,match='physical UTC'):
        execute(wrong,run_graph())
    a=execute(raw,pressure_graph(full=False)).data.dataset
    file,_=artifact(a,'detached-metpy-same-level.nc',VAR)
    with xr.open_dataset(BytesIO(file[1])) as q:
        with pytest.raises(DAGError,match='actual single-level MetPy execution receipt'):
            execute(q.load(),run_graph(detached=True))

