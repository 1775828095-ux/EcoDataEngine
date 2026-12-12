"""Reproduce second-batch desktop blockers and fail-closed contract checks."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.bridges import ExactTimeWindowBridge
from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import make_field_workflow_protocol, field_workflow_option
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_sampling import Window

V='temperature'
CLOCK=pd.date_range('2025-06-01',periods=240,freq='h')
LAT=30.025+np.arange(10)*.05
LON=LAT+80
SLAT=(LAT[::2]+LAT[1::2])/2
SLON=(LON[::2]+LON[1::2])/2

def grid(values, *, unit='K', lat=LAT, lon=LON, times=None, identity='app'):
    return xr.Dataset({V:(('lat','lon') if times is None else ('time','lat','lon'),np.asarray(values,float),{
        'units':unit,'physical_variable':'air_temperature','standard_name':'air_temperature',
        'data_kind':'continuous','spatial_semantics':'grid_estimate',
        'temporal_semantics':'instantaneous','time_basis':'UTC'})},
        coords={**dict(lat=lat,lon=lon),**({'time':times} if times is not None else {})},
        attrs=dict(crs='EPSG:4326',source_id=identity,time_basis='UTC'))

def node(name,op,parents,**parameters):
    return dict(id=name,algorithm=op,parents=parents,parameters=parameters)

def graph(a,b,*more):
    return {'nodes':[a,b,*more],'output':(more[-1] if more else b)['id']}

def checked(tmp, files, graph, *, resource=None, reference=None):
    for name,ds in files.items():
        ds.to_netcdf(tmp/name)
    scan,_=Scanner().scan(tmp)
    ids={}
    for i, row in enumerate(scan['rows'],1):
        field,= [(j,f) for j,f in enumerate(row['fields'],1) if f['name']==V]
        ids[row['name']]=f'D{i}.F{field[0]}'
    proto=make_field_workflow_protocol(scan,{'fields':list(ids.values())},{},{})
    for nd in graph['nodes']:
        nd['parents']=[ids.get(parent,parent) for parent in nd['parents']]
    kwargs={'graph':graph}
    if resource:kwargs['resource_bindings']={role:ids[f] for role,f in resource.items()}
    if reference:kwargs['acceptance_reference']=ids[reference]
    row=field_workflow_option(kwargs,{'id':'batch002-regression','field_workflow_protocol':proto})
    return scan,row

@pytest.mark.parametrize('method',['spatial.xarray_max','spatial.regrid.bilinear'])
def test_actual_desktop_reads_declared_upstream_kelvin_after_unit_preserving_spatial_alg(tmp_path,method):
    warm=6.+np.arange(100,dtype=float).reshape(10,10)/16
    scan,row=checked(tmp_path,{'a.nc':grid(warm,unit='degC'),'geometry.nc':grid(
        np.zeros((5,5)),lat=SLAT,lon=SLON,identity='checked-geometry')},
        graph(node('a','units.harmonize',['a.nc'],target_unit='K'),node('b',method,['a'])),
        resource={'target_grid':'geometry.nc'})
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    actual=field_workflows.selected_result(scan,row)
    with xr.open_dataset(BytesIO(actual['files'][0][1])) as product:
        assert product[V].attrs['units']=='K'
        expected=warm.reshape(5,2,5,2)
        expected=expected.max((1,3)) if method.endswith('_max') else expected.mean((1,3))
        np.testing.assert_allclose(product[V].values,expected+273.15)

def test_last_explicit_converter_wins_after_a_unit_preserving_alg():
    raw=grid(280+np.arange(100).reshape(10,10)/16)
    ctx=AlgorithmContext((EcoDataBundle(raw),),V,'continuous',target_lat=tuple(SLAT),target_lon=tuple(SLON))
    op=graph(node('a','units.harmonize',['source:0'],target_unit='degC'),
             node('b','spatial.regrid.bilinear',['a']),node('c','units.harmonize',['b'],target_unit='degF'))
    result=UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,op,auto_bridge=False)
    expected=(raw[V].values.reshape(5,2,5,2).mean((1,3))-273.15)*1.8+32
    assert result.data.dataset[V].attrs['units']=='degF'
    np.testing.assert_allclose(result.data.dataset[V].values,expected)

class FaultyUnit:
    spec=AlgorithmSpec('test.unexpected_unit','wrong test unit','1','spatial_filter','available',
                       ('rectilinear_grid',),('continuous',),input_contract={'source_arity':1})
    def compatibility(self,ctx):return Compatibility(True,())
    def run(self,ctx):
        bundle=ctx.sources[0]
        data=bundle.dataset.assign({V:bundle.dataset[V].assign_attrs(units='degC')})
        return AlgorithmResult(EcoDataBundle(data),self.spec.id,{})

class UncheckedFusion:
    spec=AlgorithmSpec('test.unchecked_fusion','unsafe test fixture, not an available method','1','multi_source_fusion','available',
                       ('rectilinear_grid',),('continuous',),input_contract={'source_arity':2})
    def compatibility(self,ctx):return Compatibility(True,())
    def run(self,ctx):
        return AlgorithmResult(EcoDataBundle(ctx.sources[0].dataset),self.spec.id,{})

def test_wrong_B_unit_cannot_claim_it_is_its_own_contract():
    raw=grid(np.full((10,10),6.),unit='degC')
    registry=platform_registry()
    registry.register(FaultyUnit())
    op=graph(node('a','units.harmonize',['source:0'],target_unit='K'),
             node('b',FaultyUnit.spec.id,['a']))
    ctx=AlgorithmContext((EcoDataBundle(raw),),V,'continuous')
    with pytest.raises(Exception,match='单位缺失或意外改变'):
        UnifiedAlgorithmPipeline(registry).run_graph(ctx,op,auto_bridge=False)

def test_declared_mixed_branch_scales_are_rejected_even_if_plugin_would_return_valid_kelvin():
    first=grid(np.full((10,10),6.),unit='degC')
    peer=grid(np.full((10,10),8.),unit='degC',identity='peer')
    registry=platform_registry()
    registry.register(UncheckedFusion())
    ctx=AlgorithmContext((EcoDataBundle(first),EcoDataBundle(peer)),V,'continuous')
    op=graph(node('a','units.harmonize',['source:0'],target_unit='K'),
             node('b',UncheckedFusion.spec.id,['a','source:1']))
    with pytest.raises(Exception,match='融合分支的单位口径不一致'):
        UnifiedAlgorithmPipeline(registry).run_graph(ctx,op,auto_bridge=False)

def analytic_target(times):
    # Separately specified linear law and a task-defined validity limit.
    hour=((times-CLOCK[0])/pd.Timedelta(hours=1)).to_numpy()
    position=np.add.outer(np.arange(10)*10,np.arange(10))/16.
    return np.minimum(280.+hour[:,None,None]*.4+position[None,:,:],360.)

def timed_case(tmp_path,*,removed=None,choose_only_dev=False,hold_reference=True,sample_points=False):
    vals=np.arange(240)[:,None,None]*.4+np.arange(100).reshape(1,10,10)/16+280.
    ds=grid(vals,times=CLOCK)
    if removed is not None:ds=ds.sel(time=ds.time.values[ds.time.values!=np.datetime64(removed)])
    geometry=grid(np.ones((2,2)),lat=LAT[[0,2]],lon=LON[[0,2]],identity='sample-point-coordinates')
    desired=CLOCK[::2]
    if choose_only_dev:desired=desired[desired<CLOCK[0]+pd.Timedelta(days=3)]
    files={'app.nc':ds}
    if sample_points:files['coordinates.nc']=geometry
    if hold_reference:
        target=grid(analytic_target(desired),times=desired,identity='independent-known-law-reference')
        target.attrs.update(source_role='independent_validation',split='holdout')
        files['reference.nc']=target
    method=node('b','bridge.grid_to_points',['a'],method='nearest') if sample_points else node(
        'b','constraint.declared_range_projection',['a'],target_valid_range=[250.,360.])
    op=graph(node('a','bridge.select_time',['app.nc'],timestamps=list(map(str,desired))),method)
    scan,row=checked(tmp_path,files,op,resource={'sample_points':'coordinates.nc'} if sample_points else None,
                     reference='reference.nc' if hold_reference else None)
    return scan,row,desired

def test_desktop_timestamps_are_partitioned_without_mutating_full_graph_or_exposing_acceptance(tmp_path):
    scan,row,desired=timed_case(tmp_path)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    frozen=row['_workflow_frozen']
    assert frozen['graph']['nodes'][0]['parameters']['timestamps']==list(map(str,desired))
    lock=scan['_workflow_sample_locks'][(row['task'],V)]
    assert set(lock.days).isdisjoint(*scan['_workflow_development_days'].values())
    assert set(lock.window.members)==set(lock.days)
    result=field_workflows.selected_result(scan,row)
    verdict=result['original_report'][0]['formal_acceptance']['score']
    assert verdict['status']=='scored'
    assert verdict['pairs']==12*100*len(lock.days)
    assert verdict['rmse']<1e-10
    with xr.open_dataset(BytesIO(result['files'][0][1])) as product:
        np.testing.assert_array_equal(product.time.values,desired.values)
        np.testing.assert_allclose(product[V].values,analytic_target(desired))

def test_actual_grid_point_route_runs_both_phases_and_exports_full_clock_without_claiming_accuracy(tmp_path):
    scan,row,desired=timed_case(tmp_path,hold_reference=False,sample_points=True)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    result=field_workflows.selected_result(scan,row)
    assert result['original_report'][0]['formal_acceptance']['score']['status']=='not_scored'
    with xr.open_dataset(BytesIO(result['files'][0][1])) as product:
        np.testing.assert_array_equal(product.time.values,desired.values)
        assert product[V].shape==(120,4)


def test_missing_explicit_in_window_timestamp_is_not_silently_removed(tmp_path):
    scan,row,_=timed_case(tmp_path,removed='2025-06-02T02:00:00',hold_reference=False)
    field_workflows.verify(scan,[row])
    assert not row['field_trial_passed']
    assert 'cannot fill missing target labels' in row['description']

def test_empty_acceptance_scope_fails_without_changing_held_days(tmp_path):
    scan,row,_=timed_case(tmp_path,choose_only_dev=True,hold_reference=False)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    lock=scan['_workflow_sample_locks'][(row['task'],V)]
    with pytest.raises(Exception,match='No explicitly selected timestamp belongs to this workflow phase window'):
        field_workflows.selected_result(scan,row)
    assert scan['_workflow_sample_locks'][(row['task'],V)]==lock

def test_sparse_locked_days_filter_by_ledger_not_by_any_available_coordinate():
    days=('2025-06-01','2025-06-03')
    window=Window('2025-06-01','2025-06-04',days)
    dates=pd.date_range('2025-06-01',periods=3,freq='D')
    raw=grid(np.broadcast_to(np.arange(3,dtype=float).reshape(3,1,1),(3,10,10)),times=dates)
    ctx=AlgorithmContext((EcoDataBundle(raw),),V,'continuous',parameters={
        'timestamps':list(map(str,dates)),'_workflow_calendar_window':(window.start,window.stop,window.members)})
    selected=ExactTimeWindowBridge().run(ctx).data.dataset
    np.testing.assert_array_equal(window.indices(dates.values),[0,2])
    np.testing.assert_array_equal(selected.time.values,dates.values[[0,2]])
