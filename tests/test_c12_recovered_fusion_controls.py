from dataclasses import replace
from io import BytesIO
import json,os
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import verify,selected_result
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import swap
from test_fix50_cycle005_fusion_pairs import checked_area
from test_fix50_cycle008_fusion_pairs import setup_native
from test_fix50_cycle010_fusion_pairs import saved
from test_fix50_cycle011_fusion_pairs import input_pair,qdm_scene
from test_c12_recovered_area_fusion import assets,V,MASK,DQM
import test_remediation50_cycle009_native_station_covariates as f

A='baseline.temporal_linear'; B='raster_task.coarse_consistency'; W='fusion.primary_weighted_mean'

@pytest.mark.parametrize('alt',[False,True])
@pytest.mark.parametrize('identifier,stat',[('11-083','mean'),('11-098','min')])
def test_c12_restored_reducer(monkeypatch,tmp_path,alt,identifier,stat):
    name='spatial.xarray_'+stat; sink='fusion.station_grid_affine'; mode='mean' if stat=='mean' else 'max'
    monkeypatch.setitem(f.CASES,identifier,(name,sink,mode))
    def execute(label,*,delta=0.,obs=0.,explicit=False,bypass=False,reject=False):
        folder=tmp_path/label
        scan,row,gauge,_,_=f.fixture(folder,identifier,alt=alt,a=delta,b=obs,explicit=explicit,bypass=bypass)
        verify(scan,[row])
        if reject:
            assert not row['field_trial_passed'];return row['field_trials'][-1]
        assert row['field_trial_passed'],row['field_trials']
        final=selected_result(scan,row)
        with xr.open_dataset(BytesIO(final['files'][0][1])) as nc:
            out=nc[f.V].values[:,0,0].copy(); known=np.isfinite(gauge[f.V].values[:,0,0])
            np.testing.assert_array_equal(out[known],gauge[f.V].values[:,0,0][known]);np.testing.assert_array_equal(nc.time_bounds,gauge.time_bounds)
        with xr.open_dataset(folder/f.APP) as j,xr.open_dataset(folder/f.HIST) as h,xr.open_dataset(folder/f.PRIOR) as target:
            if bypass:
                active,earlier=(s[f.V].sel(lat=float(gauge.lat.item()),lon=float(gauge.lon.item()),method='nearest').values for s in (j,h))
            else:
                func=np.mean if stat=='mean' else np.min
                active,earlier=(func(s[f.V].values[:,:2,:2],axis=(1,2)) for s in (j,h))
            expected=np.polyval(np.polyfit(earlier,target[f.V].values[:,0,0],1),active)
        np.testing.assert_allclose(out[f.FILL],expected[f.FILL],atol=3e-8,rtol=0)
        return out
    if os.getenv('C12_SEALED')=='1':
        execute('old-explicit',explicit=True,reject=stat=='min'); print(json.dumps(dict(original_id=identifier,variant=alt,baseline_refusal=execute('old-auto',reject=True),explicit_old_numeric=stat=='mean'),default=str));return
    x=execute('now'); y=execute('A-only',delta=-4.4); z=execute('B-only',obs=.43)
    raw=execute('bypass',bypass=True); raw_p=execute('bypass-A-only',delta=-4.4,bypass=True)
    np.testing.assert_array_equal(raw,raw_p); np.testing.assert_array_equal(np.flatnonzero(abs(y-x)>1e-8),f.FILL[:1]); np.testing.assert_array_equal(np.flatnonzero(abs(z-x)>1e-8),f.FILL)
    print(json.dumps(dict(original_id=identifier,variant=alt,A_only=float(abs(y-x).max()),B_only=float(abs(z-x).max()),netcdf=True,desktop=True)))

@pytest.mark.parametrize('i',[0,1])
def test_c12_area_time_real_stencil(i):
    c,base,_,fine,coarse=setup_native('09-023',i);v=c.variable
    t=base.time.values.astype('datetime64[ns]')+np.arange(5)*np.timedelta64(1,'h')
    j,k=np.indices((fine.lat.size,fine.lon.size)); real=278.4+.62*j+.35*k+.094*j*k+.12*np.cos(j*k+i)
    z=np.stack([real+.44*n+.09*j*np.sin(n) for n in range(len(t))]);z[2,1,1]=np.nan
    src=fine.drop_vars(list(q for q in fine.data_vars if not q.endswith('bounds'))).assign_coords(time=xr.DataArray(t,dims='time',attrs=dict(time_basis='UTC')))
    src.attrs.update(source_role='forecast',source_id='original bounded fine hourly forecast',time_basis='UTC')
    src[v]=(('time','lat','lon'),z,dict(base[v].attrs,source_role='forecast'))
    coarse=coarse.assign_coords(time=xr.DataArray(t[2],attrs=dict(time_basis='UTC')))
    c=replace(swap(c,src),parameters={'coarse_reference':coarse},target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values))
    a=('A',A,['source:0'],{}); b=('B',B,['A'],{}); flow=graph(a,b)
    actual=run(c,graph(a)).data.dataset; assert actual[v].values[2,1,1]==pytest.approx((z[1,1,1]+z[3,1,1])/2)
    if os.getenv('C12_SEALED')=='1':
        with pytest.raises(DAGError):run(c,flow)
        old=run(c,graph(a,('T','bridge.select_time',['A'],{'timestamps':[str(t[2])]}),('B',B,['T'],{}))).data.dataset
        assert checked_area(saved(old,v),coarse,v)<1e-7
        print(json.dumps(dict(original_id='11-082',variant=i,old_exact_converter_numeric=True)))
        return
    out=run(c,flow);d=out.data.dataset
    assert backend_report(out,B)['independent_measured_coarse_areas']
    u=src.copy(deep=True);u[v].values[1,1,1]+=.83
    g=coarse.copy(deep=True);g[v].values[1,0]+=.37
    aa=run(swap(c,u),flow).data.dataset; bb=run(replace(c,parameters={'coarse_reference':g}),flow).data.dataset
    av=float(abs(aa[v]-d[v]).max()); bv=float(abs(bb[v]-d[v]).max())
    assert av>.09 and bv>.09
    nc=saved(d,v); err=checked_area(nc,coarse,v)
    assert err<1e-7 and nc.actual_interpolated_model_cells_before_coarse_constraint.sum()==1
    for invalid in (coarse.assign_attrs(source_role='simulation'),coarse.assign_attrs(partition='holdout'),coarse.assign_attrs(source_id=src.attrs['source_id']),coarse.assign_coords(time=coarse.time+np.timedelta64(17,'m'))):
        with pytest.raises((ValueError,DAGError)):run(replace(c,parameters={'coarse_reference':invalid}),flow)
    print(json.dumps(dict(original_id='11-082',variant=i,A_only=av,B_only=bv,netcdf=True,registered=True,area_error=err)))

@pytest.mark.parametrize('i',[0,1])
def test_c12_existing_dqm_fixed_actual_distinct_peer(i):
    app,p,c,v=qdm_scene(i)
    a=('A',DQM,['source:0'],dict(nquantiles=10,adjustment_kind='+')); b=('B',W,['A','source:1'],dict(primary_index=0,primary_share=.67)); flow=graph(a,b)
    active=run(c,graph(a)).data.dataset; exact=input_pair(c,p);before=run(exact,flow).data.dataset
    np.testing.assert_allclose(before[v],.67*active[v]+.33*p[v],atol=1e-9,rtol=0)
    old=c.parameters['prior_resources']['training_reference']; new=old.copy(deep=True);new[v].values+=.89
    changed=replace(exact,parameters={**c.parameters,'prior_resources':{**c.parameters['prior_resources'],'training_reference':new},'training_reference':new[v].assign_attrs(split='train',source_id=old.attrs['source_id'])})
    o=run(changed,flow).data.dataset; peer=p.copy(deep=True);peer[v].values+=.65
    pp=run(input_pair(c,peer),flow).data.dataset
    da=float(abs(o[v]-before[v]).max()); db=float(abs(pp[v]-before[v]).max())
    assert da>.05 and db==pytest.approx(.65*.33)
    net=saved(before,v);np.testing.assert_array_equal(net[v],before[v]);np.testing.assert_array_equal(net.time_bounds,app.time_bounds)
    if os.getenv('C12_SEALED')!='1':
        for bad in (p.assign_attrs(source_role='measured'),p.assign_attrs(source_id=old.attrs['source_id']),p.assign_attrs(partition='holdout')):
            with pytest.raises((ValueError,DAGError)):run(input_pair(c,bad),flow)
    print(json.dumps(dict(original_id='11-093',variant=i,A_only=da,B_only=db,netcdf=True,registered=True)))

@pytest.mark.parametrize('i',[0,1])
def test_c12_month_total_is_not_daily_point_background(tmp_path,i):
    data=assets(tmp_path/'sources',i,DQM)
    raw,old,site,earlier=[data[k] for k in ('A.nc','H.nc','P.nc','HP.nc')]
    ctx=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(site)),V,'continuous',target_lat=tuple(site.lat),target_lon=tuple(site.lon),model_constraints=dict(unit='mm/day',nonnegative=True),parameters=dict(allow_training=True,sampling='nearest',prior_resources={'historical_simulation':old,'training_reference':earlier}))
    b=('B','fusion.station_grid_monthly_ratio',['source:0','source:1'],{})
    correct=run(ctx,graph(b)).data.dataset; daily=saved(correct,V)
    measured=site[V].values[:,0,0]; kept=np.isfinite(measured)
    np.testing.assert_array_equal(daily[V].values[:,0,0][kept],measured[kept]); np.testing.assert_array_equal(daily.time_bounds,site.time_bounds)
    old2=earlier.copy(deep=True);old2[V].values+=.57
    altered=run(replace(ctx,parameters={**ctx.parameters,'prior_resources':{'historical_simulation':old,'training_reference':old2}}),graph(b)).data.dataset
    bd=(altered[V].values-daily[V].values).ravel(); assert float(abs(bd).max())>.1;np.testing.assert_array_equal(np.flatnonzero(abs(bd)>1e-9),MASK)
    day=raw.time_bounds.values[:,0]
    depth=raw.assign_coords(time=xr.DataArray(day,dims='time',attrs={'time_basis':'UTC','bounds':'time_bounds'})).copy(deep=True)
    depth[V].attrs.update(units='mm',temporal_semantics='interval_total',physical_definition='water equivalent depth per each actual complete UTC day')
    solo=replace(ctx,sources=(EcoDataBundle(depth),),model_constraints=dict(unit='mm',nonnegative=True))
    a=('A','temporal.xclim_statistics',['source:0'],dict(statistic='sum',target_frequency='MS',ape_complete_periods=True))
    month=run(solo,graph(a)).data.dataset; disk=saved(month,V)
    np.testing.assert_allclose(disk[V],depth[V].resample(time='MS').sum(),atol=1e-8,rtol=0)
    assert disk.time.size==12;np.testing.assert_array_equal(disk.time_bounds.values[:,0],pd.date_range(day[0],periods=12,freq='MS').values)
    shape=depth.copy(deep=True);shape[V].values[6,2,2]+=2.35
    alt=run(replace(solo,sources=(EcoDataBundle(shape),)),graph(a)).data.dataset
    assert float(abs(alt[V]-month[V]).max())==pytest.approx(2.35)
    with pytest.raises((ValueError,DAGError),match='daily|interval|time|UTC|support|history'):
        run(replace(solo,sources=(EcoDataBundle(depth),EcoDataBundle(site))),graph(a,('B',b[1],['A','source:1'],{})))
    print(json.dumps(dict(original_id='12-018',variant=i,real_months=12,guarded=True,individual_A_and_B_netcdf=True)))
