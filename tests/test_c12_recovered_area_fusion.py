from hashlib import sha256
from io import BytesIO
import json,os
import numpy as np
import pytest
import xarray as xr
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_remediation50_cycle008_conservative_station import declare
from test_remediation50_cycle010_exact_historical_boundaries import earlier_same_area
from test_workflow_station_grid_pairs import _write
V='precip'; MODEL='original true area model'; POINT='separate actual surveyed point'; MASK=np.array([6,17,33])
DQM='bias.xsdba_dqm'; DYN='bias.dynamic_regime'; SCALE='bias.xsdba_scaling'

def assets(root,i,method,da=0.,db=0.,bad=None):
    root.mkdir(); n=365+i; old='2020-01-01' if i else '2018-01-01'; now='2024-01-01' if i else '2023-01-01'
    lat=np.arange(6)*.4+(63.8 if i else 57.5); lon=np.arange(6)*.4+(-39.2 if i else -113.1); coords=dict(lat=lat,lon=lon)
    dy,dx=(.172,.161) if method==DYN else (.067,.093)
    point=dict(lat=[lat[2]+dy],lon=[lon[2]+dx])
    t=np.arange(n)[:,None,None]; y,x=np.indices((6,6)); base=10.12+.31*(t%13)+.26*y+.43*x+.075*(x+y)**2
    def grid(date,earlier):
        d=_write(root,date+'.nc',MODEL,date,n,right=bool(i),role='historical_simulation' if earlier else None,link=MODEL if earlier else None)
        z=base+.31*earlier+(1.1+.04*x)*np.sin(.32*t+.19*y-.22*x)+.12*np.cos(.093*t+x*.42)
        if method==DYN:
            z+=2.37*np.sin(.197*t+.85*y+.71*x)+.73*np.cos(.43*t+.91*y-.32*x)+.41*y*y+.11*y*x
            z+=7.9+np.where(y<3,-5.2,5.9)+np.where(x<3,-2.6,4.1)+np.where(y<3,.57,1.72)*np.sin(.15*t+.81*x)
        attrs=dict(d[V].attrs,source_role='simulation',spatial_semantics='cell_mean',cell_methods='area: mean')
        return declare(d.drop_dims(['lat','lon']).assign_coords(**coords).assign({V:(('time','lat','lon'),z,attrs)}).assign_attrs(source_role='simulation'),coords,dict(lat=.4,lon=.4))
    app,hist=grid(now,False),grid(old,True)
    mx,oy=earlier_same_area(hist,V,shift=np.timedelta64(15 if bad=='overlap' else 746+17*i,'D'),obs_change=0.)
    q=mx[V].values
    if method==DYN:
        oy[V].values[:]=.68*q+6.2+1.83*np.sin(.15*q)+.14*np.cos(.25*t)+da*np.where(x+y>=5,2.51+.45*x+.25*y,-1.29+.19*x)[None]
    else:oy[V].values[:]+=da*(.95+.62*np.sin(.45*q)+.09*np.sin(.18*t))
    for kind,d in zip(('station_area_calibration_model','station_area_calibration_reference'),(mx,oy)):
        d.attrs.update(ecodata_resource_role=kind,ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    spot=_write(root,'spot.nc',POINT,now,n,station=True,station_id=POINT,right=bool(i),role='observations',link=MODEL,holes=tuple(MASK)).assign_coords(**point)
    j=np.arange(n); v=10.6+1.1*np.cos(j*.22)+.037*(j%19)+.039*(j%13)**2
    prev=_write(root,'earlier-spot.nc',POINT,old,n,station=True,station_id=POINT,right=bool(i),role='training_reference',link=POINT,values=(v+db*(.6+.045*v))[:,None,None]).assign_coords(**point)
    lock=spot.copy(deep=True); lock[V].values[:,0,0]=12.9+.72*np.cos(j*.39); lock.attrs.update(source_id='blocked held source',split='holdout',ecodata_resource_role='acceptance')
    if bad=='held':oy.time.attrs['partition']='holdout'
    if bad=='same-id':oy.attrs['source_id']=POINT
    if bad=='wrong-area':
        oldlat=oy.lat;oy=oy.assign_coords(lat=oldlat+.033);oy.lat.attrs.update(oldlat.attrs);oy.lat_bounds.values[:]+=.033
    return dict(zip(('A.nc','H.nc','P.nc','HP.nc','M.nc','O.nc','LOCK.nc'),(app,hist,spot,prev,mx,oy,lock)))

def execute(root,inputs,method,bypass=False,reject=False):
    root.mkdir()
    for name,d in inputs.items():
        d.time.encoding['units']=d.time_bounds.encoding['units']='hours since 2000-01-01';d.to_netcdf(root/name)
    scan,_=Scanner().scan(root)
    ids={r['name']:next(f'D{i}.F{j}' for j,k in enumerate(r['fields'],1) if k['name']==V) for i,r in enumerate(scan['rows'],1)}
    proto=make_field_workflow_protocol(scan,{'fields':[s for k,s in ids.items() if k!='LOCK.nc']},{},{})
    a=dict(id='A',algorithm=method,parents=[ids['A.nc']],parameters={'nquantiles':10} if method==DQM else {})
    b=dict(id='B',algorithm='fusion.station_grid_affine' if method==DYN else 'fusion.station_grid_ratio',parents=[ids['A.nc'] if bypass else 'A',ids['P.nc']],parameters={'sampling':'bilinear'} if method==DYN else {})
    opt=field_workflow_option({'graph':{'nodes':[b] if bypass else [a,b],'output':'B'}},dict(id='c12-area-to-point',field_workflow_protocol=proto))
    guard=sha256((root/'LOCK.nc').read_bytes()).hexdigest();verify(scan,[opt])
    if reject:
        assert not opt['field_trial_passed']; return opt['field_trials'][-1]
    assert opt['field_trial_passed'],opt['field_trials']; got=selected_result(scan,opt)
    witness,=got['original_report']; assert witness['output_read_back']
    with xr.open_dataset(BytesIO(got['files'][0][1])) as d:
        y=d[V].values[:,0,0].copy(); truth=inputs['P.nc'][V].values[:,0,0]
        np.testing.assert_array_equal(y[np.isfinite(truth)],truth[np.isfinite(truth)])
        np.testing.assert_array_equal(d.time_bounds,inputs['P.nc'].time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(d[V+'__recovered']),MASK)
    assert sha256((root/'LOCK.nc').read_bytes()).hexdigest()==guard
    return y

@pytest.mark.parametrize('i',[0,1])
@pytest.mark.parametrize('identifier,method',[('11-063',DQM),('11-068',DYN),('12-028',SCALE)])
def test_c12_area_point_two_independent_cohorts(tmp_path,i,identifier,method):
    home=tmp_path; a=assets(home/'asset',i,method)
    if os.getenv('C12_SEALED')=='1':
        print(json.dumps(dict(original_id=identifier,variant=i,baseline_refusal=execute(home/'baseline',a,method,reject=True)),default=str));return
    b=assets(home/'aAsset',i,method,da=1.3); c=assets(home/'bAsset',i,method,db=.76)
    x=execute(home/'now',a,method); da=execute(home/'onlyA',b,method); db=execute(home/'onlyB',c,method)
    skip=execute(home/'skip',a,method,bypass=True); skip_a=execute(home/'skipA',b,method,bypass=True)
    np.testing.assert_array_equal(skip,skip_a)
    aa,bb,delta=[float(abs(z-x).max()) for z in (da,db,skip)]
    assert min(aa,bb,delta)>.012
    for z in (da,db,skip):np.testing.assert_array_equal(np.flatnonzero(abs(z-x)>1e-9),MASK)
    for bad in ('held','same-id','overlap','wrong-area'):
        execute(home/('bad-'+bad),assets(home/('asset-'+bad),i,method,bad=bad),method,reject=True)
    print(json.dumps(dict(original_id=identifier,variant=i,A_only=aa,B_only=bb,bypass=delta,netcdf=True,desktop=True)))
