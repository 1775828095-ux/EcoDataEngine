"""Centre predictions cannot be promoted to hard coarse cell means."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch029_qa_native_nearest_snapshot import fixture as qa
from test_raster_pchip_scoped_interval import hour,VAR

K='QP needs actual areal coarse values'
OPTIONS=dict(beta=0.,adaptive=False,adaptive_smoothing=False,trusted_peak_constraints=False)
def node(i,a,*p,**options):return dict(id=i,algorithm=a,parents=list(p),parameters=options)

def run(c,*steps):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(steps),output=steps[-1]['id']),
        auto_bridge=False,allow_method_replanning=False).data.dataset

def qcontext(d,v):
    yy,xx=map(np.asarray,(d.lat,d.lon));dy=yy[1]-yy[0];dx=xx[1]-xx[0]
    fy=(yy[:,None]+[-dy/4,dy/4]).ravel();fx=(xx[:,None]+[-dx/4,dx/4]).ravel()
    y=fy[[0,3,5,7]];x=fx[[1,4,7,3]];tt=np.atleast_1d(d.time.values)
    rows=pd.DataFrame([dict(time=str(pd.Timestamp(t).tz_localize('UTC')),station_id=f'separate physical station {j}',
        latitude=l,longitude=r,split='train',value=(280. if d[v].attrs['units']=='K' else 10.)+.8*j,variable=d[v].attrs['physical_variable'],unit=d[v].attrs['units'],
        qc_flag='VALID') for t in tt for j,(l,r) in enumerate(zip(y,x))])
    rows.attrs.update(source_id='independent exact UTC stations for quality constraint',source_role='measured',crs='EPSG:4326',
                       time_basis='UTC',temporal_semantics='instantaneous')
    return AlgorithmContext((EcoDataBundle(d),),v,'continuous',tuple(fy),tuple(fx),observations=rows,
        parameters=OPTIONS,model_constraints={'unit':d[v].attrs['units']})

def roundtrip(out,v):
    f,_=artifact(out,'actual-original-prediction-scope.nc',v)
    with xr.open_dataset(BytesIO(f[1])) as disk:return disk.load()

def test_092_qa_known_centres_cannot_be_promoted_by_qp_after_netcdf():
    c=qa();c=replace(c,sources=tuple(EcoDataBundle(z.dataset.assign_attrs(source_role='model_estimate')) for z in c.sources))
    estimates=run(c,node('a','fusion.quality_aware','source:0','source:1'))
    v=c.variable;assert estimates[v].attrs['spatial_semantics']=='grid_estimate' and estimates.time.ndim==0
    bg=node('b','downscale.qp','source:0')
    with pytest.raises(DAGError,match=K):run(qcontext(roundtrip(estimates,v),v),bg)
    # Same declared variable, grid and actual UTC; independent native cell
    # average support, not borrowed QA values/roles.
    earlier=estimates[[v]].copy(deep=True)
    earlier.attrs=dict(crs='EPSG:4326',source_id='independent actual native areal PM2.5 instrument',time_basis='UTC',source_role='measured')
    i,j=np.indices(earlier[v].shape);earlier[v].values[:]=7.6+.14*i+.15*j
    earlier[v].attrs['spatial_semantics']='cell_mean'
    true=run(qcontext(earlier,v),bg)
    np.testing.assert_allclose(true[v].values.reshape(8,2,8,2).mean((1,3)),earlier[v],atol=1.e-7)

def test_100_forest_marks_only_actual_filled_areal_estimand_unverified_for_qp():
    d=hour(6).drop_vars('time_bounds');d.time.attrs.pop('bounds')
    d[VAR].attrs.update(temporal_semantics='instantaneous',spatial_semantics='cell_mean')
    d.attrs.update(source_id='existing actual areal modeled Kelvin cube',source_role='model_estimate')
    missing=d.copy(deep=True);missing[VAR].values[2,2,2]=np.nan
    times=np.r_[d.time.values[0]-np.arange(8,2,-1)*np.timedelta64(1,'h'),d.time.values]
    i,j=np.indices((6,6));feat=1.+.11*i[None]+.2*j[None]+.3*np.arange(len(times))[:,None,None]
    train=279.+.97*feat+.03*feat**2;train[6:]=np.nan
    aux=xr.Dataset({'sensor_band':(('time','lat','lon'),feat,dict(units='1',feature_role='covariate')),
        'training_target':(('time','lat','lon'),train,dict(split='train',units='K',physical_variable='air_temperature',
             spatial_semantics='grid_estimate',source_role='historical_simulation'))},
        coords=dict(time=times,lat=d.lat,lon=d.lon),
        attrs=dict(training_end=str(times[5]),source_id='earlier separated centre-labelled grid training'))
    c=qcontext(missing,VAR);c=replace(c,auxiliaries=(aux,),parameters={**c.parameters,'grid_gap_recovery':True})
    a=node('a','reconstruction.prior_grid_forest','source:0',grid_predictor_features=['sensor_band'])
    b=node('b','downscale.qp','a')
    o=run(c,a);got=o.prior_grid_forest_recovered.values.astype(bool)
    assert got.sum()==1 and got[2,2,2]
    assert np.isfinite(o[VAR]).all() and o[VAR].attrs['areal_support_status']=='unverified_centre_estimate'
    np.testing.assert_array_equal(o[VAR].values[~got],missing[VAR].values[~got])
    with pytest.raises(DAGError,match=K):run(c,a,b)
    with pytest.raises(DAGError,match=K):run(qcontext(roundtrip(o,VAR),VAR),dict(b,parents=['source:0']))
    good=run(qcontext(d,VAR),dict(b,parents=['source:0']))
    np.testing.assert_allclose(good[VAR].values.reshape(6,6,2,6,2).mean((2,4)),d[VAR].values,atol=1.e-7)

