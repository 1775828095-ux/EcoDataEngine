"""An actual physically identical model estimate fills only a missing modeled primary."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.native_modeled_fallback import MASK
from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T

B='fusion.series_missing_fallback'
DETAIL='fusion.spatiotemporal_detail'


@pytest.mark.parametrize('group',['weather','background','joint'])
def test_verified_RF_is_an_independent_actual_value_donor_not_observed_truth(group):
    c,d,o,cov,_=rf()
    d[V].attrs['physical_definition']='instantaneous PM2.5 concentration at model centres'
    src=d.copy(deep=True)
    src[V].values[2,3]=np.nan
    src=src.assign_attrs(source_id='different-model-primary')
    c=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(src)),
              parameters={**c.parameters,'feature_groups':{group:list(cov.data_vars)}})
    a=('A','fusion.station_rf_'+group,['source:0'],{})
    b=('B',B,['source:1','A'],{'primary_index':0})
    product=run(c,graph(a,b));out=product.data.dataset
    proof=backend_report(product,B)
    assert proof['verified_modeled_fallback_donor']==a[1] and proof['filled_values_are_model_estimates'] is True
    assert out[MASK].sum().item()==1 and out[MASK].values[2,3]==1
    assert out.time.values==T and out[V].attrs['source_role']=='model_estimate'
    changed=o.copy(deep=True);changed.loc[6:10,'value']+=.83
    changed_ctx=replace(c,observations=changed)
    alt=run(changed_ctx,graph(a,b)).data.dataset
    assert abs(alt[V].values[2,3]-out[V].values[2,3])>.01
    keep=src[V].notnull().values
    np.testing.assert_array_equal(out[V].values[keep],src[V].values[keep])
    np.testing.assert_array_equal(out[V].values[keep],alt[V].values[keep])
    bypass=('B',B,['source:1','source:0'],{'primary_index':0})
    xr.testing.assert_identical(run(c,graph(bypass)).data.dataset,run(changed_ctx,graph(bypass)).data.dataset)
    with xr.open_dataset(BytesIO(artifact(out,'actual-model-fallback-only.nc',V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],out[V]);assert nc.time.values==T
        assert nc[MASK].sum().item()==1
    for invalid,m in ((src.assign_attrs(split='holdout'),'separate non-protected model sources'),
                      (src.assign_attrs(source_role='measured'),'cannot write modeled values'),
                      (src.assign_attrs(source_id=d.attrs['source_id']),'separate non-protected model sources'),
                      (src.assign_coords(time=T+np.timedelta64(1,'h')),'identical original UTC|same actual scalar time')):
        with pytest.raises(ValueError,match=m):run(replace(c,sources=(c.sources[0],EcoDataBundle(invalid))),graph(a,b))


def bounded_detail():
    t=pd.date_range('2025-02-03',periods=3)
    y=np.array([33.125,33.375,33.625,33.875]);x=np.array([-120.875,-120.625,-120.375,-120.125])
    ti,yi,xi=np.indices((len(t),len(y),len(x)))
    var='pr'
    attrs=dict(units='mm',physical_variable='precipitation_amount',physical_definition='physical 24h rain depth at grid cells',
       source_role='model_estimate',data_kind='continuous',spatial_semantics='cell_mean',temporal_semantics='accumulation')
    def field(vals,y,x,src):
        ff=xr.Dataset({var:(('time','lat','lon'),vals,attrs),'time_bounds':(('time','bounds'),
             np.c_[t.values,(t+pd.Timedelta(days=1)).values])},coords=dict(time=t,lat=y,lon=x),
             attrs=dict(crs='EPSG:4326',time_basis='UTC',source_role='model_estimate',source_id=src))
        ff.time.attrs.update(bounds='time_bounds',time_basis='UTC')
        ff.time.encoding["units"]=ff.time_bounds.encoding["units"]="days since 2025-02-01"
        return ff
    a=field(.45+.15*ti+.14*yi+.11*xi,y,x,'controlled-real-fine-native-model')
    b=field(np.full((len(t),2,2),.97),y.reshape(2,2).mean(1),x.reshape(2,2).mean(1),'independent-coarse-response-model')
    r=Reconstruction(a,b,dict(variable=var,target_lat=list(y),target_lon=list(x),target_times=t))
    coarse_lift=field(r.lift(b[var].values),y,x,b.attrs['source_id'])
    target=field(.61+.13*ti+.13*yi+.07*xi,y,x,'third-independently-defined-primary-model')
    target[var].values[1,1,1]=np.nan
    c=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(coarse_lift),EcoDataBundle(target)),var,'continuous',tuple(y),tuple(x),
        parameters=dict(reconstruction=r))
    return c,a,coarse_lift,b,target,var


def test_true_bounded_detail_fallback_guard_and_sibling_causal_bypass():
    c,a,coarse,base,primary,v=bounded_detail()
    aa=('A',DETAIL,['source:0','source:1'],{'fine_index':0,'detail_strength':.7})
    bb=('B',B,['source:2','A'],{'primary_index':0})
    pipeline=run(c,graph(aa,bb));out=pipeline.data.dataset
    assert backend_report(pipeline,DETAIL)['verified_original_collocated_utc_detail'] is True
    assert out[MASK].values[1,1,1]==1 and out[MASK].sum().item()==1
    changed=a.copy(deep=True);changed[v].values[1,0,0]+=.8
    adjusted=replace(c,sources=(EcoDataBundle(changed),*c.sources[1:]))
    other=run(adjusted,graph(aa,bb)).data.dataset
    assert abs(other[v].values[1,1,1]-out[v].values[1,1,1])>.01
    rb=('B',B,['source:2','source:0'],{'primary_index':0})
    xr.testing.assert_identical(run(adjusted,graph(rb)).data.dataset,run(c,graph(rb)).data.dataset)
    with xr.open_dataset(BytesIO(artifact(out,'native-bounded-model-fallback.nc',v)[0][1])) as nc:
        np.testing.assert_array_equal(nc[v],out[v]);np.testing.assert_array_equal(nc.time_bounds,a.time_bounds)
    shift=coarse.copy(deep=True);shift.time_bounds.values[:]-=np.timedelta64(2,'h')
    wrong=replace(c,sources=(c.sources[0],EcoDataBundle(shift),c.sources[2]))
    with pytest.raises(ValueError,match='identical genuine original UTC intervals'):
        run(wrong,graph(aa,bb))
