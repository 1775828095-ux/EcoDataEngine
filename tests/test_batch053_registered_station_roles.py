"""Dedicated registered controls for genuine model roles and no duplicate clipping."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_pchip_background import RESOURCE,IDW_NAME
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup as independent,V,T,RESOURCE as GP_RESOURCE

A=('A','fusion.idw',['source:0'],{})
B=('B','fusion.station_rf_background',['A'],{})


def input_tables():
    c,d,a,b,_,_=independent(A[1])
    params={k:v for k,v in c.parameters.items() if k!=GP_RESOURCE}
    c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),auxiliaries=(),
              parameters={**params,RESOURCE:b})
    return c,d,a,b


def test_exact_fit_separate_station_roles_have_independent_numerical_effect():
    c,d,a,b=input_tables()
    original=run(c,graph(A,B))
    evidence=backend_report(original,B[1])
    assert evidence['actual_distinct_IDW_station_cohorts'] is True and evidence['features']==[IDW_NAME]
    x=original.data.dataset
    first=a.copy(deep=True);first.loc[8:13,'value']+=1.08
    second=b.copy(deep=True);second.loc[4,'value']+=.62
    y=run(replace(c,observations=first),graph(A,B)).data.dataset
    u=run(replace(c,parameters={**c.parameters,RESOURCE:second}),graph(A,B)).data.dataset
    assert np.abs(x[V]-y[V]).max().item()>.06 and np.abs(x[V]-u[V]).max().item()>.03
    raw=d.copy(deep=True);raw[V].values[:]+=5.
    xr.testing.assert_equal(run(replace(c,sources=(EcoDataBundle(raw),)),graph(A,B)).data.dataset[V],x[V])



def test_weather_nonnegative_skip_keeps_native_original_positive_raster():
    from ecodata.algorithms.registered_graph import failure_feedback
    from test_batch048_actual_station_rf_and_gap_roles import rf,RFA
    import pandas as pd

    c,d,_,_,_=rf()
    nc=('B','constraint.series_nonnegative',[RFA[0]],{})
    real=run(c,graph(RFA)).data.dataset
    assert np.isfinite(real[V]).all().item() and real[V].min().item()>=0
    with pytest.raises(ValueError) as err: run(c,graph(RFA,nc))
    proof=failure_feedback(err.value)['no_operation']
    assert proof['executed'] is False and proof['retained_values']==real[V].size
    assert proof['reason_code']=='FINITE_VERIFIED_WEATHER_STATION_RF_ALREADY_NONNEGATIVE'
    changed=replace(c,parameters={**c.parameters,'raster_target_times':[str(pd.Timestamp(T)+pd.Timedelta(minutes=4))]})
    with pytest.raises(ValueError) as e:run(changed,graph(RFA,nc))
    assert failure_feedback(e.value)['category']!='no_new_information'
    timed=d.expand_dims(time=[T]).copy(deep=True);timed[V].values[0,1,1]=-.74
    x=run(replace(c,sources=(EcoDataBundle(timed),)),graph(('B',nc[1],['source:0'],{}))).data.dataset
    assert x[V].values[0,1,1]==0
