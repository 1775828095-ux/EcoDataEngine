"""Only real in-hull modeled Kelvin and disjoint raw measured roles feed Weather RF."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_weather_model_feature import ACTUAL, OBS, COV, FEATURE, NATURAL
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch046_independent_station_gp import setup as independent, V as PM, T
from test_batch024_prior_exact_spatial import backend_report

def temperature():
 c,d,g,h,*_=independent(NATURAL)
 d=d.rename({PM:'temperature'}).copy(deep=True)
 v='temperature'
 y,x=np.indices(d[v].shape)
 d[v].values[:]=285.31+.31*y+.64*x+.09*x*y
 d[v].attrs.update(physical_variable='air_temperature',units='K',physical_definition='controlled instantaneous temperature at model centres')
 for tab,offset in ((g,0.),(h,.83)):
  tab.variable='air_temperature';tab.unit='K'
  j=np.arange(len(tab));tab.value=282.92+offset+.27*j+1.42*np.sin(.84*j)+.37*np.cos(.42*j+j*j*.02)
 a=('lat','lon')
 cov=xr.Dataset(dict(wind=(a,2.33+.19*y+.07*x+.02*x*y,
   dict(units='m s-1',physical_variable='wind_speed',temporal_semantics='instantaneous',time_basis='UTC'))),
   coords=dict(lat=d.lat,lon=d.lon,time=d.time),
   attrs=dict(crs='EPSG:4326',source_role='forecast',source_id='independent-controlled-meteorology-wind-positive',time_basis='UTC'))
 c=replace(c,sources=(EcoDataBundle(d),),variable=v,observations=g,auxiliaries=(),
   target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),model_constraints={'unit':'K'},parameters={
    'observation_crs':'EPSG:4326','allow_training':True,'feature_groups':{'weather':['wind']},OBS:h,COV:cov})
 return c,d,g,h,cov,v


A=("A",NATURAL,["source:0"],{})
B=("B","fusion.station_rf_weather",["A"],{})


def test_verified_weather_value_independence_and_original_utc():
    c,d,g,h,w,v=temperature()
    real=run(c,graph(A,B));out=real.data.dataset
    proof=backend_report(real,B[1])
    assert proof[ACTUAL]==NATURAL and proof["features"]==["wind",FEATURE]
    ga=g.copy(deep=True);ga.loc[7:13,"value"]+=np.linspace(.67,2.44,7)
    hb=h.copy(deep=True);hb.loc[3,"value"]+=1.93
    assert abs(run(replace(c,observations=ga),graph(A,B)).data.dataset[v]-out[v]).max().item()>.22
    assert abs(run(replace(c,parameters={**c.parameters,OBS:hb}),graph(A,B)).data.dataset[v]-out[v]).max().item()>.25
    template=d.copy(deep=True);template[v].values[:]+=9.
    xr.testing.assert_identical(run(replace(c,sources=(EcoDataBundle(template),)),graph(A,B)).data.dataset,out)
    assert out.time.values==T and out[v].attrs["source_role"]=="model_estimate"
    netcdf(out,v)


@pytest.mark.parametrize("fault",["different-time","holdout","station-id","coordinate","weather-source","weather-time","missing-role"])
def test_natural_weather_refuses_unverified_a_b_role_reuse(fault):
    c,_,g,h,w,_=temperature()
    h=h.copy(deep=True)
    if fault=="different-time":h=h.assign(time=h.time+pd.Timedelta(minutes=1))
    if fault=="holdout":h["partition"]=["holdout"]+["train"]*(len(h)-1)
    if fault=="station-id":h.loc[0,"station_id"]=g.station_id.iloc[0]
    if fault=="coordinate":h.loc[0,["latitude","longitude"]]=g.loc[0,["latitude","longitude"]].to_numpy()
    if fault=="weather-source":w=w.assign_attrs(source_id=g.attrs["source_id"])
    if fault=="weather-time":w=w.assign_coords(time=w.time+np.timedelta64(1,"m"))
    cfg=dict(c.parameters,**{OBS:h,COV:w})
    if fault=="missing-role":cfg.pop(COV)
    with pytest.raises(ValueError,match="Natural-neighbor|same-UTC"):
        run(replace(c,parameters=cfg),graph(A,B))
