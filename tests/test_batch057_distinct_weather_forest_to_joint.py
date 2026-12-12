"""Real first RF target estimate and separate second observed network, no reuse."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.station_rf_model_feature import JOINT_OBS,JOINT_WEATHER
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log
from test_batch048_actual_station_rf_and_gap_roles import rf,V

def inputs():
    c,d,first,cov,_=rf()
    y0,y1=d.lat.values[[0,-1]];x0,x1=d.lon.values[[0,-1]]
    yy,xx=np.meshgrid(np.linspace(y0+.047,y1-.057,4),np.linspace(x0+.035,x1-.083,4),indexing="ij")
    iy,ix=np.indices(yy.shape)
    other=pd.DataFrame(dict(time=pd.Timestamp(d.time.values),latitude=yy.ravel(),longitude=xx.ravel(),
                  station_id=[f"independent old PM site {i}" for i in range(iy.size)],
                  value=(9.2+.47*iy+.24*ix+.066*iy*ix+.051*np.sin(iy-.33*ix)).ravel(),
                  variable=d[V].attrs["physical_variable"],unit=d[V].attrs["units"],
                  source_role="measured",split="train",qc_flag="VALID"))
    other.attrs.update(source_id="other independent original same UTC PM network",source_role="measured",
                         temporal_semantics="instantaneous",crs="EPSG:4326",time_basis="UTC")
    j,k=np.indices(d[V].shape)
    new_cov=xr.Dataset({"wind":(("lat","lon"),1.9+.12*j+.18*np.sin(.92*k),
                                         dict(units="m/s",temporal_semantics="instantaneous",physical_variable="wind_speed")),
                        "temperature":(("lat","lon"),276.7+.37*j+.1*k+.079*j*k,
                                         dict(units="K",temporal_semantics="instantaneous",physical_variable="air_temperature"))},
                  coords=dict(lat=d.lat,lon=d.lon,time=d.time),
                  attrs=dict(source_id="independent original second weather compilation",source_role="forecast",
                             crs="EPSG:4326",time_basis="UTC"))
    return replace(c,parameters={**c.parameters,JOINT_OBS:other,JOINT_WEATHER:new_cov}),d,first,other

def test_two_actual_independent_forests_use_predicted_values_not_reused_observations():
    c,d,first,second=inputs()
    a=("actual_weather_fit","fusion.station_rf_weather",["source:0"],{})
    b=("actual_separate_joint_fit","fusion.station_rf_joint",[a[0]],{})
    g=graph(a,b)
    result=run(c,g)
    out=result.data.dataset
    prove=backend_report(result,b[1])
    assert prove["actual_upstream_model_feature_used"] and prove["model_feature_parent"]==a[1]
    plus=first.copy(deep=True);plus.loc[3:17,"value"]+=1.61
    a_only=run(replace(c,observations=plus),g).data.dataset
    more=second.copy(deep=True);more.loc[2:6,"value"]+=.83
    b_only=run(replace(c,parameters={**c.parameters,JOINT_OBS:more}),g).data.dataset
    da=float(abs(a_only[V]-out[V]).max());db=float(abs(b_only[V]-out[V]).max())
    assert da>.07 and db>.15
    assert out[V].attrs["source_role"]=="model_estimate" and out.time.values==d.time.values
    overlap=second.copy(deep=True);overlap.loc[0,"station_id"]=first.station_id.iloc[0]
    wrong_source=second.copy(deep=True);wrong_source.attrs["source_id"]=first.attrs["source_id"]
    for bad,re in ((overlap,"overlap"),(second.assign(split="holdout"),"separate"),
                  (second.assign(time=second.time+pd.Timedelta(minutes=13)),"window|UTC|times"),
                  (wrong_source,"distinct identities")):
        with pytest.raises(ValueError,match=re):
            run(replace(c,parameters={**c.parameters,JOINT_OBS:bad}),g)
    detached=run(c,graph(a)).data.dataset
    with pytest.raises(ValueError,match="live"):
        run(replace(c,sources=(EcoDataBundle(detached),)),graph((b[0],b[1],["source:0"],{})))
    netcdf(out,V)
    log(case=85,A_only_native_forest_delta=da,B_independent_raw_station_delta=db,NC=True)
