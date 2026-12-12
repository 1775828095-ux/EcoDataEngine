"""Non-counted preview: live weather-based PM model is numerical EDK drift, not B observations."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_edk_epoch import RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_exact_background_rf_edk import RB,VAR,inputs
from test_batch047_root_physical_pairs import log

def test_actual_native_weather_forest_runs_with_independent_same_utc_new_measured_cohort():
    c,d,a,b=inputs()
    j,k=np.indices(d[VAR].shape)
    cov=xr.Dataset({"gust":(("lat","lon"),2.1+.15*j+.042*k+.13*np.cos(.35*k),
                              dict(units="m/s",physical_variable="wind_speed",temporal_semantics="instantaneous")),
                    "air_t":(("lat","lon"),275.+.89*j+.47*k+.09*j*k,
                              dict(units="K",physical_variable="air_temperature",temporal_semantics="instantaneous"))},
                   coords=dict(lat=d.lat,lon=d.lon,time=d.time),
                   attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="original independent weather at actual epoch",source_role="forecast"))
    c=replace(c,auxiliaries=(cov,),parameters={**c.parameters,"feature_groups":{"weather":["gust","air_t"]}})
    A=("actual_RF","fusion.station_rf_weather",["source:0"],{});g=graph(A,RB)
    base=run(c,g);z=base.data.dataset;trace=backend_report(base,RB[1])
    assert trace["parent_input_role"]=="numeric_external_drift" and trace["parent_numeric_values_used"] is True
    assert trace["disjoint_original_surface_fit"] is True
    aa=a.copy(deep=True);aa.loc[5:14,"value"]+=1.03
    bb=b.copy(deep=True);bb.loc[5,"value"]+=.58
    ra=run(replace(c,observations=aa),g).data.dataset
    rb=run(replace(c,parameters={**c.parameters,RESOURCE:bb}),g).data.dataset
    da,db=float(abs(ra[VAR]-z[VAR]).max()),float(abs(rb[VAR]-z[VAR]).max())
    assert min(da,db)>.075 and z.time.values==d.time.values and z[VAR].attrs["source_role"]=="model_estimate"
    id_same=b.copy(deep=True);id_same.loc[5,"station_id"]=a.station_id.iloc[5]
    for bad,text in ((id_same,"disjoint"),(b.assign(time=b.time+pd.Timedelta(minutes=23)),"actual model UTC"),
                     (b.assign(split="acceptance"),"protected")):
        with pytest.raises(ValueError,match=text):
            run(replace(c,parameters={**c.parameters,RESOURCE:bad}),g)
    a0=run(c,graph(A)).data.dataset
    r=replace(c,sources=(EcoDataBundle(a0),),parameters={k:v for k,v in c.parameters.items() if k!=RESOURCE})
    with pytest.raises(ValueError,match="detached"):
        run(r,graph((RB[0],RB[1],["source:0"],{})))
    netcdf(z,VAR)
    log(case=42,batch=58,unofficial_preview=True,UTC=str(z.time.values),A_only_pm=da,independent_B_measured_pm=db,NC=True)
