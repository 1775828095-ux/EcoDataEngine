"""Only a live bounded native temperature estimate can supply this RF modeled feature."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch049_root_detail_and_range_cases import change_one
from test_batch056_preview_exact_area_nearest_and_linear_skip import independent_coarse_setup

def inputs():
    c,d,_,nodes=independent_coarse_setup()
    a,select=nodes[:2]
    stamp=select[3]["timestamps"][0]
    epoch=np.datetime64(stamp)
    y,x=d.lat.values,d.lon.values
    j,k=np.indices((len(y),len(x)))
    cov=xr.Dataset({"gust":(("lat","lon"),2.7+.09*j+.015*k+.135*np.sin(.64*k),
                        dict(units="m/s",physical_variable="wind_speed",temporal_semantics="instantaneous")),
                    "surface_rh":(("lat","lon"),53.+.5*j+.23*k+.61*np.sin(.8*j-.23*k),
                        dict(units="%",physical_variable="relative_humidity",temporal_semantics="instantaneous"))},
          coords=dict(lat=y,lon=x,time=xr.DataArray(epoch,attrs=dict(time_basis="UTC"))),
          attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="c4 original independent forecast weather covariates",
                     source_role="forecast"))
    yy,xx=np.meshgrid(np.linspace(y[0]+.026,y[-1]-.021,5),np.linspace(x[0]+.033,x[-1]-.028,5),indexing="ij")
    j,k=np.indices(yy.shape)
    observations=pd.DataFrame(dict(station_id=[f"different native local thermometer {z}" for z in range(j.size)],
                      latitude=yy.ravel(), longitude=xx.ravel(),time=pd.Timestamp(epoch),
                      value=(280.1+.36*j+.46*k+.052*j*k+.028*np.cos(.44*j-.42*k)).ravel(),
                      unit=d[VAR].attrs["units"],variable=d[VAR].attrs["physical_variable"],
                      source_role="measured",split="train",qc_flag="VALID"))
    observations.attrs.update(source_id="genuinely independent surface thermometers",source_role="measured",
                              crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(c,observations=observations,auxiliaries=(cov,),parameters={**c.parameters,
                      "observation_crs":"EPSG:4326","feature_groups":{"weather":["gust","surface_rh"]}})
    b=("native_weather_map","fusion.station_rf_weather",[select[0]],{})
    return c,d,epoch,a,select,b

def test_real_detail_number_in_weather_predictor_never_false_measurement():
    c,d,epoch,a,s,b=inputs()
    exact=run(c,graph(a,s,b))
    base=exact.data.dataset
    assert backend_report(exact,b[1])["actual_live_detail_temperature_used_as_distinct_model_predictor"]
    assert base[VAR].attrs["source_role"]=="model_estimate"
    assert base[VAR].attrs["spatial_semantics"]=="grid_estimate"
    q=change_one(c,d)
    changed=run(q,graph(a,s,b)).data.dataset
    da=float(abs(changed[VAR]-base[VAR]).max());assert da>.025
    raw=c.observations.copy(deep=True);raw.loc[6:13,"value"]+=.63
    changed=run(replace(c,observations=raw),graph(a,s,b)).data.dataset
    db=float(abs(changed[VAR]-base[VAR]).max());assert db>.12
    np.testing.assert_array_equal(base.time.values,epoch)
    for wrong,re in (
         (c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=17)),"exact UTC"),
         (c.observations.assign(split="holdout"),"independent"),
         (c.observations.copy(deep=True),"independent")):
        if wrong is not c.observations and wrong.time.equals(c.observations.time) and wrong.split.eq("train").all():
            wrong.attrs["source_id"]=c.parameters["reconstruction"].coarse.attrs["source_id"]
        with pytest.raises(ValueError,match=re):
            run(replace(c,observations=wrong),graph(a,s,b))
    netcdf(base,VAR)
    log(case=52,trace="original Detail exact UTC -> verified modeled weather feature -> independent observed target",
        A_only_K=da,B_independent_thermometer_K=db,NC=True)
