"""Cressman predictors may feed only a separately verified current measurement fit."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_pchip_background import CRESSMAN, CRESSMAN_NAME, RESOURCE
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup as independent, V, T, RESOURCE as GP_RESOURCE

A=("A",CRESSMAN,["source:0"],{})
B=("B","fusion.station_rf_background",["A"],{})

def input_tables():
    c,d,a,b,*_=independent(CRESSMAN)
    c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),auxiliaries=(),
        parameters={**{k:v for k,v in c.parameters.items() if k!=GP_RESOURCE},RESOURCE:b})
    return c,d,a,b

def test_two_actual_Cressman_and_RF_cohorts_change_numerical_fit_individually():
    c,d,a,b=input_tables()
    real=run(c,graph(A,B));p=real.data.dataset
    r=backend_report(real,B[1])
    assert r["actual_distinct_Cressman_station_cohorts"] and r["features"]==[CRESSMAN_NAME]
    aa=a.copy(deep=True);aa.loc[8:13,"value"]+=1.08
    bb=b.copy(deep=True);bb.loc[4,"value"]+=.62
    up=run(replace(c,observations=aa),graph(A,B)).data.dataset
    down=run(replace(c,parameters={**c.parameters,RESOURCE:bb}),graph(A,B)).data.dataset
    assert (abs(up[V]-p[V])).max().item()>.20
    assert (abs(down[V]-p[V])).max().item()>.14
    raw=d.copy(deep=True);raw[V].values[:]+=5.
    got=run(replace(c,sources=(EcoDataBundle(raw),)),graph(A,B)).data.dataset
    np.testing.assert_allclose(got[V],p[V],rtol=0,atol=1e-10)
    assert p.time.values==T and p[V].attrs["source_role"]=="model_estimate"
    netcdf(p,V)

@pytest.mark.parametrize("fault",["source","id","site","clock","held","geometry","no-raw"])
def test_unknown_provenance_clock_or_reused_origins_never_become_B_measured(fault):
    c,_,a,b=input_tables()
    b=b.copy(deep=True)
    if fault=="source":b.attrs["source_id"]=a.attrs["source_id"]
    if fault=="id":b.loc[1,"station_id"]=a.station_id.iloc[0]
    if fault=="site":b.loc[1,["latitude","longitude"]]=a.loc[0,["latitude","longitude"]].to_numpy()
    if fault=="clock":b["time"]+=pd.Timedelta(minutes=17)
    if fault=="held":b["partition"]="train";b.loc[0,"partition"]="holdout"
    if fault=="geometry":c=replace(c,target_lat=tuple(x+.23 for x in c.target_lat))
    params={**c.parameters,RESOURCE:b}
    if fault=="no-raw":params.pop(RESOURCE)
    with pytest.raises(ValueError):
        run(replace(c,parameters=params),graph(A,B))
