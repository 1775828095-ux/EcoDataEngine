"""The selected original UTC days remain modeled; climatology uses earlier independent observations."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch056_attested_daily_raster_site_month import fixture, V, GAP

A=("A","temporal.raster_nearest",["source:0"],{})
SITE=("site","bridge.station_series",["A"],dict(series_kind="daily_precipitation"))
B=("B","reconstruction.daily_month_mean",["site"],{})

def options():
    c,d,r=fixture()
    n=list(map(str,d.time.values[2:-2]))
    c=replace(c,target_lat=None,target_lon=None,parameters={**c.parameters,"raster_target_times":n})
    pair=run(c,graph(A,SITE)).data.dataset
    r=r.copy(deep=True).assign_attrs(ecodata_resource_for=d.attrs["source_id"])
    r[V].attrs["physical_definition"]=pair[V].attrs["physical_definition"]
    return replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":r}}),d,r,n

def test_actual_calendar_independent_of_retained_selected_model_native_days():
    c,d,r,_=options()
    trial=run(c,graph(A,SITE,B));x=trial.data.dataset
    assert backend_report(trial,B[1])["verified_calendar_recovery_prior"]["used_current_or_scored_labels"] is False
    assert x[V].attrs["spatial_semantics"]=="point_estimate"
    assert x[V].attrs["source_role"]=="model_estimate" and x[V+"__recovered"].sum().item()==1
    np.testing.assert_array_equal(x.time_bounds,d.time_bounds.isel(time=slice(2,-2)))
    m=d.copy(deep=True);m[V].values[GAP-1]+=.66
    y=run(replace(c,sources=(EcoDataBundle(m),)),graph(A,SITE,B)).data.dataset
    assert (y[V]-x[V]).isel(time=GAP-3).item()==pytest.approx(.66)
    assert y[V].isel(time=GAP-2).item()==x[V].isel(time=GAP-2).item()
    netcdf(x,V)

@pytest.mark.parametrize("fault",["shifted","interior-missing-time","held-gauge","cloned-record","no-op","incomplete-source-cell"])
def test_unmatched_or_archived_support_cannot_get_new_climatology_scope(fault):
    c,d,r,n=options()
    if fault=="shifted":n=[str(pd.Timestamp(x)+pd.Timedelta(hours=6)) for x in n]
    if fault=="interior-missing-time":n=n[:3]+n[4:]
    if fault=="held-gauge":r=r.assign_attrs(split="holdout")
    if fault=="no-op":n=list(map(str,d.time.values))
    if fault=="incomplete-source-cell":d[V].values[3,0,0]=np.nan
    c=replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,"raster_target_times":n,"prior_resources":{"training_reference":r}})
    if fault=="cloned-record":
        p=run(c,graph(A,SITE)).data.dataset
        with pytest.raises(ValueError):
            run(replace(c,sources=(EcoDataBundle(p),)),graph((B[0],B[1],["source:0"],{})))
    else:
        with pytest.raises(ValueError):
            run(c,graph(A,SITE,B))
