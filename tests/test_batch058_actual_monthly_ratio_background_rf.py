"""Independent reviewed 12-month native prior PM ratio before current station RF."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_exact_background_rf_edk import inputs,VAR

A=("A","bias.prior_series_monthly_ratio",["source:0"],{})
B=("B","fusion.station_rf_background",["A"],{})
G=graph(A,B)

def scene():
    ctx,a,obs,_=inputs()
    xy=(a.lat.values,a.lon.values)
    a=a.expand_dims("time").assign_attrs(source_role="simulation")
    y,x=np.indices(a[VAR].shape[1:]);dt=np.arange(365)[:,None,None]
    t=pd.date_range("2022-01-01T10","2022-12-31T10",freq="D")
    def archive(values,id,role):
        return xr.Dataset({VAR:(("time","lat","lon"),values,{**a[VAR].attrs,"source_role":role})},
            coords=dict(lat=xy[0],lon=xy[1],time=t),attrs=dict(crs="EPSG:4326",time_basis="UTC",split="train",source_id=id,source_role=role))
    h=archive(7.8+.012*dt+.51*y+.12*x+.14*np.sin(.19*dt+.4*x),a.attrs["source_id"],"simulation")
    r=archive(8.2+.014*dt+.44*y+.22*x+.26*np.cos(.14*dt+.32*y),"separate prior PM sensors before 2023","measured")
    fit=state(h,r,a)
    p=dict(prior_resources={"historical_simulation":h,"training_reference":r},fitted_state=fit,observation_crs="EPSG:4326")
    return replace(ctx,sources=(EcoDataBundle(a),),auxiliaries=(),parameters=p),a,h,r

def state(h,r,a):
    factor=r[VAR].groupby("time.month").mean(("time","lat","lon"))/h[VAR].groupby("time.month").mean(("time","lat","lon"))
    return xr.Dataset(dict(monthly_ratio=factor),attrs=dict(calibration_source_id=a.attrs["source_id"],
                       training_end=str(h.time.values[-1]),unit=a[VAR].attrs["units"]))

def test_052_actual_earlier_twelve_calendar_native_PM_Fit_and_same_epoch_RF():
    c,d,h,r=scene();res=run(c,G);z=res.data.dataset
    assert backend_report(res,A[1])["verified_original_monthly_ratios_before_background_rf"]["earlier_days"]==365
    assert backend_report(res,B[1])["actual_upstream_background_model"]==A[1]
    assert z.time.ndim==0 and z.time.values==d.time.values[0]
    q=d.copy(deep=True);q[VAR].values[0,2:5,2:5]+=2.7
    u=run(replace(c,sources=(EcoDataBundle(q),)),G).data.dataset
    obs=c.observations.copy(deep=True);obs.loc[5:14,"value"]+=.63
    v=run(replace(c,observations=obs),G).data.dataset
    ud=float(abs(u[VAR]-z[VAR]).max());vd=float(abs(v[VAR]-z[VAR]).max())
    assert min(ud,vd)>.04 and not z[VAR].attrs.get("split")
    netcdf(z,VAR)
    print("B58_HISTORY "+json.dumps(dict(case=52,verdict="N",distinct_earlier_native_pairs=365,calendar_months=12,
           current_independent_RF_samples=len(obs),A_only_current_PM_ug_m3=ud,B_only_current_PM_ug_m3=vd,
           actual_current_UTC=str(z.time.values),NC=True)))

@pytest.mark.parametrize("bad,why",[("stale","coefficients must equal"),("reuse","protected-free"),
 ("held","protected-free"),("missing","complete earlier"),("wrong_current","application hour")])
def test_052_rejects_stale_same_source_holdout_missing_or_mismatched_dates(bad,why):
    c,d,h,r=scene();p=dict(c.parameters)
    if bad=="stale":
        k=p["fitted_state"].copy(deep=True);k.monthly_ratio.values[0]+=1.;p["fitted_state"]=k
    if bad=="reuse":r=r.assign_attrs(source_id=d.attrs["source_id"])
    if bad=="held":r=r.assign_attrs(partition="acceptance")
    if bad=="missing":
        take=[i for i in range(365) if i!=50];h=h.isel(time=take);r=r.isel(time=take)
        p["fitted_state"]=state(h,r,d)
    if bad=="wrong_current":d=d.assign_coords(time=d.time+np.timedelta64(15,"m"))
    p["prior_resources"]={"historical_simulation":h,"training_reference":r}
    with pytest.raises(ValueError,match=why):
        run(replace(c,sources=(EcoDataBundle(d),),parameters=p),G)
