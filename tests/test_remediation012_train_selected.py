"""Real soil-weather geometry: fixed monthly sample minimum or actual selected UTC IDW."""
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms import native_monthly_minimum as m,selected_semantic_idw as s
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation009_train_desktop import scan_graph
from test_remediation010_train_desktop import check_result
from test_remediation011_train_station_cubic import fields as timed
from test_raster_pchip_scoped_interval import VAR as TEMP

RAIN="rain"

def rain_days(start,n,axes,identity,role=None,link=None,k=0,measured=False):
    t=pd.date_range(start,periods=n).to_numpy(dtype="datetime64[ns]")
    j=np.arange(n)[:,None,None];y,x=np.indices((len(axes[0]),len(axes[1])))
    z=(2.1+.6*np.cos(j*.46+y*.8)+.4*np.sin(j*.13+x*.89+k)+.05*y+.17*x)
    if measured:z*=1.14+.06*y+.034*x+.17*np.sin(j*.10+y*.19)
    attrs=dict(source_id=identity,crs="EPSG:4326",time_basis="UTC",source_role="measured" if measured else "forecast")
    if role:attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=link,ecodata_resource_variable=RAIN,
                         ecodata_resource_provenance="measured" if measured else "forecast")
    fattrs=dict(units="mm/day",physical_variable="precipitation_amount",physical_definition="physically collected UTC daily precipitation",
                temporal_semantics="accumulation",time_basis="UTC",data_kind="continuous",
                spatial_semantics="point" if measured else "grid_estimate")
    d=xr.Dataset({RAIN:(("time","lat","lon"),z,fattrs),
             "time_bounds":(("time","bounds"),np.column_stack((t,t+np.timedelta64(1,"D"))))},attrs=attrs,coords=dict(time=t,lat=axes[0],lon=axes[1]))
    if measured:d["station_id"]=(("lat","lon"),np.array([f"actual-gauge-{i}" for i in range(y.size)]).reshape(y.shape))
    d.time.attrs.update(timezone="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2010-01-01"
    return d

def monthly_data(k):
    ys=34.+np.arange(4)*.25;xs=117.+np.arange(4)*.25+.08*k
    identity="same original forecast product each period";prev="2016-02-01" if k else "2015-01-01"
    d=rain_days("2023-08-19" if not k else "2024-04-13",53+k,(ys,xs),identity,k=k)
    h=rain_days(prev,366 if k else 365,(ys,xs),identity,"historical_simulation",identity,k)
    r=rain_days(prev,366 if k else 365,(ys,xs),"separate measured coastal gauges",
                 "training_reference",identity,k,measured=True)
    g=xr.Dataset(coords=dict(lat=ys.reshape(-1,2).mean(1),lon=xs.reshape(-1,2).mean(1)),
                 attrs=dict(crs="EPSG:4326",source_id="unique target four sample quartets"))
    return d,h,r,g

def min_fit(d,h,r,g,manual=False):
    p=dict(target_grid=g)
    if manual:
        state=(r[RAIN].groupby("time.month").sum()/h[RAIN].groupby("time.month").sum()).to_dataset(name="monthly_ratio")
        p["fitted_state"]=state.assign_attrs(calibration_source_id=d.attrs["source_id"],
                 training_end=str(h.time.values[-1]),unit="mm/day",replay_grid_support="exact_post_transform")
    else:p["prior_resources"]=dict(historical_simulation=h,training_reference=r)
    return AlgorithmContext((EcoDataBundle(d),),RAIN,"continuous",tuple(g.lat.values),tuple(g.lon.values),parameters=p)

def min_route(legacy=False):
    return graph(("A",m.A,["source:0"],{"replay_training_prefix":False} if legacy else {}),("B",m.B,["A"],{}))

@pytest.mark.parametrize("k",[0,1])
def test_actual_monthly_gauge_ratio_before_minimum(k):
    d,h,r,g=monthly_data(k);a=run(min_fit(d,h,r,g),min_route());out=a.data.dataset
    old=run(min_fit(d,h,r,g,True),min_route(legacy=True)).data.dataset
    np.testing.assert_allclose(old[RAIN],out[RAIN],rtol=0,atol=1e-12)
    produced=run(min_fit(d,h,r,g,True),graph(("A",m.A,["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(out[RAIN],produced[RAIN].values.reshape(-1,2,2,2,2).min((2,4)))
    assert float(np.max(abs(d[RAIN].values.reshape(-1,2,2,2,2).min((2,4))-out[RAIN].values)))>.2
    d2=d.copy(deep=True);d2[RAIN].values[17,:2,:2]+=1.2
    dx=run(min_fit(d2,h,r,g),min_route()).data.dataset[RAIN].values-out[RAIN].values
    assert abs(dx[17,0,0])>.4 and np.count_nonzero(abs(dx)>1e-10)==1
    r2=r.copy(deep=True);r2[RAIN].values[:,:2,:2]*=1.21
    dy=(run(min_fit(d,h,r2,g),min_route()).data.dataset[RAIN]-out[RAIN]).values
    np.testing.assert_allclose(dy[:,0,0],.21*out[RAIN].values[:,0,0],rtol=0,atol=1e-10)
    np.testing.assert_allclose(dy[:,1,:],0,rtol=0,atol=1e-10)
    np.testing.assert_allclose(dy[:,0,1],0,rtol=0,atol=1e-10)
    assert out[RAIN].attrs["spatial_semantics"]=="grid_estimate" and out[RAIN].attrs["spatial_statistic"]=="sample_min"
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    proof=a.report["resource_preparation"]["native_monthly_minimum_prior"]
    assert proof["all_twelve_native_months"] and not proof["used_acceptance_labels_for_fitting"]
    netcdf(out,RAIN)
    print(json.dumps(dict(case="11-067",variant=k,A_only_mm_day=float(abs(dx[17,0,0])),
            earlier_gauge_mm_day=float(np.max(abs(dy))),native_gauges=16,earlier_days=len(h.time),
            legacy_numeric_also_matches=True,readback=True)))

@pytest.mark.parametrize("fault,why",[("held","split=train|surveyed"),("wrong_grid","coordinates"),
                      ("near_station","independent valid"),("partial","12 months"),("wrong_role","measured|observ")])
def test_monthly_refuses_wrong_gauge_or_calendar(fault,why):
    d,h,r,g=monthly_data(0)
    if fault=="held":r.attrs["split"]="holdout"
    if fault=="wrong_grid":r=r.assign_coords(lon=r.lon+.018)
    if fault=="near_station":r.station_id.values[0,0]=r.station_id.values[0,1]
    if fault=="partial":h=h.isel(time=slice(None,-8));r=r.isel(time=slice(None,-8))
    if fault=="wrong_role":r.attrs.update(source_role="forecast",ecodata_resource_provenance="forecast")
    with pytest.raises(ValueError,match=why):run(min_fit(d,h,r,g),min_route())

def hour_data(k):
    d,g,n=timed(k)
    stamp=pd.Timestamp(d.time_bounds.values[n,0]).strftime("%Y-%m-%dT%H:%M")
    return d,g,n,stamp

def idw_ctx(d,g):
    return AlgorithmContext((EcoDataBundle(d),),TEMP,"continuous",tuple(g.lat.values),tuple(g.lon.values),
             parameters={"target_grid":g},model_constraints={"unit":"K","output_unit":"K"})

def idw_route(n,stamp=None,*,legacy=False):
    a=("A",s.A,["source:0"],{"target_time_frequency":f"{n}h"})
    if legacy:
        return graph(a,("pick","bridge.select_time",["A"],{"timestamps":[stamp]}),("B",s.B,["pick"],{}))
    return graph(a,("B",s.B,["A"],{s.START:stamp} if stamp else {}))

@pytest.mark.parametrize("k",[0,1])
def test_actual_idw_uses_requested_interval(k):
    d,g,n,stamp=hour_data(k);c=idw_ctx(d,g)
    got=run(c,idw_route(n,stamp)).data.dataset
    label=pd.Timestamp(d.time_bounds.values[2*n-1,1] if k else d.time_bounds.values[n,0]).strftime("%Y-%m-%dT%H:%M")
    old=run(c,idw_route(n,label,legacy=True)).data.dataset
    np.testing.assert_allclose(old[TEMP],got[TEMP],rtol=0,atol=1e-12)
    bounds=d.time_bounds.values.reshape(-1,n,2)[1]
    np.testing.assert_array_equal(got.time_bounds,[bounds[0,0],bounds[-1,1]])
    assert got.time.values==(bounds[-1,1] if k else bounds[0,0]) and got[TEMP].attrs["temporal_semantics"]=="interval_mean"
    d2=d.copy(deep=True);d2[TEMP].values[n,2,2]+=2.41
    gap=float(abs(run(idw_ctx(d2,g),idw_route(n,stamp)).data.dataset[TEMP]-got[TEMP]).max())
    assert gap>.06
    offset=d.copy(deep=True);offset[TEMP].values[0,:,:]+=2.41
    np.testing.assert_array_equal(run(idw_ctx(offset,g),idw_route(n,stamp)).data.dataset[TEMP],got[TEMP])
    another=pd.Timestamp(d.time_bounds.values[3*n,0]).strftime("%Y-%m-%dT%H:%M")
    assert float(abs(run(c,idw_route(n,another)).data.dataset[TEMP]-got[TEMP]).max())>.31
    assert got[TEMP].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(got,TEMP)
    print(json.dumps(dict(case="11-095",variant=k,A_only_K=gap,window_hours=n,
         unselected_utc_does_not_change_B=True,legacy_bridge_numeric_also_matches=True,readback=True)))

@pytest.mark.parametrize("fault,why",[("no_explicit","single labelled"),("unavailable","name one actual"),
                          ("clock","UTC"),("held","under|protected|held|scor|live verified"),("outside","in-domain")])
def test_idw_refuses_invented_date_or_domain(fault,why):
    d,g,n,t=hour_data(0)
    if fault=="no_explicit":t=None
    if fault=="unavailable":t="2024-05-01T03:00"
    if fault=="clock":d.time.attrs["timezone"]="Asia/Shanghai"
    if fault=="held":d.attrs["split"]="holdout"
    if fault=="outside":g=g.assign_coords(lat=g.lat+.82)
    with pytest.raises(ValueError,match=why):run(idw_ctx(d,g),idw_route(n,t))

def geometry(g,d,v):
    return g.assign(geometry=(("lat","lon"),np.ones((g.lat.size,g.lon.size)),{"units":"1"})).assign_attrs(
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")

def test_auto_desktop_earlier_gauges_and_native_minimum(tmp_path):
    d,h,r,g=monthly_data(1)
    files={"current.nc":(d,RAIN),"earlier-actual.nc":(r,RAIN),"earlier-model.nc":(h,RAIN),"target.nc":(geometry(g,d,RAIN),"geometry")}
    scan,row=scan_graph(tmp_path,files,min_route()["nodes"],unit="mm/day")
    assert set(row["resource_bindings"])=={"historical_simulation","training_reference","target_grid"}
    check_result(scan,row,RAIN,run(min_fit(d,h,r,g),min_route()).data.dataset,"11-067",minimum=5)

def test_auto_desktop_explicit_idw_interval(tmp_path):
    d,g,n,t=hour_data(0)
    files={"current.nc":(d,TEMP),"target.nc":(geometry(g,d,TEMP),"geometry")}
    scan,row=scan_graph(tmp_path,files,idw_route(n,t)["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid"}
    check_result(scan,row,TEMP,run(idw_ctx(d,g),idw_route(n,t)).data.dataset,"11-095")
