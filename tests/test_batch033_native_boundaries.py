"""Actual native operation effects and requirements of exact downstream consumers."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph,netcdf
from test_batch025_extreme_preserve_roles_and_real_fallback import node,execute as tails,data as storms,E,V
from test_batch026_actual_scalar_bias_guard import context_factory
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_raster_pchip_scoped_interval import ctx,VAR,L,X

DQM="bias.xsdba_dqm";EQM="bias.xsdba_eqm";RATIO="bias.prior_series_ratio";MONTH="bias.prior_series_monthly_ratio"


def measured_support(native, name, seed=0):
    lat,lon=np.meshgrid(native.lat.values,native.lon.values,indexing="ij")
    n=np.arange(len(native.time))[:,None,None]
    s=native.copy(data=2.8+.06*(lat[None]-lat.min())+.17*(lon[None]-lon.min())+.117*n+.4*np.sin(.023*n+seed))
    return s.assign_attrs({**native.attrs,"split":"train","source_id":"independent-earlier-measurement","source_role":"measured"})


@pytest.mark.parametrize("n,A,B",[(14,"raster_task.spatial.bilinear",RATIO),(34,"raster_task.fusion.idw",DQM),
    (59,"raster_task.station.pykrige_ordinary",MONTH),(84,"raster_task.pchip",EQM)])
def test_native_single_utc_scalar_bounded_raster_not_real_time_series(n,A,B):
    nodea=("raster",A,["source:0"],{})
    days=pd.date_range("2022-01-01T09:00",periods=24,freq="MS") if B==MONTH else pd.date_range("2022-02-01T09:00",periods=24,freq="h")
    history=[]
    def inputs(t,x):
        c,v=context_factory(A,t,x)
        if B in {RATIO,MONTH}:
            d=c.sources[0].dataset.copy(deep=True)
            y,z=np.indices(d[v].shape)
            d[v].values[:]=4.4+.15*y+.18*z+.025*y*z+x
            d[v].attrs.update(units="mm",physical_variable="precipitation_amount",temporal_semantics="interval_total")
            c=replace(c,sources=(EcoDataBundle(d),),model_constraints=dict(unit="mm"))
        return c,v
    for i,t in enumerate(days):
        c,v=inputs(t.to_datetime64(),.097*i+.15*np.sin(.34*i))
        past=run(c,graph(nodea)).data.dataset
        assert past.time.dims==() and past.time.values==t.to_datetime64()
        history.append(past[v])
    t=np.datetime64("2025-02-01T10:00","ns")
    c,v=inputs(t,.63)
    present=run(c,graph(nodea)).data.dataset
    assert present.time.dims==() and present.time.values==t and present[v].dims==("lat","lon")
    np.testing.assert_array_equal(present.time_bounds,[t,t+np.timedelta64(1,"h")])
    c2,_=inputs(t,1.29)
    changed=run(c2,graph(nodea)).data.dataset
    np.testing.assert_allclose(changed[v]-present[v],.66,rtol=0,atol=2e-7)
    old=xr.concat(history,"time")
    observed=measured_support(old,v)
    assert old.time.values[-1]<present.time.values
    if B in {RATIO,MONTH}:
        ratio=float(observed.sum()/old.sum())
        state=xr.Dataset(dict(mean_ratio=xr.DataArray(ratio)) if B==RATIO else
            dict(monthly_ratio=observed.groupby("time.month").sum(dim=old.dims)/old.groupby("time.month").sum(dim=old.dims)),
            attrs=dict(calibration_source_id=present.attrs["source_id"],training_end=str(days[-1]),unit="mm"))
        params=dict(c.parameters,fitted_state=state)
        regex="scalar interpolated snapshot"
    else:
        params=dict(c.parameters,historical_simulation=old.assign_attrs(split="train"),training_reference=observed,
                    calibration_source_id=present.attrs["source_id"],nquantiles=10)
        regex="scalar UTC snapshot"
    with pytest.raises(ValueError,match=regex):
        run(replace(c,parameters=params),graph(nodea,("consumer",B,["raster"],{})))
    netcdf(present,v)


def test_019_native_gp_residual_reacts_but_current_not_chronological_for_dqm():
    from test_gp_residual import case
    c=case()
    ds=c.sources[0].dataset.copy(deep=True).assign_attrs(source_id="unique-GP-background-N033",time_basis="UTC")
    ds.v.attrs.update(temporal_semantics="instantaneous")
    ds.time.attrs["time_basis"]="UTC"
    c=replace(c,sources=(EcoDataBundle(ds),))
    A=("resid","fusion.gp_residual",["source:0"],{})
    output=run(c,graph(A)).data.dataset
    assert output.time.dims==() and np.isfinite(output.v).all()
    varied=c.observations.copy();varied.value+=.63
    moved=run(replace(c,observations=varied),graph(A)).data.dataset
    assert np.max(abs(output.v-moved.v)).item()>.3
    time=pd.date_range("2019-03-01",periods=80)
    n=np.arange(80)[:,None,None]; y,x=np.indices(output.v.shape)
    hist=xr.DataArray(9.8+.075*n+.23*y+.19*x+.21*np.sin(n*.3),dims=("time","lat","lon"),
                   coords=dict(time=time,lat=ds.lat,lon=ds.lon),attrs={**ds.v.attrs,"split":"train"})
    obs=hist.copy(data=10.5+.072*n+.21*y+.24*x+.24*np.cos(n*.29))
    p=dict(c.parameters,historical_simulation=hist,training_reference=obs,calibration_source_id=ds.attrs["source_id"])
    with pytest.raises(ValueError,match="scalar UTC snapshot"):
        run(replace(c,parameters=p),graph(A,("dqm",DQM,["resid"],{})))
    netcdf(output,"v")


def test_024_genuine_two_orthometric_layers_do_not_form_an_application_chronology_for_monthly_ratio():
    from test_selected_kriging_level_consumers import base,U3
    c,obs=base()
    ds=c.sources[0].dataset.assign_attrs(source_id="current-original-projected-profile-N033")
    c=replace(c,sources=(EcoDataBundle(ds),),parameters=dict(c.parameters,target_z=[150.,350.]))
    A=("u3",U3,["source:0"],{})
    y=run(c,graph(A)).data.dataset
    assert y.time.dims==() and y.x.dims==("z","lat","lon")
    assert np.array_equal(y.z,[150.,350.]) and y.z.attrs["units"]=="m"
    changed=obs.copy();changed["value"]+=.83
    z=run(replace(c,observations=changed),graph(A)).data.dataset
    assert np.max(abs(z.x-y.x)).item()>.4
    # Provide real annual independent state on native dates; it cannot supply
    # an application time axis for the actual two given height values.
    cal_dates=pd.date_range("2021-01-01",periods=730)
    i=np.arange(len(cal_dates))
    m1=4.2+.015*i+.71*np.sin(.042*i)
    m2=5.7+.014*i+.6*np.cos(.041*i)
    seasonal=pd.Series(m2,index=cal_dates).groupby(cal_dates.month).sum()/pd.Series(m1,index=cal_dates).groupby(cal_dates.month).sum()
    coef=xr.Dataset(dict(monthly_ratio=xr.DataArray(seasonal.to_numpy(),dims="month",coords=dict(month=np.arange(1,13)))),
                    attrs=dict(calibration_source_id=ds.attrs["source_id"],training_end=str(cal_dates[-1]),unit="1"))
    with pytest.raises(ValueError,match="scalar interpolated snapshot"):
        run(replace(c,parameters=dict(c.parameters,fitted_state=coef)),graph(A,("monthly",MONTH,["u3"],{})))
    netcdf(y,"x")


def test_035_actual_long_point_extreme_cannot_substitute_a_complete_raster_for_ordinary_adapter():
    app,h,o,_=storms()
    A=node("extreme",E,["source:0"])
    q,_=tails([A],[app],h,o)
    k=int(np.argmax(app[V].values)); moved=app.copy(deep=True);moved[V].values[k]+=.83
    alt,_=tails([A],[moved],h,o)
    assert abs((alt[V]-q[V]).values[k])>.3 and q[V].dims==("time",)
    B=node("area","raster_task.station.pykrige_ordinary",["extreme"])
    with pytest.raises(ValueError,match="Explicit single labelled raster time|Finite 2D lat/lon"):
        tails([A,B],[app],h,o)
    netcdf(q,V)


def test_039_actual_cubic_regional_hourly_series_not_a_native_station_extreme_trajectory():
    from test_batch026_station_grid_gap_nearest import daily,LAT,LON,V
    t=pd.date_range("2025-05-01",periods=390)
    old=pd.date_range("2022-01-01",periods=420)
    y,x=np.indices((len(LAT),len(LON)))
    jj=np.arange(len(t))[:,None,None];ii=np.arange(len(old))[:,None,None]
    app=daily(t,6.7+.011*jj+.21*y+.17*x+.012*x*y+.48*np.sin(jj*.15))
    hist=daily(old,5.5+.010*ii+.32*y+.19*x+.011*x*y+.61*np.cos(ii*.071))
    ref=daily(old,6.7+.012*ii+.24*y+.23*x+.009*x*y+.55*np.cos(ii*.061))
    ref.attrs.update(source_id="independent-matched-native-rain-layer",source_role="measured")
    app[V].values[[8,49],3,3]=np.nan
    hist[V].values[[17,151],3,3]=np.nan
    A=("cubic","reconstruction.grid_gap_cubic",["source:0"],dict(grid_gap_recovery=True,grid_gap_interior_only=True))
    C=lambda d,params=None:AlgorithmContext((EcoDataBundle(d),),V,"continuous",model_constraints=dict(unit="mm/day"),parameters=params or {})
    previous=run(C(hist),graph(A)).data.dataset
    current=run(C(app),graph(A)).data.dataset
    assert current.grid_gap_recovered.sum().item()==2 and previous.grid_gap_recovered.sum().item()==2
    assert current[V].dims==("time","lat","lon") and previous.time.values[-1]<current.time.values[0]
    inp=app.copy(deep=True);inp[V].values[8,2:5,2:5]+=.6
    m=run(C(inp),graph(A)).data.dataset
    assert abs((m[V]-current[V]).values[8,3,3])>.55
    p=dict(calibration_source_id=app.attrs["source_id"],historical_simulation=previous[V].assign_attrs(split="train"),
          training_reference=ref[V].assign_attrs(split="train"),cluster_thresh="10 mm/day",nquantiles=10)
    with pytest.raises(ValueError,match="one-dimensional time series"):
        run(C(app,p),graph(A,("tail",E,["cubic"],{})))
    netcdf(current,V)


def test_049_actual_hourly_residual_is_multisource_not_fresh_affine_priors():
    from test_residual_hourly_nearest_bridge import fixture,context,V
    ds,gauges,site=fixture(raw_gap=False,hours=24*3)
    c=context(ds,gauges,site)
    a=("residual","fusion.residual",["source:0","source:1"],{})
    first=run(c,graph(a)).data.dataset
    alt=run(context(*fixture(raw_gap=False,hours=24*3,gauge_shift=.74)),graph(a)).data.dataset
    assert first[V].dims==("time","lat","lon") and first.attrs.get("fusion_method")
    assert np.max(abs(first[V]-alt[V])).item()>.6
    days=pd.date_range("2022-04-04",periods=240,freq="h")
    t=np.arange(len(days))[:,None,None];y,x=np.indices(first[V].shape[1:])
    old=4.7+.01*t+.23*y+.17*x+.42*np.sin(t*.14)
    gauge=5.3+.014*t+.20*y+.158*x+.36*np.cos(t*.14)
    slope,intercept=np.polyfit(old.ravel(),gauge.ravel(),1)
    s=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
                attrs=dict(calibration_source_id=first.attrs["source_id"],training_end=str(days[-1]),unit=first[V].attrs["units"]))
    with pytest.raises(ValueError,match="Already calibrated distribution|second bias correction"):
        run(replace(c,parameters=dict(c.parameters,fitted_state=s)),graph(a,("aff","bias.prior_series_affine",["residual"],{})))
    netcdf(first,V)


def test_054_authorized_timed_nonnegative_is_actual_but_remains_a_scalar_for_eqm():
    d=physical_grid("2025-06-01",1)
    d[VAR].values[0,2,2]=-.34
    d[VAR].attrs.update(units="mm",physical_variable="precipitation_amount",temporal_semantics="interval_total")
    a=("clip","raster_task.nonnegative",["source:0"],{})
    c=replace(ctx(d),target_lat=tuple(L),target_lon=tuple(X),model_constraints=dict(unit="mm",nonnegative=True))
    out=run(c,graph(a)).data.dataset
    assert out.time.dims==() and out[VAR].values[2,2]==0
    raw=d.copy(deep=True);raw[VAR].values[0,2,2]=.54
    moved=run(replace(c,sources=(EcoDataBundle(raw),)),graph(a)).data.dataset
    assert moved[VAR].values[2,2]==.54 and out.time.values==d.time.values[0]
    old=physical_grid("2022-01-01",96);obs=physical_grid("2022-01-01",96,reference=True)
    t=np.arange(96)[:,None,None]; y,x=np.indices((6,6))
    for fixture,z in ((old,.21),(obs,.36)):
        fixture[VAR].values[:]=3.+.016*t+.13*y+.18*x+z+.31*np.sin(.19*t+z)
        fixture[VAR].attrs.update(d[VAR].attrs)
    p=dict(historical_simulation=old[VAR].assign_attrs(split="train"),training_reference=obs[VAR].assign_attrs(split="train"),
            calibration_source_id=d.attrs["source_id"],nquantiles=10)
    with pytest.raises(ValueError,match="scalar UTC snapshot"):
        run(replace(c,parameters=p),graph(a,("actual",EQM,["clip"],{})))
    netcdf(out,VAR)
