"""Canonical B49: same support protects both valid numerical data and categorical refusals."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import log,ctx,temp,VAR
from test_batch048_actual_station_rf_and_gap_roles import rf,V,RFA


def test_086_actual_weather_rf_native_basis_then_distinct_true_nearest_target():
    c,d,o,_,g=rf()
    # Unique non-midpoint receiver coordinates, with distinct authorized geometry.
    glat=np.array([d.lat.values[0]+.024,d.lat.values[1]+.016,d.lat.values[3]+.019,d.lat.values[4]+.016])
    glon=np.array([d.lon.values[0]+.022,d.lon.values[1]+.012,d.lon.values[2]+.018,d.lon.values[3]+.015,d.lon.values[4]+.021])
    g=g.assign_coords(lat=glat,lon=glon)
    route=replace(c,target_lat=tuple(glat),target_lon=tuple(glon),parameters={**c.parameters,"target_grid":g})
    b=("B","spatial.nearest",[RFA[0]],{})
    q=run(route,graph(RFA,b));out=q.data.dataset
    audit=backend_report(q,RFA[1]);assert audit["kept_RF_native_before_nearest"] and not audit["kept_RF_native_before_bilinear"]
    prior=run(c,graph(RFA)).data.dataset
    rows=np.argmin(abs(prior.lat.values[:,None]-glat),axis=0);cols=np.argmin(abs(prior.lon.values[:,None]-glon),axis=0)
    np.testing.assert_allclose(out[V],prior[V].values[np.ix_(rows,cols)],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(out.time,prior.time)
    changed=o.copy(deep=True);changed.loc[6:10,"value"]+=.83
    second=run(replace(route,observations=changed),graph(RFA,b)).data.dataset
    delta=float(abs(second[V]-out[V]).max());assert delta>.1
    assert out[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    wrong=g.assign_coords(time=xr.DataArray(prior.time.values+np.timedelta64(1,"h"),attrs=dict(timezone="UTC")))
    with pytest.raises(ValueError,match="final geometry UTC differs"):
        run(replace(route,parameters={**route.parameters,"target_grid":wrong}),graph(RFA,b))
    netcdf(out,V)
    log(case=86,numeric=True,A_independent_measured_original_changes_true_native_nearest_B=delta,netcdf=True)


def test_056_daily_month_imputation_does_not_manufacture_two_spatial_axes():
    from test_batch048_root_daily_recovery_sigma import sample
    from test_workflow_weighted_daily_ffill import ctx as rain_context
    a,_,_,s,mask=sample()
    c=replace(rain_context(a),parameters={"fitted_state":s})
    a1=("A","reconstruction.daily_month_mean",["source:0"],{})
    true=run(c,graph(a1)).data.dataset
    np.testing.assert_array_equal(true.rain.values[mask],np.full(mask.sum(),s.month_mean.values[2]))
    d=temp("2026-05-21T09",3,point=True)
    lat=d.lat.values.reshape(3,2).mean(1);lon=d.lon.values.reshape(3,2).mean(1)
    c=replace(c,target_lat=tuple(lat),target_lon=tuple(lon))
    with pytest.raises(ValueError):
        run(c,graph(a1,("B","spatial.xarray_median",["A"],{})))
    q=run(replace(ctx(d),target_lat=tuple(lat),target_lon=tuple(lon)),graph(("B","spatial.xarray_median",["source:0"],{}))).data.dataset
    expected=np.median(d[VAR].values.reshape(3,3,2,3,2),axis=(2,4))
    np.testing.assert_allclose(q[VAR],expected,atol=1e-9,rtol=0)
    netcdf(q,VAR)
    log(case=56,guarded=True,complete_separate_spatial_positive=True,netcdf=True)


def test_026_joint_rf_actual_separate_native_lattice_then_modern_bilinear():
    c,d,o,_,g=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":["wind","temperature"]}})
    a=("actual_native_joint","fusion.station_rf_joint",["source:0"],{})
    b=("real_distinct_bilinear","spatial.regrid.bilinear",[a[0]],{})
    wanted=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={**c.parameters,"target_grid":g})
    active=run(wanted,graph(a,b));p=active.data.dataset
    assert backend_report(active,a[1])["kept_RF_native_before_bilinear"]
    native=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(p[V],native[V].interp(lat=g.lat,lon=g.lon),atol=1e-9,rtol=0)
    assert native[V].shape==(6,6) and p[V].shape==(4,5)
    oo=o.copy(deep=True);oo["value"]+=.71
    alt=run(replace(wanted,observations=oo),graph(a,b)).data.dataset
    diff=float(abs(alt[V]-p[V]).max())
    assert diff>.4 and p[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    np.testing.assert_array_equal(p.time,native.time)
    netcdf(p,V)
    log(case=26,numeric=True,actual_joint_rf_A_only_B_delta=diff,netcdf=True)
