"""True model predictors and actual matching UTC intervals, without substitutions."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.spatiotemporal_detail import Reconstruction
from ecodata.algorithms.station_rf_pchip_background import NEAREST,NEAREST_NAME
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope
from test_batch051_metpy_model_predictor import V,setup


def test_017_verified_actual_nearest_is_a_real_independent_forest_predictor():
    c,d,o,g=setup()
    a=("A",NEAREST,["source:0"],{})
    b=("B","fusion.station_rf_background",["A"],{})
    nice=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(nice[V].values,d[V].sel(lat=g.lat,lon=g.lon,method="nearest").values,atol=1e-10,rtol=0)
    main=run(c,graph(a,b));z=main.data.dataset
    report=backend_report(main,b[1])
    assert report["actual_upstream_nearest_background_used"] and report["features"]==[NEAREST_NAME]
    raw=d.copy(deep=True);raw[V].values[1:4,2:5]+=4.35
    qa=replace(c,sources=(EcoDataBundle(raw),))
    onlya=run(qa,graph(a,b)).data.dataset
    bs=o.copy(deep=True);bs.loc[6:11,"value"]+=.73
    onlyb=run(replace(c,observations=bs),graph(a,b)).data.dataset
    delta=float(abs(onlya[V]-z[V]).max());bd=float(abs(onlyb[V]-z[V]).max())
    assert delta>.3 and bd>.25
    standalone=replace(c,sources=(EcoDataBundle(nice),),auxiliaries=(nice[[V]].rename({V:NEAREST_NAME}),),
                       parameters={**c.parameters,"feature_groups":{"background":[NEAREST_NAME]}})
    pred=run(standalone,graph((b[0],b[1],["source:0"],{}))).data.dataset
    np.testing.assert_allclose(pred[V],z[V],atol=1e-10,rtol=0)
    wrong=g.assign_coords(time=xr.DataArray(nice.time.values+np.timedelta64(5,"m"),attrs={"time_basis":"UTC"}))
    assert "actual in-domain" in scope(replace(c,parameters={**c.parameters,"target_grid":wrong}),a,b)["reason"]
    assert scope(replace(c,observations=o.assign(split="holdout")),a,b)["category"]!="no_new_information"
    netcdf(z,V);log(case=17,A_only_prediction_delta_ug_m3=delta,independent_B_sites_delta_ug_m3=bd,actual_met_clock=True,netcdf=True)


def test_021_matching_actual_2h_windows_not_same_label_with_wrong_duration():
    c,d,t=detail_setup()
    wanted=t[1::2]
    recipe=c.parameters["reconstruction"]
    def actual_hours(ds,ticks,hours,identity,bump=0.):
        ds=ds.copy(deep=True).assign_coords(time=ticks)
        ds.attrs.update(source_id=identity,time_basis="UTC")
        ds.time.attrs.update(timezone="UTC",bounds="time_bounds")
        ds[VAR].attrs["temporal_semantics"]="interval_mean"
        ds["time_bounds"]=(("time","edges"),np.stack([ticks-np.timedelta64(hours,"h"),ticks],axis=1))
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2000-01-01"
        ds[VAR].values[:]+=bump
        return ds
    d=actual_hours(d,t,1,"true independent hourly modeled source")
    peer=actual_hours(c.sources[1].dataset.isel(time=slice(1,None,2)),wanted,2,"true separate co-registered parent",.31)
    fine=actual_hours(d.isel(time=slice(1,None,2)),wanted,2,"true separate observed fine anchors",.53)
    coarse=actual_hours(recipe.coarse.sel(time=wanted),wanted,2,"true independent measured coarse",.42)
    def with_recipe(obs):
        return Reconstruction(fine,obs,dict(variable=VAR,target_lat=d.lat.values,target_lon=d.lon.values,target_times=wanted))
    r=with_recipe(coarse)
    q=replace(c,sources=(EcoDataBundle(d),EcoDataBundle(peer)),parameters={"reconstruction":r,"target_time_frequency":"2h","temporal_semantics":"mean"})
    a=("A","temporal.semantic_resample",["source:0"],{})
    b=(A[0],A[1],["A","source:1"],A[3])
    y=run(q,graph(a,b)).data.dataset
    np.testing.assert_array_equal(y.time,wanted)
    np.testing.assert_array_equal(y.time_bounds,peer.time_bounds)
    np.testing.assert_allclose(r.aggregate(y[VAR].values),coarse[VAR].values,atol=1e-10,rtol=0)
    perturbed=d.copy(deep=True);perturbed[VAR].values[2,2,2]+=.83
    moved=run(replace(q,sources=(EcoDataBundle(perturbed),q.sources[1])),graph(a,b)).data.dataset
    dx=(moved[VAR]-y[VAR]).values
    assert float(abs(dx[1]).max())>.2
    np.testing.assert_array_equal(dx[[0,2]],0.)
    wrong=peer.copy(deep=True);wrong.time_bounds.values[:,0]+=np.timedelta64(1,"h")
    assert "exact actual UTC interval endpoints" in scope(replace(q,sources=(q.sources[0],EcoDataBundle(wrong))),a,b)["reason"]
    wrong=coarse.copy(deep=True);wrong.time_bounds.values[:,0]+=np.timedelta64(1,"h")
    assert "exact actual UTC interval endpoints" in scope(replace(q,parameters={**q.parameters,"reconstruction":with_recipe(wrong)}),a,b)["reason"]
    netcdf(y,VAR);log(case=21,A_only_true_middle_window_delta_K=float(abs(dx).max()),wrong_same_label_intervals_refused=True,netcdf=True)
