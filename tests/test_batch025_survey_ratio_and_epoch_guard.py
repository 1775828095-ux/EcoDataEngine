"""A surveyed daily ratio is not interchangeable with a scalar interpolation snapshot."""
from dataclasses import replace
from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import REG
from test_batch021_history_output_directions import area_pair, graph, run, AREAL
from test_metpy_verified_epoch import context as metpy_context, VAR as TEMP
from test_batch021_history_output_directions import netcdf

POINTS="bridge.grid_to_points"
RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
MONTHLY="bias.prior_series_monthly_ratio"
SCALING="bias.xsdba_scaling"
EXTREME="bias.xsdba_extreme"


def paired_survey():
    app,hist,_,_=area_pair()
    lat,lon=25.27,-107.71
    sid="field-survey-gauge-025"
    geo=xr.Dataset(coords=dict(point=[0],lat=("point",[lat]),lon=("point",[lon]),station_id=("point",[sid])),
                   attrs=dict(source_id="actual-survey-only-025",source_role="surveyed_geometry",crs="EPSG:4326"))
    site=dict(point=[0],lat=("point",[lat]),lon=("point",[lon]),station_id=("point",[sid]))
    for ds in (app,hist):
        ds[AREAL].attrs["spatial_semantics"]="grid_estimate"
    t=np.arange(len(hist.time),dtype=float)
    amount=9.1+.019*t+.72*np.sin(.18*t)+.22*np.cos(.99*t)
    obs=xr.Dataset({AREAL:(("time","point"),amount[:,None],dict(hist[AREAL].attrs,spatial_semantics="point",
                     source_role="measured")), "time_bounds":hist.time_bounds},
                   coords=dict(time=hist.time,**site),attrs=dict(crs="EPSG:4326",time_basis="UTC",
                   source_id="independent-original-recording-gauge-025",source_role="measured",split="train",
                   ecodata_resource_role="training_reference",ecodata_resource_provenance="measured",
                   ecodata_resource_for=app.attrs["source_id"],ecodata_resource_variable=AREAL))
    return app,hist,geo,obs


def scfg(app,hist,geo,obs):
    return AlgorithmContext((EcoDataBundle(app),EcoDataBundle(geo)),AREAL,"continuous",
                   parameters=dict(prior_resources=dict(historical_simulation=hist,training_reference=obs)))


def route(replay=True,sample="linear"):
    return graph(("surveyed",POINTS,["source:0","source:1"],dict(method=sample)),
                 ("ratio",RATIO,["surveyed"],dict(replay_training_prefix=True) if replay else {}))


def direct_bilinear(d,geo):
    return d[AREAL].interp(lat=geo.lat,lon=geo.lon,method="linear").values[:,0]


def test_010_real_early_selected_point_pair_training_and_application_estimate_readback():
    app,hist,geo,obs=paired_survey()
    result=run(scfg(app,hist,geo,obs),route())
    out=result.data.dataset
    coeff=obs[AREAL].values[:,0].sum()/direct_bilinear(hist,geo).sum()
    expected=direct_bilinear(app,geo)*coeff
    np.testing.assert_allclose(out[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    assert out[AREAL].attrs["spatial_semantics"]=="point_estimate"
    assert out.attrs["source_role"]=="model_estimate" and out.station_id.item()==geo.station_id.item()
    evidence=result.report["resource_preparation"]["prior_graph_replay"]
    assert evidence["training_records"]==730 and evidence["operations"]==[POINTS]
    assert evidence["verified_survey_geometry"]["paired_single_site"]
    assert not evidence["used_application_values_for_fitting"]
    assert not evidence["verified_survey_geometry"]["created_measurements"]
    changed=app.copy(deep=True);changed[AREAL].values[7,1,1]+=.87
    moved=run(scfg(changed,hist,geo,obs),route()).data.dataset
    dif=(moved[AREAL]-out[AREAL]).values[:,0]
    assert np.flatnonzero(abs(dif)>1e-10).tolist()==[7] and dif[7]>.2
    np.testing.assert_allclose(dif,(direct_bilinear(changed,geo)-direct_bilinear(app,geo))*coeff,rtol=0,atol=1e-10)
    old=obs.copy(deep=True);old[AREAL].values*=1.03
    changed_fit=run(scfg(app,hist,geo,old),route()).data.dataset
    np.testing.assert_allclose(changed_fit[AREAL].values[:,0],1.03*expected,rtol=0,atol=1e-10)
    payload,_=artifact(out,"ratio-series-estimate-at-a-true-surveyed-location.nc",AREAL)
    with xr.open_dataset(BytesIO(payload[1])) as net:
        np.testing.assert_allclose(net[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(net.time_bounds,app.time_bounds)
        assert net.station_id.item()==geo.station_id.item()


@pytest.mark.parametrize("issue,reason",[
    ("nearest","linear sampler"),("other_survey","coordinates differ"),("wrong_site","station IDs differ"),
    ("model_as_truth","measured"),("no_early_year","complete earlier UTC year"),
    ("prebound","actual same-prefix"),("evaluation","protected|Protected|split=train|before the original"),
])
def test_010_false_survey_or_coefficients_cannot_bypass_actual_native_history(issue,reason):
    a,h,g,y=paired_survey();r=route()
    if issue=="nearest":r=route(sample="nearest")
    if issue=="other_survey":y=y.assign_coords(lon=("point",[float(y.lon.item())+.03]))
    if issue=="wrong_site":y=y.assign_coords(station_id=("point",["different-gauge"]))
    if issue=="model_as_truth":y.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if issue=="no_early_year":h,y=(i.isel(time=slice(0,200)) for i in (h,y))
    if issue=="evaluation":y.attrs.update(split="holdout")
    cfg=scfg(a,h,g,y)
    if issue=="prebound":
        r=route(replay=False)
        state=xr.Dataset(dict(mean_ratio=xr.DataArray(1.2)),attrs=dict(calibration_source_id=a.attrs["source_id"],
                                      training_end=str(h.time.values[-1])))
        cfg=replace(cfg,parameters=dict(fitted_state=state))
    with pytest.raises(ValueError,match=reason):
        run(cfg,r)


STATIONS=[
    (14,"station.metpy_cressman",RATIO),
    (50,"station.pykrige_ordinary",AFFINE),
    (54,"station.metpy_linear",AFFINE),
    (86,"station.metpy_cressman",AFFINE),
    (94,"station.pykrige_ordinary",MONTHLY),
]


def actual_station_context(stamp,index,algorithm):
    ctx=metpy_context(target_stamp=stamp)
    source=ctx.sources[0].dataset.assign_coords(time=xr.DataArray(stamp,attrs=dict(time_basis="UTC")))
    source.attrs.update(source_id="native-station-interpolation-forecast-025")
    measured=ctx.observations.copy(deep=True)
    measured["time"]=pd.to_datetime(np.repeat(stamp,len(measured)),utc=True)
    measured["value"]+=.09*index+.06*np.sin(index*.81)
    measured.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
    options=(dict(minimum_neighbors=2,search_radius=160000.) if algorithm=="station.metpy_cressman"
             else dict(variogram_model="linear") if algorithm=="station.pykrige_ordinary" else {})
    return replace(ctx,sources=(EcoDataBundle(source),),observations=measured,
                   parameters=dict(ctx.parameters,**options)),options


@lru_cache
def station_snapshots(algorithm):
    dates=pd.date_range("2022-01-01T09:00:00",periods=24,freq="MS")
    estimated=[]
    for i,date in enumerate(dates):
        cfg,params=actual_station_context(date.to_datetime64(),i,algorithm)
        A=("A",algorithm,["source:0"],params)
        ds=run(cfg,graph(A)).data.dataset
        assert ds.time.dims==() and ds.time.values==date.to_datetime64()
        assert np.isfinite(ds[TEMP]).all()
        estimated.append(float(ds[TEMP].values[1,1]))
    # Separate synthetic surveyed gauge history at the exact output cell centre.
    age=np.arange(len(dates),dtype=float)
    truth=288.+.10*age+.21*np.cos(age*.53)+.02*np.sin(age*1.3)
    stamp=np.datetime64("2024-03-14T09:00:00","ns")
    cfg,params=actual_station_context(stamp,29,algorithm)
    return cfg,params,dates,np.asarray(estimated),truth


@pytest.mark.parametrize("number,A,B",STATIONS)
def test_station_routes_real_earlier_snapshots_not_fabricated_b_series(number,A,B):
    cfg,params,dates,forecasts,measured=station_snapshots(A)
    actual=("A",A,["source:0"],params)
    a=run(cfg,graph(actual)).data.dataset
    dates=np.asarray(dates)
    assert dates[-1]<a.time.values and a.time.dims==()
    assert a[TEMP].dims==("lat","lon") and np.isfinite(a[TEMP]).all()
    monitored=(float(a.lat.values[1]),float(a.lon.values[1]))
    y=cfg.observations.copy(deep=True);y["value"]+=.53
    changed=run(replace(cfg,observations=y),graph(actual)).data.dataset
    np.testing.assert_allclose(changed[TEMP]-a[TEMP],.53,rtol=0,atol=1e-7)
    slope,offset=np.polyfit(forecasts,measured,1)
    # A candidate state exists before the genuine application epoch, but a
    # scalar grid snapshot provides no dated series through the exact B port.
    if B==RATIO:
        values=dict(mean_ratio=xr.DataArray(measured.sum()/forecasts.sum()))
    elif B==AFFINE:
        values=dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset))
    else:
        m=pd.DatetimeIndex(dates).month.to_numpy()
        values=dict(monthly_ratio=("month",[measured[m==month].sum()/forecasts[m==month].sum() for month in range(1,13)]))
    stored=xr.Dataset(values,coords={"month":np.arange(1,13)} if B==MONTHLY else {},attrs=dict(
        calibration_source_id=a.attrs["source_id"],training_end=str(dates[-1]),unit="K",
        retained_latitude=monitored[0],retained_longitude=monitored[1]))
    complete=replace(cfg,parameters=dict(cfg.parameters,fitted_state=stored))
    with pytest.raises(ValueError,match="scalar interpolated snapshot is not a time series"):
        run(complete,graph(actual,("B",B,["A"],{})))
    netcdf(a,TEMP)


def test_010_automatically_matched_scanner_unchanged_static_geometry_and_earlier_sources(tmp_path):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,hist,geo,obs=paired_survey()
    locator=geo.drop_vars("station_id").assign(surveyed_location_id=("point",geo.station_id.values))
    expected=direct_bilinear(app,geo)*(obs[AREAL].values[:,0].sum()/direct_bilinear(hist,geo).sum())
    for tag,ds in dict(app=app,hist=hist,survey=locator,obs=obs).items():
        ds.to_netcdf(tmp_path/(tag+".nc"))
    scan,_=Scanner().scan(tmp_path);ids={};checked={}
    for i,row in enumerate(scan["rows"],1):
        name="surveyed_location_id" if row["name"]=="survey.nc" else AREAL
        j,field=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        checked[fid]=dict(variable_name=name,header=field.get("original_header",name))
    protocol=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["survey.nc"]]},{"target_unit":"mm/day"},checked)
    include_training_resources(scan,protocol,checked)
    g=route(replay=False);g["nodes"][0]["parents"]=[ids["app.nc"],ids["survey.nc"]]
    option=field_workflow_option(dict(graph=g),dict(id="surveyed-real-prior-rain-ratio",field_workflow_protocol=protocol))
    assert option["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["obs.nc"])
    field_workflows.verify(scan,[option]);assert option["field_trial_passed"],option["field_trials"]
    final=field_workflows.selected_result(scan,option)
    assert final["original_report"][0]["output_read_back"]
    with xr.open_dataset(BytesIO(final["files"][0][1])) as o:
        np.testing.assert_allclose(o[AREAL].values[:,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(o.time_bounds,app.time_bounds)
        assert o.station_id.item()==geo.station_id.item()


def test_018_actual_extreme_and_prior_ratio_are_alternatives_never_second_bias():
    from test_workflow_station_series import dataset
    from test_batch009_station_affine_history import VAR

    def one(start,n,earlier=False,measured=False):
        frame=dataset("D",n,daily=True,station=True,earliest=start,measured=measured,
                      split="train" if earlier else "application").squeeze(("lat","lon"))
        j=np.arange(n,dtype=float)
        rng=np.random.default_rng(1941 if measured else 4372 if earlier else 8611)
        amplitude=rng.uniform(7.,19.,n//8+1)
        storms=np.where((j%8)<2,amplitude[(j//8).astype(int)]-.26*(j%8),0.)
        frame[VAR].values[:]=(8.9+.93*np.sin(j*.39)+1.025*storms+.22*np.sin(j*.29) if measured
                              else 8.4+.82*np.sin(j*.36)+storms)
        return frame
    a,h,y=one("2025-01-01",365),one("2022-01-01",730,True),one("2022-01-01",730,True,True)
    factor=float(y[VAR].sum()/h[VAR].sum())
    fit=xr.Dataset(dict(mean_ratio=xr.DataArray(factor)),attrs=dict(
                   calibration_source_id=a.attrs["source_id"],training_end=str(h.time.values[-1])))
    c=AlgorithmContext((EcoDataBundle(a),),VAR,"continuous",parameters=dict(
        training_reference=y[VAR].assign_attrs(split="train"),historical_simulation=h[VAR].assign_attrs(split="train"),
        calibration_source_id=a.attrs["source_id"],cluster_thresh="12 mm/day",q_thresh=.69,fitted_state=fit))
    E=("extreme",EXTREME,["source:0"],{})
    R=("ratio",RATIO,["source:0"],{})
    rain=run(c,graph(E)).data.dataset
    assert rain.attrs["bias_adjustment_applied"]==EXTREME and np.isfinite(rain[VAR]).all()
    assert float(abs(rain[VAR]-a[VAR]).max())>.3
    np.testing.assert_allclose(run(c,graph(R)).data.dataset[VAR],factor*a[VAR],rtol=0,atol=1e-10)
    with pytest.raises(ValueError,match="second bias correction"):
        run(c,graph(E,("ratio",RATIO,["extreme"],{})))
    netcdf(rain,VAR)
