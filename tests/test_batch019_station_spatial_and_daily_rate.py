"""Batch19 supplied-support causal witnesses, no fabricated site provenance."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import VAR,REG,GEO,LAT,LON,fixture,runtime
from test_batch015_monthly_site_ratio_and_weighted import monthly_fixture
from test_batch017_sampled_station_histories import (
    AFFINE,MONTHLY,RATIO,STATION,WARP,proposed,native_proj,donor_index,assert_real_desktop,
)
from test_batch018_station_nearest_and_monthly_xclim import nearest_oracle
from test_workflow_station_series import dataset

LEGACY="spatial.bilinear"
MODERN="spatial.regrid.bilinear"
NEAREST="reconstruction.daily_nearest"
XCLIM="temporal.xclim_statistics"


def bilinear(ds):
    return ds[VAR].interp(lat=LAT[1],lon=LON[1],method="linear").values

def test_015_legacy_bilinear_true_same_fit_and_output_not_alias_substitution(tmp_path):
    app,hist,gauge,_=fixture()
    p=UnifiedAlgorithmPipeline(REG);g=proposed(LEGACY,AFFINE)
    r=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False,allow_method_replanning=False)
    assert [n["algorithm"] for n in r.report["graph"]["nodes"]]==[LEGACY,STATION,AFFINE]
    expected=np.polyfit(bilinear(hist),gauge[VAR].values[:,0,0],1)
    out=r.data.dataset
    np.testing.assert_allclose(out[VAR].values[:,0,0],np.polyval(expected,bilinear(app)),rtol=0,atol=1e-10)
    assert r.report["resource_preparation"]["prior_graph_replay"]["operations"]==[LEGACY,STATION]
    assert out[VAR].attrs["source_role"]=="model_estimate" and out[VAR].attrs["spatial_semantics"]=="point_estimate"
    alt=app.copy(deep=True);alt[VAR].values[7,3,3]+=2.5
    new=p.run_graph(runtime(alt,gauge,hist),g,auto_bridge=False).data.dataset
    change=(new[VAR]-out[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(change)>1e-10).tolist()==[7] and change[7]>1.
    np.testing.assert_allclose(change,(bilinear(alt)-bilinear(app))*expected[0],rtol=0,atol=1e-10)
    assert_real_desktop(tmp_path,app,hist,gauge,LEGACY,AFFINE,GEO,None,np.polyval(expected,bilinear(app)))

def test_055_bilinear_full_utc_year_monthly_ratio_co_located_actual_station(tmp_path):
    app,hist,gauge=monthly_fixture()
    p=UnifiedAlgorithmPipeline(REG);g=proposed(MODERN,MONTHLY)
    out=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False)
    actual=out.data.dataset
    months=hist.time.dt.month.values
    model=bilinear(hist); measured=gauge[VAR].values[:,0,0]
    rates=np.array([measured[months==m].sum()/model[months==m].sum() for m in range(1,13)])
    expected=bilinear(app)*rates[app.time.dt.month.values-1]
    np.testing.assert_allclose(actual[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    proof=out.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[MODERN,STATION] and proof["confirmed_calendar_months"]==list(range(1,13))
    assert proof["complete_earlier_utc_calendar_years"]==[2022,2023]
    changed=app.copy(deep=True);changed[VAR].values[7,3,3]+=2.5
    updated=p.run_graph(runtime(changed,gauge,hist),g,auto_bridge=False).data.dataset
    d=(updated[VAR]-actual[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]>1.
    np.testing.assert_allclose(d,(bilinear(changed)-bilinear(app))*rates[app.time.dt.month.values-1],rtol=0,atol=1e-10)
    independent=gauge.copy(deep=True);independent[VAR].values[independent.time.dt.month.values==3]*=1.03
    shifted=p.run_graph(runtime(app,independent,hist),g,auto_bridge=False).data.dataset
    np.testing.assert_allclose(shifted[VAR].values[:,0,0],expected*np.where(app.time.dt.month.values==3,1.03,1.),
                               rtol=0,atol=1e-10)
    assert_real_desktop(tmp_path,app,hist,gauge,MODERN,MONTHLY,GEO,None,expected)

def test_095_reproject_real_nearest_transforms_each_prior_grid_and_honest_site_ratio(tmp_path):
    a,h,gauge,_=fixture()
    app,hist=native_proj(a),native_proj(h)
    opts=dict(target_crs="EPSG:4326",resampling="nearest")
    y,x=donor_index(app,gauge)
    factor=float(gauge[VAR].sum())/float(hist[VAR].values[:,y,x].sum())
    expected=app[VAR].values[:,y,x]*factor
    p=UnifiedAlgorithmPipeline(REG);g=proposed(WARP,RATIO,options=opts)
    r=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False)
    ds=r.data.dataset
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    assert ds.attrs["crs"]=="EPSG:4326" and ds[VAR].attrs["source_role"]=="model_estimate"
    evidence=r.report["resource_preparation"]["prior_graph_replay"]
    assert evidence["operations"]==[WARP,STATION] and evidence["station_point_pair"]["true_crs_warp"]
    raw=app.copy(deep=True);raw[VAR].values[7,y,x]+=2.5
    changed=p.run_graph(runtime(raw,gauge,hist),g,auto_bridge=False).data.dataset
    d=(changed[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]==pytest.approx(2.5*factor)
    assert_real_desktop(tmp_path,app,hist,gauge,WARP,RATIO,None,opts,expected)

@pytest.mark.parametrize("problem,reason",[
    ("missing_complete_year","calendar year"),("area_support","centers"),
    ("warp_fake","3857|forecast center"),("warp_resampler","explicit projected"),
    ("wrong_earlier_model","same_station|original application source_id"),("wrong_station","same station|support coordinates"),
])
def test_verified_station_paths_reject_false_history_or_unsupported_geometry(problem,reason):
    p=UnifiedAlgorithmPipeline(REG)
    if problem in {"missing_complete_year","area_support"}:
        app,hist,gauge=monthly_fixture()
        if problem=="missing_complete_year":hist,gauge=(ds.isel(time=slice(1,365)) for ds in (hist,gauge))
        if problem=="area_support":
            for ds in (app,hist):ds[VAR].attrs["spatial_semantics"]="cell_mean"
        with pytest.raises(ValueError,match=reason):
            p.run_graph(runtime(app,gauge,hist),proposed(MODERN,MONTHLY),auto_bridge=False)
        return
    app,hist,gauge,_=fixture()
    if problem.startswith("warp"):
        for ds in (app,hist):ds.attrs["source_role"]="forecast"
        if problem=="warp_resampler":app,hist=(native_proj(ds) for ds in (app,hist))
        options=dict(target_crs="EPSG:4326",resampling="bilinear" if problem=="warp_resampler" else "nearest")
        with pytest.raises(ValueError,match=reason):
            p.run_graph(runtime(app,gauge,hist),proposed(WARP,RATIO,options=options),auto_bridge=False)
        return
    kwargs={}
    if problem=="wrong_earlier_model":hist.attrs["source_id"]="other-model"
    if problem=="wrong_station":
        kwargs["verified_station_target"]=runtime(app,gauge).parameters["verified_station_target"]
        gauge=gauge.assign_coords(lon=gauge.lon+.019)
    with pytest.raises(ValueError,match=reason):
        p.run_graph(runtime(app,gauge,hist,**kwargs),proposed(LEGACY,AFFINE),auto_bridge=False)

def raw_rate():
    data=dataset("D",60,daily=True,station=True,earliest="2024-01-01",unit="mm/day")
    data[VAR].attrs["temporal_semantics"]="accumulation"
    data[VAR].values[[5,6,38],0,0]=np.nan
    return data

def rate_graph(kind="mean",meaning="interval_mean",complete=True):
    nodes=[dict(id="nearest",algorithm=NEAREST,parents=["source:0"],parameters={}),
           dict(id="summary",algorithm=XCLIM,parents=["nearest"],parameters=dict(statistic=kind,
                     temporal_semantics=meaning,target_frequency="MS",ape_complete_periods=complete))]
    return dict(nodes=nodes,output="summary")

def xctx(data):
    return AlgorithmContext((EcoDataBundle(data),),VAR,"continuous")

def test_033_actual_daily_nearest_rates_use_full_leap_months_without_losing_original_support():
    raw=raw_rate()
    p=UnifiedAlgorithmPipeline(REG);g=rate_graph()
    result=p.run_graph(xctx(raw),g,auto_bridge=False)
    out=result.data.dataset
    expected=nearest_oracle(raw).resample(time="MS").mean()
    np.testing.assert_allclose(out[VAR].values,expected.values,rtol=0,atol=1e-10)
    assert out[VAR].attrs["units"]=="mm/day" and out[VAR].attrs["temporal_semantics"]=="interval_mean"
    assert out.contributing_sample_count.values[:,0,0].tolist()==[31,29]
    assert out.daily_nearest_estimated_day_count.values[:,0,0].tolist()==[2,1]
    assert out.daily_nearest_retained_day_count.values[:,0,0].tolist()==[29,28]
    np.testing.assert_array_equal(out.daily_nearest_filled_utc_day.values,
       np.array(["2024-01-06","2024-01-07","2024-02-08"],dtype="datetime64[ns]"))
    assert "recovery_mask" not in out[VAR].attrs
    spec=np.array([["2024-01-01","2024-02-01"],["2024-02-01","2024-03-01"]],dtype="datetime64[ns]")
    np.testing.assert_array_equal(out.time_bounds.values,spec)
    alt=raw.copy(deep=True);alt[VAR].values[7,0,0]+=.93
    after=p.run_graph(xctx(alt),g,auto_bridge=False).data.dataset
    d=(after[VAR]-out[VAR]).values[:,0,0]
    assert d[0]==pytest.approx(2*.93/31.) and d[1]==pytest.approx(0.)
    dst,_=artifact(out,"actual-daily-nearest-monthly-rate.nc",VAR)
    with xr.open_dataset(BytesIO(dst[1])) as check:
        np.testing.assert_allclose(check[VAR].values,expected.values)
        np.testing.assert_array_equal(check.daily_nearest_filled_utc_day.values,out.daily_nearest_filled_utc_day.values)
        np.testing.assert_array_equal(check.time_bounds.values,spec)

@pytest.mark.parametrize("stat",["sum","accumulation"])
def test_033_actual_daily_nearest_rate_does_not_become_amount_by_override(stat):
    p=UnifiedAlgorithmPipeline(REG)
    with pytest.raises(ValueError,match="Actual daily nearest output contains rates"):
        p.run_graph(xctx(raw_rate()),rate_graph(stat,"interval_total",False),auto_bridge=False)

def test_033_partial_month_does_not_acquire_fabricated_complete_support():
    p=UnifiedAlgorithmPipeline(REG)
    with pytest.raises(ValueError,match="complete|period|interval"):
        p.run_graph(xctx(raw_rate().isel(time=slice(2,None))),rate_graph(),auto_bridge=False)


def test_023_true_projected_rain_trajectory_does_not_pretend_to_be_one_extreme_series():
    name=VAR
    a0,h0,gauge,_=fixture()
    import pandas as pd
    def season(template,start,years):
        days=pd.date_range(start,periods=years*365,freq="D")
        view=template.drop_vars("time_bounds").isel(time=np.zeros(len(days),int)).assign_coords(time=days).copy(deep=True)
        j=np.arange(len(days),dtype=float)
        view[name].values[:]+=(1.1*np.sin(j[:,None,None]*.31)+.013*j[:,None,None])
        view["time_bounds"]=(("time","bounds"),np.column_stack([days.values,(days+pd.Timedelta(days=1)).values]))
        view.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        view.time.encoding["units"]=view.time_bounds.encoding["units"]="days since 2000-01-01"
        return native_proj(view)
    app=season(a0,"2025-01-01",1);hist=season(h0,"2022-01-01",2)
    pipe=UnifiedAlgorithmPipeline(REG)
    a=dict(id="warp",algorithm=WARP,parents=["source:0"],parameters=dict(target_crs="EPSG:4326",resampling="nearest"))
    step=dict(nodes=[a],output="warp")
    def warped(ds):
        return pipe.run_graph(xctx(ds),step,auto_bridge=False).data.dataset
    present,past=warped(app),warped(hist)
    assert present[name].sizes["time"]==365 and past[name].sizes["time"]==730
    assert present.attrs["crs"]==past.attrs["crs"]=="EPSG:4326"
    assert present[name].ndim==3 and np.isfinite(present[name]).all()
    hist_values=past[name].assign_attrs(split="train")
    independent=past[name].copy(deep=True)
    tt=np.arange(len(past.time),dtype=float)
    yy,xx=np.meshgrid(past.lat.values-30.4,past.lon.values-110.4,indexing="ij")
    independent.values[:]=27.+.013*tt[:,None,None]+.7*np.sin(tt[:,None,None]*.32)+.46*yy[None]+.75*xx[None]
    independent.attrs.update(split="train",source_role="measured")
    assert np.isfinite(independent).all() and not np.allclose(independent,past[name])
    b=dict(id="extreme",algorithm="bias.xsdba_extreme",parents=["warp"],parameters={})
    ctx=replace(xctx(app),parameters=dict(training_reference=independent,historical_simulation=hist_values,
                                        cluster_thresh="30 mm/day",q_thresh=.91))
    with pytest.raises(ValueError,match="one-dimensional time series"):
        pipe.run_graph(ctx,dict(nodes=[a,b],output="extreme"),auto_bridge=False,allow_method_replanning=False)
    dst,_=artifact(present,"full-projected-trajectory-not-one-series.nc",name)
    with xr.open_dataset(BytesIO(dst[1])) as reopened:
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)
        np.testing.assert_allclose(reopened[name],present[name])
