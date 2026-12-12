"""Real monthly calendar support and corrected daily station neighbors, Batch023."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import VAR
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture
from test_batch018_station_nearest_and_monthly_xclim import nearest_oracle
from test_batch019_station_spatial_and_daily_rate import raw_rate
from test_batch021_history_output_directions import area_pair, desktop_case, graph, netcdf, run, AREAL, MONTHLY
from test_batch022_monthly_and_spatial_calibration import BOUNDS, assert_closed_calendar, setting

DAILY_LINEAR="reconstruction.daily_linear"
DAILY_NEAREST="reconstruction.daily_nearest"
DAILY_FFILL="reconstruction.daily_ffill"
SCALING="bias.xsdba_scaling"
QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
DECLARED_RANGE="constraint.declared_range_projection"
XCLIM="temporal.xclim_statistics"
BILINEAR="spatial.regrid.bilinear"


def linear_month(statistic,meaning):
    return graph(("linear",DAILY_LINEAR,["source:0"],dict(max_gap_days=2)),
                 ("actual_month",XCLIM,["linear"],dict(statistic=statistic,temporal_semantics=meaning,
                                                      target_frequency="MS")))


@pytest.mark.parametrize("stat,meaning", [("mean","interval_mean"),("accumulation","rate")])
def test_076_real_linear_recovery_produces_complete_utc_months_and_correct_units(stat,meaning):
    raw=raw_rate()
    raw.attrs["source_role"]="simulation"
    t=np.arange(len(raw.time),dtype=float)
    original=11.7+.07*t+.51*np.sin(t*.27)+.12*np.cos(t*.88)
    raw[VAR].values[:,0,0]=original
    holes=[5,6,38]
    raw[VAR].values[holes,0,0]=np.nan
    phase=setting(raw,amount=stat=="accumulation")
    exact=linear_month(stat,meaning)
    result=run(phase,exact)
    out=result.data.dataset
    # The two-day interpolation uses both true bounding model values, not ffill.
    np.testing.assert_allclose([np.interp(k,[4,7],original[[4,7]]) for k in (5,6)],
                [original[4]*2/3+original[7]/3,original[4]/3+original[7]*2/3],atol=1e-12,rtol=0)
    keep=np.flatnonzero(np.isfinite(raw[VAR].values[:,0,0]))
    series=pd.Series(np.interp(t,keep,original[keep]),index=pd.DatetimeIndex(raw.time.values))
    numbers=getattr(series.resample("MS"),"mean" if stat=="mean" else "sum")().values
    assert_closed_calendar(out,numbers,"mm/day" if stat=="mean" else "mm",
                           "interval_mean" if stat=="mean" else "interval_total")
    assert out.daily_linear_estimated_day_count.values[:,0,0].tolist()==[2,1]
    assert out.daily_linear_retained_day_count.values[:,0,0].tolist()==[29,28]
    flagged=np.array(["2024-01-06","2024-01-07","2024-02-08"],dtype="datetime64[ns]")
    np.testing.assert_array_equal(out.daily_linear_filled_utc_day,flagged)
    assert out[VAR].attrs["source_station_filled_utc_days"]=="daily_linear_filled_utc_day"
    assert "recovery_mask" not in out[VAR].attrs
    changed=raw.copy(deep=True);changed[VAR].values[7,0,0]+=.93
    edited=run(replace(phase,sources=(EcoDataBundle(changed),)),exact).data.dataset
    np.testing.assert_allclose((edited[VAR]-out[VAR]).values[:,0,0],[.93*2/(31 if stat=="mean" else 1.),0.],
                               rtol=0,atol=1e-10)
    f,_=artifact(out,"actual-linear-model-restored-days.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as reread:
        np.testing.assert_array_equal(reread.daily_linear_filled_utc_day,flagged)
        np.testing.assert_array_equal(reread.time_bounds,BOUNDS)
        np.testing.assert_allclose(reread[VAR].values[:,0,0],numbers,rtol=0,atol=1e-10)


@pytest.mark.parametrize("bad,reason", [
    ("fake_sum","Actual daily linear output contains rates"),("fake_total","Actual daily linear output contains rates"),
    ("partial","cover every requested period"),("false_clock","UTC day basis|time_basis"),
    ("long_hole","Missing/invalid"),("no_unit","explicit mm output"),
])
def test_076_rejects_rate_resign_and_missing_real_daily_support(bad,reason):
    ds=raw_rate();stat,meaning="mean","interval_mean"
    if bad=="fake_sum":stat,meaning="sum","interval_total"
    if bad=="fake_total":stat,meaning="accumulation","interval_total"
    if bad=="partial":ds=ds.isel(time=slice(1,None))
    if bad=="false_clock":ds.attrs["time_basis"]="civil-day"
    if bad=="long_hole":ds[VAR].values[12:17,0,0]=np.nan
    if bad=="no_unit":stat,meaning="accumulation","rate"
    with pytest.raises((ValueError,ValidationError),match=reason):
        run(setting(ds),linear_month(stat,meaning))


def test_025_declared_physical_range_uses_no_training_and_actual_clipped_temperature():
    small="temperature";days=pd.date_range("2024-01-01",periods=60,freq="D")
    coords={"time":days,"lat":[29.5,30.5],"lon":[109.5,110.5]}
    values=283.+.017*np.arange(60)[:,None,None]+.2*np.arange(2)[None,:,None]+.4*np.arange(2)[None,None,:]
    values[5,0,1]=309.
    values[44,1,0]=249.
    source=xr.Dataset({small:(("time","lat","lon"),values,dict(units="K",physical_variable="air_temperature",
        temporal_semantics="interval_mean",spatial_semantics="cell_mean",data_kind="continuous")),
        "time_bounds":(("time","bounds"),np.column_stack([days.values,(days+pd.Timedelta(days=1)).values]))},
        coords=coords,attrs=dict(source_id="actual-two-month-temperature",time_basis="UTC",crs="EPSG:4326",
                                source_role="model_estimate"))
    source.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    source.time.encoding["units"]=source.time_bounds.encoding["units"]="days since 2000-01-01"
    g=graph(("range",DECLARED_RANGE,["source:0"],dict(target_valid_range=[272.,300.])),
            ("month",XCLIM,["range"],dict(statistic="mean",temporal_semantics="interval_mean",
                                         target_frequency="MS",ape_complete_periods=True)))
    ctx=AlgorithmContext((EcoDataBundle(source),),small,"continuous")
    r=run(ctx,g)
    out=r.data.dataset
    np.testing.assert_allclose(out[small],source[small].clip(min=272,max=300).resample(time="MS").mean(),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,BOUNDS)
    assert out[small].attrs["temporal_semantics"]=="interval_mean" and out[small].attrs["units"]=="K"
    info=next(row for row in r.report["trace"] if row["operation"]==DECLARED_RANGE)
    receipt=next(x["metadata"]["report"] for x in info["outputs"].values() if "report" in x["metadata"])
    assert receipt["reference_used"] is False
    source2=source.copy(deep=True);source2[small].values[5,0,1]-=12.
    change=run(replace(ctx,sources=(EcoDataBundle(source2),)),g).data.dataset
    delta=(change[small]-out[small]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[0,0,1]] and delta[0,0,1]==pytest.approx(-3./31)
    netcdf(out,small)
    invalid=graph(("range",DECLARED_RANGE,["source:0"],dict(target_valid_range=[272.,300.])),
        ("month",XCLIM,["range"],dict(statistic="sum",temporal_semantics="interval_total",target_frequency="MS")))
    with pytest.raises(ValueError,match="Temperature is a state"):
        run(ctx,invalid)


def fit_fixture():
    app,hist,observed,held=dqm_fixture()
    time=np.arange(len(hist.time),dtype=float)
    hist[VAR].values[:,0,0]=12.+3*np.sin(time*.13)+.8*np.cos(time*.037)+.013*time
    for ds in (hist,observed):
        ds[VAR].attrs["split"]="train"
    assert hist.attrs["source_id"]==app.attrs["source_id"]!=observed.attrs["source_id"]
    np.testing.assert_array_equal(hist.time_bounds,observed.time_bounds)
    assert hist.time_bounds.values[-1,1]<app.time.values[0]
    return app,hist,observed,held


def fit_apply(app,hist,obs):
    return replace(daily_scaling_context(app,hist,obs),parameters=dict(
        training_reference=obs[VAR],historical_simulation=hist[VAR],
        calibration_source_id=app.attrs["source_id"], verified_station_target=station_target_from_dataset(obs,VAR)))


def correction_graph(a,b=None,desktop=False):
    A=("adjustment",a,["application" if desktop else "source:0"],dict(adjustment_kind="+",
                                        **({"nquantiles":10} if a!=SCALING else {})))
    return graph(A,*([] if b is None else [("actual_recovery",b,["adjustment"],dict(max_gap_days=2))]))


@pytest.mark.parametrize("ordinal,A,B",[(43,SCALING,DAILY_NEAREST),(82,QDM,DAILY_NEAREST),(91,DQM,DAILY_FFILL)])
def test_real_prior_numerical_calibration_then_corrected_donor_fills(ordinal,A,B):
    a,h,y,_=fit_fixture()
    if B==DAILY_NEAREST:
        a[VAR].values[8:10,0,0]=np.nan
    base=fit_apply(a,h,y)
    parent=run(base,correction_graph(A)).data.dataset
    final=run(base,correction_graph(A,B)).data.dataset
    active=parent[VAR].values[:,0,0]
    holes=np.flatnonzero(np.isnan(active))
    assert holes.tolist()==([3,8,9,35] if B==DAILY_NEAREST else [3,35])
    target=(nearest_oracle(parent).values[:,0,0] if B==DAILY_NEAREST else pd.Series(active).ffill().values)
    np.testing.assert_allclose(final[VAR].values[:,0,0],target,rtol=0,atol=1e-11)
    assert final.attrs["bias_adjustment_applied"]==A
    assert np.flatnonzero(final[VAR+"__recovered"].values[:,0,0]).tolist()==holes.tolist()
    if B==DAILY_NEAREST:
        assert target[8]==active[7] and target[9]==active[10] and target[8]!=target[9]
    else:
        assert target[3]==active[2] and target[3]!=active[4]
    j,donor=(9,10) if B==DAILY_NEAREST else (3,2)
    changed=a.copy(deep=True);changed[VAR].values[donor,0,0]+=.85
    cfg=replace(base,sources=(EcoDataBundle(changed),))
    newp=run(cfg,correction_graph(A)).data.dataset
    new=run(cfg,correction_graph(A,B)).data.dataset
    assert abs(float((new[VAR]-final[VAR]).values[j,0,0]))>.2
    assert new[VAR].values[j,0,0]==pytest.approx(newp[VAR].values[donor,0,0])
    complete=a.assign({VAR:a[VAR].interpolate_na("time")})
    with pytest.raises(DAGError,match="没有缺口.*不执行重复补缺"):
        run(replace(base,sources=(EcoDataBundle(complete),)),correction_graph(A,B))
    np.testing.assert_array_equal(final.time_bounds,a.time_bounds)
    netcdf(final,VAR)


@pytest.mark.parametrize("A,B",[(SCALING,DAILY_NEAREST),(QDM,DAILY_NEAREST),(DQM,DAILY_FFILL)])
def test_these_real_corrections_and_untouched_locked_test_in_desktop_catalogue(A,B,tmp_path):
    from ecodata.desktop import field_workflows

    app,hist,obs,held=fit_fixture()
    catalog=tmp_path/"independent-prior";catalog.mkdir()
    for n,item in (("earlier-forecast",hist),("earlier-observed",obs)):
        item.to_netcdf(catalog/(n+".nc"))
    work=tmp_path/"trial";work.mkdir()
    route=correction_graph(A,B,desktop=True)
    scan,row=desktop_case(work,[("application",app,VAR),("held",held,VAR)],route,
                         VAR,catalog=catalog,hold="held")
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    selected=field_workflows.selected_result(scan,row)
    assert selected["original_report"][0]["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as o:
        assert np.isfinite(o[VAR]).all()
        assert np.flatnonzero(o[VAR+"__recovered"].values[:,0,0]).tolist()==[3,35]
        np.testing.assert_array_equal(o.time_bounds.values,app.time_bounds.values)


def test_011_actual_full_grid_monthly_prior_then_modern_bilinear_target_centres():
    app,hist,obs,_=area_pair()
    for ds in (app,hist,obs):
        ds[AREAL].attrs["spatial_semantics"]="grid_estimate"
    for d in (app,hist):
        d[AREAL].values[:]/=1000.
        d[AREAL].attrs["units"]="m/day"
    lat=[24.92,25.53,26.09];lon=[-108.07,-107.53,-106.87]
    geometry=xr.Dataset(coords=dict(lat=lat,lon=lon),attrs=dict(crs="EPSG:4326"))
    g=graph(("units","units.harmonize",["source:0"],dict(target_unit="mm/day")),
            ("monthly",MONTHLY,["units"],dict(replay_training_prefix=True)),
            ("bilinear",BILINEAR,["monthly"],{}))
    ctx=AlgorithmContext((EcoDataBundle(app),),AREAL,"continuous",target_lat=tuple(lat),target_lon=tuple(lon),
                         parameters=dict(target_grid=geometry,prior_resources=dict(historical_simulation=hist,
                                             training_reference=obs)))
    result=run(ctx,g)
    out=result.data.dataset
    old=hist.time.dt.month.values
    fact=np.stack([obs[AREAL].values[old==m].sum(axis=0)/(1000.*hist[AREAL].values[old==m]).sum(axis=0)
                   for m in range(1,13)])
    p=app[AREAL].copy(data=app[AREAL].values*1000.*fact[app.time.dt.month.values-1])
    control=p.interp(lat=geometry.lat,lon=geometry.lon,method="linear")
    np.testing.assert_allclose(out[AREAL],control,rtol=0,atol=1e-10)
    assert out["precipitation"].attrs["spatial_semantics"]=="grid_estimate"
    assert result.report["resource_preparation"]["prior_graph_replay"]["training_records"]==730
    perturbed=app.copy(deep=True);perturbed[AREAL].values[6,1,1]+=.0009
    shifted=run(replace(ctx,sources=(EcoDataBundle(perturbed),)),g).data.dataset
    delta=(shifted[AREAL]-out[AREAL]).values
    assert np.flatnonzero(np.max(abs(delta),axis=(1,2))>1e-10).tolist()==[6] and delta[6].max()>.2
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    netcdf(out,AREAL)
