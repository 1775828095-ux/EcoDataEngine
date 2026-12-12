"""Executable daily-to-calendar and true gridded calibration witnesses, Batch022."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from test_batch009_station_affine_history import VAR, REG
from test_batch019_station_spatial_and_daily_rate import raw_rate
from test_batch021_history_output_directions import (
    area_pair, graph, netcdf, run, AREAL, RATIO, AFFINE, temperature_grid,
)
from test_workflow_station_series import dataset

FFILL="reconstruction.daily_ffill"
FALLBACK="fusion.series_missing_fallback"
XCLIM="temporal.xclim_statistics"
MEAN="spatial.xarray_mean"
MINIMUM="spatial.xarray_min"
BOUNDS=np.array([["2024-01-01","2024-02-01"],["2024-02-01","2024-03-01"]],dtype="datetime64[ns]")


def month_graph(operation, statistic, meaning, complete=False):
    A=("restore",operation,["source:0"] if operation==FFILL else ["source:0","source:1"],
       dict(max_gap_days=2) if operation==FFILL else dict(primary_index=0))
    B=("monthly",XCLIM,["restore"],dict(statistic=statistic,temporal_semantics=meaning,target_frequency="MS",
                                      ape_complete_periods=complete))
    return graph(A,B)


def setting(*data,amount=False):
    return AlgorithmContext(tuple(EcoDataBundle(i) for i in data),VAR,"continuous",
                            model_constraints=dict(output_unit="mm") if amount else {})


def assert_closed_calendar(ds, numeric, unit, meaning):
    np.testing.assert_allclose(ds[VAR].values[:,0,0],numeric,atol=1e-10,rtol=0)
    assert ds[VAR].attrs["units"]==unit and ds[VAR].attrs["temporal_semantics"]==meaning
    assert ds.contributing_sample_count.values[:,0,0].tolist()==[31,29]
    np.testing.assert_array_equal(ds.time_bounds,BOUNDS)
    netcdf(ds,VAR)


@pytest.mark.parametrize("stat,meaning", [("mean","interval_mean"),("accumulation","rate")])
def test_010_actual_forward_fill_hole_dates_roll_up_without_false_totals(stat,meaning):
    raw=raw_rate()
    original=raw[VAR].values[:,0,0]
    expected=pd.Series(original,index=raw.time.values).ffill()
    c=setting(raw,amount=stat=="accumulation")
    route=month_graph(FFILL,stat,meaning)
    out=run(c,route).data.dataset
    month=(expected.resample("MS").mean() if stat=="mean" else expected.resample("MS").sum())
    assert_closed_calendar(out,month.to_numpy(),"mm/day" if stat=="mean" else "mm",
                           "interval_mean" if stat=="mean" else "interval_total")
    assert out.daily_ffill_estimated_day_count.values[:,0,0].tolist()==[2,1]
    assert out.daily_ffill_retained_day_count.values[:,0,0].tolist()==[29,28]
    np.testing.assert_array_equal(out.daily_ffill_filled_utc_day.values,
                     np.array(["2024-01-06","2024-01-07","2024-02-08"],dtype="datetime64[ns]"))
    assert "recovery_mask" not in out[VAR].attrs
    assert expected.iloc[6]==original[4] and expected.iloc[6]!=original[7]
    changed=raw.copy(deep=True);changed[VAR].values[4,0,0]+=.93
    moved=run(replace(c,sources=(EcoDataBundle(changed),)),route).data.dataset
    np.testing.assert_allclose((moved[VAR]-out[VAR]).values[:,0,0],[.93*3/(31 if stat=="mean" else 1.),0],
                               atol=1e-10,rtol=0)


@pytest.mark.parametrize("issue,reason",[
    ("false_sum","daily forward-fill output contains rates"),
    ("false_total","daily forward-fill output contains rates"),
    ("partial","cover every requested period"),
    ("long","Missing/invalid"),
    ("unit","explicit mm output"),
])
def test_010_forward_fill_never_produces_false_month_or_unit(issue,reason):
    raw=raw_rate();stat,meaning="mean","interval_mean"
    if issue=="false_sum":stat,meaning="sum","interval_total"
    if issue=="false_total":stat,meaning="accumulation","interval_total"
    if issue=="partial":raw=raw.isel(time=slice(1,None))
    if issue=="long":raw[VAR].values[11:14,0,0]=np.nan
    if issue=="unit":stat,meaning="accumulation","rate"
    with pytest.raises((ValueError,ValidationError),match=reason):
        run(setting(raw),month_graph(FFILL,stat,meaning))


def two_daily_observers(unit="mm/day"):
    site=("gauge-primary-UTC", "independent-collocated-gauge-UTC")
    p,q=[dataset("D",60,daily=True,station=True,measured=True,earliest="2024-01-01",unit=unit)
           for i in range(2)]
    for source,name in zip((p,q),site):
        source.attrs.update(source_id=name,source_role="measured")
        source[VAR].attrs.update(temporal_semantics="interval_mean" if unit=="mm/day" else "interval_total",
            physical_definition="same station, explicitly synchronized 24-hour UTC rain")
        source.time.encoding["units"]=source.time_bounds.encoding["units"]="days since 2000-01-01"
    i=np.arange(60,dtype=float)
    p[VAR].values[:,0,0]=7.+.06*i+.4*np.sin(i*.17)
    q[VAR].values[:,0,0]=8.1+.041*i+.7*np.sin(i*.152+.4)
    p[VAR].values[[5,6,38],0,0]=np.nan
    return p,q


@pytest.mark.parametrize("stat,unit,meaning",[("mean","mm/day","interval_mean"),("accumulation","mm/day","rate"),
                                           ("sum","mm","interval_total"),("accumulation","mm","interval_total")])
def test_094_true_independent_station_gauges_not_repeated_values(stat,unit,meaning):
    first,other=two_daily_observers(unit)
    data=first[VAR].values[:,0,0]; support=other[VAR].values[:,0,0]
    true_daily=pd.Series(np.where(np.isfinite(data),data,support),index=first.time.values)
    g=month_graph(FALLBACK,stat,meaning)
    c=setting(first,other,amount=stat=="accumulation" and meaning=="rate")
    output=run(c,g).data.dataset
    expected=(true_daily.resample("MS").mean() if stat=="mean" else true_daily.resample("MS").sum())
    assert_closed_calendar(output,expected.to_numpy(),"mm/day" if stat=="mean" else "mm",
                           "interval_mean" if stat=="mean" else "interval_total")
    assert output.independent_fallback_observed_day_count.values[:,0,0].tolist()==[2,1]
    assert output.retained_primary_observed_day_count.values[:,0,0].tolist()==[29,28]
    assert output.independent_fallback_observed_day_count.attrs["source_id"]==other.attrs["source_id"]
    assert output.retained_primary_observed_day_count.attrs["source_id"]==first.attrs["source_id"]
    np.testing.assert_array_equal(output.independent_fallback_observed_utc_day.values,
                    np.array(["2024-01-06","2024-01-07","2024-02-08"],dtype="datetime64[ns]"))
    changed=other.copy(deep=True)
    changed[VAR].values[5,0,0]+=1.24    # True fallback input day.
    changed[VAR].values[7,0,0]+=99.     # Retained primary day: must not affect output.
    shifted=run(replace(c,sources=(EcoDataBundle(first),EcoDataBundle(changed))),g).data.dataset
    np.testing.assert_allclose((shifted[VAR]-output[VAR]).values[:,0,0],[1.24/(31 if stat=="mean" else 1.),0],
                               atol=1e-10,rtol=0)


@pytest.mark.parametrize("issue,reason",[
    ("same","two independent original measured sources"),
    ("estimate","two independent original measured sources"),
    ("held","two independent original measured sources|reserved|Protected|保护"),
    ("different_bounds","same declared time interval"),
    ("false_total","fallback output contains rates"),
    ("partial","cover every requested period"),
])
def test_094_does_not_clone_another_source_measurement_or_mix_clocks(issue,reason):
    first,other=two_daily_observers()
    stat,meaning="mean","interval_mean"
    if issue=="same":other.attrs["source_id"]=first.attrs["source_id"]
    if issue=="estimate":other.attrs["source_role"]="model_estimate"
    if issue=="held":other.attrs["split"]="holdout"
    if issue=="different_bounds":other.time_bounds.values[:]+=np.timedelta64(1,"h")
    if issue=="false_total":stat,meaning="sum","interval_total"
    if issue=="partial":first,other=(x.isel(time=slice(1,None)) for x in (first,other))
    with pytest.raises((ValueError,ValidationError),match=reason):
        run(setting(first,other),month_graph(FALLBACK,stat,meaning))


@pytest.mark.parametrize("ordinal,A,B,stat",[(56,RATIO,MEAN,"mean"),(95,AFFINE,MINIMUM,"min")])
def test_056_095_actual_matched_earlier_grid_state_and_exact_aggregated_centres(ordinal,A,B,stat):
    a,h,obs,target=area_pair()
    # A mean of native centre estimates is only a sample mean. For the
    # minimum route instead construct genuinely sampled subcell minima on a
    # full nested lattice, not relabel centre values as native area minima.
    for idx,x in enumerate((a,h,obs)):
        if ordinal==56:
            x[AREAL].attrs["spatial_semantics"]="grid_estimate"
        else:
            anchor=x[AREAL].values.copy()
            offsets=np.array([.02,-.023,.078,-.014])+(idx==2)*np.array([0.,.006,0.,.008])
            fine_samples=anchor[...,None]+offsets
            x[AREAL].values[:]=fine_samples.min(axis=-1)
            x[AREAL].attrs.update(spatial_semantics="cell_min",
                                  physical_definition="minimum on the nested native subcell samples for each 24-hour hydro epoch")
    hval,truth=h[AREAL].values,obs[AREAL].values
    if A==RATIO:
        slope=float(truth.sum()/hval.sum());offset=0.
        params=dict(mean_ratio=xr.DataArray(slope))
    else:
        slope,offset=np.polyfit(hval.ravel(),truth.ravel(),1)
        params=dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset))
    assert h.attrs["source_id"]==a.attrs["source_id"]!=obs.attrs["source_id"]
    assert np.array_equal(h.time_bounds,obs.time_bounds) and h.time_bounds.values[-1,1]<a.time.values[0]
    assert slope > 0
    state=xr.Dataset(params,attrs=dict(calibration_source_id=a.attrs["source_id"],
                                    training_end=str(h.time.values[-1]),unit="mm/day"))
    cfg=AlgorithmContext((EcoDataBundle(a),),AREAL,"continuous",target_lat=tuple(target.lat.values),
                         target_lon=tuple(target.lon.values),parameters=dict(fitted_state=state,target_grid=target))
    route=graph(("prior",A,["source:0"],{}),("coarse",B,["prior"],{}))
    out=run(cfg,route).data.dataset
    expected=getattr((a[AREAL]*slope+offset).coarsen(lat=2,lon=2,boundary="exact"),stat)().values
    np.testing.assert_allclose(out[AREAL],expected,atol=1e-10,rtol=0)
    assert out[AREAL].shape==(42,2,2) and out.attrs["calibration_signature"]==A.removeprefix("bias.")
    assert out[AREAL].attrs["spatial_semantics"]==("grid_estimate" if ordinal==56 else "cell_min")
    np.testing.assert_array_equal(out.time_bounds,a.time_bounds)
    alt=a.copy(deep=True);alt[AREAL].values[8,0,0]+=.07
    shifted=run(replace(cfg,sources=(EcoDataBundle(alt),)),route).data.dataset
    delta=(shifted[AREAL]-out[AREAL]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[8,0,0]]
    assert delta[8,0,0]==pytest.approx(slope*.07/(4 if stat=="mean" else 1))
    netcdf(out,AREAL)


def test_094_no_new_fallback_values_leaves_primary_not_a_causal_connection():
    first,other=two_daily_observers()
    first[VAR].values[[5,6,38],0,0]=[7.3,7.34,9.1]
    result=run(setting(first,other),month_graph(FALLBACK,"mean","interval_mean"))
    fallback=next(s for s in result.report["trace"] if s["operation"]==FALLBACK)
    receipt=next(out["metadata"]["report"] for out in fallback["outputs"].values() if "report" in out["metadata"])
    assert receipt["filled"]==0
    assert not receipt["verified_daily_observation_fallback"]["fallback_added_new_values"]
    out=result.data.dataset
    assert out.independent_fallback_observed_utc_day.size==0
    assert out.independent_fallback_observed_day_count.values[:,0,0].tolist()==[0,0]
    np.testing.assert_allclose(out[VAR],first[VAR].resample(time="MS").mean(),atol=1e-10,rtol=0)
