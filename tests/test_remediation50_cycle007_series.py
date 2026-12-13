"""Exact C7 directed station effects and pulse/control experiments."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.algorithms.station_series import station_target_from_dataset
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop
from test_remediation50_cycle006_series import two_models,trace,rainprior,PEER
from test_remediation50_station_double_guard import old_fit,with_state,check_independent
from test_workflow_monthly_station_replay import rain,VAR


MONTHLY="bias.prior_series_monthly_ratio"
RATIO="bias.prior_series_ratio"
FALLBACK="fusion.series_missing_fallback"
WEIGHTED="fusion.primary_weighted_mean"
LINEAR="baseline.temporal_linear"
FORWARD="baseline.temporal_ffill"
MEDIAN="baseline.temporal_hour_median"
KNN="baseline.temporal_calendar_knn"
EXTREME="bias.xsdba_extreme"
T="temperature"
HOUR={"07-046":(LINEAR,MEDIAN),"07-085":(FORWARD,MEDIAN),"07-091":(FORWARD,KNN)}

def emit(i,**p): print("REM50C7 "+json.dumps(dict(original_id=i,**p),sort_keys=True))

def prior_pair(i,alt):
    c,x,y,h,m,held,a,_=two_models("06-054" if i=="08-052" else "07-009",alt)
    method=RATIO if i=="08-052" else MONTHLY
    if method==MONTHLY:
        p=h[0][VAR].values; s=h[1][VAR].values
        m[VAR].values[:]=np.where(np.isfinite(p),p,s)*(.9+.04*m.time.dt.month.values[:,None,None])
    else:
        share=a[3]["primary_share"] if not a[3]["primary_index"] else 1.-a[3]["primary_share"]
        m[VAR].values[:]=(share*h[0][VAR].values +(1.-share)*h[1][VAR].values)*(1.24+.025*alt)
    return c,x,y,h,m,held,a,("b",method,["a"],{})

@pytest.mark.parametrize("i",["07-031","08-052"])
@pytest.mark.parametrize("alt",[False,True])
def test_actual_two_original_history_refits_positive_monthly_or_global_ratio(tmp_path,i,alt):
    c,x,y,h,m,held,a,b=prior_pair(i,alt)
    hist_c=replace(c,sources=tuple(map(wrap,h if a[1]==WEIGHTED or not alt else h[::-1])))
    old=run(hist_c,graph(a)).data.dataset
    app=run(c,graph(a)).data.dataset
    z=run(c,graph(a,b));prod=z.data.dataset
    proof=trace(z)["verified_actual_two_model_station_ratio"]
    if b[1]==MONTHLY:
        ratio=np.array([float(m[VAR].where(m.time.dt.month==k).sum()/old[VAR].where(old.time.dt.month==k).sum()) for k in range(1,13)])
        factors=ratio[prod.time.dt.month.values-1,None,None]
        np.testing.assert_allclose(trace(z)["global_monthly_ratios"],ratio,atol=1e-10,rtol=0)
        assert proof["earlier_UTC_pairs"] in (365,366) and proof["earlier_fills"]==6 and proof["application_fills"]==5
        np.testing.assert_array_equal(np.flatnonzero(prod["two_original_modeled_fallback_mask"]),[5,16,30,48,64])
    else:
        factors=float(m[VAR].sum()/old[VAR].sum())
    assert not proof["used_application_values_for_fitting"]
    np.testing.assert_allclose(prod[VAR],app[VAR]*factors,atol=1e-10,rtol=0)
    k=a[3]["primary_index"]
    source=[x.copy(deep=True),y.copy(deep=True)];source[1-k][VAR].values[5,0,0]+=.71
    aa=run(replace(c,sources=tuple(map(wrap,source))),graph(a,b)).data.dataset
    d=float(abs(aa[VAR]-prod[VAR]).max());assert d>.12
    q=m.copy(deep=True);q[VAR].values[:]*=1.07
    def ctx(older,reference):
        return replace(c,parameters={**c.parameters,"prior_resources":dict(
                historical_simulation=older[0],training_reference=reference,**{PEER:older[1]})})
    bb=run(ctx(h,q),graph(a,b)).data.dataset
    np.testing.assert_allclose(bb[VAR],1.07*prod[VAR],atol=1e-9,rtol=0)
    wrong=m.copy(deep=True);wrong.time_bounds.values[4,1]+=np.timedelta64(2,"h")
    for wrong_history,wrong_gauge,message in [(h,held,"train|hold"),(h,wrong,"bounds|interval"),
          (h,m.assign_attrs(source_id=y.attrs["source_id"].upper()),"independent"),
          ((h[0],h[1].assign_coords(lon=h[1].lon.values+.01)),m,"site|station|coordinate")]:
        with pytest.raises(ValueError,match="(?i)"+message):run(ctx(wrong_history,wrong_gauge),graph(a,b))
    if b[1]==MONTHLY:
        with pytest.raises(ValueError,match="(?i)complete earlier UTC calendar"):
            run(ctx(tuple(d.isel(time=slice(18,None)) for d in h),m.isel(time=slice(18,None))),graph(a,b))
        peer=source[1-k];peer.attrs["source_role"]="measured"
        with pytest.raises(ValueError,match="(?i)modeled|independent"):
            run(replace(c,sources=tuple(map(wrap,source))),graph(a,b))
    saved=read_artifact(prod,VAR);np.testing.assert_array_equal(saved[VAR],prod[VAR]);np.testing.assert_array_equal(saved.time_bounds,x.time_bounds)
    with pytest.raises(ValueError,match="(?i)already calibrated|actual earlier replay"):
        run(with_state(read_artifact(app,VAR),VAR,old_fit(app,VAR,b[1],alt=alt)),graph(("b",b[1],["source:0"],{})))
    emit(i,alt=alt,entry="registered",A_only=d,B_only_factor=1.07,UTC_prior_days=len(m.time),NetCDF=True)
    files=[("a-live-one.nc",x,VAR),("b-live-two.nc",y,VAR),("c-older-primary.nc",h[0],VAR),
           ("d-older-secondary.nc",h[1],VAR),("e-independent-older-gauge.nc",m,VAR)]
    sc,row=station_desktop(tmp_path/"two",files,("a",a[1],[files[0][0],files[1][0]],a[3]),b,
                           selected=[files[0][0],files[1][0]])
    p,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(p[VAR],prod[VAR],rtol=0,atol=1.e-9)
    assert rep["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",UTC_read_back=True,NetCDF=True)


def hourly(times, values, *, alt, measured=False):
    identity="same identified short-range modeled hourly forecast"
    d=xr.Dataset({T:("time",values,dict(units="K",physical_variable="air_temperature",
                physical_definition="Native original hour-start surface air temperature mean",
                temporal_semantics="interval_mean",spatial_semantics="point",time_basis="UTC",
                data_kind="continuous")),
          "time_bounds":(("time","bounds"),np.c_[times.values,(times+pd.Timedelta(hours=1)).values])},
        coords=dict(time=xr.DataArray(times,dims="time",attrs=dict(time_basis="UTC",bounds="time_bounds")),
                    lat=34.7 if alt else 31.2,lon=116.8 if alt else 110.8),
        attrs=dict(source_role="measured" if measured else "forecast",
                   source_id="independent earlier actual thermometer" if measured else identity,
                   crs="EPSG:4326",time_basis="UTC",station_id="different alternate site" if alt else "primary surveyed site",
                   **(dict(split="train",ecodata_resource_role="training_reference",ecodata_resource_for=identity,
                            ecodata_resource_variable=T,ecodata_resource_provenance="measured") if measured else {})))
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    return d

def hourfixture(i,alt,*,fully_covered=False):
    a0=pd.Timestamp("2025-02-17T00:00" if alt else "2025-06-22T00:00")
    ns=86*24
    app=pd.date_range(a0,periods=ns,freq="h")
    hp=pd.date_range(a0-pd.Timedelta(days=367 if alt else 368),periods=51*24,freq="h")
    j=np.arange(len(app),dtype=float)
    previous=280.+.089*np.sin(np.arange(len(hp))/27)+.56*np.cos(hp.hour.values*.39) + .15*alt
    values=278.+1.63*np.sin(j*.301)+.007*j+.4*alt
    holes=([] if fully_covered else [0,1]) + [13,51,125,319,1143,1607,1969]
    if i=="07-046" and not fully_covered: holes.extend([ns-1,ns-2])
    values[holes]=np.nan
    raw=hourly(app,values,alt=alt);prior=hourly(hp,previous,alt=alt,measured=True)
    c=AlgorithmContext((wrap(raw),),T,"continuous",parameters={"allow_training":True,
        "verified_station_target":station_target_from_dataset(prior,T),"prior_resources":{"training_reference":prior}})
    return c,raw,prior,("a",HOUR[i][0],["source:0"],{}),("b",HOUR[i][1],["a"],{})

@pytest.mark.parametrize("i",HOUR)
@pytest.mark.parametrize("alt",[False,True])
def test_hourly_real_earlier_gauge_owns_only_gaps_that_A_did_not_fill(tmp_path,i,alt):
    c,d,h,a,b=hourfixture(i,alt)
    A=run(c,graph(a)).data.dataset
    actual=run(c,graph(a,b));out=actual.data.dataset
    primary=np.isfinite(A[T].values);new=~primary
    assert new.sum()==(4 if i=="07-046" else 2)
    assert np.isfinite(out[T]).all()
    np.testing.assert_array_equal(out[T].values[primary],A[T].values[primary])
    f=run(c,graph(("b",b[1],["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(f[T].values[new],out[T].values[new])
    moved=d.copy(deep=True);moved[T].values[12]+=1.1
    aa=run(replace(c,sources=(wrap(moved),)),graph(a,b)).data.dataset
    np.testing.assert_array_equal((aa[T]-out[T]).values[new],0.)
    av=float(abs(aa[T]-out[T]).values[13]);assert av>.49
    r=h.copy(deep=True);r[T].values[:]+=.61
    latest=replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":r}})
    bb=run(latest,graph(a,b)).data.dataset
    np.testing.assert_allclose((bb[T]-out[T]).values[new],.61,atol=1e-9,rtol=0)
    np.testing.assert_array_equal((bb[T]-out[T]).values[primary],0.)
    assert out[T].attrs.get("source_role")=="model_estimate" or out.attrs["source_role"] in ("forecast","model_estimate")
    reopened=read_artifact(out,T)
    np.testing.assert_array_equal(reopened.time_bounds,d.time_bounds); np.testing.assert_array_equal(reopened[T],out[T])
    emit(i,alt=alt,entry="registered",A_only_retained_K=av,A_only_on_B_fills_K=0.0,B_only_fills_K=.61,
         newly_B_filled=int(new.sum()),earlier_hours=len(h.time),NetCDF=True)
    files=[("a-original-hourly-model.nc",d,T),("b-older-independent-gauge.nc",h,T)]
    sc,row=station_desktop(tmp_path/"ordinary",files,("a",a[1],[files[0][0]],{}),b,selected=[files[0][0]])
    q,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(q[T],out[T],atol=1e-10,rtol=0)
    assert rep["output_read_back"]
    from ecodata.desktop import workflow_sampling
    from ecodata.desktop.field_workflows import execute
    from ecodata.algorithms.platform_search import platform_registry

    np.testing.assert_array_equal(q["short_hour_recovery_mask"],~np.isfinite(d[T])&np.isfinite(A[T]))
    np.testing.assert_array_equal(q["prior_hour_backup_mask"],new)
    reg=platform_registry()
    frozen=row["_workflow_frozen"]
    lock=sc["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])]
    plan=workflow_sampling.prepare(sc,row,reg,locked=lock)
    # Reopen the same locked phase; don't choose other dates when A
    # covers it and B correctly has nothing to add in this phase.
    _,_,formal=execute(sc,row,registry=reg,plan=plan,window=lock.window,frozen_graph=frozen["graph"])
    last=formal["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert sc["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])].signature==lock.signature
    if i in {"07-085","07-091"}:
        assert last["status"]=="SKIPPED_NO_NEW_INFORMATION" and last["phase_preserved_actual_parent"] and not last["executed"]
    emit(i,alt=alt,entry="ordinary_desktop",same_locked_phase=True,checked_typed_skip=last.get("executed") is False,NetCDF=True)

def extreme_fixture(alt):
    from test_batch026_extreme_native_daily_history import build, gaps, rate
    from test_batch025_extreme_preserve_roles_and_real_fallback import V,station

    c,d,h,m,_=build()
    start=pd.Timestamp(d.time.values[0])
    vi=np.random.default_rng(70940+int(alt))
    vals=vi.gamma(3.,.95,820)
    for n in range(7,len(vals)-3,7):
        vals[n:n+3]+=np.array([.2,1.,.3])*vi.weibull(1.7)*15.
    vals=.17+.97*vals+vi.uniform(-.03,.31,len(vals))
    raw=station(vals,start,d.attrs["source_id"])
    d=gaps(rate(raw),(25,79,175))
    if alt:
        for ds in (d,h,m):
            coord=ds.time.values+np.timedelta64(365,"D")
            edges=ds.time_bounds.values+np.timedelta64(365,"D")
            enc=ds.time.encoding
            ds.coords["time"]=xr.DataArray(coord,dims="time",attrs=ds.time.attrs)
            ds.time.encoding=enc
            ds.time_bounds.values[:]=edges
            ds[V].values[:]+=np.where(np.isfinite(ds[V].values),.18,0.)
            ds.attrs.update(entity_id="second surveyed rain gauge",station_id="second surveyed rain gauge")
            ds.coords["lat"]=33.15;ds.coords["lon"]=112.27
    src=d.attrs["source_id"]
    h.attrs.update(ecodata_resource_role="historical_simulation",ecodata_resource_for=src,ecodata_resource_variable=V)
    m.attrs.update(ecodata_resource_role="training_reference",ecodata_resource_for=src,ecodata_resource_variable=V,
                   ecodata_resource_provenance="measured")
    c=replace(c,sources=(wrap(d),),parameters=dict(verified_station_target=station_target_from_dataset(m,V),
                        prior_resources={"historical_simulation":h,"training_reference":m}))
    a=("a",FORWARD,["source:0"],{})
    b=("b",EXTREME,["a"],dict(cluster_thresh="4 mm/day",q_thresh=.8,frac=.3,power=1,nquantiles=10))
    return c,d,h,m,V,a,b

@pytest.mark.parametrize("alt",[False,True])
def test_forward_daily_baseline_replayed_real_same_source_before_extreme(tmp_path,alt):
    c,d,h,m,v,a,b=extreme_fixture(alt)
    first=run(c,graph(a)).data.dataset
    r=run(c,graph(a,b));out=r.data.dataset
    p=r.report["resource_preparation"]["prior_graph_replay"]
    assert p["operations"]==[FORWARD] and p["training_records"]==len(h.time) and p["used_application_values_for_fitting"] is False
    assert p["baseline_ffill_extreme"]["previous_original_model_day_verified"]
    slots=np.flatnonzero(np.isnan(d[v].values))
    assert len(slots)==3 and p["baseline_ffill_extreme"]["historical_recovered_count"]==3
    np.testing.assert_array_equal(first[v].values[slots],d[v].values[slots-1])
    moved=d.copy(deep=True);moved[v].values[slots[0]-1]+=.42
    aa=run(replace(c,sources=(wrap(moved),)),graph(a,b)).data.dataset
    da=float(abs(aa[v]-out[v]).isel(time=slots[0]))
    assert da==pytest.approx(.42,abs=1e-9)
    m2=m.copy(deep=True);m2[v].values[:]*=1.07
    bb=run(rainprior(c,h,m2),graph(a,b)).data.dataset
    db=float(abs(bb[v]-out[v]).max());assert db>.03
    with pytest.raises(ValueError,match="(?i)earlier replay"):
        run(replace(c,sources=(wrap(read_artifact(first,v)),),parameters=dict(training_reference=m[v].assign_attrs(split="train"),
            historical_simulation=h[v].interpolate_na("time").assign_attrs(split="train"))),graph(("b",EXTREME,["source:0"],b[3])))
    hm=h.copy(deep=True); s=np.flatnonzero(np.isnan(hm[v].values))[0];hm[v].values[s-1]=5.3
    with pytest.raises(ValueError,match="(?i)create or bridge wet clusters"):
        run(rainprior(c,hm,m),graph(a,b))
    with pytest.raises(ValueError,match="(?i)train|hold|validation"):
        run(rainprior(c,h,m.assign_attrs(split="holdout")),graph(a,b))
    saved=read_artifact(out,v);np.testing.assert_array_equal(saved[v],out[v]);np.testing.assert_array_equal(saved.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(saved[v+"__recovered"]),slots)
    emit("07-094",alt=alt,entry="registered",A_only_on_real_filled_day=da,B_only=db,earlier_UTC_days=len(h.time),NetCDF=True)
    files=[("a-native-daily-model.nc",d,v),("b-older-native-model.nc",h,v),("c-older-independent-real-rain-gauge.nc",m,v)]
    sc,row=station_desktop(tmp_path/"extreme",files,("a",a[1],[files[0][0]],{}),b,selected=[files[0][0]])
    q,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(q[v],out[v],rtol=0,atol=1.e-9)
    assert rep["output_read_back"] and rep["formal_acceptance"]["lock"]["days"]>=365
    assert rep["formal_acceptance"]["score"]["status"]=="not_scored"
    emit("07-094",alt=alt,entry="ordinary_desktop",locked_days=rep["formal_acceptance"]["lock"]["days"],NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_actual_native_station_monthly_fill_keeps_original_measurements_no_repeat(tmp_path,alt):
    from test_remediation50_station_gap_chain import fixture as raw_mix

    opname="fusion.station_grid_monthly_ratio"
    sc,row,gauge,_=raw_mix(tmp_path/"actual-mixed-A",opname,alt=alt,mode="only-B")
    a_result,_=reopen_desktop(sc,row)
    truth=gauge[VAR].values
    real=np.isfinite(truth)
    assert real.sum()>=53
    np.testing.assert_array_equal(a_result[VAR].values[real],truth[real])
    assert np.isfinite(a_result[VAR]).all()
    d=rain(pd.DatetimeIndex(gauge.time_bounds.values[:,0]),3.5+.13*np.arange(len(gauge.time)),
           source="different uncorrected station prediction",grid=False,right=alt).assign_coords(lat=gauge.lat,lon=gauge.lon)
    d.attrs.update(station_id=gauge.attrs["station_id"],entity_id=gauge.attrs["entity_id"])
    state=old_fit(d,VAR,MONTHLY,alt=alt)
    standalone=check_independent(MONTHLY,d,VAR,state)
    b=("b",MONTHLY,["source:0"],{})
    with pytest.raises(ValueError,match="(?i)already calibrated"):
        run(with_state(read_artifact(a_result,VAR),VAR,state.assign_attrs(calibration_source_id=a_result.attrs["source_id"])),graph(b))
    location=sc["path"]
    def dset(name):
        with xr.open_dataset(location/name) as o:return o.load()
    current,old,m=(dset(f) for f in ("a-app-grid.nc","c-hist-grid.nc","d-earlier-measure.nc"))
    a=("a",opname,["source:0","source:1"],dict(sampling="nearest"))
    direct=AlgorithmContext((wrap(current),wrap(gauge)),VAR,"continuous",parameters=dict(
             fitted_state=state,prior_resources=dict(historical_simulation=old,training_reference=m)))
    with pytest.raises(ValueError,match="(?i)second bias correction"):
        run(direct,graph(a,("b",MONTHLY,["a"],{})))
    emit("08-018",alt=alt,entry="native_Desktop_A_registered_independent_B_and_guard",
         measured_days_preserved=int(real.sum()),actual_A_modeled_gaps=int((~real).sum()),separate_B_changes=standalone,NetCDF=True)

@pytest.mark.parametrize("alt",[False,True])
def test_actual_earlier_monthly_and_prior_ratio_each_runnable_but_not_serial(alt):
    dates=pd.date_range("2025-03-01" if alt else "2024-06-01",periods=123+alt)
    d=rain(dates,4.1+.09*np.arange(len(dates))+.51*np.sin(np.arange(len(dates))*.7),
           grid=False,source="actual native uncalibrated model alternate" if alt else "actual native uncalibrated model base")
    m,r=(old_fit(d,VAR,k,alt=alt) for k in (MONTHLY,RATIO))
    both=xr.merge([m,r],combine_attrs="override")
    c=with_state(d,VAR,both)
    a=("a",MONTHLY,["source:0"],{}); b=("b",RATIO,["a"],{})
    ao=run(c,graph(a)).data.dataset
    aa=float(abs(ao[VAR]-d[VAR]).max()); assert aa>.3
    br=check_independent(RATIO,d,VAR,r)
    with pytest.raises(ValueError,match="(?i)second bias correction"):
        run(c,graph(a,b))
    with pytest.raises(ValueError,match="(?i)second bias correction"):
        run(c,graph(a,("u","units.harmonize",["a"],dict(target_unit="mm/day")),("b",RATIO,["u"],{})))
    ao2=read_artifact(ao,VAR)
    assert ao2.attrs["calibration_signature"]=="prior_series_monthly_ratio"
    with pytest.raises(ValueError,match="(?i)already calibrated"):
        run(with_state(ao2,VAR,r),graph(("b",RATIO,["source:0"],{})))
    emit("08-058",alt=alt,entry="registered_two_independent_numerical_controls_hard_guard",
          A_separate_max=aa,B_separate_max=br,stale_reopened_and_unit_bridge_refused=True,NetCDF=True)

@pytest.mark.parametrize("i",HOUR)
def test_native_hourly_backup_skips_whole_no_gap_and_refuses_unverified_history(i):
    c,d,h,a,b=hourfixture(i,False,fully_covered=True)
    with pytest.raises(ValueError,match="没有缺口") as skip:
        run(c,graph(a,b))
    assert skip.value.details["kind"]=="no_new_information" and not skip.value.details["no_operation"].get("executed",False)
    c,d,h,a,b=hourfixture(i,False)
    bad_nativity=h.copy(deep=True);bad_nativity.time.attrs["time_basis"]="LOCAL"
    half_hour=h.copy(deep=True)
    old_edges=half_hour.time_bounds.values.copy()
    half_hour=half_hour.assign_coords(time=half_hour.time+pd.Timedelta(minutes=30))
    half_hour.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    half_hour.time_bounds.values[:]=old_edges+np.timedelta64(30,"m")
    bads=[
        (h.assign_attrs(source_id=d.attrs["source_id"].upper()),"independent"),
        (h.assign_attrs(split="holdout"),"held|protected"),
        (h.assign_coords(lon=h.lon.values+.03),"site|location|station"),
        (bad_nativity,"UTC|clock"),
        (half_hour,"UTC|interval"),
    ]
    for old,why in bads:
        trial=replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":old}})
        with pytest.raises(ValueError,match="(?i)"+why):run(trial,graph(a,b))
