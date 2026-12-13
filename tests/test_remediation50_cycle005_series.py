"""C5 exact live spatial/series paths and independently executable repeat-fit controls."""
from dataclasses import replace
import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_spatial_affine import case as spatial_fixture, V as T,persisted,AFFINE
from test_remediation50_cycle003_series import read_artifact, station_desktop, reopen_desktop
from test_remediation50_station_gap_chain import fixture as gap_fixture
from test_remediation50_station_double_guard import old_fit
from test_workflow_monthly_station_replay import rain,VAR,SITE

DYNAMIC="bias.dynamic_regime"
RATIO="bias.prior_series_ratio"
MONTHLY="bias.prior_series_monthly_ratio"
PRIOR_AFFINE="bias.prior_series_affine"
RANGE="constraint.declared_range_projection"
NEAREST="reconstruction.daily_nearest"
MAD="quality.robust_spike_mask"
KRIG="raster_task.station.pykrige_ordinary"
EDK="fusion.kriging_edk"

def emit(i,**p):print("REM50C5 "+json.dumps(dict(original_id=i,**p),sort_keys=True))

def trace(r):return r.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]

def joined(c,a,b):return run(c,graph(a,b))

def named(c,obs):
    return replace(c,parameters={**c.parameters,"calibration_observations":obs})


def motions(c,V,raw,i,obs,k):
    x=raw.copy(deep=True)
    if i=="05-050":
        x[V].values[0,0]=283.7
    else:
        x[V].values[4,4]+=.74
    measured=obs.copy(deep=True)
    measured["value"]+=k
    return replace(c,sources=(wrap(x),*c.sources[1:])),named(c,measured)


def aff_fixture(i,alt):
    c,d,g,obs,_=spatial_fixture("spatial-reconstruction-control",alt=alt)
    if i=="05-050":
        d[T].values[0,0]=355.+2*alt
        # A is a genuinely active median replacement at one observed UTC
        # raster; use a modeled telemetry spike, not an original gauge.
        g=xr.Dataset(coords=dict(lat=d.lat,lon=d.lon),attrs=g.attrs)
        c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
                  parameters={**c.parameters,"target_grid":g})
    return c,d,g,obs


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op"),[("05-050",MAD),("05-070",KRIG)])
def test_exact_grid_affine_quantitative_with_true_alternate_snapshot(i,op,alt):
    c,d,g,obs=aff_fixture(i,alt)
    a=("a",op,["source:0"],dict(clip_mode="median",k_sigma=8.5) if op==MAD else {})
    b=("b",AFFINE,["a"],{})
    initial=run(c,graph(a)); raw_A=initial.data.dataset
    if op==MAD:
        assert trace(initial)["quarantined"]==1 and raw_A[T].values[0,0]==np.median(d[T])
    p=joined(c,a,b);q=p.data.dataset;proof=trace(p)
    assert q.time.ndim==0 and q.time.values==d.time.values
    assert proof["verified_station_affine_utc"]==str(d.time.values) and not proof["reference_used"]
    np.testing.assert_allclose(q[T],proof["slope"]*raw_A[T]+proof["intercept"],rtol=0,atol=1e-10)
    pa,pb=motions(c,T,d,i,obs,.49)
    qa=joined(pa,a,b).data.dataset;q_b=joined(pb,a,b).data.dataset
    da=float(abs(qa[T]-q[T]).max());assert da>.025
    np.testing.assert_allclose(q_b[T]-q[T],.49,atol=1e-9,rtol=0)
    wrong=obs.copy(deep=True);wrong["time"]=[(pd.Timestamp(x)+pd.Timedelta(minutes=23)).isoformat() for x in wrong.time]
    with pytest.raises(ValueError,match="(?i)time|UTC"):
        joined(named(c,wrong),a,b)
    z=read_artifact(q,T);np.testing.assert_array_equal(z[T],q[T]);assert z.time.values==d.time.values
    emit(i,alt=alt,entry="registered",A_only=da,B_only=.49,UTC=str(d.time.values),NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op"),[("05-050",MAD),("05-070",KRIG)])
def test_exact_grid_same_utc_ordinary_station_selection(i,op,alt,tmp_path):
    c,d,g,obs=aff_fixture(i,alt)
    st=table_dataset(obs,crs="EPSG:4326").assign_attrs(obs.attrs)
    st.attrs.update(ecodata_resource_role="calibration_observations",ecodata_resource_for=d.attrs["source_id"],
                    ecodata_resource_variable=T,ecodata_resource_provenance="measured",split="train")
    ge=g.assign(geometry=(("lat","lon"),np.zeros((len(g.lat),len(g.lon))),dict(units="1")))
    files=[("a-original-model.nc",d,T),("b-raw-stations.nc",st,"value"),("g-target.nc",ge,"geometry")]
    opts=dict(clip_mode="median",k_sigma=8.5) if op==MAD else {}
    a=("a",op,[files[0][0]],opts);b=("b",AFFINE,["a"],{})
    sc,row=station_desktop(tmp_path/"native",files,a,b,explicit={"target_grid":files[2][0]},selected=[files[0][0],files[2][0]])
    product,report=reopen_desktop(sc,row)
    registered=joined(c,(a[0],a[1],["source:0"],a[3]),b).data.dataset
    np.testing.assert_allclose(product[T],registered[T],rtol=0,atol=1e-10)
    assert report["output_read_back"] and product.time.values==d.time.values
    emit(i,alt=alt,entry="ordinary_desktop",UTC=str(d.time.values),NetCDF=True)


def dry_prior(alt, op):
    id="same identified weather prediction and historical simulation"
    previous=pd.date_range("2020-01-01" if alt else "2023-01-01","2020-12-31" if alt else "2023-12-31")
    active=pd.date_range("2025-02-15" if alt else "2025-07-04",periods=87+alt)
    def vals(t):
        n=np.arange(len(t));return 4.40+.22*np.cos(n*.28)+.35*np.sin(n*.49+alt)+.017*n
    old=np.array(vals(previous));live=np.array(vals(active));pobs=(.83*old+.06 if op==RANGE else 1.18*old+.46)+.13*np.sin(np.arange(len(old))*.37)
    if op==NEAREST:
        old[[12,102,221]]=np.nan
        live[[4,21,39] if alt else [4,21,39,-3]]=np.nan
    if op==RANGE:
        old[[12,102,221]]=[-.78,-2.,74.77]
        live[[4,21,39]]=[-.59,-1.18,79.27]
    a=rain(active,live,source=id,grid=False)
    h=rain(previous,old,source=id,grid=False,role="historical_simulation",link=id)
    m=rain(previous,pobs,source="independent earlier pristine gauge file",grid=False,measured=True,
           role="training_reference",link=id)
    for d in (a,h,m):
        d[VAR].attrs.update(physical_definition="Original site-synchronous daily precipitation on bounded UTC days",
                            confirmed_station_output_bounds=[0.,60.])
    m.attrs.update(ecodata_resource_provenance="measured",split="train")
    h.attrs.update(split="train")
    held=rain(active,1.3+vals(active),source="different held independent gauge",grid=False,measured=True)
    held.attrs.update(split="holdout",source_role="independent_validation")
    from ecodata.algorithms.contracts import AlgorithmContext
    c=AlgorithmContext((wrap(a),),VAR,"continuous",parameters=dict(prior_resources=
                dict(historical_simulation=h,training_reference=m),verified_station_target=station_target_from_dataset(m,VAR)))
    return c,a,h,m,held


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op"),[("05-044",RANGE),("05-069",NEAREST)])
def test_same_calendar_prior_ratio_refits_from_actually_replayed_earlier_model(tmp_path,i,op,alt):
    c,d,h,m,held=dry_prior(alt,op)
    q=dict(target_valid_range=[0.,60.]) if op==RANGE else {}
    a=("a",op,["source:0"],q);b=("b",RATIO,["a"],{})
    ca=run(c,graph(a)).data.dataset
    prior_inputs={**c.parameters,"prior_resources":{}}
    ch=run(replace(c,sources=(wrap(h),),parameters=prior_inputs),graph(a)).data.dataset
    ns=joined(c,a,b)
    out=ns.data.dataset
    assert ns.report["resource_preparation"]["prior_graph_replay"]["operations"]==[op]
    fit=float(m[VAR].sum()/ch[VAR].sum())
    np.testing.assert_allclose(out[VAR],ca[VAR]*fit,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    raw=d.copy(deep=True)
    if op==RANGE:raw[VAR].values[4,0,0]=.62
    else:raw[VAR].values[3,0,0]+=.72
    switched=joined(replace(c,sources=(wrap(raw),)),a,b).data.dataset
    difference=float(abs(switched[VAR]-out[VAR]).max());assert difference>.25
    fresh=m.copy(deep=True);fresh[VAR].values[:]*=1.11
    r=joined(replace(c,parameters={**c.parameters,"prior_resources":dict(historical_simulation=h,training_reference=fresh)}),a,b).data.dataset
    np.testing.assert_allclose(r[VAR],1.11*out[VAR],rtol=0,atol=1e-10)
    wrong_time=m.copy(deep=True);wrong_time.time_bounds.values[7]+=np.timedelta64(1,"h")
    wrong_qty=m.copy(deep=True);wrong_qty[VAR].attrs["physical_variable"]="soil_moisture"
    for data,reason in [(held,"(?i)protected|before|hold|train"),(m.assign_attrs(station_id="incorrect station"),"(?i)station|entity"),
                         (m.assign_attrs(source_id=h.attrs["source_id"]),"(?i)independent"),
                         (wrong_time,"(?i)time|interval|support|hours|bounds"),(wrong_qty,"(?i)physical|quantity")]:
        with pytest.raises(ValueError,match=reason):
            joined(replace(c,parameters={**c.parameters,"prior_resources":dict(historical_simulation=h,training_reference=data)}),a,b)
    reopen=read_artifact(out,VAR);np.testing.assert_array_equal(out[VAR],reopen[VAR]);np.testing.assert_array_equal(out.time_bounds,reopen.time_bounds)
    maskname=ca[VAR].attrs.get("recovery_mask")
    if maskname:np.testing.assert_array_equal(out[maskname],reopen[maskname])
    stale=old_fit(d,VAR,RATIO,alt=alt)
    with pytest.raises(ValueError,match="(?i)stale or detached|actual same-prefix"):
        run(replace(c,sources=(wrap(read_artifact(ca,VAR)),),parameters={"fitted_state":stale}),
            graph(("b",RATIO,["source:0"],{})))
    with pytest.raises(ValueError,match="(?i)cannot skip|replay"):
        joined(c,a,("b",RATIO,["a"],dict(replay_training_prefix=False)))
    emit(i,alt=alt,entry="registered",only_A=difference,past_only_factor=1.11,prior_days=len(h.time),no_evaluation_in_fit=True,NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op"),[("05-044",RANGE),("05-069",NEAREST)])
def test_desktop_prior_ratio_automatically_binds_earlier_model_and_independent_reference(tmp_path,i,op,alt):
    c,d,h,m,_=dry_prior(alt,op)
    files=[("a-original.nc",d,VAR),("b-prior-model.nc",h,VAR),("c-earlier-independent-gauge.nc",m,VAR)]
    opts=dict(target_valid_range=[0.,60.]) if op==RANGE else {}
    a=("a",op,[files[0][0]],opts); b=("b",RATIO,["a"],{})
    sc,row=station_desktop(tmp_path/"native",files,a,b,selected=[files[0][0]])
    assert any(x["role"]=="same_upstream_prior" for x in row["automatic_connections"])
    product,report=reopen_desktop(sc,row)
    equivalent=joined(c,("a",op,["source:0"],opts),("b",RATIO,["a"],dict(replay_training_prefix=True))).data.dataset
    np.testing.assert_allclose(product[VAR],equivalent[VAR],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(product.time_bounds,d.time_bounds)
    assert report["formal_acceptance"]["score"]["status"]=="not_scored"
    emit(i,alt=alt,entry="ordinary_desktop",locked_UTC_days=report["formal_acceptance"]["lock"]["days"],NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op","cal"),[("05-049","fusion.station_grid_ratio",MONTHLY),("05-089","fusion.station_grid_monthly_ratio",PRIOR_AFFINE)])
def test_two_independent_methods_but_not_a_second_correction_over_true_gauge(tmp_path,i,op,cal,alt):
    sc,row,d,_=gap_fixture(tmp_path/"actual-native-A",op,alt=alt,mode="only-B")
    first,_=reopen_desktop(sc,row)
    untouched=np.isfinite(d[VAR]);np.testing.assert_array_equal(first[VAR].values[untouched],d[VAR].values[untouched])
    assert int(untouched.sum())>=53
    time=pd.DatetimeIndex(d.time_bounds.values[:,0])
    pure=rain(time,3.5+.13*np.arange(len(time)),source="new independent uncalibrated original weather",
              grid=False,right=alt).assign_coords(lat=d.lat,lon=d.lon)
    pure.attrs.update(station_id=d.attrs["station_id"],entity_id=d.attrs["entity_id"])
    state=old_fit(pure,VAR,cal,alt=alt)
    from ecodata.algorithms.contracts import AlgorithmContext
    ready=AlgorithmContext((wrap(pure),),VAR,"continuous",parameters={"fitted_state":state})
    b=("b",cal,["source:0"],{})
    solo=run(ready,graph(b)).data.dataset
    stronger=float(abs(solo[VAR]-pure[VAR]).max());assert stronger>.35
    disk=read_artifact(solo,VAR);np.testing.assert_array_equal(disk[VAR],solo[VAR])
    with pytest.raises(ValueError,match="(?i)Already calibrated|second bias correction"):
        fake=state.assign_attrs(calibration_source_id=first.attrs["source_id"])
        run(replace(ready,sources=(wrap(first),),parameters={"fitted_state":fake}),graph(b))
    base=sc["path"]
    with xr.open_dataset(base/"a-app-grid.nc") as f:d0=f.load()
    with xr.open_dataset(base/"c-hist-grid.nc") as f:h=f.load()
    with xr.open_dataset(base/"d-earlier-measure.nc") as f:r=f.load()
    with pytest.raises(ValueError,match="second bias correction"):
        joined(replace(ready,sources=(wrap(d0),wrap(d)),parameters={**ready.parameters,
                 "prior_resources":dict(historical_simulation=h,training_reference=r)}),
                ("a",op,["source:0","source:1"],dict(sampling="nearest")),("b",cal,["a"],{}))
    emit(i,alt=alt,entry="registered_hard_guard",A_current_original_gauge_preserved=int(untouched.sum()),
         A_modeled_gaps=int((~untouched).sum()),separate_B_changes_standalone=stronger,NC=True)


@pytest.mark.parametrize("alt",[False,True])
def test_dynamic_and_direct_station_fit_are_valid_alternatives_not_serial(alt):
    c,d,g,obs=aff_fixture("dynamic",alt)
    c=replace(c,target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values))
    yr=np.linspace(float(d.lat[0])+.021,float(d.lat[-1])-.033,8)
    xr0=np.linspace(float(d.lon[0])+.024,float(d.lon[-1])-.026,7)
    yy,xx=np.meshgrid(yr,xr0,indexing="ij")
    ng=np.arange(yy.size)
    old=obs.iloc[:1].loc[obs.index[:1].repeat(len(ng))].reset_index(drop=True)
    old["station_id"]=[f"original-A-{j}" for j in ng];old["latitude"]=yy.ravel();old["longitude"]=xx.ravel()
    old["value"]=d[T].interp(lat=xr.DataArray(old.latitude.values,dims="pt"),
                           lon=xr.DataArray(old.longitude.values,dims="pt")).values+1.4+.36*np.sin(ng*.23)
    old.attrs.update(obs.attrs,source_id="separate genuine A station network")
    c=replace(c,observations=old,parameters={**c.parameters,"calibration_observations":obs})
    a=("a",DYNAMIC,["source:0"],{});b=("b",AFFINE,["source:0"],{})
    first=run(c,graph(a)).data.dataset
    separate=run(c,graph(b)).data.dataset
    aa=float(abs(first[T]-d[T]).max());bb=float(abs(separate[T]-d[T]).max());assert min(aa,bb)>.1
    changed_b=run(named(c,obs.assign(value=obs.value+.26)),graph(b)).data.dataset
    np.testing.assert_allclose(changed_b[T]-separate[T],.26,rtol=0,atol=1e-10)
    with pytest.raises(ValueError,match="(?i)second bias correction"):
        joined(c,a,("b",AFFINE,["a"],{}))
    assert first.attrs["bias_adjustment_applied"]==DYNAMIC
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(replace(c,sources=(wrap(read_artifact(first,T)),)),graph(b))
    persisted(separate)
    emit("05-035",alt=alt,entry="registered_hard_guard",dynamic_numeric_difference=aa,affine_separate=bb,
         independent_B_only=.26,NetCDF=True)


def edk_case(alt):
    from test_batch048_exact_background_rf_edk import inputs,VAR
    c,d,first,second=inputs()
    if alt:
        d=d.assign_coords(time=d.time+np.timedelta64(41,"D"))
        d.time.attrs.update(time_basis="UTC")
        d[VAR].values[0,0]+=.19
        first=first.copy(deep=True);second=second.copy(deep=True)
        first["time"]+=pd.Timedelta(days=41);second["time"]+=pd.Timedelta(days=41)
        first["value"]+=.18*np.sin(np.arange(len(first))*.39)
    # Ensure a validated, usable drift relationship independent from observed B.
    sample=d[VAR].interp(lat=xr.DataArray(first.latitude.values,dims="pt"),
                          lon=xr.DataArray(first.longitude.values,dims="pt")).values
    first["value"]=1.03*sample+.36+.10*np.cos(np.arange(len(first))*.67)
    return replace(c,sources=(wrap(d),),observations=first,auxiliaries=(),
                   parameters={"observation_crs":"EPSG:4326","calibration_observations":second}), d,first,second,VAR


@pytest.mark.parametrize("alt",[False,True])
def test_live_edk_station_affine_keeps_distinct_station_fits_and_numeric_drift(alt):
    c,d,first,second,v=edk_case(alt)
    a=("a",EDK,["source:0"],{});b=("b",AFFINE,["a"],{})
    actual=joined(c,a,b);p=actual.data.dataset
    assert p.time.ndim==0 and p.time.values==d.time.values and p[v].attrs["source_role"]=="model_estimate"
    a_report=actual.report["trace"][-2]["outputs"]["field"]["metadata"]["report"]
    assert a_report["parent_numeric_values_used"] and a_report["method"]=="external_drift_kriging"
    aa=first.copy(deep=True);aa.loc[[3,7,9],"value"]+=.56
    bb=second.copy(deep=True);bb["value"]+=.46
    rA=joined(replace(c,observations=aa),a,b).data.dataset
    rB=joined(named(c,bb),a,b).data.dataset
    va=float(abs(rA[v]-p[v]).max());assert va>.03
    np.testing.assert_allclose(rB[v]-p[v],.46,rtol=0,atol=1e-10)
    item=read_artifact(p,v);np.testing.assert_array_equal(item[v],p[v]);assert item.time.values==p.time.values
    for bad,error in [(second.assign(time=second.time+pd.Timedelta(minutes=6)),"UTC|epoch|time"),
                       (second.assign(split="holdout"),"protected|held|train"),
                       (second.assign(station_id=second.station_id.where(second.index!=0,first.station_id.iloc[0])),"disjoint|distinct"),
                       (second.assign(unit="K"),"units|physical|same|unit")]:
        with pytest.raises(ValueError,match="(?i)"+error):
            joined(named(c,bad),a,b)
    emit("06-005",alt=alt,entry="registered",actual_A_only=va,independent_B_only=.46,UTC=str(p.time.values),NC=True)


@pytest.mark.parametrize("alt",[False,True])
def test_desktop_edk_binds_two_proven_independent_original_station_roles(tmp_path,alt):
    c,d,first,second,v=edk_case(alt)
    tables=[]
    for name,frame,role in (("b-edk-fit-raw.nc",first,"observations"),
                            ("c-independent-affine-raw.nc",second,"calibration_observations")):
        df=frame.assign(time=[pd.Timestamp(stamp).isoformat()+"Z" for stamp in frame["time"]])
        f=table_dataset(df,crs="EPSG:4326").assign_attrs(frame.attrs)
        f.attrs.update(ecodata_resource_role=role,ecodata_resource_for=d.attrs["source_id"],
                       ecodata_resource_variable=v,ecodata_resource_provenance="measured",split="train")
        tables.append((name,f,"value"))
    a=("a",EDK,["a-model.nc"],{});b=("b",AFFINE,["a"],{})
    sc,row=station_desktop(tmp_path/"native",[("a-model.nc",d,v),*tables],a,b,selected=["a-model.nc"])
    assert {i["role"] for i in row["automatic_connections"]}=={"observations","calibration_observations"}
    p,r=reopen_desktop(sc,row)
    standard=joined(c,("a",EDK,["source:0"],{}),b).data.dataset
    np.testing.assert_allclose(p[v],standard[v],rtol=0,atol=1e-10)
    assert p.time.values==d.time.values and r["output_read_back"]
    emit("06-005",alt=alt,entry="ordinary_desktop",UTC=str(p.time.values),NC=True)
