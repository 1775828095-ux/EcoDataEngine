"""Exact causal UTC station interpolation and independent earlier fitting, C12."""
import json
import numpy as np
import pytest
from ecodata.algorithms import native_metpy_daily as st,native_cressman_calendar as ca
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
from ecodata.algorithms.station_live_drift import UNIVERSAL
from ecodata.algorithms.platform_search import platform_registry
from test_remediation009_train_metpy import V,ctx,execute,graph,op,reopen,rerun_each
from test_remediation009_train_desktop import scan_graph,shapes
from test_remediation010_train_calendar import actual
from test_remediation010_train_stations import daily,hourly,route_opts
from test_remediation010_train_desktop import check_result

LIN="baseline.temporal_linear"
OPS={"12-011":st.BARNES,"12-026":st.CRESSMAN}

def queries(d,k):
    t=d.time.values
    return [str(t[0]),str(t[4]+np.timedelta64(19+3*k,"m")),str(t[8]+np.timedelta64(15+3*k,"m"))]

@pytest.mark.parametrize("k",[0,1])
@pytest.mark.parametrize("i",OPS)
def test_same_station_lattice_each_hour_drives_new_b(i,k):
    a=OPS[i];d,q,g=hourly(k)
    c=ctx(d,q,g);pending=queries(d,k)
    n=graph(a,LIN,**{TARGETS:pending})
    out,trace=execute(c,*n)
    # Keep the oracle's native UTC axis and queries at the same precision.
    # Mixed us/ns interpolation can incorrectly return NaN inside the interval.
    hourly_values=rerun_each(c,a)
    expected=hourly_values.interp(time=np.asarray(pending,dtype=hourly_values.time.dtype))
    left,right=np.array([0,4,8]),np.array([0,5,9])
    fractions=np.array([0,19+3*k,15+3*k])[:,None,None]/60
    anchors=hourly_values.values
    np.testing.assert_allclose(expected,anchors[left]+fractions*(anchors[right]-anchors[left]),atol=1e-10,rtol=0)
    np.testing.assert_allclose(out[V],expected,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(out.baseline_linear_right_utc_anchor,d.time.values[[0,5,9]])
    np.testing.assert_array_equal(out.baseline_linear_left_utc_anchor,d.time.values[[0,4,8]])
    assert int(out.estimated_baseline_utc_query.sum())==2
    q2=q.copy()
    q2.loc[(q2.time==d.time.values[4])&(q2.longitude>109.2),"value"]+=1.54
    switched,_=execute(ctx(d,q2,g),*n)
    delta=np.max(abs(switched[V].values-out[V].values),axis=(1,2))
    assert delta[1]>.2 and delta[0]==delta[2]==0.
    moved=list(pending);moved[1]=str(d.time.values[4]+np.timedelta64(39,"m"))
    other,_=execute(c,*graph(a,LIN,**{TARGETS:moved}))
    assert float(abs(other[V].values[1]-out[V].values[1]).max())>.015
    assert float(abs(d[V].interp(lat=g.lat,lon=g.lon,time=out.time)-out[V]).max())>1.
    reopen(out)
    print(json.dumps(dict(case=i,variant=k,A_only_K=float(delta[1]),true_station_UTC=len(d.time),
                          new_queries=2,other_queries_unchanged=True,readback=True)))

@pytest.mark.parametrize("i",OPS)
@pytest.mark.parametrize("wrong",["clock","sites","extrap","held"])
def test_hourly_refuses_wrong_clock_site_or_held(i,wrong):
    d,q,g=hourly(0);request=queries(d,0)
    if wrong=="clock":d.time.attrs["timezone"]="Asia/Shanghai"
    if wrong=="sites":q.loc[(q.time==d.time.values[4])&(q.station_id=="independent-3"),"longitude"]+=.021
    if wrong=="extrap":request=[str(d.time.values[-1]+np.timedelta64(1,"m"))]
    if wrong=="held":q.loc[q.time==d.time.values[4],"split"]="holdout"
    with pytest.raises(ValueError,match="(?i)station|site|UTC|bracketed|protected"):
        execute(ctx(d,q,g),*graph(OPS[i],LIN,**{TARGETS:request}))

def ordinary(d,q,g,p):
    return execute(ctx(d,q,g,prior_resources=p),*graph(st.ORDINARY,st.EXTREME,**route_opts(st.EXTREME)))

@pytest.mark.parametrize("k",[0,1])
def test_ordinary_actual_earlier_separate_fits_drive_extreme(k):
    d,q,g,p=daily(k,st.EXTREME)
    out,trace=ordinary(d,q,g,p)
    current=ctx(d,q,g)
    samples=st.run(current,platform_registry().get(st.ORDINARY),st.prepare(current,"temperature",long_tail=True)).data.dataset
    day=int(samples[V].values[:,0,0].argmax())
    for j in (1,day):
        q1=q.loc[q.time==d.time.values[j]].copy()
        check=platform_registry().get(st.ORDINARY).run(ctx(d.isel(time=j),q1,g)).data.dataset
        np.testing.assert_allclose(samples[V].values[j],check[V],atol=1e-12,rtol=0)
        assert check.time.values==d.time.values[j]
    proof=trace[-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    assert proof["actual_earlier_days"]==850 and proof["operations"]==[st.ORDINARY]
    assert proof["verified_independent_exact_target_measurements"] and not proof["used_acceptance_labels_for_fitting"]
    assert proof["application_unlabelled_distribution_used_for_adjustment"]
    q2=q.copy();q2.loc[(q2.time==d.time.values[day])&(q2.latitude<34.64),"value"]+=1.6
    switched,_=ordinary(d,q2,g,p)
    r=p["training_reference"].copy(deep=True);r[V].values[:,0,0]+=.46
    other,_=ordinary(d,q,g,{**p,"training_reference":r})
    dx=switched[V].values-out[V].values;dy=other[V].values-out[V].values
    assert np.max(abs(dx[day]))>.25 and np.max(abs(dy[:,0,0]))>.3
    np.testing.assert_allclose(dy[:,1:,:],0,rtol=0,atol=1e-10)
    np.testing.assert_allclose(dy[:,:,1:],0,rtol=0,atol=1e-10)
    assert float(abs(samples[V]-out[V]).max())>.2
    reopen(out)
    print(json.dumps(dict(case="11-074",variant=k,A_only_K=float(np.max(abs(dx[day]))),
             B_earlier_K=float(np.max(abs(dy))),app_days=len(d.time),earlier_days=850,verified_independent_centres=9,readback=True)))

@pytest.mark.parametrize("fault,why",[("held","split=train"),("site","coordinates"),("same","distinct identities"),
                                       ("wrong_time","matched exact UTC"),("thin_tail","Too few separated hot")])
def test_ordinary_refuses_bad_prior_or_wrong_historical_tail(fault,why):
    d,q,g,p=daily(0,st.EXTREME)
    r=p["training_reference"];opts=route_opts(st.EXTREME)
    if fault=="held":r.attrs["split"]="holdout"
    if fault=="site":p["training_reference"]=r.assign_coords(lat=r.lat+.006)
    if fault=="same":r.attrs["source_id"]=q.attrs["source_id"]
    if fault=="wrong_time":
        p["training_reference"]=r.assign_coords(time=r.time+np.timedelta64(1,"h"))
        p["training_reference"].time.attrs.update(timezone="UTC",time_basis="UTC")
    if fault=="thin_tail":opts["cluster_thresh"]="340 K"
    with pytest.raises(ValueError,match=why):
        execute(ctx(d,q,g,prior_resources=p),*graph(st.ORDINARY,st.EXTREME,**opts))

def universal(d,q,g,r,site):
    c=ctx(d,q,g,prior_resources={"training_reference":r},allow_training=True,verified_station_target=site)
    return execute(c,op("A",UNIVERSAL),op("station",ca.BRIDGE,"A",series_kind="hourly"),op("B",ca.B,"station"))

@pytest.mark.parametrize("k",[0,1])
def test_calendar_new_values_are_not_from_current_universal(k):
    d,q,g,r,site,holes=actual(k)
    base,trace=universal(d,q,g,r,site)
    a=next(t for t in trace if t["operation"]==UNIVERSAL)["outputs"]["field"]["metadata"]["report"]
    assert a["backend"]=="PyKrige" and a["each_epoch_fitted_actual_variogram"]
    assert a[ca.RECEIPT]==[str(x) for x in d.time.values[holes]]
    standalone=platform_registry().get(UNIVERSAL).run(ctx(d.isel(time=14),q.loc[q.time==d.time.values[14]].copy(),g)).data.dataset
    assert base[V].values[14]==pytest.approx(float(standalone[V].sel(lat=site["lat"],lon=site["lon"])),abs=1e-10)
    q2=q.copy();q2.loc[q2.time==d.time.values[14],"value"]+=1.22
    z,_=universal(d,q2,g,r,site)
    u=z[V].values-base[V].values
    assert u[14]==pytest.approx(1.22) and np.max(abs(u[holes]))==0.
    r2=r.copy(deep=True);r2[V].values[:]+=.35
    other,_=universal(d,q,g,r2,site)
    dy=(other[V]-base[V]).values
    np.testing.assert_allclose(dy[holes],.35,atol=1e-10,rtol=0)
    assert np.count_nonzero(abs(dy)>1e-10)==2 and np.isfinite(base[V]).all()
    reopen(base)
    print(json.dumps(dict(case="11-069",variant=k,A_changed_retained_K=float(u[14]),
                    A_effect_on_new_B_K=float(np.max(abs(u[holes]))),earlier_B_K=float(np.max(abs(dy))),
                    prior_hours=len(r.time),application_hours=len(d.time),estimated_new_hours=2,readback=True)))

@pytest.mark.parametrize("kind",["held","same","site","late"])
def test_universal_calendar_rejects_invalid_earlier_reference(kind):
    d,q,g,r,site,_=actual(0)
    if kind=="held":r.attrs["split"]="holdout"
    if kind=="same":r.attrs["source_id"]=q.attrs["source_id"]
    if kind=="site":site={**site,"lat":site["lat"]+.01}
    if kind=="late":
        r=r.assign_coords(time=r.time+np.timedelta64(444,"D"));r.time.attrs.update(timezone="UTC",time_basis="UTC")
    with pytest.raises(ValueError,match="(?i)independent|earlier|same|target|hold|train|protected"):
        universal(d,q,g,r,site)

@pytest.mark.parametrize("i",OPS)
def test_auto_hourly_desktop(tmp_path,i):
    d,q,g=hourly(1);p=queries(d,1);a=OPS[i]
    target,_=execute(ctx(d,q,g),*graph(a,LIN,**{TARGETS:p}))
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g),graph(a,LIN,**{TARGETS:p}),unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations"}
    check_result(scan,row,V,target,i)

def test_ordinary_extreme_desktop_fixed_independent_lock(tmp_path):
    d,q,g,p=daily(1,st.EXTREME,app_days=796)
    target,_=ordinary(d,q,g,p)
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g,earlier=p),
                         graph(st.ORDINARY,st.EXTREME,**route_opts(st.EXTREME)),unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations",st.EARLIER,"training_reference","historical_simulation"}
    check_result(scan,row,V,target,"11-074",minimum=365)

def test_auto_universal_calendar_desktop_inserts_survey_bridge(tmp_path):
    d,q,g,r,site,_=actual(1);target,_=universal(d,q,g,r,site)
    files=shapes(tmp_path,d,q,g);files["earlier-measured-site.nc"]=(r,V)
    scan,row=scan_graph(tmp_path,files,graph(UNIVERSAL,ca.B),unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations","training_reference"}
    assert [n["algorithm"] for n in row["graph"]["nodes"]]==[UNIVERSAL,ca.BRIDGE,ca.B]
    check_result(scan,row,V,target,"11-069")
