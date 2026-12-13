"""Complete exact C6 station routes, controls and guarded rereads."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_spatial_affine import case as spatial_fixture,V as T,AFFINE
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop
from test_remediation50_cycle005_series import dry_prior,trace,old_fit
from test_workflow_monthly_station_replay import rain,VAR


OPS={"06-035":"spatial.median_filter","06-060":"spatial.regrid.bilinear","06-075":"spatial.nearest"}
RANGE="constraint.declared_range_projection"
MONTHLY="bias.prior_series_monthly_ratio"
RATIO="bias.prior_series_ratio"
PRIOR="bias.prior_series_affine"
FALLBACK="fusion.series_missing_fallback"
WEIGHTED="fusion.primary_weighted_mean"
SELECT="bridge.select_time"

def emit(i,**p): print("REM50C6 "+json.dumps(dict(original_id=i,**p),sort_keys=True))
def nodes(a,b): return graph(a,b)
def named(c,obs): return replace(c,parameters={**c.parameters,"calibration_observations":obs})
def pair(d):return (wrap(d),)

def single(i,alt):
    from scipy.ndimage import median_filter
    c,d,g,obs,_=spatial_fixture("latest native original",alt=alt)
    A=OPS[i]
    d.attrs["source_id"]+=" alternate" if alt else " base"
    if A=="spatial.median_filter":
        d[T].values[3,3]+=6.2
        g=xr.Dataset(coords=dict(lat=d.lat,lon=d.lon),attrs=g.attrs)
        c=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                  parameters={**c.parameters,"target_grid":g})
        expected=median_filter(d[T],size=3,mode="reflect")
    else:
        expected=d[T].interp(lat=g.lat,lon=g.lon,method="nearest" if A=="spatial.nearest" else "linear").values
    return c,d,g,obs,("a",A,["source:0"],{}),("b",AFFINE,["a"],{}),expected

@pytest.mark.parametrize("i",OPS)
@pytest.mark.parametrize("alt",[False,True])
def test_native_spatial_real_values_role_utc_on_registered_and_desktop(tmp_path,i,alt):
    c,d,g,obs,a,b,expected=single(i,alt)
    part=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(part[T],expected,rtol=0,atol=1e-10)
    if i=="06-035": assert float(abs(part[T]-d[T]).max())>4.
    p=run(c,nodes(a,b)); prod=p.data.dataset; report=trace(p)
    assert report["verified_station_affine_utc"]==str(d.time.values) and not report["reference_used"]
    np.testing.assert_allclose(prod[T],report["slope"]*part[T]+report["intercept"],rtol=0,atol=1e-10)
    changed=d.copy(deep=True);changed[T].values[:3,:3]+=.74
    a_move=float(abs(run(replace(c,sources=pair(changed)),nodes(a,b)).data.dataset[T]-prod[T]).max())
    assert a_move>.04
    m=obs.copy(deep=True);m["value"]+=.51
    np.testing.assert_allclose(run(named(c,m),nodes(a,b)).data.dataset[T]-prod[T],.51,atol=1e-9,rtol=0)
    bad=obs.copy(deep=True);bad["time"]=[(pd.Timestamp(t)+pd.Timedelta(minutes=13)).isoformat() for t in obs.time]
    with pytest.raises(ValueError,match="(?i)time|utc"):run(named(c,bad),nodes(a,b))
    frozen=read_artifact(prod,T)
    np.testing.assert_array_equal(frozen[T],prod[T]); assert frozen.time.values==d.time.values
    emit(i,alt=alt,entry="registered",Only_A_K=a_move,B_only_K=.51,UTC=str(d.time.values),NetCDF=True)
    st=table_dataset(obs,crs="EPSG:4326").assign_attrs(obs.attrs)
    st.attrs.update(ecodata_resource_role="calibration_observations",ecodata_resource_for=d.attrs["source_id"],
                    ecodata_resource_variable=T,ecodata_resource_provenance="measured",split="train")
    geo=g.assign(geometry=(("lat","lon"),np.zeros((len(g.lat),len(g.lon))),dict(units="1")))
    files=[("a-original-model.nc",d,T),("b-raw-stations.nc",st,"value"),("g-target.nc",geo,"geometry")]
    x=(a[0],a[1],[files[0][0]],{})
    sc,row=station_desktop(tmp_path/"native",files,x,b,explicit={"target_grid":files[2][0]},selected=[files[0][0],files[2][0]])
    q,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(q[T],prod[T],rtol=0,atol=1e-10)
    assert rep["output_read_back"] and q.time.values==d.time.values
    emit(i,alt=alt,entry="ordinary_desktop",UTC=str(d.time.values),NetCDF=True)
    wrong=obs.copy(deep=True);wrong.attrs["source_id"]=d.attrs["source_id"].upper()
    with pytest.raises(ValueError,match="(?i)distinct|independent"):run(named(c,wrong),nodes(a,b))

def rainprior(c,old,obs):
    return replace(c,parameters={**c.parameters,"prior_resources":{"historical_simulation":old,"training_reference":obs}})

@pytest.mark.parametrize("alt",[False,True])
def test_declared_range_actually_replayed_for_each_retained_month(tmp_path,alt):
    c,d,h,m,held=dry_prior(alt,RANGE)
    # Keep positive gauge; make the month's true ratio differ across the year.
    m[VAR].values[:,0,0]*=.87+.013*m.time.dt.month.values
    # Keep a legal output below the range, even in the month with one upper clip.
    m[VAR].values[:]*=.70
    a=("a",RANGE,["source:0"],{"target_valid_range":[0.,60.]})
    b=("b",MONTHLY,["a"],{})
    rawout=run(c,graph(a)).data.dataset
    old_a=run(replace(c,sources=pair(h)),graph(a)).data.dataset
    expected=np.array([float(m[VAR].sel(time=m.time.dt.month==k).sum()/old_a[VAR].sel(time=h.time.dt.month==k).sum()) for k in range(1,13)])
    scored=run(c,nodes(a,b));out=scored.data.dataset
    np.testing.assert_allclose(out[VAR].values[:,0,0],rawout[VAR].values[:,0,0]*expected[d.time.dt.month.values-1],rtol=0,atol=1e-10)
    np.testing.assert_allclose(trace(scored)["global_monthly_ratios"],expected,atol=1e-10,rtol=0)
    assert scored.report["resource_preparation"]["prior_graph_replay"]["training_records"]==len(h.time)
    changed=d.copy(deep=True);changed[VAR].values[4,0,0]=.95
    first_only=float(abs(run(replace(c,sources=pair(changed)),nodes(a,b)).data.dataset[VAR]-out[VAR]).max())
    assert first_only>.3
    m2=m.copy(deep=True);m2[VAR].values[:]*=1.05
    b2=run(rainprior(c,h,m2),nodes(a,b)).data.dataset
    np.testing.assert_allclose(b2[VAR],out[VAR]*1.05,rtol=0,atol=1e-10)
    wrong=m.copy(deep=True);wrong.time_bounds.values[7]+=np.timedelta64(1,"h")
    invalid=m.copy(deep=True);invalid[VAR].values[:]*=5.
    for hh,mm,why in [(h,held,"hold|protected|train"),(h,m.assign_attrs(source_id=h.attrs["source_id"].upper()),"independent"),
        (h,wrong,"interval|time|bounds"),(h,invalid,"range"),(h.isel(time=slice(7,None)),m.isel(time=slice(7,None)),"complete earlier UTC calendar")]:
        with pytest.raises(ValueError,match="(?i)"+why):run(rainprior(c,hh,mm),nodes(a,b))
    with pytest.raises(ValueError,match="(?i)same-prefix|replay"):
        state=old_fit(d,VAR,MONTHLY,alt=alt)
        run(replace(c,sources=pair(read_artifact(rawout,VAR)),parameters={"fitted_state":state}),
            graph(("b",MONTHLY,["source:0"],{})))
    saved=read_artifact(out,VAR)
    np.testing.assert_array_equal(saved.time_bounds,d.time_bounds);np.testing.assert_array_equal(saved[VAR],out[VAR])
    emit("06-059",alt=alt,entry="registered",earlier_UTC_days=len(h.time),A_only=first_only,B_only_factor=1.05,NetCDF=True)
    files=[("a-original.nc",d,VAR),("b-prior-model.nc",h,VAR),("c-independent-earlier-gauge.nc",m,VAR)]
    sc,row=station_desktop(tmp_path/"range",files,("a",RANGE,[files[0][0]],a[3]),b,selected=[files[0][0]])
    q,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(q[VAR],out[VAR],atol=1e-10,rtol=0)
    assert rep["output_read_back"] and rep["formal_acceptance"]["score"]["status"]=="not_scored"
    emit("06-059",alt=alt,entry="ordinary_desktop",locked=rep["formal_acceptance"]["lock"]["days"],NetCDF=True)

def selection_fixture(alt):
    c,d,h,m,held=dry_prior(alt,RANGE)
    for x in (d,h):
        vals=x[VAR].values
        vals[:]=5.5 + np.sin(np.arange(len(vals))[:,None,None]*.4+alt)*1.1
    m[VAR].values[:]=h[VAR].values*(1.12+.06*m.time.dt.month.values[:,None,None])
    for x in (h,m): x.attrs["ecodata_training_window_policy"]="independent_complete_earlier_utc_year"
    return rainprior(c,h,m),d,h,m,held

@pytest.mark.parametrize(("i","meth"),[("06-074",MONTHLY),("06-089",RATIO)])
@pytest.mark.parametrize("alt",[False,True])
def test_time_selector_coordinates_only_genuine_independent_prior_and_original_bounds(tmp_path,i,meth,alt):
    c,d,h,m,held=selection_fixture(alt)
    region=slice(1,81) if alt else slice(2,82)
    stamps=d.time.values[region]
    a=("a",SELECT,["source:0"],{"timestamps":[pd.Timestamp(v).isoformat() for v in stamps]}); b=("b",meth,["a"],{})
    actual=run(c,nodes(a,b));q=actual.data.dataset
    rule=trace(actual)["verified_native_selected_ratio"]
    assert rule["geometry_and_coverage_only"] and not rule["used_application_values_for_fitting"]
    assert rule["earlier_UTC_days"]==len(h.time) and rule["selected_dates"]==80
    np.testing.assert_array_equal(q.time,stamps)
    np.testing.assert_array_equal(q.time_bounds,d.time_bounds[region])
    orig=d.isel(time=region)
    if meth==MONTHLY:
        factors=np.array([float(m[VAR].where(m.time.dt.month==k).sum()/h[VAR].where(h.time.dt.month==k).sum()) for k in range(1,13)])
        ratio=factors[q.time.dt.month.values-1,None,None]
    else:
        ratio=float(m[VAR].sum()/h[VAR].sum())
    np.testing.assert_allclose(q[VAR],ratio*orig[VAR],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(run(c,graph(a)).data.dataset[VAR],orig[VAR])
    edited=d.copy(deep=True);edited[VAR].values[0]+=.5
    np.testing.assert_array_equal(run(replace(c,sources=pair(edited)),nodes(a,b)).data.dataset[VAR],q[VAR])
    edited[VAR].values[18]+=.38
    changed=run(replace(c,sources=pair(edited)),nodes(a,b)).data.dataset
    np.testing.assert_array_equal(np.flatnonzero(np.abs(changed[VAR].values-q[VAR].values).ravel()>1.e-9),
                                  [18-(1 if alt else 2)])
    other=m.copy(deep=True);other[VAR].values[:]*=1.07
    np.testing.assert_allclose(run(rainprior(c,h,other),nodes(a,b)).data.dataset[VAR],
                               1.07*q[VAR],rtol=0,atol=1e-9)
    for xx,yy,why in ((h,held,"hold|train"),(h,m.assign_attrs(ecodata_training_window_policy="post trial"),"declared"),
            (h.isel(time=slice(1,None)),m.isel(time=slice(1,None)),"complete earlier UTC calendar")):
        with pytest.raises(ValueError,match="(?i)"+why): run(rainprior(c,xx,yy),nodes(a,b))
    out=read_artifact(q,VAR);np.testing.assert_array_equal(out.time_bounds,q.time_bounds)
    emit(i,alt=alt,entry="registered",A="exact unchanged native UTC coverage only",earlier_UTC_days=len(h.time),
         A_excluded_effect=0.,B_only_factor=1.07,NetCDF=True)
    files=[("a-original.nc",d,VAR),("b-prior.nc",h,VAR),("c-earlier-gauge.nc",m,VAR)]
    x=(a[0],a[1],[files[0][0]],a[3])
    sc,row=station_desktop(tmp_path/"selector",files,x,b,selected=[files[0][0]])
    o,r=reopen_desktop(sc,row)
    np.testing.assert_allclose(o[VAR],q[VAR],rtol=0,atol=1.e-9)
    assert r["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)

PEER="historical_secondary_station_simulation"

def two_models(i,alt):
    c,x,h,m,held=selection_fixture(alt)
    op=WEIGHTED if i=="06-054" else FALLBACK
    idx=int(alt)
    y=x.copy(deep=True).assign_attrs(source_id="distinct co-located secondary model")
    y[VAR].values[:]=.83*x[VAR].values + .67 + .38*np.sin(np.arange(len(x.time))[:,None,None]*.71)
    j=h.copy(deep=True).assign_attrs(source_id=y.attrs["source_id"],ecodata_resource_for=y.attrs["source_id"],
                    ecodata_resource_role=PEER if not idx or op==WEIGHTED else "historical_simulation")
    j[VAR].values[:]=.75*h[VAR].values+1.47+.42*np.cos(np.arange(len(h.time))[:,None,None]*.8)
    opts={"primary_index":idx}
    if op==WEIGHTED:
        opts["primary_share"]=.69 if alt else .73
        ww=opts["primary_share"] if idx==0 else 1.-opts["primary_share"]
        raw_prior=ww*h[VAR].values+(1.-ww)*j[VAR].values
    else:
        primary,other=(h,j) if not idx else (j,h)
        primary[VAR].values[[8,19,122,184,223,275],0,0]=np.nan
        cur=(x,y)[idx]
        cur[VAR].values[[5,16,30,48,64],0,0]=np.nan
        if idx:
            h.attrs["ecodata_resource_role"]=PEER
            m.attrs["ecodata_resource_for"]=y.attrs["source_id"]
        raw_prior=np.where(np.isfinite(primary[VAR]),primary[VAR],other[VAR])
    m[VAR].values[:]=(1.09+.04*alt)*raw_prior + .31+.06*alt
    earlier=(h,j) if op==WEIGHTED or idx==0 else (j,h)
    parameters={**c.parameters,"prior_resources":dict(historical_simulation=earlier[0],training_reference=m,**{PEER:earlier[1]})}
    c=replace(c,sources=(wrap(x),wrap(y)),parameters=parameters)
    return c,x,y,earlier,m,held,("a",op,["source:0","source:1"],opts),("b",PRIOR,["a"],{})

@pytest.mark.parametrize("i",["06-054","07-009"])
@pytest.mark.parametrize("alt",[False,True])
def test_two_original_models_actual_earlier_replay_never_rewrites_measured_fallback(tmp_path,i,alt):
    c,x,y,earlier,m,held,a,b=two_models(i,alt)
    A=run(c,graph(a)).data.dataset
    r=run(c,nodes(a,b));out=r.data.dataset
    p=trace(r)["verified_actual_two_model_station_affine"]
    assert p["earlier_UTC_pairs"]==len(m.time) and not p["used_application_values_for_fitting"]
    np.testing.assert_allclose(out[VAR],(1.09+.04*alt)*A[VAR]+.31+.06*alt,rtol=0,atol=1e-10)
    j=a[3]["primary_index"]; idx=5
    dyn=[x.copy(deep=True),y.copy(deep=True)]
    dyn[1-j][VAR].values[idx]+=1.23
    out_a=run(replace(c,sources=tuple(wrap(d) for d in dyn)),nodes(a,b)).data.dataset
    da=float(abs(out_a[VAR]-out[VAR]).max());assert da>.21
    obs=m.copy(deep=True);obs[VAR].values[:]+=.42
    def hist(t):
        return replace(c,parameters={**c.parameters,"prior_resources":dict(historical_simulation=earlier[0],
                   training_reference=t,**{PEER:earlier[1]})})
    np.testing.assert_allclose(run(hist(obs),nodes(a,b)).data.dataset[VAR]-out[VAR],.42,rtol=0,atol=1e-9)
    w=m.copy(deep=True);w.time_bounds.values[9]+=np.timedelta64(1,"h")
    for bad,reason in [(held,"protected|train"),(m.assign_attrs(source_id=y.attrs["source_id"].upper()),"independent"),
                       (w,"interval|UTC|bounds")]:
        with pytest.raises(ValueError,match="(?i)"+reason):run(hist(bad),nodes(a,b))
    if i=="07-009":
        mask="two_model_station_affine_fallback_mask"
        assert p["earlier_fills"]==6 and p["application_fills"]==5
        np.testing.assert_array_equal(np.flatnonzero(out[mask]),[5,16,30,48,64])
        change=[x.copy(deep=True),y.copy(deep=True)]
        donor=change[1-j]; donor.attrs["source_role"]="measured"
        with pytest.raises(ValueError,match="(?i)modeled|independent"):
            run(replace(c,sources=tuple(wrap(d) for d in change)),nodes(a,b))
    saved=read_artifact(out,VAR)
    np.testing.assert_array_equal(saved.time_bounds,x.time_bounds);np.testing.assert_array_equal(saved[VAR],out[VAR])
    assert saved.attrs["source_role"]=="model_estimate"
    emit(i,alt=alt,entry="registered",A_only=da,B_only=.42,earlier_UTC=len(m.time),NetCDF=True)
    files=[("a-live-one.nc",x,VAR),("b-live-two.nc",y,VAR),
           ("c-older-primary.nc",earlier[0],VAR),("d-older-secondary.nc",earlier[1],VAR),("e-older-gauge.nc",m,VAR)]
    sc,row=station_desktop(tmp_path/"pair",files,("a",a[1],[files[0][0],files[1][0]],a[3]),b,
                            selected=[files[0][0],files[1][0]])
    result,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(result[VAR],out[VAR],rtol=0,atol=1.e-9)
    assert rep["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)

def affine_backup_fixture(alt):
    c,x,h,obs,held=selection_fixture(alt)
    obs[VAR].values[:]=(1.12+.04*alt)*h[VAR].values+.53+.08*alt
    current=x.copy(deep=True).assign_attrs(source_id="independent actual current gauge",source_role="measured",
        ecodata_resource_provenance="measured",ecodata_resource_role="observations",
        ecodata_resource_for=x.attrs["source_id"],ecodata_resource_variable=VAR,split="application")
    current[VAR].values[:]+= .45+.26*np.cos(np.arange(len(x.time))[:,None,None]*.41)
    x[VAR].values[[4,25,43,76],0,0]=np.nan
    current[VAR].values[11,0,0]=np.nan
    c=replace(rainprior(c,h,obs),sources=(wrap(x),wrap(current)))
    a=("a",PRIOR,["source:0"],{}); b=("b",FALLBACK,["a","source:1"],{"primary_index":0})
    return c,x,h,obs,current,a,b

@pytest.mark.parametrize("alt",[False,True])
def test_affine_fallback_fills_only_original_gaps_without_rewriting_direct_gauge(tmp_path,alt):
    c,x,h,obs,current,a,b=affine_backup_fixture(alt)
    q=run(c,nodes(a,b));out=q.data.dataset
    p=trace(q)
    mask=VAR+"__fallback_observed"
    assert p["verified_prior_affine_independent_measured_backup"]
    assert p["filled"]==4 and p["retained_values_unchanged"]
    np.testing.assert_array_equal(np.flatnonzero(out[mask]),[4,25,43,76])
    finite=np.isfinite(x[VAR].values)
    np.testing.assert_allclose(out[VAR].values[finite],((1.12+.04*alt)*x[VAR]+.53+.08*alt).values[finite],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out[VAR].values[out[mask].values.astype(bool)],
                                  current[VAR].values[out[mask].values.astype(bool)])
    assert np.isfinite(out[VAR]).all()
    incomplete=current.copy(deep=True);incomplete[VAR].values[43,0,0]=np.nan
    control=run(replace(c,sources=(wrap(x),wrap(incomplete))),nodes(a,b)).data.dataset
    assert np.isnan(control[VAR].values[43]).all() and control[mask].values[43,0,0]==0
    xm=x.copy(deep=True);xm[VAR].values[6,0,0]+=.7
    af=run(replace(c,sources=(wrap(xm),wrap(current))),nodes(a,b)).data.dataset
    df=(af[VAR]-out[VAR]).values[:,0,0]
    assert df[6]==pytest.approx(.7*(1.12+.04*alt))
    np.testing.assert_array_equal(np.flatnonzero(abs(df)>1.e-10),[6])
    cm=current.copy(deep=True);cm[VAR].values[4,0,0]+=.86;cm[VAR].values[6,0,0]+=.80
    bf=run(replace(c,sources=(wrap(x),wrap(cm))),nodes(a,b)).data.dataset
    db=(bf[VAR]-out[VAR]).values[:,0,0]
    assert db[4]==pytest.approx(.86)
    np.testing.assert_array_equal(np.flatnonzero(abs(db)>1.e-10),[4])
    g=obs.copy(deep=True);g[VAR].values[:]+=.33
    qg=run(rainprior(c,h,g),nodes(a,b)).data.dataset
    np.testing.assert_allclose((qg[VAR]-out[VAR]).values[finite],.33,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(qg[VAR].values[out[mask].values.astype(bool)],out[VAR].values[out[mask].values.astype(bool)])
    z=current.copy(deep=True);z.time_bounds.values[9,1]+=np.timedelta64(1,"h")
    for bad,reason in [(z,"utc|bounds|interval"),(current.assign_attrs(split="holdout"),"hold|protect|held"),
            (current.assign_attrs(station_id="other station"),"site|station|entity"),
            (current.assign_attrs(source_id=x.attrs["source_id"].upper()),"distinct|independent")]:
        with pytest.raises(ValueError,match="(?i)"+reason):run(replace(c,sources=(wrap(x),wrap(bad))),nodes(a,b))
    frozen=read_artifact(out,VAR)
    np.testing.assert_array_equal(frozen[mask],out[mask]);np.testing.assert_array_equal(frozen.time_bounds,x.time_bounds)
    assert frozen.attrs["source_role"]=="mixed_observation_and_model_estimate"
    emit("06-063",alt=alt,entry="registered",A_only_retained=float(df[6]),B_only_missing=float(db[4]),
         A_has_no_numeric_effect_on_Bs_independent_backup_days=True,actual_complete_fills=4,no_invented_values_if_unpaired=True,NetCDF=True)
    files=[("a-live-model.nc",x,VAR),("b-current-independent-gauge.nc",current,VAR),
           ("c-older-model.nc",h,VAR),("d-older-independent-gauge.nc",obs,VAR)]
    sc,row=station_desktop(tmp_path/"affine_then_measured",files,
        ("a",PRIOR,[files[0][0]],{}),("b",FALLBACK,["a"],{"primary_index":0}),selected=[files[0][0]])
    prod,rep=reopen_desktop(sc,row)
    np.testing.assert_allclose(prod[VAR],out[VAR],rtol=0,atol=1.e-9)
    np.testing.assert_array_equal(prod[mask],out[mask])
    assert rep["output_read_back"]
    emit("06-063",alt=alt,entry="ordinary_desktop",NetCDF=True)

@pytest.mark.parametrize("method",[RATIO,MONTHLY])
@pytest.mark.parametrize("alt",[False,True])
def test_registered_exact_single_day_keeps_actual_interval_and_never_infers_an_absent_date(method,alt):
    c,d,h,m,_=selection_fixture(alt)
    native=d.time.values[14]
    a=("a",SELECT,["source:0"],{"timestamps":[pd.Timestamp(native).isoformat()]})
    b=("b",method,["a"],{})
    o=run(c,nodes(a,b)).data.dataset
    assert o[VAR].dims==("time","lat","lon")
    np.testing.assert_array_equal(o.time.values,[native])
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds[14:15])
    with pytest.raises(ValueError,match="(?i)actual|match|timestamp|no exact"):
        run(c,nodes((*a[:3],{"timestamps":[pd.Timestamp(native+np.timedelta64(1,"h")).isoformat()]}),b))

@pytest.mark.parametrize("i",["06-054","07-009"])
def test_reopened_two_original_model_output_cannot_reuse_a_single_model_old_fit(i):
    c,x,y,history,obs,_held,a,b=two_models(i,False)
    prod=read_artifact(run(c,graph(a)).data.dataset,VAR)
    stale=old_fit(prod,VAR,PRIOR)
    override={"fitted_state":stale,"_verified_actual_two_model_station_affine":{
        "operation":a[1]},"two_model_station_affine_receipt":{"operation":a[1]}}
    with pytest.raises(ValueError,match="(?i)already calibrated|actual earlier replay|cannot adjust"):
        run(replace(c,sources=pair(prod),parameters=override),graph(("b",PRIOR,["source:0"],{})))
