"""Real station forecasts and exact physical UTC means, plus ordinary Desktop."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RectBivariateSpline

from ecodata.algorithms import native_cubic_intervals as cubic
from ecodata.algorithms import native_metpy_daily as st
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
from ecodata.core.schemas import EcoDataBundle
from test_batch024_prior_exact_spatial import backend_report
from test_batch021_history_output_directions import run,netcdf
from test_raster_pchip_scoped_interval import hour,ctx as cubic_context,VAR
from test_remediation009_train_desktop import scan_graph,shapes
from test_remediation009_train_metpy import V,ctx,execute,graph,rerun_each,reopen
from test_remediation010_train_desktop import check_result
from test_remediation010_train_stations import daily,hourly

N="baseline.temporal_nearest"


def queries(d,k):
    native=d.time.values
    return [native[1],native[4]+np.timedelta64(17+k*4,"m"),native[6]+np.timedelta64(39+k*3,"m")]


@pytest.mark.parametrize("k",[0,1])
def test_station_linear_then_actual_nearest_k(k):
    d,q,g=hourly(k)
    c=ctx(d,q,g);want=queries(d,k)
    n=graph(st.LINEAR,N,**{TARGETS:list(map(str,want))})
    output,_=execute(c,*n)
    a=rerun_each(c,st.LINEAR)
    ids=[1,4,7]
    np.testing.assert_array_equal(output[V],a.values[ids])
    np.testing.assert_array_equal(output.baseline_nearest_anchor_time,d.time.values[ids])
    assert not np.array_equal(output[V],d[V].interp(lat=g.lat,lon=g.lon).values[ids])
    q2=q.copy();q2.loc[(q2.time==d.time.values[4])&(q2.longitude>109.2),"value"]+=1.66
    another,_=execute(ctx(d,q2,g),*n)
    dq=np.max(abs(another[V].values-output[V].values),axis=(1,2))
    assert dq[1]>.25 and dq[0]==dq[2]==0
    changed=list(want);changed[1]=d.time.values[2]+np.timedelta64(11,"m")
    tgt,_=execute(c,*graph(st.LINEAR,N,**{TARGETS:list(map(str,changed))}))
    assert tgt.baseline_nearest_anchor_time.values[1]==d.time.values[2]
    np.testing.assert_array_equal(tgt[V].values[1],a.values[2])
    assert float(abs(tgt[V]-output[V].assign_coords(time=tgt.time)).max())>.15
    reopen(output)
    print(json.dumps(dict(case="11-026",variant=k,A_only_K=float(dq[1]),other_queries_unchanged=True,
                          anchors=len(d.time),new_utc_queries=2,readback=True)))


@pytest.mark.parametrize("kind,why",[("tie","equal-distance"),("outside","bracketed"),("wrong_location","same fixed")])
def test_nearest_does_not_guess_time_or_station(kind,why):
    d,q,g=hourly(0)
    t=d.time.values
    if kind=="tie": want=t[4]+np.timedelta64(30,"m")
    elif kind=="outside":want=t[-1]+np.timedelta64(1,"m")
    else:
        want=t[4]+np.timedelta64(20,"m")
        q.loc[(q.time==t[4])&(q.station_id=="independent-3"),"longitude"]+=.015
    with pytest.raises(ValueError,match=why):
        execute(ctx(d,q,g),*graph(st.LINEAR,N,**{TARGETS:[str(want)]}))


@pytest.mark.parametrize("k",[0,1])
def test_ordinary_actual_earlier_fits_to_official_scaling(k):
    d,q,g,p=daily(k,st.SCALING)
    c=ctx(d,q,g,prior_resources=p)
    n=graph(st.ORDINARY,st.SCALING)
    f,trace=execute(c,*n)
    proof=trace[-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    assert proof["operations"]==[st.ORDINARY] and proof["used_acceptance_labels_for_fitting"] is False
    ar=rerun_each(c,st.ORDINARY)
    old=rerun_each(ctx(p["historical_simulation"],p[st.EARLIER],g),st.ORDINARY)
    target=p["training_reference"][V]
    np.testing.assert_allclose(f[V],ar+(target-old).mean("time"),rtol=0,atol=1e-9)
    assert float(abs(f[V]-ar).max())>.15
    q2=q.copy()
    q2.loc[(q2.time==d.time.values[6])&(q2.latitude<34.64),"value"]+=1.75
    z,_=execute(ctx(d,q2,g,prior_resources=p),*n)
    r=p["training_reference"].copy(deep=True);r[V].values[:,0,0]+=.57
    other,_=execute(ctx(d,q,g,prior_resources={**p,"training_reference":r}),*n)
    a=z[V].values-f[V].values
    b=other[V].values-f[V].values
    assert np.max(abs(a[6]))>.2 and np.max(abs(np.delete(a,6,axis=0)))<1e-10
    np.testing.assert_allclose(b[:,0,0],.57,atol=1e-9,rtol=0)
    np.testing.assert_allclose(b[:,1:,:],0.,atol=1e-9,rtol=0)
    np.testing.assert_allclose(b[:,:,1:],0.,atol=1e-9,rtol=0)
    reopen(f)
    print(json.dumps(dict(case="11-044",variant=k,A_only_K=float(np.max(abs(a))),
                          earlier_B_K=float(np.max(abs(b))),readback=True,
                          earlier=p["historical_simulation"].time.size,app=len(d.time),stations=len(g.lat)*len(g.lon))))


@pytest.mark.parametrize("wrong,why",[("hold","split=train"),("earlier_site","same measured station IDs"),
                                      ("phase","matched exact UTC"),("fit_off","earlier network")])
def test_ordinary_refuses_wrong_prior_support(wrong,why):
    d,q,g,p=daily(0,st.SCALING)
    opts={}
    if wrong=="hold":p["training_reference"].attrs["split"]="holdout"
    if wrong=="earlier_site":p[st.EARLIER].loc[p[st.EARLIER].station_id=="independent-3","longitude"]+=.02
    if wrong=="phase":
        r=p["training_reference"]
        p["training_reference"]=r.assign_coords(time=r.time+np.timedelta64(1,"h"))
        p["training_reference"].time.attrs.update(timezone="UTC",time_basis="UTC")
    if wrong=="fit_off":opts["replay_training_prefix"]=False
    with pytest.raises(ValueError,match=why):
        execute(ctx(d,q,g,prior_resources=p),*graph(st.ORDINARY,st.SCALING,**opts))


def fields(k,n=None):
    width=2+k
    d=hour(n or width*6).assign_attrs(source_id="original synthetic weather model"+str(k))
    # A different nonplanar spatial field, not representable by point select.
    y,x=np.meshgrid(d.lat,d.lon,indexing="ij")
    d[VAR].values+=1.42*np.sin(y*2.3)*np.cos(x*2.7)
    if k:
        d=d.assign_coords(time=d.time_bounds.values[:,1])
        d.time.attrs.update(timezone="UTC",bounds="time_bounds")
        d.time.encoding["units"]="hours since 2025-07-01"
    g=xr.Dataset(coords=dict(lat=[30.45+k*.06,31.13,31.65],lon=[110.29,110.91,111.48]),attrs={
        "crs":"EPSG:4326","source_id":"distinct actual target geometry","source_role":"target_geometry"})
    return d,g,width


def cubic_route(g,size):
    return dict(nodes=[dict(id="A",algorithm=cubic.A,parents=["source:0"],parameters={}),
                       dict(id="B",algorithm=cubic.B,parents=["A"],parameters={"target_time_frequency":f"{size}h"})],output="B")


def cubic_call(d,g,size):
    c=replace(cubic_context(d),target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={"target_grid":g})
    return run(c,cubic_route(g,size))


@pytest.mark.parametrize("k",[0,1])
def test_cubic_dated_fields_used_for_actual_overlap_means(k):
    d,g,n=fields(k)
    a=cubic_call(d,g,n)
    out=a.data.dataset
    frozen=backend_report(a,cubic.A)
    assert frozen["source_intervals"]==len(d.time)
    expected=np.stack([RectBivariateSpline(d.lat,d.lon,plane,s=0)(g.lat,g.lon) for plane in d[VAR].values])
    p=expected.reshape(-1,n,g.lat.size,g.lon.size).mean(1)
    # Independent single-frame numerical execution and alternate tensor spline
    # have different numerical approximation tolerances in the SciPy backend.
    # Verify the actual selected cubic frame then require an independently
    # calculated temporal mean of exactly these real frames, no interpolation
    # within the time axis by A.
    from ecodata.algorithms.platform_search import platform_registry
    base_ctx=replace(cubic_context(d),target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters={"target_grid":g})
    official=platform_registry().get(cubic.A)
    actual=[]
    for j in range(len(d.time)):
        one=d.isel(time=j).drop_vars("time_bounds")
        a=official.run(replace(base_ctx,sources=(EcoDataBundle(one),))).data.dataset
        actual.append(a[VAR].values)
    actual=np.asarray(actual).reshape(-1,n,g.lat.size,g.lon.size).mean(1)
    np.testing.assert_allclose(out[VAR],actual,rtol=0,atol=1e-11)
    # Secondary tensor-spline cross-check: not a product accuracy guarantee.
    assert np.max(abs(actual-p))<.012
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds.values.reshape(-1,n,2)[:,[0,-1],[0,1]])
    assert abs(out[VAR].isel(time=0)-d[VAR].isel(time=slice(0,n)).mean("time").interp(lat=g.lat,lon=g.lon)).max()>.005
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    d2=d.copy(deep=True);d2[VAR].values[1,2,2]+=3.2
    move=cubic_call(d2,g,n).data.dataset
    delta=move[VAR].values-out[VAR].values
    assert np.max(abs(delta[0]))>.1 and np.max(abs(delta[1:]))==0
    # B-only changes physical aggregation duration; no reused raw target data.
    other=cubic_call(d,g,n*2).data.dataset
    np.testing.assert_allclose(other[VAR],out[VAR].values.reshape(-1,2,g.lat.size,g.lon.size).mean(1))
    netcdf(out,VAR)
    print(json.dumps(dict(case="11-056",variant=k,A_only_K=float(np.max(abs(delta[0]))),
                          hours=len(d.time),complete_bins=len(out.time),readback=True)))


@pytest.mark.parametrize("wrong,why",[("unknown_duration","infer missing"),("outside","interior target"),
                                      ("held","not generated"),("partial","full aligned")])
def test_cubic_refuses_invented_bounds_or_support(wrong,why):
    d,g,n=fields(0)
    if wrong=="unknown_duration":d=d.drop_vars("time_bounds")
    if wrong=="outside":g=g.assign_coords(lat=[29.9,31.1,31.8])
    if wrong=="held":d.attrs["split"]="holdout"
    if wrong=="partial":d=d.isel(time=slice(1,None))
    with pytest.raises(ValueError,match=why):
        cubic_call(d,g,n)


def test_desktop_native_nearest(tmp_path):
    d,q,g=hourly(1)
    n=graph(st.LINEAR,N,**{TARGETS:list(map(str,queries(d,1)))})
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g),n,unit="K")
    assert {"target_grid","observations"}<=set(row["resource_bindings"])
    p,_=execute(ctx(d,q,g),*graph(st.LINEAR,N,**{TARGETS:list(map(str,queries(d,1)))}))
    check_result(scan,row,V,p,"11-026")


def test_desktop_ordinary_training(tmp_path):
    d,q,g,p=daily(1,st.SCALING)
    n=graph(st.ORDINARY,st.SCALING)
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g,earlier=p),n,unit="K")
    assert set(row["resource_bindings"])=={"target_grid","observations","training_reference","historical_simulation",st.EARLIER}
    out,_=execute(ctx(d,q,g,prior_resources=p),*graph(st.ORDINARY,st.SCALING))
    check_result(scan,row,V,out,"11-044",minimum=5)


def test_ordinary_desktop_cubic_temporal_never_relabels_hourly_bounds(tmp_path):
    d,g,n=fields(1)
    g=g.assign(geometry=(("lat","lon"),np.ones((g.lat.size,g.lon.size)),{"units":"1"})).assign_attrs(
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")
    original=g.drop_vars("geometry")
    files={"current.nc":(d,VAR),"target.nc":(g,"geometry")}
    scan,row=scan_graph(tmp_path,files,cubic_route(g,n)["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid"}
    check_result(scan,row,VAR,cubic_call(d,original,n).data.dataset,"11-056")
