"""C12 geographic roles: real PM2.5 residual versus station-only or 3D rejection."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms import native_clip_cressman as clip,native_metpy_daily as met
from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_measured_and_vertical_routing import real3d
from test_remediation009_train_metpy import V,ctx,execute,input_data,graph as mgraph,reopen
from test_remediation009_train_desktop import shapes,scan_graph
from test_remediation010_train_desktop import check_result
from test_remediation010_train_stations import daily
from test_remediation010_train_calendar import actual,call
from test_remediation012_train_epochs import universal

def clip_inputs(k):
    d,q,g=input_data(k,pm=True,n=8+k)
    t=pd.date_range("2025-06-11T01" if k else "2024-07-01T11",periods=len(d.time),freq="h")
    d=d.assign_coords(time=t);d.time.attrs.update(time_basis="UTC",timezone="UTC")
    d[V].attrs["physical_definition"]="actual instantaneous ambient PM2.5 mass concentration"
    q=q.loc[q.time==q.time.unique()[4]].copy()
    q.time=np.repeat(t.values[4],len(q));q.attrs["source_id"]="independent current surface PM2.5 monitors"
    d[V].values+=4.1
    d[V].values[4,1,1]=-.7;d[V].values[4,2,2]=-1.07;d[V].values[7,2,3]=-.21
    return d,q,g

def residual(d,q,g):
    c=ctx(d,None,g,**{RESOURCE:q,RESULT_TARGET:g})
    c=replace(c,model_constraints={**c.model_constraints,"nonnegative":True})
    return run(c,graph(("A",clip.A,["source:0"],{}),("B",clip.B,["A"],{})))

def platform_cressman(c):
    return platform_registry().get(clip.B).run(c).data.dataset

@pytest.mark.parametrize("k",[0,1])
def test_clipped_real_pm25_causes_actual_new_measured_residual(k):
    d,q,g=clip_inputs(k);result=residual(d,q,g);out=result.data.dataset
    proof=backend_report(result,clip.B)
    assert proof["verified_independent_measured_residual_parent"]==clip.A and proof["parent_numeric_values_used"] is True
    assert float(out[V].min())>=0 and proof["training_count"]==len(q)
    expected=d[V].isel(time=4).clip(min=0).interp(lat=g.lat,lon=g.lon)
    np.testing.assert_allclose(out.metpy_live_background,expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(out[V],out.metpy_live_background+out.metpy_measured_residual,atol=1e-10,rtol=0)
    assert out.time.values==d.time.values[4]
    replaced=d.copy(deep=True);replaced[V].values[4,2,2]=1.48
    effect=float(abs(residual(replaced,q,g).data.dataset[V]-out[V]).max());assert effect>.055
    onlyb=q.copy();onlyb.value+=.51
    dy=(residual(d,onlyb,g).data.dataset[V]-out[V])
    np.testing.assert_allclose(dy,.51,rtol=0,atol=1e-10)
    ctrl=d.copy(deep=True);ctrl[V].values[7,2,3]=4.9
    np.testing.assert_array_equal(residual(ctrl,q,g).data.dataset[V],out[V])
    assert float(abs(platform_cressman(ctx(d.isel(time=4),q,g))[V]-out[V]).max())>.15
    reopen(out)
    print(json.dumps(dict(case="12-005",variant=k,A_only_PM25=effect,B_independent_PM25=float(abs(dy).max()),
                          unused_UTC_unchanged=True,prior_is_model=True,valid_now_measured=len(q),readback=True)))

@pytest.mark.parametrize("wrong,why",[("single","surface|network|increasing|centres"),("time","actually clipped model epoch"),
      ("reused","independent"),("held","train|development|protected"),("negative_observed","real nonnegative")])
def test_clip_residual_requires_original_physical_source(wrong,why):
    d,q,g=clip_inputs(0)
    if wrong=="single":d=d.isel(lat=slice(0,1),lon=slice(0,1))
    if wrong=="time":q.time+=pd.Timedelta(minutes=9)
    if wrong=="reused":q.attrs["source_id"]=d.attrs["source_id"]
    if wrong=="held":q.loc[q.index[0],"split"]="holdout"
    if wrong=="negative_observed":q.loc[q.index[0],"value"]=-.30
    with pytest.raises(ValueError,match=why):residual(d,q,g)

def test_desktop_residual_real_model_and_independent_current_cohort(tmp_path):
    d,q,g=clip_inputs(1)
    scan,row=scan_graph(tmp_path,shapes(tmp_path,d,q,g),mgraph(clip.A,clip.B),unit="ug/m3")
    assert set(row["resource_bindings"])=={"observations","target_grid"}
    try:check_result(scan,row,V,residual(d,q,g).data.dataset,"12-005")
    except AssertionError:
        print("DESKTOP_CLIP_DIAGNOSTICS",repr(row.get("field_trials")))
        raise

def dynamic_inputs(k):
    d,stations,g,p=daily(k,met.DYNAMIC)
    nodes=mgraph(met.BARNES,met.DYNAMIC)
    base=execute(ctx(d,stations,g,prior_resources=p),*nodes)[0]
    subset=stations.time==d.time.values[6]
    raised=stations.copy();raised.loc[subset,"value"]+=1.33
    changed=execute(ctx(d,raised,g,prior_resources=p),*nodes)[0]
    fixed=stations.loc[subset].copy()
    fixed.station_id=[f"independent-current-test-sensor-{j}" for j in range(len(fixed))]
    fixed.latitude+=.005;fixed.longitude-=.006;fixed.value+=.42
    fixed.attrs["source_id"]="independent current Cressman field validation sensors"
    return base,changed,fixed,g

@pytest.mark.parametrize("k",[0,1])
def test_cressman_geometry_only_after_dynamic_with_a_true_independent_b_input(k):
    prev,changed,q,g=dynamic_inputs(k);a=prev.isel(time=6);b=changed.isel(time=6)
    np.testing.assert_array_equal(a.time,b.time)
    before=platform_cressman(ctx(a,q,g));after=platform_cressman(ctx(b,q,g))
    assert float(abs(a[V]-b[V]).max())>.7
    np.testing.assert_array_equal(before[V],after[V])
    q2=q.copy();q2.value+=.34
    switched=platform_cressman(ctx(a,q2,g))
    np.testing.assert_allclose(switched[V]-before[V],.34,rtol=0,atol=1e-10)
    c=ctx(a,None,g,**{RESOURCE:q,RESULT_TARGET:g})
    with pytest.raises(ValueError,match="supported actual live background"):
        run(c,graph(("B",clip.B,["source:0"],{})))
    reopen(before)
    print(json.dumps(dict(case="11-080",variant=k,A_nonzero_K=float(abs(a[V]-b[V]).max()),
        A_changes_B_K=float(abs(before[V]-after[V]).max()),independent_B_K=float(abs(switched[V]-before[V]).max()),
        used_same_geometry_only=True,detached_not_background=True,readback=True)))

def real_hour_3d(k):
    # Deliberately generate the complete alternate B scene at a real UTC
    # top-hour; the original independent 3-D test uses an off-hour clock.
    # B still owns independently measured heights, A owns no z labels.
    c,ds,rows,a,b=real3d(k)
    utc=np.datetime64("2024-06-30T12" if not k else "2025-07-02T15","ns")
    ds=ds.assign_coords(time=utc);ds.time.attrs["time_basis"]="UTC"
    rows=rows.copy();rows.time=pd.Timestamp(utc)
    g=c.parameters["target_grid"].assign_coords(time=utc);g.time.attrs["time_basis"]="UTC"
    c=replace(c,sources=(EcoDataBundle(ds),),observations=rows,parameters={**c.parameters,"target_grid":g})
    return c,ds,rows,a,b

def aligned_calendar(k,d3):
    # Build a lawful alternate physical scene with A's actual one target site
    # located at B's real horizontal centre. Establish those coordinates/UTC
    # on both ORIGINAL A resources before any fit, never relabel an A result.
    d,q,g,r,site,holes=actual(k)
    dy=float(d3.lat.values[len(d3.lat)//2])-site["lat"];dx=float(d3.lon.values[len(d3.lon)//2])-site["lon"]
    delta=d3.time.values.astype("datetime64[ns]")-d.time.values[12].astype("datetime64[ns]")
    d=d.assign_coords(lat=d.lat+dy,lon=d.lon+dx,time=d.time+delta)
    q=q.copy();q.latitude+=dy;q.longitude+=dx;q.time+=pd.Timedelta(delta)
    g=g.assign_coords(lat=g.lat+dy,lon=g.lon+dx)
    r=r.assign_coords(lat=r.lat+dy,lon=r.lon+dx,time=r.time+delta)
    for ds in (d,r):ds.time.attrs.update(time_basis="UTC",timezone="UTC")
    return d,q,g,r,station_target_from_dataset(r,V),holes

@pytest.mark.parametrize("k",[0,1])
def test_calendar_station_does_not_supply_independent_verified_3d(k):
    c,d3,q3,_,_=real_hour_3d(k)
    d,q,g,r,site,holes=aligned_calendar(k,d3)
    a=call(d,q,g,r,site)[0]
    assert a[V].dims==("time",) and "z" not in a.coords and np.isfinite(a[V]).all()
    method="station.pykrige_universal3d";B=("B",method,["source:0"],{})
    z=run(c,graph(B)).data.dataset
    assert z["temp"].dims==("z","lat","lon") and z.z.attrs["units"]=="m"
    q4=q3.copy();q4.value+=.32
    other=run(replace(c,observations=q4),graph(B)).data.dataset
    delta=float(abs(other["temp"]-z["temp"]).max());assert delta>.17
    archive=a.sel(time=d3.time.values).rename({V:"temp"})
    np.testing.assert_equal(archive.time.values,d3.time.values)
    with pytest.raises(ValueError,match="(?i)coordinate|lat|height|time|surface|needs|axis|grid"):
        run(replace(c,sources=(EcoDataBundle(archive),)),graph(B))
    reopen(a);netcdf(z,"temp")
    print(json.dumps(dict(case="11-090",variant=k,A_earlier_hours=len(r.time),A_active_hours=len(d.time),
                         calendar_new_hours=len(holes),B_real_heights=len(z.z),
                         B_independent_measured_K=delta,same_verified_utc=True,single_site_refused=True,readback=True)))
