"""C12 reconstructed independent history witnesses; no production/raw data or external API."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import native_grid_station_prior as grid, primary_area_eqm_prior as weighted
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch009_station_affine_history import VAR
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,repaired
from test_remediation003_train_temporal import shift_time
from test_remediation50_cycle008_conservative_station import (
    fixture as area_fixture,area_oracle,declare,V,APP,OLD,PRIOR,POINT,MODEL,GEOMETRY,DF)
from test_remediation50_cycle008_honest_points import step

CASES={
    "11-059":(grid.LEGACY,grid.RATIO),
    "12-004":(grid.MODERN,grid.RATIO),
    "12-014":(grid.LEGACY,grid.AFFINE),
    "12-019":(grid.MIN,grid.AFFINE),
}
EQM="bias.xsdba_eqm"
NEAR="reconstruction.daily_nearest"
FALLBACK="fusion.series_missing_fallback"


def option(folder,names,nodes,key):
    scan,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1) if r["name"] in names}
    proto=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    public=[{**x,"parents":[ids.get(p,p) for p in x["parents"]]} for x in nodes]
    row=field_workflow_option(dict(graph=dict(nodes=public,output=nodes[-1]["id"])),
        dict(id=key,field_workflow_protocol=proto))
    return scan,row


def assets(folder,case,alt,only_a=0.,only_b=0.,fault=None):
    _,_,app,old,now,prior,target=area_fixture(folder,alt=alt)
    a,b=CASES[case]
    if a==grid.MIN:
        yy=app.lat.values.reshape(3,2).mean(axis=1);xx=app.lon.values.reshape(3,2).mean(axis=1)
        target=declare(xr.Dataset({"geometry":(("lat","lon"),np.zeros((3,3)))},
                   coords=dict(lat=yy,lon=xx),attrs=target.attrs),dict(lat=yy,lon=xx),dict(lat=.8,lon=.8))
        for d in (app,old):
            d[V].values[:,2,2]-=2.
        app[V].values[8,2,2]+=only_a
        prior.coords.update({"lat":[yy[1]+.015],"lon":[xx[1]+.012]})
        sample=lambda d:d[V].values.reshape(len(d.time),3,2,3,2).min(axis=(2,4))[:,1,1]
    else:
        app[V].values[8,3,2]+=only_a
        sample=lambda d:area_oracle(d,target)[:,1,1]
    u=sample(old)
    y=u*(1.16+.025*only_b)+.77+.15*np.cos(np.arange(len(old.time))*.41)+only_b
    prior[V].values[:,0,0]=y
    prior.attrs.update(ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    for d in (old,prior):
        d.attrs["training_end"]=str(pd.Timestamp(d.time.values[-1]))
    estimate=lambda z,x: z*y.sum()/x.sum() if b==grid.RATIO else np.polyval(np.polyfit(x,y,1),z)
    expected=estimate(sample(app),u)
    pt={k:float(prior[k].item()) for k in ("lat","lon")}
    native=lambda d:d[V].sel(**pt,method="nearest").values
    raw=app.drop_dims(["lat","lon"]).assign_coords(**pt)
    raw[V]=(("time",),native(app),{**app[V].attrs,"spatial_semantics":"point_estimate","source_role":"model_estimate"})
    raw.attrs={"time_basis":"UTC","crs":"EPSG:4326","source_id":"independent-bypass-native-point-model","source_role":"model_estimate"}
    x=native(old)
    state=(dict(mean_ratio=xr.DataArray(y.sum()/x.sum())) if b==grid.RATIO else
           dict(zip(("affine_slope","affine_intercept"),map(xr.DataArray,np.polyfit(x,y,1)))))
    state=xr.Dataset(state,attrs=dict(calibration_source_id=raw.attrs["source_id"],unit="mm/day",
       training_end=str(pd.Timestamp(old.time.values[-1]))))
    actual_bypass=run(AlgorithmContext((EcoDataBundle(raw),),V,"continuous",parameters={"fitted_state":state}),
                      graph(step("B",b,["source:0"]))).data.dataset[V].values
    np.testing.assert_allclose(actual_bypass,estimate(native(app),x),atol=1.e-10,rtol=0)
    if fault=="held-old-axis":
        old.time.attrs["partition"]="holdout"
    if fault=="held-gauge-bounds":
        prior.time_bounds.attrs["validation_role"]="locked"
    if fault=="reused-gauge":
        prior.attrs["source_id"]=MODEL
    if fault=="point-as-area":
        app[V].attrs["spatial_semantics"]="grid_estimate"
    if fault=="outside":
        prior.coords["lat"]=[float(target.lat.values[-1])+.85]
    if fault=="wrong-earlier-day":
        labels=prior.time.copy(deep=True)
        prior.coords["time"]=labels+np.timedelta64(1,"D"); prior.time.attrs.update(labels.attrs)
        prior.time_bounds.values[:]+=np.timedelta64(1,"D")
        prior.attrs["training_end"]=str(pd.Timestamp(prior.time.values[-1]))
    for d,n in ((app,APP),(old,OLD),(prior,PRIOR),(target,GEOMETRY)):
        if "time" in d.coords:
            d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
        d.to_netcdf(folder/n)
    scan,row=option(folder,{APP,OLD,PRIOR,GEOMETRY},[dict(id="A",algorithm=a,parents=[APP],parameters={}),
                 dict(id="B",algorithm=b,parents=["A"],parameters={})],"C12-real-grid-prior-station")
    return scan,row,app,expected,actual_bypass


def desktop(folder,case,alt,**kwargs):
    scan,row,app,expect,bypass=assets(folder,case,alt,**kwargs)
    stamps={p:sha256((folder/p).read_bytes()).hexdigest() for p in (DF,PRIOR)}
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"][-1]
    out=selected_result(scan,row);proof,=out["original_report"]
    assert proof["output_read_back"] and (proof.get("formal_acceptance") or {}).get("score",{}).get("status")!="scored"
    receipt=proof["trace"][-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    a=CASES[case][0]
    assert receipt[grid.RECEIPT]["modeled_covariate_not_measurement"]
    assert receipt["operations"]==[a] and not receipt["used_acceptance_labels_for_fitting"]
    if a in grid.AREA_PRODUCERS:
        a_trace=next(r for r in proof["trace"] if r["operation"]==a)
        assert a_trace["outputs"]["field"]["metadata"]["report"]["backend"]=="exact spherical overlap"
    with xr.open_dataset(BytesIO(out["files"][0][1])) as d:
        z=d[V].values[:,0,0].copy()
        np.testing.assert_allclose(z,expect,atol=3.e-9,rtol=0)
        np.testing.assert_array_equal(d.time_bounds,app.time_bounds)
        assert d[V].attrs["spatial_semantics"]=="point_estimate" and d.attrs["source_role"]=="model_estimate"
    assert all(sha256((folder/p).read_bytes()).hexdigest()==h for p,h in stamps.items())
    return z,bypass


@pytest.mark.parametrize("case",CASES)
@pytest.mark.parametrize("alt",[False,True])
def test_reconstructed_grid_to_station(tmp_path,case,alt):
    base,direct=desktop(tmp_path/"base",case,alt)
    edited,raw=desktop(tmp_path/"A-only",case,alt,only_a=.85 if case=="12-019" else 1.3)
    measured,_=desktop(tmp_path/"B-only",case,alt,only_b=.55)
    np.testing.assert_allclose(raw,direct,atol=1.e-12,rtol=0)
    assert np.flatnonzero(abs(edited-base)>1.e-9).tolist()==[8]
    a,b,c=(float(abs(z-base).max()) for z in (edited,measured,direct))
    assert min(a,b,c)>.023
    print("REM50C12 "+json.dumps(dict(original_id=case,alt=alt,A_only=a,B_earlier_gauge_only=b,actual_B_bypass=c,
        NC=True,desktop=True,live_and_old_actual_operator=CASES[case][0],locked_and_gauge_unchanged=True)))


@pytest.mark.parametrize("fault,reason",[("held-old-axis","evaluation"),("held-gauge-bounds","evaluation"),
   ("reused-gauge","independent"),("point-as-area","area|spatial_semantics"),
   ("outside","inside"),("wrong-earlier-day","paired UTC")])
def test_reconstructed_grid_scope_safety(tmp_path,fault,reason):
    import re

    scan,row,*_=assets(tmp_path/"invalid","11-059",False,fault=fault)
    verify(scan,[row]); assert not row["field_trial_passed"]
    assert re.search(reason,row["field_trials"][-1]["failure"]["reason"],re.I)


def nearest_graph():
    return graph(step("A",NEAR,["source:0"],{"max_gap_days":1}),step("B",EQM,["A"],{"nquantiles":10}))


def nearest_assets(alt):
    app,old,ref,held=dqm_fixture()
    if alt:
        old,ref=(shift_time(d,np.timedelta64(-366,"D")) for d in (old,ref))
        app,held=(shift_time(d,np.timedelta64(27,"D")) for d in (app,held))
        ref[VAR].values[:]+=.16
    return app,old,ref,held


@pytest.mark.parametrize("alt",[False,True])
def test_reconstructed_nearest_eqm(tmp_path,alt):
    app,old,ref,held=nearest_assets(alt)
    c=daily_scaling_context(app,old,ref)
    result=run(c,nearest_graph())
    output=result.data.dataset
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["daily_nearest_eqm"]["nearest_original_model_day_verified"]
    assert proof["training_records"]==730 and not proof["used_application_values_for_fitting"]
    holes=np.flatnonzero(~np.isfinite(app[VAR].values[:,0,0]))
    assert holes.tolist()==[3,35]
    changed=app.copy(deep=True); changed[VAR].values[2,0,0]+=.93
    a=run(daily_scaling_context(changed,old,ref),nearest_graph()).data.dataset
    gauge=ref.copy(deep=True); gauge[VAR].values[:,0,0]+=.43+.14*np.sin(.3*np.arange(len(ref.time)))
    b=run(daily_scaling_context(app,old,gauge),nearest_graph()).data.dataset
    a_effect=float(abs(a[VAR].values[3,0,0]-output[VAR].values[3,0,0]))
    b_effect=float(abs(b[VAR]-output[VAR]).max())
    bypass=run(replace(c,parameters={"nquantiles":10,
        "historical_simulation":repaired(old).assign_attrs(split="train"),"training_reference":ref[VAR].assign_attrs(split="train")}),
        graph(step("B",EQM,["source:0"]))).data.dataset
    assert np.isnan(bypass[VAR].values[holes]).all() and min(a_effect,b_effect)>.1
    netcdf(output,VAR)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=old,gauge=ref,held=held),nearest_graph(),reference=True)
    locked=sha256((tmp_path/"held.nc").read_bytes()).hexdigest()
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"][-1]
    out=selected_result(scan,row)
    assert out["original_report"][0]["output_read_back"]
    with xr.open_dataset(BytesIO(out["files"][0][1])) as n:
        np.testing.assert_allclose(n[VAR],output[VAR],atol=1.e-11,rtol=0)
        np.testing.assert_array_equal(n.time_bounds,app.time_bounds)
    assert sha256((tmp_path/"held.nc").read_bytes()).hexdigest()==locked
    print("REM50C12 "+json.dumps(dict(original_id="11-094",alt=alt,A_only=a_effect,B_earlier_gauge_only=b_effect,
         bypass_actual_B_has_no_values_on_2_holes=True,NC=True,desktop=True)))


@pytest.mark.parametrize("fault",["prior-axis","gauge-bound","two-days","disabled"])
def test_reconstructed_nearest_scope_safety(fault):
    app,old,ref,_=nearest_assets(False); g=nearest_graph()
    if fault=="prior-axis":
        old.time.attrs["partition"]="holdout"
    if fault=="gauge-bound":
        ref.time_bounds.attrs["phase"]="acceptance"
    if fault=="two-days":
        app[VAR].values[4,0,0]=np.nan
    if fault=="disabled":
        g["nodes"][-1]["parameters"]["replay_training_prefix"]=False
    with pytest.raises(ValueError,match="evaluation|same-prefix|complete numeric paired"):
        run(daily_scaling_context(app,old,ref),g)


def blend_case(folder,alt):
    _,_,app,old,_,_,_=area_fixture(folder,alt=alt)
    key="independent-peer-model"
    second=app.copy(deep=True); second_old=old.copy(deep=True)
    for d in (second,second_old):
        t=np.arange(len(d.time))[:,None,None]; yy,xx=np.mgrid[:len(d.lat),:len(d.lon)]
        d[V].values[:]=.83*d[V].values+2.34+.49*np.sin(.22*t+(xx+yy/2.)*.58)+.12*xx
        d.attrs["source_id"]=key
    old.attrs["training_end"]=second_old.attrs["training_end"]=str(pd.Timestamp(old.time.values[-1]))
    second_old.attrs.update(ecodata_resource_role=weighted.SECOND,ecodata_resource_for=key,ecodata_resource_variable=V)
    true=old.copy(deep=True)
    true.attrs.update(source_role="measured",source_id="separate-true-native-measured-area",
        ecodata_resource_provenance="measured",ecodata_resource_role="training_reference",
        ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    true[V].attrs.update(source_role="measured",ecodata_resource_provenance="measured")
    t=np.arange(len(old.time))[:,None,None]; yy,xx=np.mgrid[:len(old.lat),:len(old.lon)]
    true[V].values[:]=old[V].values*1.17+.43+.16*np.cos(.25*t+.19*xx)+.11*yy
    w=dict(primary_index=int(alt),primary_share=.64 if alt else .71)
    c=AlgorithmContext((EcoDataBundle(app),EcoDataBundle(second)),V,"continuous",
        parameters={"prior_resources":dict(historical_simulation=old,training_reference=true,**{weighted.SECOND:second_old})},
        model_constraints={"nonnegative":True})
    g=graph(step("A",weighted.A,["source:0","source:1"],w),step("B",EQM,["A"],{"nquantiles":10}))
    return c,g,app,second,old,second_old,true,w


@pytest.mark.parametrize("alt",[False,True])
def test_reconstructed_weighted_eqm(tmp_path,alt):
    folder=tmp_path/"controls"
    c,g,app,peer,old,peer_old,measurement,w=blend_case(folder,alt)
    marker=sha256((folder/DF).read_bytes()).hexdigest()
    out=run(c,g)
    z=out.data.dataset
    evidence=out.report["resource_preparation"][weighted.PROOF]
    assert evidence["earlier_days"]==len(old.time) and not evidence["used_acceptance_labels_for_fitting"]
    edited=peer.copy(deep=True); edited[V].values[6,3,2]+=1.43
    a=run(replace(c,sources=(c.sources[0],EcoDataBundle(edited))),g).data.dataset
    edited_past=peer_old.copy(deep=True);edited_past[V].values[:,3,2]+=.81+.16*np.sin(.17*np.arange(len(old.time)))
    edited_measured=measurement.copy(deep=True);edited_measured[V].values[:,3,2]+=.91+.13*np.cos(.17*np.arange(len(old.time)))
    side=lambda key,d:run(replace(c,parameters={"prior_resources":{**c.parameters["prior_resources"],key:d}}),g).data.dataset
    actual_bypass=run(AlgorithmContext((EcoDataBundle(app),),V,"continuous",parameters=dict(nquantiles=10,
        calibration_source_id=MODEL,historical_simulation=old[V].assign_attrs(split="train"),
        training_reference=measurement[V].assign_attrs(split="train"))),
        graph(step("B",EQM,["source:0"]))).data.dataset
    delta=[float(abs(q[V]-z[V]).max()) for q in (a,side(weighted.SECOND,edited_past),
         side("training_reference",edited_measured),actual_bypass)]
    assert min(delta)>.13
    assert np.argwhere(abs(a[V].values-z[V].values)>1.e-9).tolist()==[[6,3,2]]
    netcdf(z,V);assert z.attrs["source_role"]=="model_estimate"
    catalog=tmp_path/"catalog";catalog.mkdir()
    names=["a-live.nc","b-live.nc","a-earlier.nc","b-earlier.nc","actual-independent-earlier-area-measurement.nc"]
    for n,d in zip(names,(app,peer,old,peer_old,measurement)):
        d.to_netcdf(catalog/n)
    scan,row=option(catalog,names,[dict(id="A",algorithm=weighted.A,parents=names[:2],parameters=w),
        dict(id="B",algorithm=EQM,parents=["A"],parameters={"nquantiles":10})],"C12-native-weighted-area-EQM")
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"][-1]
    desktop=selected_result(scan,row);r,=desktop["original_report"]
    assert r["output_read_back"] and (r.get("formal_acceptance") or {}).get("score",{}).get("status")!="scored"
    q=r["trace"][-1]["outputs"]["field"]["metadata"]["task_resources"]
    assert q["desktop_primary_weighted_area_inputs"]["member_count"]==5 and q[weighted.PROOF]["two_original_prior_model_members"]
    with xr.open_dataset(BytesIO(desktop["files"][0][1])) as d:
        np.testing.assert_allclose(d[V],z[V],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(d.time_bounds,app.time_bounds)
        assert all(d[k].attrs.get("bounds") in d for k in ("lat","lon"))
    assert sha256((folder/DF).read_bytes()).hexdigest()==marker
    print("REM50C12 "+json.dumps(dict(original_id="11-064",alt=alt,A_live_second_only=delta[0],
              A_earlier_second_only=delta[1],B_earlier_true_area_only=delta[2],actual_B_bypass=delta[3],
              true_bounds=True,independent_earlier_pairs=len(old.time),NC=True,desktop=True)))


@pytest.mark.parametrize("fault,why",[("held-axis","evaluation"),("held-bound","evaluation"),("reused","independently"),
          ("wrong-identity","identity"),("wrong-UTC","UTC day"),("wrong-area","footprint|spatial bounds|coordinates")])
def test_reconstructed_weighted_scope_safety(tmp_path,fault,why):
    c,g,*_=blend_case(tmp_path/"base",False)
    p=dict(c.parameters["prior_resources"]); raw=p[weighted.SECOND].copy(deep=True)
    if fault=="held-axis":
        raw.time.attrs["partition"]="holdout"
    if fault=="held-bound":
        raw.time_bounds.attrs["data_role"]="acceptance"
    if fault=="reused":
        p["training_reference"]=p["training_reference"].assign_attrs(source_id=MODEL)
    if fault=="wrong-identity":
        raw.attrs["ecodata_resource_for"]=MODEL
    if fault=="wrong-area":
        raw.lat_bounds.values[:]+=.03
    if fault=="wrong-UTC":
        times=raw.time.copy(deep=True); raw.coords["time"]=times+np.timedelta64(1,"D"); raw.time.attrs.update(times.attrs)
        raw.time_bounds.values[:]+=np.timedelta64(1,"D"); raw.attrs["training_end"]=str(pd.Timestamp(raw.time.values[-1]))
    p[weighted.SECOND]=raw
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters={"prior_resources":p}),g)


@pytest.mark.parametrize("case,method",[("11-078","bias.xsdba_scaling"),("12-008","bias.xsdba_qdm")])
@pytest.mark.parametrize("alt",[False,True])
def test_reconstructed_partial_new_gaps_belong_to_independent_donor(tmp_path,case,method,alt):
    app,old,ref,held=nearest_assets(alt)
    old=old.assign({VAR:repaired(old)})
    held.to_netcdf(tmp_path/"locked.nc")
    marker=sha256((tmp_path/"locked.nc").read_bytes()).hexdigest()
    donor=app.copy(deep=True).assign_attrs(source_id="real-independent-current-model-donor")
    donor[VAR].values[:,0,0]=10.7+.63*np.cos(.14*np.arange(len(donor.time)))+.24*np.sin(.27*np.arange(len(donor.time)))
    context=AlgorithmContext((EcoDataBundle(app),EcoDataBundle(donor)),VAR,"continuous",
        parameters=dict(calibration_source_id=app.attrs["source_id"],nquantiles=10,
           historical_simulation=old[VAR].assign_attrs(split="train"),training_reference=ref[VAR].assign_attrs(split="train")),
        model_constraints={"nonnegative":True})
    a=step("A",method,["source:0"]); b=step("B",FALLBACK,["A","source:1"],{"primary_index":0})
    holes=[3,35]
    assert np.flatnonzero(~np.isfinite(run(context,graph(a)).data.dataset[VAR].values.ravel())).tolist()==holes
    actual=run(context,graph(a,b)).data.dataset
    bypass=run(context,graph(step("B",FALLBACK,["source:0","source:1"],{"primary_index":0}))).data.dataset
    adjusted=ref[VAR].copy(deep=True)
    adjusted.values[:]+=.89+.19*np.cos(np.arange(len(ref.time))*.43)[:,None,None]
    only_a=run(replace(context,parameters={**context.parameters,"training_reference":adjusted.assign_attrs(split="train")}),
               graph(a,b)).data.dataset
    moved=donor.copy(deep=True); moved[VAR].values[holes,0,0]+=.77
    only_b=run(replace(context,sources=(context.sources[0],EcoDataBundle(moved))),graph(a,b)).data.dataset
    np.testing.assert_array_equal(only_a[VAR].values[holes],actual[VAR].values[holes])
    np.testing.assert_array_equal(bypass[VAR].values[holes],actual[VAR].values[holes])
    np.testing.assert_allclose((only_b[VAR]-actual[VAR]).values[holes],.77,atol=1.e-12,rtol=0)
    retain=float(abs(only_a[VAR]-actual[VAR]).max())
    assert retain>.21 and sha256((tmp_path/"locked.nc").read_bytes()).hexdigest()==marker
    netcdf(actual,VAR)
    print("REM50C12 "+json.dumps(dict(original_id=case,alt=alt,A_on_retained_B_artifact=retain,
     A_on_new_B_gap=0.,B_only_new_gap=.77,B_without_A_same_new_gaps=True,NC=True,registered=True)))
