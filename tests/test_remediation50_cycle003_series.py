"""Third remediation cycle: native station support, dates, and measured roles."""
from dataclasses import replace
from copy import deepcopy
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import sparse

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.prior_graph_replay import SELECTION_POLICY
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.field_workflows import selected_result,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle001_series import affine_fixture,readback,T,B_AFFINE,FALLBACK
from test_remediation50_station_double_guard import old_fit
from test_remediation50_station_gap_chain import fixture as gap_fixture
from test_workflow_monthly_station_replay import rain, VAR, SITE


AFFINE='bias.prior_series_affine'
RATIO='bias.prior_series_ratio'
MONTHLY='fusion.station_grid_monthly_ratio'
SIMPLE='fusion.station_grid_ratio'
FIRST='raster_task.coarse_consistency'
NEAREST='raster_task.spatial.nearest'
SELECT='bridge.select_time'

def wrap(ds):return EcoDataBundle(ds)
def emit(row,**proof):print("REM50SERIES "+json.dumps(dict(original_id=row,**proof),sort_keys=True))

def read_artifact(ds,variable):
    result,_=artifact(ds,"cycle003-series-native.nc",variable)
    with xr.open_dataset(BytesIO(result[1])) as nc:
        return nc.load()

def reopen_desktop(sc,row):
    verify(sc,[row]);assert row["field_trial_passed"],row["field_trials"]
    x=selected_result(sc,row);receipt,=x["original_report"]
    assert receipt["output_read_back"]
    with xr.open_dataset(BytesIO(x["files"][0][1])) as nc:
        return nc.load(),receipt

def real_models(kind,*,hole=False):
    clock=pd.date_range(["2024-03-14","2025-07-05"][kind],periods=87+kind)
    j=np.arange(len(clock),dtype=float)
    base=4.5+.019*j+.9*np.sin(j*.23)+.17*np.cos(j*.46+kind)
    if hole:base[[3,19,37]]=np.nan
    raw=rain(clock,base,source="unique original station-sited model",grid=False,right=bool(kind))
    held=rain(clock,1.1+5.8+.084*j+.29*np.sin(j*.29),source="independent locked gauge",grid=False,measured=True,right=bool(kind))
    held.attrs.update(source_role="independent_validation",split="holdout")
    return raw,held

@pytest.mark.parametrize("kind",[0,1])
def test_03_064_affine_and_ratio_independent_complete_but_double_blocked(kind):
    raw,locked=real_models(kind)
    prior_a=old_fit(raw,VAR,AFFINE,alt=bool(kind));prior_b=old_fit(raw,VAR,RATIO,alt=not kind)
    combined=xr.merge([prior_a,prior_b],combine_attrs="override")
    c=AlgorithmContext((wrap(raw),),VAR,"continuous",parameters={"fitted_state":combined})
    a=("a",AFFINE,["source:0"],{});b=("b",RATIO,["a"],{})
    aa,bb=[run(c,graph(step)).data.dataset for step in (a,(b[0],b[1],["source:0"],{}))]
    aaB=float(abs(aa[VAR]-raw[VAR]).max());bbA=float(abs(bb[VAR]-raw[VAR]).max())
    assert min(aaB,bbA)>.2 and np.isfinite(bb[VAR]).all()
    assert abs(float(((aa[VAR]-locked[VAR])**2).mean())-float(((bb[VAR]-locked[VAR])**2).mean()))>.01
    u=("u","units.harmonize",["a"],dict(target_unit="mm/day"))
    for g in (graph(a,b),graph(a,u,(b[0],b[1],["u"],{}))):
        with pytest.raises(ValueError,match="second bias correction"):
            run(c,g)
    restored=read_artifact(aa,VAR)
    with pytest.raises(ValueError,match="Already calibrated"):
        run(replace(c,sources=(wrap(restored),)),graph((b[0],b[1],["source:0"],{})))
    readback(bb,VAR)
    emit("03-064",variant=kind,individual_A_change=aaB,individual_B_change=bbA,
         same_separate_held_days=len(locked.time),blocked_direct_bridge_detached=True,netcdf=True)

@pytest.mark.parametrize("kind",[0,1])
@pytest.mark.parametrize(("row_id","actual"),[("03-094",MONTHLY),("04-019",SIMPLE)])
def test_station_estimate_with_unchanged_original_gauge_not_a_second_bias_candidate(tmp_path,row_id,actual,kind):
    sc,row,original,_=gap_fixture(tmp_path/"A",actual,alt=bool(kind),mode="only-B")
    out,outrep=reopen_desktop(sc,row)
    assert any(x["operation"]==actual for x in outrep["trace"])
    clean=original[VAR].values[:,0,0]
    finite=np.isfinite(clean);mask=np.flatnonzero(~finite)
    np.testing.assert_array_equal(out[VAR].values[:,0,0][finite],clean[finite])
    assert len(mask)==3 and bool(np.isfinite(out[VAR]).all())
    changed_sc,changed_row,_,_=gap_fixture(tmp_path/"A-model-only",actual,alt=bool(kind),mode="only-B",move_model=.61)
    changed,_=reopen_desktop(changed_sc,changed_row)
    effects=(changed[VAR]-out[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(effects)>1e-9).tolist()==[21]
    assert effects[21]>.6
    start=pd.DatetimeIndex(original.time_bounds.values[:,0])
    raw=rain(start,3.6+.16*np.arange(len(start)),source="separate raw forecast-only station stream",
             grid=False,right=bool(kind))
    raw=raw.assign_coords(lat=original.lat,lon=original.lon)
    raw.attrs.update(station_id=original.attrs["station_id"],entity_id=original.attrs["entity_id"])
    bstate=old_fit(raw,VAR,RATIO,alt=bool(kind))
    b=("b",RATIO,["source:0"],{})
    c=AlgorithmContext((wrap(raw),),VAR,"continuous",parameters={"fitted_state":bstate})
    standalone=run(c,graph(b)).data.dataset
    assert float(abs(standalone[VAR]-raw[VAR]).max())>.5
    # Even state with precisely matching source labels cannot re-fit the
    # mixed station artifact: that would alter actual gauge measurements.
    repurposed=bstate.assign_attrs(calibration_source_id=out.attrs["source_id"])
    after=replace(c,sources=(wrap(out),),parameters={"fitted_state":repurposed})
    with pytest.raises(ValueError,match="Already calibrated|second bias correction"):
        run(after,graph(b))
    with xr.open_dataset(sc["path"]/"a-app-grid.nc") as base:
        model=base.load()
    with xr.open_dataset(sc["path"]/"c-hist-grid.nc") as base:
        hm=base.load()
    with xr.open_dataset(sc["path"]/"d-earlier-measure.nc") as base:
        hm_obs=base.load()
    controlled=replace(c,sources=(wrap(model),wrap(original)),parameters={**c.parameters,
        "prior_resources":dict(historical_simulation=hm,training_reference=hm_obs)})
    disallowed=graph(("a",actual,["source:0","source:1"],dict(sampling="nearest")),("b",RATIO,["a"],{}))
    with pytest.raises(ValueError,match="second bias correction"):
        run(controlled,disallowed)
    readback(standalone,VAR)
    emit(row_id,variant=kind,A_model_effect=float(effects[21]),original_measured_days=len(clean)-len(mask),
         separate_B_numeric=True,B_would_change_observations=True,blocked_real_chain_and_reimport=True,netcdf=True)

def ratio_fallback_case(kind,*,shift_a=0.,shift_b=0.,fault=None):
    x,unused=real_models(kind,hole=True)
    when=pd.DatetimeIndex(x.time_bounds.values[:,0])
    partner=rain(when,9.8+.5*np.sin(np.arange(len(when))*.53)+shift_b,source="separate raw instrument same site",
                 measured=True,grid=False,right=bool(kind))
    if shift_a:x[VAR].values[15,0,0]+=shift_a
    prior=old_fit(x,VAR,RATIO,alt=bool(kind)).assign_attrs(ecodata_resource_role="state",
        ecodata_resource_for=x.attrs["source_id"],ecodata_resource_variable=VAR,split="train",
        retained_entity_id=SITE,retained_latitude=float(x.lat.item()),retained_longitude=float(x.lon.item()))
    if fault=="site":partner.attrs["station_id"]="different surveyed site"
    if fault=="alias":partner.attrs["source_id"]=" "+x.attrs["source_id"].upper()+" "
    if fault=="fake":partner.attrs["source_role"]="simulation"
    if fault=="held":partner.attrs["split"]="holdout"
    if fault=="interval":partner.time_bounds.values[13]+=np.timedelta64(1,"h")
    return x,partner,prior

def station_desktop(folder,files,a,b,*,explicit=None, selected=None):
    folder.mkdir()
    for name,data,_ in files:
        data.to_netcdf(folder/name)
    sc,_=Scanner().scan(folder)
    wanted={f:v for f,_,v in files};ids={};checked={}
    for i,row in enumerate(sc["rows"],1):
        v=wanted[row["name"]];fid=next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"]==v)
        ids[row["name"]]=fid;checked[fid]=dict(variable_name=v)
    protocol=make_field_workflow_protocol(sc,{"fields":list(ids.values()) if selected is None else [ids[x] for x in selected]}, {},checked)
    include_training_resources(sc,protocol,checked)
    route=[(a[0],a[1],[ids.get(k,k) for k in a[2]],a[3]),(b[0],b[1],[ids.get(k,k) for k in b[2]],b[3])]
    option=dict(graph=graph(*route),variable=files[0][2])
    if explicit:option["resource_bindings"]={k:ids[f] for k,f in explicit.items()}
    row=field_workflow_option(option,dict(id="cycle003-station-scope",field_workflow_protocol=protocol))
    return sc,row

@pytest.mark.parametrize("kind",[0,1])
def test_03_073_prior_ratio_then_separate_original_measured_fill_both_react(tmp_path,kind):
    main,spare,state=ratio_fallback_case(kind)
    a=("a",RATIO,["source:0"],{});b=("b",FALLBACK,["a","source:1"],dict(primary_index=0))
    c=AlgorithmContext((wrap(main),wrap(spare)),VAR,"continuous",
        parameters=dict(fitted_state=state,verified_station_target=station_target_from_dataset(spare,VAR)))
    expected=np.where(np.isfinite(main[VAR]),main[VAR]*float(state.mean_ratio),spare[VAR])
    result=run(c,graph(a,b));out=result.data.dataset
    np.testing.assert_allclose(out[VAR],expected,rtol=0,atol=1e-10)
    assert out.attrs["source_role"]=="mixed_observation_and_model_estimate"
    np.testing.assert_array_equal(np.flatnonzero(out[VAR+"__fallback_observed"]),[3,19,37])
    readback(out,VAR)
    def desk(path,**sw):
        x,y,c=ratio_fallback_case(kind,**sw)
        files=[("a-forecast.nc",x,VAR),("b-other-gauge.nc",y,VAR),("c-state.nc",c,"mean_ratio")]
        scan,row=station_desktop(path,files,(a[0],a[1],[files[0][0]],{}),(b[0],b[1],["a",files[1][0]],b[3]))
        if sw.get("fault"):
            verify(scan,[row]);assert not row["field_trial_passed"]
            return row["field_trials"][-1]["failure"]["reason"]
        return reopen_desktop(scan,row)[0]
    base=desk(tmp_path/"base")
    da=desk(tmp_path/"A-only",shift_a=.52)[VAR]-base[VAR]
    db=desk(tmp_path/"B-only",shift_b=.78)[VAR]-base[VAR]
    assert np.flatnonzero(abs(da.values)>1e-9).tolist()==[15]
    assert np.flatnonzero(abs(db.values)>1e-9).tolist()==[3,19,37]
    np.testing.assert_allclose(da.values[15,0,0],.52*float(state.mean_ratio),rtol=0,atol=1e-10)
    if not kind:
        import re
        for fault,wanted in [("site","station|location"),("alias","independent|distinct"),("fake","measured|provenance"),
                             ("held","holdout|protected|reserved|受保护"),("interval","UTC|interval|bounds|时间窗边界")]:
            try:err=desk(tmp_path/fault,fault=fault)
            except ValueError as exc:err=str(exc)
            assert re.search(wanted,err,re.I),err
        for index in (0,1):
            marked=[main,spare]
            split=np.asarray(["application"]*len(marked[index].time),dtype=object);split[3]="holdout"
            marked[index]=marked[index].assign(partition=("time",split))
            with pytest.raises(ValueError,match="(?i)held|protected"):
                run(replace(c,sources=tuple(map(wrap,marked))),graph(a,b))
    emit("03-073",variant=kind,A_only=float(da.values[15,0,0]),B_only=float(db.values[3,0,0]),
         distinct_a_model_and_b_measured=True,ordinary_desktop_trial=True,filled=3,netcdf=True)

def calendar_data(kind):
    y,h=(2025,2023) if not kind else (2024,2020)
    days=lambda year:pd.date_range(f"{year}-01-01",f"{year}-12-31",freq="D")
    i=days(y);t=days(h)
    rawid="unique same model station forecast source"
    fmt=lambda d:3.8+.017*np.arange(len(d))+.47*np.sin(np.arange(len(d))*.25)+.15*np.cos(np.arange(len(d))*.42)
    app=rain(i,fmt(i),source=rawid,grid=False)
    sim=rain(t,fmt(t),source=rawid,grid=False,role="historical_simulation",link=rawid)
    vals=(1.17+.01*kind)*fmt(t)+.81+((t.month>3) | ((t.month==3)&(t.day>8)))*np.arange(len(t))*.015
    measured=rain(t,vals,source="independent historical thermometer-style rain gauge",grid=False,measured=True,
              role="training_reference",link=rawid)
    measured.attrs["ecodata_resource_provenance"]="measured"
    for ds in (sim,measured):ds.attrs["ecodata_training_window_policy"]=SELECTION_POLICY
    use=i[ (i.month==2) | ((i.month==3)&(i.day<=8)) ]
    return app,sim,measured,use

@pytest.mark.parametrize("kind",[0,1])
def test_03_079_exact_selected_utc_prior_affine_refits_same_actual_earlier_season(tmp_path,kind):
    app,sim,gauge,days=calendar_data(kind)
    a=("a",SELECT,["source:0"],dict(timestamps=list(map(str,days))));b=("b",AFFINE,["a"],{})
    prior=dict(historical_simulation=sim,training_reference=gauge)
    c=AlgorithmContext((wrap(app),),VAR,"continuous",parameters=dict(prior_resources=prior,
        verified_station_target=station_target_from_dataset(gauge,VAR)))
    history=pd.DatetimeIndex([d.replace(year=pd.Timestamp(sim.time.values[0]).year) for d in days])
    slope,intercept=np.polyfit(sim[VAR].sel(time=history).values[:,0,0],gauge[VAR].sel(time=history).values[:,0,0],1)
    out=run(c,graph(a,b));ds=out.data.dataset
    p=out.report["resource_preparation"]["prior_graph_replay"]
    assert p["operations"]==[SELECT] and not p["used_application_values_for_fitting"]
    assert p["time_selection"]["application_timestamps_reused"] is False
    np.testing.assert_allclose(ds[VAR],slope*app[VAR].sel(time=days)+intercept,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(ds.time_bounds,app.time_bounds.sel(time=days))
    moved=app.copy(deep=True);moved[VAR].loc[dict(time=days[4])]+=.42;moved[VAR].values[0]+=45.
    newer=run(replace(c,sources=(wrap(moved),)),graph(a,b)).data.dataset
    delta=newer[VAR]-ds[VAR]
    assert np.flatnonzero(abs(delta.values)>1e-9).tolist()==[4]
    assert abs(float(delta.values[4,0,0])-.42*slope)<1e-9
    g2=gauge.copy(deep=True);g2[VAR].loc[dict(time=history)]+=.62
    before_again=run(replace(c,parameters=dict(c.parameters,prior_resources=dict(prior,training_reference=g2))),graph(a,b)).data.dataset
    np.testing.assert_allclose(before_again[VAR]-ds[VAR],.62,rtol=0,atol=1e-9)
    if not kind:
        historical_roles=np.asarray(["train"]*len(gauge.time),dtype=object)
        historical_roles[np.flatnonzero(np.isin(gauge.time.values,history.values))[3]]="holdout"
        for bad,match in ((gauge.assign_attrs(split="holdout"),"(?i)train|protect"),(gauge.assign_attrs(station_id="wrong"),"(?i)station|entity"),
               (gauge.assign(partition=("time",historical_roles)),"(?i)held|protected|locked"),
               (gauge.assign_attrs(ecodata_training_window_policy="unknown"),"(?i)declared.*calendar|policy")):
            with pytest.raises(ValueError,match=match):
                run(replace(c,parameters=dict(c.parameters,prior_resources=dict(prior,training_reference=bad))),graph(a,b))
        split=np.asarray(["train"]*len(app.time),dtype=object);split[np.flatnonzero(np.isin(app.time.values,days.values))[3]]="holdout"
        with pytest.raises(ValueError,match="(?i)protected|locked"):
            run(replace(c,sources=(wrap(app.assign(partition=("time",split))),)),graph(a,b))
    else:
        _,nonleap_model,nonleap_obs,_=calendar_data(0)
        with pytest.raises(ValueError,match="(?i)leap-day|calendar label"):
            run(replace(c,parameters=dict(c.parameters,prior_resources=dict(
                historical_simulation=nonleap_model,training_reference=nonleap_obs))),graph(a,b))
    readback(ds,VAR)
    emit("03-079",variant=kind,earlier_exact_days=len(history),only_A=float(delta.values[4,0,0]),only_independent_prior=.62,
         same_original_UTC_bounds=True,history_from_separate_calendar=True,netcdf=True)

@pytest.mark.parametrize("kind",[0,1])
def test_03_079_desktop_exact_season_before_lock_keeps_disjoint_active_windows(tmp_path,kind):
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.field_workflows import execute
    from ecodata.desktop.workflow_sampling import prepare

    original,sim,gauge,short=calendar_data(kind)
    selected=pd.date_range(short[0],periods=76+kind)
    earlier=pd.DatetimeIndex([d.replace(year=int(sim.time.dt.year.values[0])) for d in selected])
    gauge=gauge.copy(deep=True)
    gauge[VAR].loc[dict(time=earlier)] = 1.12*sim[VAR].sel(time=earlier) + .90
    def make(path,dates,source=original,observed=gauge):
        files=[("a-original.nc",source,VAR),("b-earlier-sim.nc",sim,VAR),("c-earlier-gauge.nc",observed,VAR)]
        return station_desktop(path,files,("a",SELECT,["a-original.nc"],dict(timestamps=list(map(str,dates)))),
                               ("b",AFFINE,["a"],{}),selected=["a-original.nc"])
    scan,row=make(tmp_path/"base",selected)
    automatic,=row["automatic_connections"]
    assert automatic["role"]=="same_upstream_prior"
    assert len(set(automatic["fields"].values()))==2
    disk,report=reopen_desktop(scan,row)
    trial=next(x for x in row["field_trials"] if x["status"]=="PASS")
    proof=trial["resources"]["prior_graph_replay"]
    assert proof["time_selection"]["applications_verified_by_header_only"]
    dev=trial["sample_preparation"]["window"]
    held=next(iter(scan["_workflow_sample_locks"].values()))
    assert set(held.days) <= set(map(str,selected.to_numpy(dtype="datetime64[D]")))
    assert max(pd.date_range(dev["start_day"],periods=proof["training_records"]))<pd.Timestamp(held.window.start)
    assert min(proof["training_records"],len(held.days))>=30
    assert report["formal_acceptance"]["lock"]["id"]==held.signature
    assert report["formal_acceptance"]["score"]["status"]=="not_scored"
    slope,intercept=np.polyfit(sim[VAR].sel(time=earlier).values[:,0,0],gauge[VAR].sel(time=earlier).values[:,0,0],1)
    np.testing.assert_allclose(disk[VAR],slope*original[VAR].sel(time=selected)+intercept,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(disk.time_bounds,original.time_bounds.sel(time=selected))
    if not kind:
        moved=original.copy(deep=True);day=pd.Timestamp(held.days[-1]);moved[VAR].loc[dict(time=day)]+=1.1
        s2,r2=make(tmp_path/"only-held-model-moved",selected,moved)
        product,rpt2=reopen_desktop(s2,r2)
        t2=next(x for x in r2["field_trials"] if x["status"]=="PASS")
        assert t2["resources"]["prior_graph_replay"]==proof
        assert next(iter(s2["_workflow_sample_locks"].values())).days==held.days
        shift=(product[VAR]-disk[VAR]).values[:,0,0]
        assert np.flatnonzero(abs(shift)>1e-9).tolist()==[len(selected)-1]
        np.testing.assert_allclose(shift[-1],1.1*slope,atol=1e-10)
        revise=deepcopy(row);revise["graph"]["nodes"][0]["parameters"]["timestamps"].pop()
        with pytest.raises(ValueError,match="已锁定"):
            prepare(scan,revise,platform_registry(),locked=held)
        revise=deepcopy(row);revise["graph"]["nodes"][0]["parameters"]["timestamps"][0]=str(selected[0]+pd.Timedelta(hours=1))
        with pytest.raises(ValueError,match="不补造日期"):
            prepare(scan,revise,platform_registry(),locked=held)
        s3,r3=make(tmp_path/"short-no-frozen-substitution",short)
        verify(s3,[r3]);assert not r3["field_trial_passed"] and not s3["_workflow_sample_locks"]
        assert "30" in r3["field_trials"][-1]["failure"]["reason"]
        # The 36-day explicit run cannot be represented as two adequate phases.
        assert execute(s3,r3,full=True)[2]["output_read_back"]
    emit("03-079",variant=kind,scope="ordinary_verify_select",
         development_dates=proof["training_records"],locked_acceptance_dates=len(held.days),
         independent_formal_scoring=False,unchanged_locked_dates=True,netcdf=True)


def spatial_setup(kind,*,coarse=False):
    src,_,cal,obs=affine_fixture(kind)
    src=src.drop_vars("uncertainty");src[T].attrs.pop("uncertainty_variable")
    y,x=src.lat.values,src.lon.values
    if coarse:
        src[T].attrs.update(spatial_semantics="cell_mean",physical_definition="instantaneous spherical-area mean model temperature")
        dst=xr.Dataset({T:(("lat","lon"),np.array([[281.6,282.4,284.3],[282.1,286.3,288.1],[286.0,287.9,290.7]])+.35*kind,
            dict(src[T].attrs))},coords=dict(lat=y.reshape(3,2).mean(1),lon=x.reshape(3,2).mean(1),time=src.time),
            attrs=dict(crs="EPSG:4326",source_id="separate native measured coarse cells",source_role="measured",time_basis="UTC"))
        # Explicit true edges of the rectilinear nested support.
        for d in (src,dst):
            for ax in ("lat","lon"):
                z=d[ax].values;w=z[1]-z[0]
                d[f"{ax}_bounds"]=((ax,"bnds"),z[:,None]+w*np.array([-.5,.5]))
                d[ax].attrs["bounds"]=f"{ax}_bounds"
        y1,x1=y,x
        target=src[["lat_bounds","lon_bounds"]].assign_attrs(source_id="authorized actual fine supports",crs="EPSG:4326")
        gfield={"coarse_reference":dst}
    else:
        y1=np.linspace(y[0]+.022,y[-1]-.019,7);x1=np.linspace(x[0]+.016,x[-1]-.023,8)
        target=xr.Dataset(coords=dict(lat=y1,lon=x1,time=src.time),attrs=dict(crs="EPSG:4326",source_id="checked distinct target centres",time_basis="UTC"))
        gfield={}
    c=AlgorithmContext((wrap(src),),T,"continuous",tuple(y1),tuple(x1),parameters=dict(gfield,
        calibration_observations=cal,observation_crs="EPSG:4326",target_grid=target),model_constraints=dict(unit="K",nonnegative=True))
    return c,src,cal,obs,target

@pytest.mark.parametrize("kind",[0,1])
def test_04_015_native_true_nearest_then_affine_ordinary_path(tmp_path,kind):
    c,d,cal,obs,geo=spatial_setup(kind)
    a=("a",NEAREST,["source:0"],{});b=("b",B_AFFINE,["a"],{})
    pre=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(pre[T],d[T].interp(lat=geo.lat,lon=geo.lon,method="nearest"),atol=1e-12)
    out=run(c,graph(a,b)).data.dataset
    ref=pre[T].interp(lon=xr.DataArray(obs.longitude.values,dims="station"),lat=xr.DataArray(obs.latitude.values,dims="station")).values
    slope,offset=np.polyfit(ref,obs.value,1)
    np.testing.assert_allclose(out[T],slope*pre[T]+offset,rtol=0,atol=1e-9)
    shift=d.copy(deep=True);shift[T].values[2:4,1:3]+=.81
    dz=float(abs(run(replace(c,sources=(wrap(shift),)),graph(a,b)).data.dataset[T]-out[T]).max())
    later=cal.copy(deep=True);later["value"].values[:]+=.41
    oo=run(replace(c,parameters=dict(c.parameters,calibration_observations=later)),graph(a,b)).data.dataset
    np.testing.assert_allclose(oo[T]-out[T],.41,rtol=0,atol=1e-9);assert dz>.05
    wrong=cal.copy(deep=True)
    wrong["time"].values[:]=[pd.Timestamp(d.time.values+np.timedelta64(13,"m")).isoformat()+"Z"]*len(obs)
    with pytest.raises(ValueError,match="(?i)time|UTC"):
        run(replace(c,parameters=dict(c.parameters,calibration_observations=wrong)),graph(a,b))
    gnc=geo.assign(geometry=(("lat","lon"),np.zeros((len(geo.lat),len(geo.lon))),dict(units="1")))
    files=[("a-source.nc",d,T),("b-measured.nc",cal,"value"),("c-verified-target.nc",gnc,"geometry")]
    opt=dict(explicit={"target_grid":"c-verified-target.nc"},selected=["a-source.nc","c-verified-target.nc"])
    sc,ro=station_desktop(tmp_path/"desktop",files,("a",NEAREST,["a-source.nc"],{}),b,**opt)
    disk,rep=reopen_desktop(sc,ro)
    np.testing.assert_allclose(disk[T],out[T],rtol=0,atol=1e-9)
    assert out.time.values==disk.time.values and rep["output_read_back"]
    emit("04-015",variant=kind,actual_A_only=dz,independent_station_B_only=.41,ordinary_desktop_trial=True,netcdf=True)

def means_grid(fine,coarse,var=T):
    H=sparse.kron(overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),latitude=True),
                  overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon")),format="csr")
    return H@fine[var].values.ravel(),H

@pytest.mark.parametrize("kind",[0,1])
def test_03_100_coarse_consistency_station_affine_restore_original_anchor(kind):
    from ecodata.algorithms.coarse_station_affine_restore import KEY,RECEIPT,bind
    from ecodata.spatial.regridding import uses_unverified_centre_support

    c,d,cal,_,fine=spatial_setup(kind,coarse=True)
    ref=c.parameters["coarse_reference"]
    want=ref[T].values.ravel()
    a=("a",FIRST,["source:0"],{});b=("b",B_AFFINE,["a"],{});cc=("restore",FIRST,["b"],{})
    area=run(c,graph(a)).data.dataset
    z,h=means_grid(area,ref)
    np.testing.assert_allclose(z,want,atol=1e-7,rtol=0)
    direct=run(c,graph(a,b))
    intermediate=direct.data.dataset
    assert uses_unverified_centre_support(intermediate,T)
    assert not direct.report["trace"][-1]["outputs"]["field"]["metadata"]["report"].get(RECEIPT)
    before_error=float(abs(means_grid(intermediate,ref)[0]-want).max());assert before_error>.2
    joined=run(c,graph(a,b,cc))
    restored=joined.data.dataset
    _,pr_b,pr_c=[el["outputs"]["field"]["metadata"]["report"] for el in joined.report["trace"][-3:]]
    assert pr_c["actual_station_affine_only_as_soft_prior"] and pr_c["original_coarse_measured_area_used"]
    assert pr_c["physical_total_conservation_asserted"] is False
    np.testing.assert_allclose(intermediate[T],pr_b["slope"]*area[T]+pr_b["intercept"],atol=1e-10,rtol=0)
    disk=read_artifact(restored,T)
    assert disk.attrs["source_role"]==disk[T].attrs["source_role"]=="model_estimate"
    assert not uses_unverified_centre_support(disk,T)
    u,op=means_grid(disk,ref);np.testing.assert_allclose(u,want,atol=1e-7,rtol=0)
    change=d.copy(deep=True);change[T].values[2,1]+=.93
    da=float(abs(run(replace(c,sources=(wrap(change),)),graph(a,b,cc)).data.dataset[T]-restored[T]).max())
    alter=cal.copy(deep=True);alter["value"].values[[0,4]]+=2.7
    db=float(abs(run(replace(c,parameters=dict(c.parameters,calibration_observations=alter)),graph(a,b,cc)).data.dataset[T]-restored[T]).max())
    assert min(da,db)>.01
    assert float(abs(disk[T]-area[T]).max())>.01
    for invalid,key in ((ref.assign_attrs(split="holdout"),"(?i)locked|protected"),
              (ref.assign_coords(time=ref.time+np.timedelta64(1,"h")),"(?i)actual.*epoch|UTC")):
        with pytest.raises(ValueError,match=key):
            run(replace(c,parameters=dict(c.parameters,coarse_reference=invalid)),graph(a,b,cc))
    detached=read_artifact(intermediate,T)
    # Even attaching a JSON lookalike receipt to a live method request cannot
    # turn numeric values reopened from disk into the original executed chain.
    detached_context=replace(c,sources=(wrap(detached),),parameters={**c.parameters,KEY:pr_b[RECEIPT]})
    # The current earlier guard refuses a detached affine even before the
    # generic area-support check. Require that exact assertion, not any error.
    with pytest.raises(ValueError, match=(
        r"Affine coarse projection needs a live certified modeled-area fit, "
        r"not a detached or centre-estimated field"
    )):
        run(detached_context,graph(("restore",FIRST,["source:0"],{})))
    changed_ref=ref.copy(deep=True);changed_ref[T].values[0,0]+=.44
    with pytest.raises(ValueError,match="different or protected coarse"):
        bind(replace(c,sources=(wrap(intermediate),),parameters={**c.parameters,"coarse_reference":changed_ref}),pr_b[RECEIPT])
    if not kind:
        def changed_run(source=d,**kw):
            return run(replace(c,sources=(wrap(source),),parameters={**c.parameters,**kw}),graph(a,b,cc))
        with pytest.raises(ValueError,match="(?i)distinct original"):
            changed_run(coarse_reference=ref.assign_attrs(source_id=d.attrs["source_id"].upper()))
        with pytest.raises(ValueError,match="(?i)distinct original"):
            changed_run(source=d.assign_attrs(algorithm_id="opaque processed center field"))
        with pytest.raises(ValueError,match="(?i)protected|locked"):
            changed_run(calibration_observations=cal.assign_attrs(split="holdout"))
        with pytest.raises(ValueError,match="(?i)protected|locked"):
            changed_run(coarse_reference=ref.assign_attrs(ecodata_resource_role="acceptance_reference"))
        with pytest.raises(ValueError,match="(?i)actual fine and coarse cell bounds"):
            changed_run(target_grid=fine.drop_vars("lat_bounds"))
    emit("03-100",variant=kind,direct_affine_lost_area_max=before_error,restored_original_anchor_error=float(abs(u-want).max()),
         only_A=da,only_B=db,actual_intermediate_restore=True,detached_B_and_substitute_coarse_refused=True,netcdf=True)
