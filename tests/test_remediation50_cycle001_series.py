"""Persistent witnesses for seven specific previous unconnected directions."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.resource_preparation import prepare
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph, run, area_pair, AREAL
from test_workflow_station_series import dataset, algorithm_context, VAR, PAST, PRESENT, LOCATION

A_DAILY='bias.prior_series_ratio'
B_NEAR='reconstruction.daily_nearest'
B_FFILL='reconstruction.daily_ffill'
A_UNIT='units.harmonize'
A_WEIGHT='fusion.uncertainty_weighted'
A_METPY='raster_task.station.metpy_linear'
B_AFFINE='bias.station_affine'
FALLBACK='fusion.series_missing_fallback'
T='temperature'
STAMP=np.datetime64("2025-06-17T07:32:00","ns")

def emit(ident, **values):
    print("REM50SERIES "+json.dumps(dict(original_id=ident,**values),sort_keys=True))

def bundle(ds):
    return EcoDataBundle(ds)

def readback(ds, variable):
    file,_=artifact(ds,'verified-cycle001-series.nc',variable)
    with xr.open_dataset(BytesIO(file[1])) as result:
        xr.testing.assert_identical(ds[variable],result[variable])
        if 'time_bounds' in ds:
            xr.testing.assert_equal(ds.time_bounds,result.time_bounds)

@pytest.mark.parametrize('start,site',[ (3,(25.12,-107.78)), (6,(25.84,-107.03)) ])
def test_01_014_true_conservative_area_to_station_is_a_hard_guard(start,site):
    original,_,_,target=area_pair()
    original=original.isel(time=slice(start,start+9)).copy(deep=True)
    original[AREAL].values[4]=np.nan
    if 'time_bounds' in original:
        original.time.encoding["units"]=original.time_bounds.encoding["units"]="days since 2000-01-01"
    c=AlgorithmContext((bundle(original),),AREAL,'continuous',tuple(target.lat.values),tuple(target.lon.values),
        parameters={'target_grid':target})
    a=("a","spatial.regrid.conservative",["source:0"],{})
    b=("b",B_FFILL,["a"],{})
    out=run(c,graph(a)).data.dataset
    assert out[AREAL].shape==(9,2,2) and out[AREAL].attrs["spatial_semantics"]=="cell_mean"
    altered=original.copy(deep=True);altered[AREAL].values[2,0,0]+=2.
    aa=run(replace(c,sources=(bundle(altered),)),graph(a)).data.dataset
    change=float(abs(aa[AREAL]-out[AREAL]).max())
    assert change>.49
    independent=dataset("D",9,daily=True,station=True,measured=True,missing=(4,),
        earliest=pd.Timestamp(original.time.values[0])).assign_coords(lat=[site[0]],lon=[site[1]])
    independent.time.encoding["units"]=independent.time_bounds.encoding["units"]="days since 2000-01-01"
    loc=station_target_from_dataset(independent,VAR)
    with pytest.raises(ValueError,match="(?i)conserv|area|support") as exc:
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(replace(c,parameters={**c.parameters,"verified_station_target":loc}),
            graph(a,b),allow_method_replanning=False)
    single=algorithm_context(independent,verified_station_target=loc,with_target=False)
    one=run(single,graph(("b",B_FFILL,["source:0"],{}))).data.dataset
    assert one[VAR].values[4,0,0]==independent[VAR].values[3,0,0]
    readback(out,AREAL);readback(one,VAR)
    emit("01-014",a_only_max=change,independent_B_recovered=1,guard=str(exc.value),netcdf=True,
          area_shape=list(out[AREAL].shape),A_times=[str(out.time.values[0]),str(out.time.values[-1])])

@pytest.mark.parametrize('setting',[(3,1.19,365),(4,1.37,397)])
def test_02_021_actual_prior_ratio_then_real_nearest_day_gap(setting):
    missing,factor,days=setting
    app=dataset("D",12,daily=True,station=True,missing=(missing,))
    old=dataset("D",days,daily=True,station=True,earliest=PAST,split="train")
    measured=dataset("D",days,daily=True,station=True,measured=True,earliest=PAST,split="train")
    # Synthetic controlled independent gauge history; application not used for fit.
    old[VAR].values[:,0,0]=4.2+.4*np.sin(np.arange(days)*.213)+.013*np.arange(days)
    measured[VAR].values[:]=old[VAR].values * factor
    for ds in (app,old,measured):
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    resources=dict(training_reference=measured,historical_simulation=old)
    c=algorithm_context(app,allow_training=True,prior_resources=resources)
    c=prepare(c,resources,None,dict(task="temporal"),input_variable=VAR)
    a=("a",A_DAILY,["source:0"],{})
    b=("b",B_NEAR,["a"],{})
    output=run(c,graph(a,b)).data.dataset
    expected=factor*app[VAR].values[:,0,0]
    expected[missing]=expected[missing-1]
    np.testing.assert_allclose(output[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    src=app.copy(deep=True);src[VAR].values[missing-1,0,0]+=.5
    delta=run(replace(c,sources=(bundle(src),)),graph(a,b)).data.dataset[VAR]-output[VAR]
    np.testing.assert_allclose(delta.values[missing,0,0],factor*.5,rtol=0,atol=1e-10)
    off=c.parameters["fitted_state"].assign_attrs(retained_entity_id="wrong-original-site")
    with pytest.raises(ValueError,match="(?i)coefficients"):
        run(replace(c,parameters={**c.parameters,"fitted_state":off}),graph(a,b))
    bad=app.copy(deep=True);bad.time_bounds.values[missing,1]-=np.timedelta64(1,"h")
    with pytest.raises(ValueError,match="(?i)bound|interval"):
        run(replace(c,sources=(bundle(bad),)),graph(a,b))
    readback(output,VAR)
    emit("02-021",a_only_fill_change=float(delta.values[missing,0,0]),fitted_ratio=factor,training_days=days,
        gap=missing,effects_positive=True,abiotic_precipitation="UTC 24h mm/day, one known site",netcdf=True)

def affine_fixture(replicate=0):
    stamp=STAMP+np.timedelta64(replicate*24,"h")
    y=list(31.14+np.arange(6)*.08);x=list(112.94+np.arange(6)*.09)
    q,w=np.indices((len(y),len(x)))
    physical=dict(units="K",physical_variable="air_temperature",data_kind="continuous",
        spatial_semantics="grid_estimate",temporal_semantics="instantaneous")
    def field(values,ids):
        return xr.Dataset({T:(("lat","lon"),values,physical.copy())},
            coords=dict(lat=y,lon=x,time=xr.DataArray(stamp,attrs={"time_basis":"UTC"})),
            attrs=dict(crs="EPSG:4326",source_role="model_estimate",source_id=ids,time_basis="UTC"))
    first=field(283.4+.41*q+.38*w+.043*q*w+.13*np.sin(w),f"2025-model-temperature-one-{replicate}")
    second=field(284.2+.43*q+.33*w+.021*q*w+.07*np.sin(q),f"2025-model-temperature-two-{replicate}")
    for p,s in ((first,.47+.023*q+.013*w),(second,.68+.015*q+.024*w)):
        p[T].attrs['uncertainty_variable']='uncertainty'
        p['uncertainty']=(("lat","lon"),s,dict(units="K",uncertainty_kind="standard_deviation"))
    pos=[(1.2,1.4),(1.7,2.3),(2.35,3.35),(3.8,3.5),(4.2,1.6),(2.55,2.17)]
    q1,w1=np.asarray(pos).T
    observed=280+.55*q1+.74*w1+.11*q1*w1+.04*np.sin(q1)+.18*replicate
    times=[pd.Timestamp(stamp).isoformat()+"Z"]*len(q1)
    tab=pd.DataFrame(dict(latitude=y[0]+.08*q1,longitude=x[0]+.09*w1,time=times,
        value=observed,station_id=[f"cal-{replicate}-{i}" for i in range(len(q1))],
        variable="air_temperature",unit="K",split="train",qc_flag="VALID",source_role="measured"))
    cal=table_dataset(tab,crs="EPSG:4326").assign_attrs(source_id=f"original-independent-cal-network-{replicate}",
        source_role="measured",time_basis="UTC",temporal_semantics="instantaneous",split="train",
        ecodata_resource_role="calibration_observations",ecodata_resource_provenance="measured",
        ecodata_resource_for=first.attrs["source_id"],ecodata_resource_variable=T)
    return first,second,cal,tab

def make_affine_inputs(operator,c):
    first,second,cal,tab=c
    t=first.time.values
    if operator==A_UNIT:
        first=first.drop_vars('uncertainty')
        first[T].attrs.pop('uncertainty_variable')
        first[T].values[:]=(first[T].values-273.15)*1.8+32
        first[T].attrs['units']='degF'
        sources=(first,);args={'target_unit':'K'};axes=(tuple(first.lat.values),tuple(first.lon.values));settings={}
    elif operator==A_METPY:
        first=first.drop_vars('uncertainty')
        first[T].attrs.pop('uncertainty_variable')
        y=np.linspace(float(first.lat.min())+.019,float(first.lat.max())-.022,7)
        x=np.linspace(float(first.lon.min())+.013,float(first.lon.max())-.027,8)
        target=xr.Dataset(coords=dict(lat=y,lon=x,time=xr.DataArray(t,attrs={"time_basis":"UTC"})),
                          attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="verified-interior-target"))
        sources=(first,);args={};axes=(tuple(y),tuple(x));settings={'target_grid':target}
    else:
        sources=(first,second);args={};axes=(tuple(first.lat.values),tuple(first.lon.values));settings={}
    ctx=AlgorithmContext(tuple(map(bundle,sources)),T,'continuous',*axes,
        parameters={**settings,"calibration_observations":cal,"observation_crs":"EPSG:4326"})
    return sources,cal,tab,ctx,args

@pytest.mark.parametrize("ident,operator",[("02-010",A_WEIGHT),("02-025",A_METPY),("02-030",A_UNIT)])
@pytest.mark.parametrize("replicate",[0,1])
def test_affine_uses_actual_preprocessed_field_and_separate_station_values(ident,operator,replicate):
    sources,cal,tab,c,args=make_affine_inputs(operator,affine_fixture(replicate))
    a=("a",operator,[f"source:{i}" for i in range(len(sources))],args)
    b=("b",B_AFFINE,["a"],{})
    base=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    assert np.isfinite(out[T]).all() and out.time.values==sources[0].time.values
    x1,y1=[xr.DataArray(tab[k].values,dims="obs") for k in ('longitude','latitude')]
    sample=base[T].interp(lat=y1,lon=x1).values
    s,i=np.polyfit(sample,tab.value.to_numpy(float),1)
    np.testing.assert_allclose(out[T],s*base[T]+i,rtol=0,atol=1e-8)
    moved=sources[0].copy(deep=True);moved[T].values[2:4,1:3]+=.85
    revised=run(replace(c,sources=(bundle(moved),*c.sources[1:])),graph(a,b)).data.dataset
    a_effect=float(abs(revised[T]-out[T]).max())
    assert a_effect>.05
    other=cal.copy(deep=True);other['value'].values[:]+=.42
    fit=run(replace(c,parameters={**c.parameters,"calibration_observations":other}),graph(a,b)).data.dataset
    np.testing.assert_allclose(fit[T]-out[T],.42,rtol=0,atol=1e-8)
    wrong=cal.copy(deep=True);wrong.time.values[:]=[pd.Timestamp(sources[0].time.values+np.timedelta64(17,"m")).isoformat()+"Z"]*len(tab)
    with pytest.raises(ValueError,match="(?i)time|epoch|UTC"):
        run(replace(c,parameters={**c.parameters,"calibration_observations":wrong}),graph(a,b))
    held=cal.copy(deep=True).assign(split=cal.split.astype(object))
    held["split"].values[-1]="holdout"
    hidden_shift=held.copy(deep=True);hidden_shift["value"].values[-1]+=10_000.
    def from_table(table):
        return run(replace(c,parameters={**c.parameters,"calibration_observations":table}),graph(a,b)).data.dataset
    xr.testing.assert_identical(from_table(held)[T],from_table(hidden_shift)[T])
    if operator==A_WEIGHT:
        # Neither actually weighted model, including the non-primary model, may
        # also name the separately declared raw station calibration cohort.
        for source in sources:
            bad=cal.assign_attrs(source_id=" " + source.attrs["source_id"].upper() + " ")
            with pytest.raises(ValueError,match="(?i)distinct.*(station|source)|independent.*(station|source)"):
                from_table(bad)
        with pytest.raises(ValueError,match="(?i)weighted.*independent|independent.*calibration"):
            run(replace(c,parameters={},observations=tab.assign(time=pd.to_datetime(tab.time,utc=True))),graph(a,b))
    readback(out,T)
    emit(ident,a_only_max=a_effect,independent_B_shift_K=.42,netcdf=True,wrong_UTC_refused=True,
         holdout_values_ignored=True,aliased_weighted_station_refused=operator==A_WEIGHT,
         epoch=str(out.time.values),shape=list(out[T].shape))

@pytest.mark.parametrize("donor_position",[0,1])
def test_02_033_true_unit_conversion_with_original_daily_donor_and_frozen_acceptance(tmp_path,donor_position):
    from ecodata.desktop import field_workflows as workflows,workflow_sampling
    from ecodata.desktop.scan import inventory
    from test_workflow_sampling import fixture
    folder=tmp_path/"ordinary";folder.mkdir()
    changed=tmp_path/"change-A";changed.mkdir()
    def package(path,amount):
        scan,row=fixture(path,days=45+10*donor_position)
        p=path/"input.nc"
        with xr.open_dataset(p) as loaded:
            original=loaded.load()
        original.precipitation.values[0,0,0]=amount
        original.to_netcdf(p)
        scan["signature"]=tuple(inventory(path))
        return scan,row
    raw=4.+.2*donor_position
    scan,row=package(folder,raw)
    graphdef=row["graph"]
    convert,fill,_=graphdef["nodes"]
    assert convert["algorithm"]==A_UNIT and fill["algorithm"]==FALLBACK
    # Keep the desktop original registered graph, including the return unit conversion.
    locked=workflow_sampling.prepare(scan,row,platform_registry()).lock
    workflows.verify(scan,[row]); assert row["field_trial_passed"],row["field_trials"]
    final=workflows.selected_result(scan,row,provider=lambda _:pytest.fail("No external model call"))
    p,=final["original_report"]
    assert p["output_read_back"] and p["formal_acceptance"]["lock"]["id"]==locked.signature
    trace=p["trace"]
    assert any(t["operation"]==FALLBACK for t in trace)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as nc:
        np.testing.assert_allclose(nc.precipitation.values[:2,0,0],[raw,7.])
    moved_scan,moved_row=package(changed,raw+.7)
    workflows.verify(moved_scan,[moved_row]); assert moved_row["field_trial_passed"]
    edited=workflows.selected_result(moved_scan,moved_row,provider=lambda _:pytest.fail("No external model call"))
    with xr.open_dataset(BytesIO(edited["files"][0][1])) as nc:
        np.testing.assert_allclose(nc.precipitation.values[:2,0,0],[raw+.7,7.])
    emit("02-033",scope="desktop Verify/Select (fixture supplied exact graph)",A_present=True,a_only_change=.7,
        product_native_unit="mm/day",retained=raw,filled=7.,netcdf=True,locked_days=len(locked.days))



def fallback_context(replicate=0):
    # Same known physical station: independent primary and fallback model series
    # with their actual native gaps and a third earlier measured series.
    start=["2025-04-01","2025-06-11"][replicate]
    past=["2023-01-02","2022-05-27"][replicate]
    n=44+10*replicate
    primary_id="Original model primary"
    fallback_id="Independently generated model donor"
    measured_id="Independent original survey gauge"
    def make(ident,when,count,values,role,flag=None):
        tm=pd.date_range(when,periods=count,freq="D")
        attrs=dict(units="mm/day",physical_variable="precipitation_amount",physical_definition="native 24 hour UTC precipitation depth",
            spatial_semantics="point",temporal_semantics="accumulation",time_basis="UTC",source_role=role)
        ds=xr.Dataset({VAR:("time",values,attrs),"time_bounds":(("time","bounds"),np.c_[tm.values,(tm+pd.Timedelta(days=1)).values])},
            coords=dict(time=tm,lat=LOCATION[0],lon=LOCATION[1]),
            attrs=dict(source_id=ident,source_role=role,entity_id="G-precip-068",time_basis="UTC",crs="EPSG:4326"))
        ds.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
        if flag:
            ds.attrs.update(split="train",ecodata_resource_role=flag,
                ecodata_resource_for=ident if role!="measured" else primary_id,ecodata_resource_variable=VAR)
        return ds
    def values(k,a):
        z=np.arange(k);return 9.+.021*z+.53*np.sin(z*.23+a)+a
    primary=values(13,0.); primary[[4,9]]=np.nan
    donor=values(13,1.6)
    old=values(n,.2); old[[9,18,20,38]]=np.nan
    old_donor=values(n,2.+.25*replicate)
    measured=values(n,3.3)+.043*np.cos(np.arange(n)*.31)
    orig=make(primary_id,start,13,primary,"forecast")
    help_now=make(fallback_id,start,13,donor,"model_estimate")
    hist=make(primary_id,past,n,old,"forecast","historical_simulation")
    helper=make(fallback_id,past,n,old_donor,"model_estimate","historical_fallback_simulation")
    gauge=make(measured_id,past,n,measured,"measured","training_reference")
    prior=dict(historical_simulation=hist,historical_fallback_simulation=helper,training_reference=gauge)
    target=station_target_from_dataset(gauge,VAR)
    ctx=AlgorithmContext((bundle(orig),bundle(help_now)),VAR,"continuous",
        parameters=dict(prior_resources=prior,verified_station_target=target))
    a=("a",FALLBACK,["source:0","source:1"],dict(primary_index=0))
    b=("b",A_DAILY,["a"],{})
    return ctx,a,b,prior,target

@pytest.mark.parametrize("replicate",[0,1])
def test_02_049_same_prefix_two_model_rain_fallback_replay_then_ratio(replicate):
    c,a,b,prior,site=fallback_context(replicate)
    if replicate:
        a=(a[0],a[1],a[2][::-1],dict(primary_index=1))
    original,donor=[z.dataset for z in c.sources]
    p,peer,obs=[prior[k] for k in ("historical_simulation","historical_fallback_simulation","training_reference")]
    previous=np.where(np.isfinite(p[VAR]),p[VAR],peer[VAR])
    fitted=float(obs[VAR].sum())/previous.sum()
    seen=run(c,graph(a,b))
    out=seen.data.dataset
    correct=fitted*np.where(np.isfinite(original[VAR]),original[VAR],donor[VAR])
    np.testing.assert_allclose(out[VAR],correct,rtol=0,atol=1e-10)
    assert out.attrs["source_role"] in {"forecast","model_estimate"}
    proof=seen.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[FALLBACK] and proof["historical_fallback_added"]==4
    assert proof["application_fallback_added"]==2 and not proof["used_application_values_for_fitting"]
    p2=donor.copy(deep=True);p2[VAR].values[4]+=.7
    switch=run(replace(c,sources=(c.sources[0],bundle(p2))),graph(a,b)).data.dataset
    dx=switch[VAR]-out[VAR]
    np.testing.assert_allclose(dx.values[4],fitted*.7,rtol=0,atol=1e-10)
    assert np.flatnonzero(abs(dx.values)>1e-9).tolist()==[4]
    peer2=peer.copy(deep=True);peer2[VAR].values[9]+=1.7
    history=run(replace(c,parameters={**c.parameters,"prior_resources":dict(prior,historical_fallback_simulation=peer2)}),graph(a,b)).data.dataset
    assert float(abs(history[VAR]-out[VAR]).max())>.04
    readback(out,VAR)
    emit("02-049",a_only_fill_change=float(dx.values[4]),fitted_ratio=fitted,prior_donor_only_max=float(abs(history[VAR]-out[VAR]).max()),
         early_days=p.sizes["time"],actual_filled=2,independent_measured=True,reference_shift_measured=False,netcdf=True)

@pytest.mark.parametrize("violation",["late", "wrong_site","held","fake_measured","alias_current", "unmatched_donor", "prefit","optout","wrong_interval"])
def test_02_049_replay_refuses_shortcuts(violation):
    c,a,b,prior,_=fallback_context()
    m={**c.parameters}
    if violation=="late":
        r=prior["training_reference"];delta=np.timedelta64(900,"D")
        q=r.assign_coords(time=r.time.values+delta);q.time.attrs.update(r.time.attrs)
        q=q.assign(time_bounds=r.time_bounds+delta);prior["training_reference"]=q;msg="(?i)earlier|application"
    elif violation=="wrong_site":
        prior["historical_fallback_simulation"]=prior["historical_fallback_simulation"].assign_attrs(entity_id="different-station");msg="(?i)same station"
    elif violation=="held":
        prior["training_reference"]=prior["training_reference"].assign_attrs(split="holdout");msg="(?i)split=train|protected"
    elif violation=="fake_measured":
        prior["training_reference"]=prior["training_reference"].assign_attrs(source_role="model_estimate");msg="(?i)measured"
    elif violation=="alias_current":
        ds=c.sources[1].dataset.assign_attrs(source_id=c.sources[0].dataset.attrs["source_id"].upper())
        c=replace(c,sources=(c.sources[0],bundle(ds)));msg="(?i)distinct"
    elif violation=="unmatched_donor":
        del prior["historical_fallback_simulation"];msg="(?i)historical_fallback_simulation"
    elif violation=="optout":
        b=(b[0],b[1],b[2],dict(replay_training_prefix=False));msg="(?i)same-prefix"
    elif violation=="wrong_interval":
        q=prior["historical_fallback_simulation"].copy(deep=True);q.time_bounds.values[3,1]-=np.timedelta64(1,"h")
        prior["historical_fallback_simulation"]=q;msg="(?i)bounds|interval"
    else:
        payload=xr.Dataset(dict(mean_ratio=xr.DataArray(2.)),attrs={"unit":"mm/day",
            "calibration_source_id":"Original model primary","training_end":"2023-02-11"})
        m["fitted_state"]=payload;msg="(?i)pre-fitted|state"
    with pytest.raises(ValueError,match=msg):
        run(replace(c,parameters=m),graph(a,b))


@pytest.mark.parametrize("operator",[A_UNIT,A_METPY])
def test_ordinary_named_collocated_calibration_file_bind(tmp_path,operator):
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    sources,cal,tab,c,args=make_affine_inputs(operator,affine_fixture())
    sources[0].to_netcdf(tmp_path/"a-raw.nc")
    cal.to_netcdf(tmp_path/"b-independent-station.nc")
    if operator==A_METPY:
        target=c.parameters["target_grid"].copy(deep=True)
        target["geometry"]=(("lat","lon"),np.zeros((len(target.lat),len(target.lon))),dict(units="1"))
        target.to_netcdf(tmp_path/"c-verified-geometry.nc")
    sc,_=Scanner().scan(tmp_path)
    ids={}
    checked={}
    for idx,record in enumerate(sc["rows"],1):
        wanted={"a-raw.nc":T,"b-independent-station.nc":"value","c-verified-geometry.nc":"geometry"}[record["name"]]
        name=next(f"D{idx}.F{j}" for j,f in enumerate(record["fields"],1) if f["name"]==wanted)
        ids[record["name"]]=name
        checked[name]=dict(variable_name=wanted)
    originals=[ids["a-raw.nc"]]
    if operator==A_METPY:
        originals.append(ids["c-verified-geometry.nc"])
    proto=make_field_workflow_protocol(sc,dict(fields=originals),{},checked)
    include_training_resources(sc,proto,checked)
    nodes=graph(("a",operator,[ids["a-raw.nc"]],args),("b",B_AFFINE,["a"],{}))
    options=dict(graph=nodes,variable=T)
    if operator==A_METPY:
        options["resource_bindings"]=dict(target_grid=ids["c-verified-geometry.nc"])
    row=field_workflow_option(options,dict(id="known-same-UTC-affine",field_workflow_protocol=proto))
    assert row.get("resource_bindings",{}).get("calibration_observations") is None
    verify(sc,[row])
    assert row.get("field_trial_passed"),row["field_trials"]
    out=selected_result(sc,row)
    p,=out["original_report"]
    assert p["output_read_back"]
    proof=next(r["outputs"]["field"]["metadata"]["report"] for r in p["trace"] if r["operation"]==B_AFFINE)
    assert proof["scoped_calibration_observations"] and proof["reference_used"] is False
    with xr.open_dataset(BytesIO(out["files"][0][1])) as f:
        desired=run(c,graph(("a",operator,["source:0"],args),("b",B_AFFINE,["a"],{}))).data.dataset
        np.testing.assert_allclose(f[T],desired[T],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(f.time,desired.time)
    emit("02-030" if operator==A_UNIT else "02-025",additional="ordinary_automatic_named_calibration",netcdf=True)
