"""C11 exact supports; native registry witnesses on two independent physical fixtures."""
from dataclasses import replace
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_fix50_cycle003_fusion_pairs import swap
from test_fix50_cycle008_fusion_pairs import setup_native
from test_fix50_cycle009_fusion_pairs import area_stations
from test_fix50_cycle010_fusion_pairs import height_inputs,log,saved
from test_remediation50_cycle010_spatial import cressman_case

SEALED=os.getenv("FUSION_C11_SEALED")=="1"
U3="station.pykrige_universal3d"
U2="station.pykrige_universal"
RES="fusion.residual"
QDM="bias.xsdba_qdm"
PRIMARY="fusion.primary_weighted_mean"
SEM="temporal.semantic_resample"
LINEAR="station.metpy_linear"
PCHIP="raster_task.pchip"
NEAR="baseline.temporal_nearest"
IDW="fusion.idw"
MED="baseline.temporal_hour_median"
HEIGHT_GRID="pchip_height_target_grid"
FAIL=(DAGError,SchemaError,ValueError)


def just(op,opts=None):return ("A",op,["source:0"],opts or {})


def station_peer(rows,**attrs):
    return table_dataset(rows,crs=rows.attrs.get("crs","EPSG:4326")).assign_attrs({**rows.attrs,**attrs})


def input_pair(ctx,second):
    return replace(ctx,sources=(ctx.sources[0],EcoDataBundle(second)))


def actual_difference(p,q,v):
    return float(abs(p[v]-q[v]).max())


@pytest.mark.parametrize("i",[0,1])
def test_universal3d_residual_selects_from_two_actual_levels_only_using_independent_rows(i):
    c,raw,ref,rows,height=height_inputs(i);v=c.variable
    src=run(c,graph(just(U3))).data.dataset
    assert src.z.size==2 and src.time.ndim==0
    rows.attrs.update(physical_definition=src[v].attrs["physical_definition"])
    peer=station_peer(rows)
    exact=input_pair(c,peer)
    a=just(U3);b=("B",RES,["A","source:1"],{})
    flow=graph(a,b)
    from ecodata.algorithms.workflow_station_ports import checked_observation_parent
    one=replace(c,parameters={**c.parameters,"target_z":[height]})
    manually_typed=input_pair(one,checked_observation_parent(peer,field_metadata={}).assign_attrs(physical_definition=rows.attrs["physical_definition"],vertical_datum=rows.attrs["vertical_datum"]))
    preexisting=run(manually_typed,flow).data.dataset
    assert preexisting.z.item()==height and np.isfinite(preexisting[v]).all()
    if SEALED:
        with pytest.raises(FAIL) as e:run(exact,flow)
        log("10-098",i,baseline_full_refusal=str(e.value),A_actual_levels=list(src.z.values),baseline_manually_typed_single_numeric=True)
        return
    r=run(exact,flow);out=r.data.dataset
    proof=backend_report(r,RES)
    assert proof["selected_height_m"]==height and proof["independent_measured_cohort"]
    assert out.z.item()==height and out.z.attrs["vertical_datum"]==rows.attrs["vertical_datum"] and "kriging_variance" not in out
    np.testing.assert_allclose(out.background_value,src[v].sel(z=height),atol=1e-12,rtol=0)
    np.testing.assert_allclose(out[v],out.background_value+out.residual_correction,atol=1e-12,rtol=0)
    changed=c.observations.copy();changed.loc[8:14,"value"]+=1.23
    altered=run(replace(exact,observations=changed),flow).data.dataset
    independent=run(input_pair(c,station_peer(rows.assign(value=rows.value+.62))),flow).data.dataset
    da,db=actual_difference(out,altered,v),actual_difference(out,independent,v)
    assert da>.02 and db==pytest.approx(.62)
    assert float(abs(out.residual_correction-altered.residual_correction).max())>.05
    for wrong in (peer.assign(z=peer.z+10.),peer.assign_attrs(vertical_datum="different datum"),
                 station_peer(rows.assign(time=pd.to_datetime(rows.time)+pd.Timedelta(minutes=15))), peer.assign_attrs(partition="holdout"),
                 peer.assign(unit=xr.full_like(peer.unit,"C")),peer.assign_attrs(source_id=c.observations.attrs["source_id"])):
        with pytest.raises(FAIL):run(input_pair(c,wrong),flow)
    with pytest.raises(FAIL):run(input_pair(swap(c,src),peer),graph(("B",RES,["source:0","source:1"],{})))
    f=saved(out,v);np.testing.assert_array_equal(f[v],out[v]);assert f.z.item()==height and f.time.values==out.time.values
    log("10-098",i,baseline_manually_typed_single_numeric=True,A_only_B_residual_K=da,B_measured_only_K=db,metres=height,netcdf=True)


@pytest.mark.parametrize("i",[0,1])
def test_universal3d_pchip_existing_one_level_and_distinct_approved_multilevel_route(i):
    c,raw,_,_,height=height_inputs(i);v=c.variable
    native=c.parameters["target_grid"]
    y=np.linspace(float(native.lat[0])+.013,float(native.lat[-1])-.024,4)
    x=np.linspace(float(native.lon[0])+.028,float(native.lon[-1])-.015,4)
    a=just(U3);b=("B",PCHIP,["A"],{})
    f=graph(a,b)
    one=replace(c,target_lat=tuple(y),target_lon=tuple(x),parameters={**c.parameters,"target_z":[height]})
    single=run(one,f).data.dataset
    assert single.z.item()==height and single[v].shape==(4,4)
    target=xr.Dataset(coords=dict(lat=y,lon=x,time=raw.time,
         z=xr.DataArray(height,attrs={"units":"m","vertical_datum":c.observations.attrs["vertical_datum"]})),
         attrs=dict(crs="EPSG:4326",source_id="independent spatial reporting geometry",source_role="target_geometry",time_basis="UTC"))
    full=replace(c,parameters={**c.parameters,HEIGHT_GRID:target})
    src=run(full,graph(a)).data.dataset
    assert len(src.z)==2
    if SEALED:
        with pytest.raises(FAIL) as e:run(full,f)
        log("11-042",i,baseline_full_refusal=str(e.value),baseline_single_level_numeric=True)
        return
    out=run(full,f).data.dataset
    plane=src[v].sel(z=height)
    expect=PchipInterpolator(plane.lon,PchipInterpolator(plane.lat,plane,axis=0,extrapolate=False)(y),axis=1,extrapolate=False)(x)
    np.testing.assert_allclose(out[v],expect,rtol=0,atol=1e-10)
    assert out.z.item()==height and out.time.item()==src.time.item() and "kriging_variance" not in out
    assert out.z.attrs["vertical_datum"]==target.z.attrs["vertical_datum"]
    obs=c.observations.copy();obs.loc[8:14,"value"]+=1.29
    da=actual_difference(run(replace(full,observations=obs),f).data.dataset,out,v);assert da>.04
    for g in (target.assign_coords(time=target.time+np.timedelta64(5,"m")),
              target.assign_coords(z=target.z.assign_attrs(units="hPa")),
              target.assign_coords(z=target.z.assign_attrs(vertical_datum="other vertical datum")),
              target.assign_coords(z=target.z+17),target.assign_attrs(partition="holdout"),
              target.assign_coords(lat=native.lat,lon=native.lon)):
        with pytest.raises(FAIL):run(replace(full,parameters={**full.parameters,HEIGHT_GRID:g}),f)
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);assert disk.z.item()==height
    log("11-042",i,A_only_changes_new_interior_K=da,B_uses_approved_geometry_only=True,selected_m=height,
        baseline_single_level_numeric=True,netcdf=True)


@pytest.mark.parametrize("i",[0,1])
def test_nearest_recovers_true_model_donor_for_independent_target_idw_not_measurements(i):
    c,raw,_,fine,_=setup_native("09-023",i);v=c.variable
    clock=raw.time.values+np.arange(4)*np.timedelta64(1,"h")
    native=raw.drop_vars("time").assign_coords(time=("time",clock,{"time_basis":"UTC"})).assign_attrs(source_role="simulation")
    z=np.stack([raw[v].values+.3*j for j in range(4)])
    pos=(1,2,3);z[pos]=np.nan
    native[v]=(("time","lat","lon"),z,dict(raw[v].attrs,source_role="simulation"))
    tgt=fine.drop_vars(list(fine.data_vars)).assign_coords(time=xr.DataArray(clock[1],attrs={"time_basis":"UTC"}))
    for ax in ("lat","lon"):tgt[ax].attrs.pop("bounds",None)
    c=replace(swap(c,native),parameters={"target_grid":tgt})
    a=just(NEAR);b=("B",IDW,["A"],{})
    live=run(c,graph(a)).data.dataset
    assert live[v].values[pos]==native[v].values[0,2,3]
    f=graph(a,b)
    if SEALED:
        with pytest.raises(FAIL) as e:run(c,f)
        log("11-045",i,baseline_refusal=str(e.value),A_native_restored_model_cell=True)
        return
    out=run(c,f);d=out.data.dataset
    assert backend_report(out,IDW)["actual_model_donor_temporal_method"]==NEAR
    assert backend_report(out,IDW)["independent_measured_donors_created"] is False
    assert d[v].attrs["source_role"]=="model_estimate" and d.original_model_donor_was_nearest_filled.sum()==1
    raw2=native.copy(deep=True);raw2[v].values[0,2,3]+=1.25
    da=actual_difference(run(swap(c,raw2),f).data.dataset,d,v);assert da>.06
    for g in (tgt.assign_coords(time=tgt.time+np.timedelta64(11,"m")),
              tgt.assign_coords(time=native.time.isel(time=2)),tgt.assign_attrs(partition="holdout")):
        with pytest.raises(FAIL):run(replace(c,parameters={"target_grid":g}),f)
    with pytest.raises(FAIL):run(swap(c,native.assign_attrs(source_role="measured")),f)
    with pytest.raises(FAIL):run(c,graph(just(IDW)))
    disk=saved(d,v);np.testing.assert_array_equal(disk[v],d[v])
    np.testing.assert_array_equal(disk.original_model_donor_was_nearest_filled,d.original_model_donor_was_nearest_filled)
    log("11-045",i,A_recovered_modeled_donor_only_K=da,B_geometry_only=True,actual_nearest_donor_not_measured=True,netcdf=True)


@pytest.mark.parametrize("i",[0,1])
def test_actual_linear_on_measured_hourly_interval_means_then_genuine_aggregation(i):
    d,q,g,c,v=cressman_case(i)
    width=3+i
    a=just(LINEAR);b=("B",SEM,["A"],{"target_time_frequency":f"{width}h"})
    f=graph(a,b)
    if SEALED:
        with pytest.raises(FAIL) as e:run(c,f)
        log("11-046",i,baseline_refusal=str(e.value),explicit_actual_hour_windows=len(d.time))
        return
    r=run(c,f);out=r.data.dataset
    # Independently evaluate the official same MetPy linear kernel at each original measured period.
    from ecodata.algorithms.open_source_stations import station_inputs,metpy_geometry_context
    from metpy.interpolate import interpolate_to_points
    predictions=[]
    for j,t in enumerate(d.time.values):
        rows=q.loc[q.time==t].copy()
        local=replace(swap(c,d.isel(time=j)),observations=rows)
        _,_,_,train,points,query,_,_=station_inputs(metpy_geometry_context(local))
        x=interpolate_to_points(points,train.value.to_numpy(float),query,interp_type="linear")
        predictions.append(x.reshape((g.lat.size,g.lon.size)))
    values=np.stack(predictions).reshape(4,width,g.lat.size,g.lon.size).mean(1)
    true_bounds=d.time_bounds.values.reshape(4,width,2)[:,[0,-1],[0,1]]
    np.testing.assert_allclose(out[v],values,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,true_bounds)
    assert backend_report(r,SEM)["actual_hourly_linear_interval_products_used"]
    shifted=q.copy(deep=True);shifted.loc[shifted.time==d.time.values[2],"value"]+=1.92
    out2=run(replace(c,observations=shifted),f).data.dataset
    delta=(out2[v]-out[v]).values
    np.testing.assert_allclose(delta[0],1.92/width,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(delta[1:],0)
    # Mutate geometry-carrier numeric values; station fits and downstream output must stay identical.
    changed=d.copy(deep=True);changed[v].values+=2.70
    np.testing.assert_array_equal(run(swap(c,changed),f).data.dataset[v],out[v])
    for wrong in (q.assign(interval_start=q.interval_start-np.timedelta64(15,"m")),q.assign(unit="degC"),
                  q.drop(index=q.index[1]),q.assign(split="holdout"),q.assign(interval_end=q.interval_end+np.timedelta64(17,"m"))):
        with pytest.raises(FAIL):run(replace(c,observations=wrong),f)
    instant=q.copy();instant.attrs["temporal_semantics"]="instantaneous"
    with pytest.raises(FAIL):run(replace(c,observations=instant),f)
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);np.testing.assert_array_equal(disk.time_bounds,true_bounds)
    log("11-046",i,A_one_original_measured_hour_changes_new_B_mean_K=float(delta[0].max()),
        B_consumes_actual_A_only=True,source_hours=len(d.time),B_hours_per_window=width,netcdf=True)


def intervals(i):
    d,old,g,c,v=cressman_case(i);width=3+i
    d.attrs.update(source_role="forecast")
    d[v].attrs.update(source_role="forecast",temporal_semantics="interval_mean",
                      physical_definition="matching dry-air temperature mean over the declared UTC interval")
    end=d.time_bounds.values[:,1].reshape(-1,width)[:,-1]
    lo=d.time_bounds.values[:,0].reshape(-1,width)[:,0]
    rows=[]
    for j,(start,stop) in enumerate(zip(lo,end)):
        t=d.isel(time=j).assign_coords(time=stop).drop_vars("time_bounds")
        q=area_stations(t,v,i)
        q["latitude"]=np.linspace(float(t.lat[0])+.005,float(t.lat[-1])-.005,5).repeat(5)
        q["longitude"]=np.tile(np.linspace(float(t.lon[0])+.005,float(t.lon[-1])-.005,5),5)
        q["time"]=stop;q["interval_start"]=start;q["interval_end"]=stop
        q["value"]+=.44*j+np.arange(len(q))*.053
        q["station_id"]="independent period integrating instrument "+q.station_id
        rows.append(q)
    measured=pd.concat(rows,ignore_index=True);measured.attrs.update(rows[0].attrs,
        source_id="independent original interval-measuring thermometers",temporal_semantics="interval_mean",
        physical_definition=d[v].attrs["physical_definition"])
    return d,measured,g,replace(swap(c,d),observations=None,parameters={}),v,width


@pytest.mark.parametrize("i",[0,1])
def test_real_semantic_mean_residual_needs_matching_actual_measured_periods(i):
    d,rows,g,c,v,width=intervals(i);a=just(SEM,{"target_time_frequency":f"{width}h"})
    b=("B",RES,["A","source:1"],{})
    exact=input_pair(c,station_peer(rows))
    f=graph(a,b)
    source=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(source[v],d[v].values.reshape(4,width,d.lat.size,d.lon.size).mean(1),atol=1e-10,rtol=0)
    if SEALED:
        with pytest.raises(FAIL) as e:run(exact,f)
        log("11-048",i,baseline_refusal=str(e.value),A_completed_actual_intervals=4)
        return
    r=run(exact,f);out=r.data.dataset
    assert backend_report(r,RES)["verified_independent_same_UTC_measured_intervals"]
    np.testing.assert_array_equal(out.time_bounds,source.time_bounds)
    np.testing.assert_array_equal(out.background_value,source[v])
    np.testing.assert_allclose(out[v],out.background_value+out.residual_correction,atol=1e-10,rtol=0)
    change=d.copy(deep=True);change[v].values[2,2,2]+=2.10
    ad=run(input_pair(swap(c,change),station_peer(rows)),f).data.dataset
    peer=station_peer(rows.assign(value=rows.value+.51))
    bd=run(input_pair(c,peer),f).data.dataset
    da=actual_difference(out,ad,v);db=actual_difference(out,bd,v)
    assert da>.08 and db==pytest.approx(.51)
    np.testing.assert_array_equal(ad[v].isel(time=slice(1,None)),out[v].isel(time=slice(1,None)))
    np.testing.assert_allclose(bd[v]-out[v],.51,atol=1e-10,rtol=0)
    for g in (station_peer(rows.assign(interval_start=rows.interval_start+np.timedelta64(9,"m"))),
              station_peer(rows.assign(interval_end=rows.interval_end+np.timedelta64(7,"m"))),
              station_peer(rows,temporal_semantics="instantaneous"),station_peer(rows.assign(unit="degC")),
              station_peer(rows.assign(split="holdout")),station_peer(rows,source_id=d.attrs["source_id"])):
        with pytest.raises(FAIL):run(input_pair(c,g),f)
    with pytest.raises(FAIL):run(input_pair(swap(c,source),station_peer(rows)),graph(("B",RES,["source:0","source:1"],{})))
    for bad in ("1s","1h","3MS"):
        with pytest.raises(FAIL,match="Interval residual"):
            run(exact,graph(just(SEM,{"target_time_frequency":bad}),b))
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);np.testing.assert_array_equal(disk.time_bounds,source.time_bounds)
    log("11-048",i,A_only_B_same_window_K=da,B_independent_measured_window_only_K=db,complete_windows=4,width_h=width,netcdf=True)


def qdm_scene(i):
    from test_batch006_bilinear_quantile_replay import data
    from test_batch029_grid_gap_qdm import context
    app=data("2025-06-01" if not i else "2026-02-01",42,"application")
    hist=data("2022-06-01" if not i else "2023-02-01",80,"historical_simulation")
    obs=data("2022-06-01" if not i else "2023-02-01",80,"historical_simulation")
    from test_batch006_bilinear_quantile_replay import VAR as v
    app.attrs.update(source_role="simulation")
    hist.attrs.update(source_role="simulation")
    obs.attrs.update(source_id="distinct independently measured earlier Celsius-translated to K centres",
                     source_role="measured",ecodata_resource_provenance="measured",ecodata_resource_role="training_reference")
    k=np.arange(80)[:,None,None];dy,dx=np.indices(obs[v].shape[-2:])
    obs[v].values[:]=284.29+.74*np.sin(k*.22+.31*i)+.27*np.cos(k*.29)+.022*k+.18*dy+.11*dx
    peer=app.copy(deep=True).assign_attrs(source_id="independent atmospheric simulation for the same UTC windows",source_role="forecast")
    k=np.arange(len(app.time))[:,None,None];dy,dx=np.indices(peer[v].shape[-2:])
    peer[v].values[:]=279.7+.44*np.sin(k*.3-.2*i)+.09*dy**2+.34*dx
    h={"prior_resources":{"historical_simulation":hist,"training_reference":obs},
       "historical_simulation":hist[v].assign_attrs(split="train",source_id=hist.attrs["source_id"]),
       "training_reference":obs[v].assign_attrs(split="train",source_id=obs.attrs["source_id"]),
       "calibration_source_id":app.attrs["source_id"]}
    return app,peer,context(app,h),v


@pytest.mark.parametrize("i",[0,1])
def test_complete_qdm_then_fixed_independent_timed_model_weighting_existing_or_repaired(i):
    app,peer,c,v=qdm_scene(i)
    a=just(QDM,dict(nquantiles=10,adjustment_kind="+"))
    b=("B",PRIMARY,["A","source:1"],{"primary_index":0,"primary_share":.67})
    x=run(c,graph(a)).data.dataset
    exact=input_pair(c,peer);f=graph(a,b)
    out=run(exact,f).data.dataset
    np.testing.assert_allclose(out[v],.67*x[v]+.33*peer[v],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    # Mutating only the independent earlier instrument values changes actual A calibration, not the input model.
    params=c.parameters;old=params["prior_resources"]["training_reference"]
    cooler=old.copy(deep=True);cooler[v].values+=.94
    qa=replace(exact,parameters={**params,"prior_resources":{**params["prior_resources"],"training_reference":cooler},
        "training_reference":cooler[v].assign_attrs(split="train",source_id=cooler.attrs["source_id"])})
    alt=run(qa,f).data.dataset
    new_peer=peer.copy(deep=True);new_peer[v].values+=1.64
    bd=run(input_pair(c,new_peer),f).data.dataset
    raw=run(exact,graph(("B",PRIMARY,["source:0","source:1"],b[3]))).data.dataset
    da,db,d0=actual_difference(out,alt,v),actual_difference(out,bd,v),actual_difference(out,raw,v)
    assert da>.4 and db==pytest.approx(.33*1.64) and d0>.2
    for bad in (peer.assign_coords(lon=peer.lon+.011),peer.assign_coords(time=peer.time+np.timedelta64(2,"h")),
                peer.assign({v:peer[v].assign_attrs(units="mm/day")})):
        with pytest.raises(FAIL):run(input_pair(c,bad),f)
    if not SEALED:
        for bad in (peer.assign_attrs(source_role="measured"),peer.assign_attrs(partition="holdout"),
                    peer.assign_attrs(ecodata_resource_provenance="measured"),
                    peer.assign_attrs(source_id=app.attrs["source_id"]),peer.assign_attrs(source_id=old.attrs["source_id"])):
            with pytest.raises(FAIL):run(input_pair(c,bad),f)
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);np.testing.assert_array_equal(disk.time_bounds,app.time_bounds)
    log("11-018",i,baseline=SEALED,A_only_prior_measured_fit_changes_B_K=da,B_independent_model_only_K=db,
        bypass_raw_model_difference_K=d0,older_samples=80,B_model_not_measured=True,netcdf=True)


@pytest.mark.parametrize("i",[0,1])
def test_complete_2d_universal_and_separate_same_utc_point_model(i):
    c,raw,_,_,_=height_inputs(i);v=c.variable
    train=c.observations.drop(columns=["z","elevation_unit"])
    former=c.parameters["target_grid"]
    centers=xr.Dataset(coords={dim:former[dim].values for dim in ("lat","lon")},attrs=dict(former.attrs))
    c=replace(c,parameters={**c.parameters,"target_grid":centers})
    a=just(U2)
    src=run(replace(c,observations=train),graph(a)).data.dataset
    f=src[v]
    assert f.dims==("lat","lon") and f.attrs["spatial_semantics"]=="point_estimate"
    y,x=np.indices(f.shape)
    peer=xr.Dataset({v:(f.dims,278.3+.21*y+.18*x+.034*x*y+.11*i,dict(f.attrs,source_role="simulation"))},
                   coords=dict(lat=f.lat,lon=f.lon,time=f.time),
                   attrs=dict(crs="EPSG:4326",source_id="independent same-footprint original estimated atmospheric centres",
                              source_role="simulation",time_basis="UTC"))
    exact=input_pair(replace(c,observations=train),peer)
    b=("B",PRIMARY,["A","source:1"],{"primary_index":0,"primary_share":.68})
    flow=graph(a,b)
    d=run(exact,flow).data.dataset
    np.testing.assert_allclose(d[v],.68*f+.32*peer[v],atol=1e-10,rtol=0)
    q=train.copy(deep=True);q.loc[8:14,"value"]+=.92
    qa=run(replace(exact,observations=q),flow).data.dataset
    peer2=peer.copy(deep=True);peer2[v].values+=.83
    qb=run(input_pair(replace(c,observations=train),peer2),flow).data.dataset
    da,db=actual_difference(d,qa,v),actual_difference(d,qb,v)
    assert da>.05 and db==pytest.approx(.32*.83)
    for bad in (peer.assign_coords(time=peer.time+np.timedelta64(14,"m")),peer.assign_coords(lat=peer.lat+.03),
                peer.assign({v:peer[v].assign_attrs(units="degC")}),
                peer.assign({v:peer[v].assign_attrs(spatial_semantics="cell_mean")})):
        with pytest.raises(FAIL):run(input_pair(replace(c,observations=train),bad),flow)
    if not SEALED:
        for bad in (peer.assign_attrs(source_role="measured"),peer.assign_attrs(partition="holdout"),
                    peer.assign_attrs(ecodata_resource_provenance="measured"),
                    peer.assign_attrs(source_id=c.observations.attrs["source_id"]),peer.assign_attrs(source_id=raw.attrs["source_id"])):
            with pytest.raises(FAIL):run(input_pair(replace(c,observations=train),bad),flow)
    disk=saved(d,v);np.testing.assert_array_equal(disk[v],d[v]);assert disk.time.values==src.time.values
    log("11-028",i,baseline=SEALED,A_only_original_kriging_measurements_changes_B_K=da,
        B_separate_original_same_UTC_model_only_K=db,netcdf=True)


def median_scene(i):
    c,raw,_,fine,_=setup_native("09-023",i);v=c.variable
    t=raw.time.values.astype("datetime64[ns]")+np.arange(6)*np.timedelta64(1,"h")
    s=t[0]-np.timedelta64(18+i,"D")+np.arange((8+i)*24)*np.timedelta64(1,"h")
    base=raw.drop_vars("time")
    y,x=np.indices(raw[v].shape)
    f=np.stack([raw[v].values+.4*j+.1*np.sin(y*x+j) for j in range(len(t))])
    q=np.stack([277.1+.04*(j%24)+.16*y+.21*x+.048*y*x+.06*np.sin(j*.31+i) for j in range(len(s))])
    f[2,2,3]=np.nan
    meta=dict(raw[v].attrs,source_role="simulation",physical_definition="instantaneous temperature of the original native model")
    def put(date,values):
        out=base.assign_coords(time=xr.DataArray(date,dims="time",attrs={"time_basis":"UTC"}))
        out[v]=(("time","lat","lon"),values,meta)
        return out.assign_attrs(source_role="simulation",model_configuration_id="same physical model revision WRF development grid")
    original=put(t,f)
    earlier=put(s,q).assign_attrs(source_id="independent earlier archive file with same recipe and geometry",
               split="train",ecodata_resource_for=original.attrs["source_id"])
    raw2=raw.assign_coords(time=t[2]);rows=area_stations(raw2,v,i)
    rows["latitude"]=np.linspace(float(raw.lat[0])+.040,float(raw.lat[-1])-.035,5).repeat(5)
    rows["longitude"]=np.tile(np.linspace(float(raw.lon[0])+.039,float(raw.lon[-1])-.028,5),5)
    rows["value"]+=.055*np.arange(len(rows));rows.attrs["physical_definition"]=meta["physical_definition"]
    ctx=replace(swap(c,original),parameters={"hour_median_original_model_history":earlier,"allow_training":True},observations=None)
    return original,earlier,ctx,rows,v


@pytest.mark.parametrize("i",[0,1])
def test_actual_native_grid_hour_medians_then_independent_measured_residual_not_single_station(i):
    raw,old,c,rows,v=median_scene(i)
    a=just(MED);b=("B",RES,["A","source:1"],{})
    measured=station_peer(rows)
    ctx=input_pair(c,measured)
    flow=graph(a,b)
    if SEALED:
        with pytest.raises(FAIL) as e:run(ctx,flow)
        log("11-053",i,baseline_refusal=str(e.value),eligible_earlier_hours=old.time.size,actual_gaps=1)
        return
    r=run(ctx,flow);out=r.data.dataset
    proof=backend_report(r,RES)
    assert proof["actual_hourly_residual_background_producer"]==MED and proof["actual_A_changed_cells_at_B_epochs"]==1
    mask=pd.DatetimeIndex(old.time.values).hour==pd.Timestamp(out.time.values).hour
    expected=raw[v].values[2].copy();expected[2,3]=np.median(old[v].values[mask,2,3])
    np.testing.assert_array_equal(out.background_value,expected)
    np.testing.assert_allclose(out[v],out.background_value+out.residual_correction,atol=1e-10,rtol=0)
    modified=old.copy(deep=True);modified[v].values[mask,2,3]+=.85
    with_new=replace(ctx,parameters={**ctx.parameters,"hour_median_original_model_history":modified})
    altered=run(with_new,flow).data.dataset
    peer=station_peer(rows.assign(value=rows.value+.58))
    from_b=run(input_pair(c,peer),flow).data.dataset
    da,db=actual_difference(out,altered,v),actual_difference(out,from_b,v)
    assert da>.09 and db==pytest.approx(.58)
    for invalid in (old.assign_attrs(split="holdout"),old.assign_attrs(model_configuration_id="other model"),
                    old.assign_coords(time=old.time+np.timedelta64(60,"D")),old.isel(lat=0,lon=0),
                    old.assign_coords(lon=old.lon+.01),old.assign_attrs(source_id=raw.attrs["source_id"])):
        with pytest.raises(FAIL):run(replace(ctx,parameters={**ctx.parameters,"hour_median_original_model_history":invalid}),flow)
    for invalid in (station_peer(rows.assign(time=pd.to_datetime(rows.time)+pd.Timedelta(minutes=15))),
                    station_peer(rows,source_role="simulation"),station_peer(rows.assign(split="holdout"))):
        with pytest.raises(FAIL):run(input_pair(c,invalid),flow)
    with pytest.raises(FAIL):run(ctx,graph(("B",RES,["source:0","source:1"],{})))
    disk=saved(out,v);np.testing.assert_array_equal(disk[v],out[v]);assert disk.time.values==out.time.values
    assert disk.original_model_background_cell_recovered_by_earlier_hour_median.sum()==1
    log("11-053",i,A_only_real_earlier_model_median_changes_B_K=da,B_only_independent_measured_K=db,
        earlier_model_hours=old.time.size,actually_filled_at_selected_hour=1,netcdf=True)
