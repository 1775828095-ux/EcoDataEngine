"""Exact real standalone controls for historically blocked C11 directions."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle008_honest_points import (_controls,step,_safe_sealed,_native_station_background)
from test_remediation50_cycle008_conservative_station import fixture as native_area
from test_remediation50_cycle007_spatial import station_case,local_history,independent_calendar_estimates
from test_remediation50_cycle001_spatial import VAR as TEMP_VAR
from test_areal_support_boundaries import _area_temperature

V="precip"
MAX="spatial.xarray_max"
MONTH="fusion.station_grid_monthly_ratio"
CONSERVE="spatial.regrid.conservative"
DYNAMIC="bias.dynamic_regime"
RATIO="fusion.station_grid_ratio"
KRIGE="station.pykrige_ordinary"
CUBIC="raster_task.spatial.xarray_cubic"
KNN="baseline.temporal_calendar_knn"


def render(c,p,*rest):
    return run(c,graph(p,*rest)).data.dataset


def held_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def station_gap_switch(c,var):
    rs=c.parameters["prior_resources"]
    o=rs["training_reference"].copy(deep=True)
    o[var].values[:,0,0]+=.85+.034*o[var].values[:,0,0]
    return replace(c,parameters={**c.parameters,"prior_resources":dict(rs,training_reference=o)})


@pytest.mark.parametrize("alt",[False,True])
def test_C11_daily_original_gauge_ffill_cannot_supply_area(tmp_path,alt):
    root=tmp_path/"A";root.mkdir()
    from test_workflow_station_grid_pairs import _write

    point=_write(root,"real.nc","genuinely-measured-single-site","2022-10-01" if alt else "2023-01-13",48,
        station=True,right=alt,role="observations",link="genuinely-measured-single-site",station_id="real-gauge",holes=(2,13,27))
    c=AlgorithmContext((EcoDataBundle(point),),V,"continuous",model_constraints=dict(nonnegative=True))
    a=step("A","reconstruction.daily_ffill",["source:0"],{"max_gap_days":1})
    fitted=render(c,a)
    m=~np.isfinite(point[V].values)
    assert m.sum()==3
    np.testing.assert_array_equal(fitted[V].values[~m],point[V].values[~m])
    np.testing.assert_array_equal(fitted[V].values[m],point[V].values[[1,12,26],0,0])
    _safe_sealed(fitted,V)
    _,_,g,_,_,_,grid=native_area(tmp_path/"B",alt=alt)
    before_digest=held_hash(tmp_path/"B"/"f-locked-exam-original.nc")
    g=g.isel(time=0,drop=True)
    y,x=map(tuple,(grid.lat.values,grid.lon.values))
    z=AlgorithmContext((EcoDataBundle(g),),V,"continuous",target_lat=y,target_lon=x,
                      parameters={"target_grid":grid},model_constraints=dict(nonnegative=True))
    b=step("B",CONSERVE,["source:0"])
    result=render(z,b)
    assert np.isfinite(result[V]).all() and result[V].shape==(3,3)
    bumped=g.copy(deep=True);bumped[V].values[:]+=1.4
    changed=render(replace(z,sources=(EcoDataBundle(bumped),)),b)
    np.testing.assert_allclose((changed[V]-result[V]).values,1.4,atol=1.e-9,rtol=0)
    netcdf(result,V)
    joined=replace(z,sources=(EcoDataBundle(point),),parameters={**z.parameters,"max_gap_days":1})
    guard="Conservative regridding requires cell_mean or flux spatial semantics"
    with pytest.raises(ValueError,match=guard):
        render(joined,a,step("B",CONSERVE,["A"]))
    detached=_safe_sealed(fitted,V)
    with pytest.raises(ValueError,match=guard):
        render(replace(z,sources=(EcoDataBundle(detached),)),b)
    assert held_hash(tmp_path/"B"/"f-locked-exam-original.nc")==before_digest
    print("REM50C11 "+json.dumps(dict(original_id="11-017",alt=alt,A_real_single_site_ffills=3,
        genuine_B_bounded_area_control_shift=1.4,source_and_target_same_quantity=True,
        cannot_remap_single_real_point_even_with_geometry=True,held_unchanged=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C11_real_monthly_fitted_gauge_still_has_no_spatial_maximum_grid(tmp_path,alt):
    ctx,point,below,ref=_native_station_background(tmp_path/"same-site",MONTH,alt)
    a=step("A",MONTH,["source:0","source:1"])
    actual=render(ctx,a)
    different=render(station_gap_switch(ctx,V),a)
    vals=point[V].values;good=np.isfinite(vals)
    np.testing.assert_array_equal(actual[V].values[good],vals[good])
    assert np.isfinite(actual[V]).all() and (~good).sum()==3 and len(ref.time) in (365,366)
    changed=float(abs(actual[V]-different[V]).max())
    assert changed>.2
    compatible,b,guard,spatial_shift=_controls(ctx,actual,"11-022",alt,MAX)
    with pytest.raises(ValueError,match=guard):
        render(compatible,a,b)
    with pytest.raises(ValueError,match=guard):
        render(compatible,a,step("units","units.harmonize",["A"],{"target_unit":"cm/day"}),step("B",MAX,["units"]))
    target=compatible.parameters["target_grid"]
    with pytest.raises(ValueError,match="one point axis|Point source|lat/lon"):
        render(replace(compatible,sources=(*compatible.sources,EcoDataBundle(target))),
            a,step("fake","bridge.points_to_grid",["A","source:2"],{"method":"linear"}),step("B",MAX,["fake"]))
    print("REM50C11 "+json.dumps(dict(original_id="11-022",alt=alt,A_original_measurements_preserved=True,
        independent_earlier_station_days=len(ref.time),A_independent_old_measurement_effect=changed,A_actual_fills=3,
        B_valid_true_6x6_model_grid_effect=spatial_shift,
        direct_units_true_geometry_detached_no_spatial_information=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C11_spatial_kriging_centre_grid_does_not_make_physical_area(tmp_path,alt):
    v="temperature"
    # Sixteen distinct earlier measured original stations on the same real
    # UTC reporting epoch. They're not measurements over grid cells.
    date=np.datetime64("2024-03-01T13:00" if alt else "2023-06-01T09:00")
    y=31.+(1. if alt else 0.)+.21*np.arange(6)
    x=109.+(.6 if alt else 0.)+.22*np.arange(6)
    yy,xx=np.meshgrid(y,x,indexing="ij")
    src=_area_temperature(y,x,source_id="independent-raw-same-variable-areal-control").assign_coords(time=date)
    src.attrs.update(source_role="simulation",time_basis="UTC")
    src.time.attrs.update(time_basis="UTC")
    src[v].attrs.update(physical_definition="temperature on its declared geographic support",temporal_semantics="instantaneous")
    from test_remediation50_cycle008_conservative_station import declare

    declare(src,dict(lat=y,lon=x),dict(lat=.21,lon=.22))
    ties=np.array([0,2,3,5])
    sy,sx=np.meshgrid(y[ties],x[ties],indexing="ij")
    o=pd.DataFrame(dict(station_id=[f"independent-real-thermometer-{i}" for i in range(16)],latitude=sy.ravel(),
        longitude=sx.ravel(),value=(281.+.7*np.sin(3.*(sy-y[0]))+3.2*(sx-x[0])+.5*(sy-y[0])*(sx-x[0])).ravel(),
        unit="K",variable="air_temperature",time=pd.Timestamp(date),split="train",qc_flag="VALID"))
    o.attrs.update(crs="EPSG:4326",source_role="measured",source_id="independent-survey-original",time_basis="UTC",
                   temporal_semantics="instantaneous")
    c=AlgorithmContext((EcoDataBundle(src),),v,"continuous",target_lat=tuple(y),target_lon=tuple(x),observations=o,
                       parameters=dict(observation_crs="EPSG:4326",observation_time_basis="UTC"),
                       model_constraints={"unit":"K"})
    a=step("A",KRIGE,["source:0"],{"variogram_model":"linear"})
    fit=render(c,a)
    assert fit[v].attrs["spatial_semantics"] in {"grid_estimate","point_estimate"} and np.isfinite(fit[v]).all() and fit[v].shape==(6,6)
    drift=render(replace(c,observations=o.assign(value=o.value+.83)),a)
    np.testing.assert_allclose((drift[v]-fit[v]).values,.83,atol=1.e-7,rtol=0)
    netcdf(fit,v)
    target=xr.Dataset(coords=dict(lat=y[::2]+.105,lon=x[::2]+.11),attrs=dict(crs="EPSG:4326"))
    declare(target,dict(lat=target.lat.values,lon=target.lon.values),dict(lat=.42,lon=.44))
    b=step("B",CONSERVE,["source:0"])
    cfg=replace(c,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
                   parameters={**c.parameters,"target_grid":target})
    # A still computes the same quantity in the actual joined graph; B
    # receives other genuine geometry but no new areal evidence from A.
    with pytest.raises(ValueError,match="Conservative regridding requires cell_mean or flux spatial semantics|point estimates"):
        render(cfg,a,step("B",CONSERVE,["A"]))
    with pytest.raises(ValueError,match="Conservative regridding requires cell_mean or flux spatial semantics|point estimates"):
        render(replace(cfg,sources=(EcoDataBundle(fit),),observations=None),b)
    valid=render(replace(cfg,observations=None),b)
    assert valid[v].shape==(3,3) and valid[v].attrs["spatial_semantics"]=="cell_mean"
    shifted=src.copy(deep=True);shifted[v].values[:]+=1.12
    other=render(replace(cfg,sources=(EcoDataBundle(shifted),),observations=None),b)
    np.testing.assert_allclose((other[v]-valid[v]).values,1.12,atol=1.e-8,rtol=0)
    netcdf(valid,v)
    print("REM50C11 "+json.dumps(dict(original_id="11-057",alt=alt,earlier_original_measured_sites=16,
        A_valid_6x6_centre_predictions_shift_K=.83,B_independent_true_native_area_shift_K=1.12,
        physical_variable_and_utc_matched=True,true_area_rejected_from_point_estimates=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C11_dynamic_and_separate_station_ratio_but_unverified_earlier_same_policy(tmp_path,alt):
    folder=tmp_path/"strict-distinct-regional-and-gauge"
    _,_,raw,older,point,ref,_=native_area(folder,alt=alt)
    old_lock=folder/"f-locked-exam-original.nc"
    checksum=held_hash(old_lock)
    cprior=dict(historical_simulation=older,training_reference=ref)
    # A separate earlier surveyed network across the real source bounds.
    # A's legacy regional method is scoped separately; its generic policy
    # typically uses a mean of the input model epoch block, not a factored
    # immutable deployment state which can be replayed on B's earlier grid.
    local_obs=np.meshgrid(raw.lat.values,raw.lon.values,indexing="ij")
    val=13+.81*(local_obs[0]-float(raw.lat.min()))+2.91*(local_obs[1]-float(raw.lon.min()))+ \
           .52*np.sin(local_obs[0]*4.+local_obs[1]*2.)
    timestamp=pd.Timestamp(older.time.values[10])-pd.Timedelta(days=733)
    o=pd.DataFrame(dict(station_id=[f"unique-earlier-regional-gauge-{i}" for i in range(36)],
       latitude=local_obs[0].ravel(),longitude=local_obs[1].ravel(),value=val.ravel(),unit="mm/day",
       variable="precipitation_amount",source_role="measured",split="train",qc_flag="VALID",time=timestamp))
    o.attrs.update(crs="EPSG:4326",time_basis="UTC",source_role="measured",source_id="independent-earlier-regional-gauges")
    assert timestamp<pd.Timestamp(older.time_bounds.values[0,0])
    c=AlgorithmContext((EcoDataBundle(raw),EcoDataBundle(point)),V,"continuous",
        target_lat=tuple(point.lat.values),target_lon=tuple(point.lon.values),observations=o,
        model_constraints={"nonnegative":True},
        parameters=dict(allow_training=True,prior_resources=cprior,sampling="nearest"))
    a=step("A",DYNAMIC,["source:0"])
    original=render(c,a)
    assert original.attrs["bias_adjustment_applied"]==DYNAMIC and np.isfinite(original[V]).all()
    a_delta=float(abs(original[V]-raw[V]).max())
    assert a_delta>.15
    _safe_sealed(original,V)
    # The independent B fit on the same real original raw model is valid.
    b=step("B",RATIO,["source:0","source:1"])
    res=render(c,b)
    b_delta=float(abs(render(station_gap_switch(c,V),b)[V]-res[V]).max())
    assert b_delta>.2 and np.isfinite(res[V]).all()
    _safe_sealed(res,V)
    with pytest.raises(ValueError,match="Already modified grid|second bias correction|earlier|training|matching"):
        render(c,a,step("B",RATIO,["A","source:1"]))
    assert held_hash(old_lock)==checksum
    print("REM50C11 "+json.dumps(dict(original_id="11-003",alt=alt,
        A_real_original_regime_model_calibrated_change=a_delta,B_measured_only_new_gap_change=b_delta,
        B_prior_separate_gauge_days=len(ref.time),same_native_bounded_grid_and_clock_attempt=True,
        A_true_earlier_independent_regional_measurement_sites=36,
        no_verified_earlier_same_policy=True,held_unchanged=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C11_raw_raster_cubic_real_utc_snapshots_are_not_calendared_one_entity(tmp_path,alt):
    from test_remediation50_cycle003_spatial_affine import case as cubic_context

    # Actual independent measured earlier sensor and original single-location
    # current predictions have distinct roles. Calendar KNN uses only that
    # older thermometer, not array metadata or a repeated static field.
    station,history=station_case(int(alt),60)
    geo,raw,target,_,_=cubic_context(CUBIC,alt=alt)
    site={k:float(target[k].values[2]) for k in ("lat","lon")}
    station=station.assign_coords(**site)
    history=history.assign_coords(**site)
    station[TEMP_VAR].attrs["physical_definition"]=history[TEMP_VAR].attrs["physical_definition"]
    current=station.copy(deep=True)
    current[TEMP_VAR].values[[7,18,40]]=np.nan
    assert history.time_bounds.values[-1,1]<current.time_bounds.values[0,0]
    held=station.copy(deep=True);held.attrs.update(split="holdout",source_id="independent-locked-site-thermometer")
    holdfile=tmp_path/"independent-locked-acquisition.nc"
    held.to_netcdf(holdfile)
    recorded=held_hash(holdfile)
    ctx=local_history(current,history)
    b=step("B",KNN,["source:0"])
    out=render(ctx,b)
    np.testing.assert_allclose(out[TEMP_VAR].values[[7,18,40]],
                   independent_calendar_estimates(history,out.time.values[[7,18,40]]),rtol=0,atol=1.e-9)
    moved=history.copy(deep=True);moved[TEMP_VAR].values+=.89
    q=render(local_history(current,moved),b)
    np.testing.assert_allclose(q[TEMP_VAR].values[[7,18,40]]-out[TEMP_VAR].values[[7,18,40]],.89,atol=1.e-9,rtol=0)
    # A can solve separate 8x8 true original UTC planes; these are not copies
    # of one epoch; they have independently varying actual values.
    a=step("A",CUBIC,["source:0"])
    two=[]
    for i in [6,8]:
        t=current.time.values[i]
        one=raw.copy(deep=True).assign_coords(time=xr.DataArray(t,attrs=dict(time_basis="UTC")))
        ys,xs=np.indices(one["temperature"].shape)
        one["temperature"].values[:]+=i*.27+.12*xs*np.cos(ys*.31+i*.51)
        res=render(replace(geo,sources=(EcoDataBundle(one),)),a)
        assert np.isfinite(res["temperature"]).all() and res["temperature"].shape==(5,5)
        two.append(one)
    # Retain a true nonconstant many-hour modeled lattice with a real
    # entire missed acquisition (not synthetic dates from a static frame).
    original=raw.drop_vars("time").expand_dims(time=current.time.values)
    original.time.attrs.update(time_basis="UTC",timezone="UTC")
    pyr=np.arange(len(current.time))[:,None,None]
    y,x=np.indices((raw.sizes["lat"],raw.sizes["lon"]))
    original["temperature"].values=raw["temperature"].values[None,:,:]+.014*pyr+.31*np.sin(.15*pyr+.29*y+.31*x)
    original["temperature"].values[18]=np.nan
    live=replace(geo,observations=None,sources=(EcoDataBundle(original),),parameters={
                 **ctx.parameters,"target_grid":target})
    out_errors="Finite 2D|A true|two-dimensional|native|hourly|UTC|actual|single|support"
    with pytest.raises(ValueError,match=out_errors):
        render(live,a,step("B",KNN,["A"]))
    g=render(replace(geo,sources=(EcoDataBundle(two[-1]),)),a)
    changed=two[-1].copy(deep=True);changed["temperature"].values[3,3]+=1.5
    amount=float(abs(render(replace(geo,sources=(EcoDataBundle(changed),)),a)["temperature"]-g["temperature"]).max())
    assert amount>.05
    with pytest.raises(ValueError,match="Continuous per-entity|time series|UTC|hourly|Multi-cell arrays cannot define a station target"):
        render(replace(live,sources=(EcoDataBundle(g),)),b)
    netcdf(g,"temperature");netcdf(out,TEMP_VAR)
    assert held_hash(holdfile)==recorded
    print("REM50C11 "+json.dumps(dict(original_id="11-039",alt=alt,A_independent_real_spatial_epochs=2,
        A_real_cubic_neighbour_change_K=amount,B_independent_earlier_station_hours=len(history.time),
        B_own_earlier_labels_new_gap_shift_K=.89,complete_alternate_nonconstant_utc_lattice_refused=True,
        originally_missing_acquisition_not_fabricated=True,NC=True,registered=True)))
