"""Try both physical controls before retaining a genuine time/space/recalibration guard."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch030_hour_median_preserves_utc_rain_totals import native,MEDIAN
from test_batch019_edk_already_selected_time import freeze
from test_pressure_level_consumers import pnode,P
from test_remediation005_train_dynamic import sample,ctx as dynamics,path as dynamic_path,VAR as T
from test_remediation50_cycle008_honest_points import step,_safe_sealed
from test_remediation50_cycle008_conservative_station import fixture as area_fixture
from test_workflow_station_grid_pairs import _write

CONS="spatial.regrid.conservative"
DAILY="reconstruction.daily_linear"
CUBIC="raster_task.spatial.xarray_cubic"
EDK="fusion.kriging_edk"
NEAR="baseline.temporal_nearest"
RATIO="bias.prior_series_ratio"
DYN="bias.dynamic_regime"


def sealed(ds,var):
    file,_=artifact(ds,"verified-C9-physical-control.nc",var)
    with xr.open_dataset(BytesIO(file[1])) as product:
        reopened=product.load()
        np.testing.assert_array_equal(reopened[var],ds[var])
        for k in ("time","time_bounds","lat","lon"):
            if k in ds:
                np.testing.assert_array_equal(reopened[k],ds[k])
        return reopened


@pytest.mark.parametrize("alt",[0,1])
def test_C9_a_real_station_negative_does_not_assert_conservative_is_broken(tmp_path,alt):
    folder=tmp_path/"actual-geometry"
    _,_,raw,__,point,__,with_geom=area_fixture(folder,alt=bool(alt))
    v="precip"
    geom=with_geom.drop_vars("geometry")
    ctx=AlgorithmContext((EcoDataBundle(point),),v,"continuous",model_constraints=dict(nonnegative=True),
        target_lat=tuple(geom.lat.values),target_lon=tuple(geom.lon.values),parameters=dict(target_grid=geom))
    a=step("A",DAILY,["source:0"],{"max_gap_days":2})
    first=run(ctx,graph(a)).data.dataset
    known=np.isfinite(point[v].values)
    np.testing.assert_array_equal(first[v].values[known],point[v].values[known])
    assert int((~known).sum())==4 and bool(np.isfinite(first[v]).all())
    raw_NC=sealed(first,v)
    cb=replace(ctx,sources=(EcoDataBundle(raw),))
    b=step("B",CONS,["source:0"])
    area=run(cb,graph(b)).data.dataset
    assert area[v].shape[1:]==(3,3) and area[v].attrs["spatial_semantics"]=="cell_mean" and np.ptp(area[v].values)>1.
    z=raw.copy(deep=True);z[v].values[8]+=1.24
    moved=run(replace(cb,sources=(EcoDataBundle(z),)),graph(b)).data.dataset
    effect=float(abs(moved[v]-area[v]).max());assert effect>1.
    sealed(area,v)
    fail="cell_mean or flux|areal support"
    with pytest.raises(ValueError,match=fail):
        run(ctx,graph(a,step("B",CONS,["A"])))
    with pytest.raises(ValueError,match=fail):
        run(replace(ctx,sources=(EcoDataBundle(raw_NC),)),graph(b))
    with pytest.raises(ValueError,match=fail):
        run(ctx,graph(a,step("convert","units.harmonize",["A"],{"target_unit":"cm/day"}),
                      step("B",CONS,["convert"])))
    full=replace(ctx,sources=(*ctx.sources,EcoDataBundle(geom)))
    with pytest.raises(ValueError,match="one point axis|Point source|lat/lon"):
        run(full,graph(a,step("grid","bridge.points_to_grid",["A","source:1"],{"method":"linear"}),step("B",CONS,["grid"])))
    print("REM50C9 "+json.dumps(dict(original_id="09-079",alternate=alt,actual_station_gaps=4,
          A_preserved_original_utc=True,B_actual_6_by_6_area_control_delta=effect,
          actual_one_point_not_verified_area=True,direct_physical_unit_bridge_and_reload_refused=True,NC=True,registered=True)))


def _point_hour(n,values,alt,*,earlier):
    start="2022-02-13" if earlier and alt else "2023-01-01" if earlier else "2025-02-02" if alt else "2024-06-19"
    return native(start,np.asarray(values)[:n],earlier)


@pytest.mark.parametrize("alt",[0,1])
def test_C9_hourly_median_sequence_is_not_a_raster_despite_complete_old_data_and_true_UTC(alt):
    v="precipitation"
    count=4*24
    p=.7+.019*(np.arange(count)%24)+.07*np.sin(np.arange(count)*.17)
    p[[11,39]]=np.nan
    current=_point_hour(count,p,alt,earlier=False)
    hz=7*24
    old=_point_hour(hz,1.1+.012*(np.arange(hz)%24)+.09*np.cos(np.arange(hz)*.17),alt,earlier=True)
    assert old.time_bounds.values[-1,1]<current.time_bounds.values[0,0]
    target=station_target_from_dataset(old,v)
    p0=dict(allow_training=True,verified_station_target=target,prior_resources={"training_reference":old})
    ctx=AlgorithmContext((EcoDataBundle(current),),v,"continuous",parameters=p0)
    s=step("station","bridge.station_series",["source:0"],{"series_kind":"hourly"})
    a=step("A",MEDIAN,["station"])
    a_result=run(ctx,graph(s,a)).data.dataset
    ar=sealed(a_result,v)
    use=np.isfinite(current[v].values)
    assert np.isfinite(ar[v]).all() and (~use).sum()==2
    np.testing.assert_array_equal(ar[v].values.ravel()[use],current[v].values[use])
    lat=31.18+np.arange(6)*.04;lon=110.23+np.arange(6)*.05
    values=1.1+(.15+np.arange(6)[:,None]*.11)*np.arange(6)[None,:]+.04*alt
    scalar=xr.Dataset({v:(("lat","lon"),values,dict(current[v].attrs,spatial_semantics="grid_estimate")),
                    "time_bounds":(("bounds",),current.time_bounds.values[11])},
                    coords=dict(lat=lat,lon=lon,time=current.time.values[11]),
                    attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="independent-real-hourly-centre-grid",source_role="model_estimate"))
    scalar.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    gx=xr.Dataset(coords=dict(lat=lat[[1,2,4]]+.004,lon=lon[[1,2,4]]+.005),attrs=dict(crs="EPSG:4326"))
    req=replace(ctx,parameters={**p0,"target_grid":gx},target_lat=tuple(gx.lat.values),target_lon=tuple(gx.lon.values))
    sep=replace(req,sources=(EcoDataBundle(scalar),),parameters={"target_grid":gx})
    side=step("B",CUBIC,["source:0"])
    bx=run(sep,graph(side)).data.dataset
    revised=scalar.copy(deep=True);revised[v].values[2,2]+=.42
    by=run(replace(sep,sources=(EcoDataBundle(revised),)),graph(side)).data.dataset
    vv=float(abs(bx[v]-by[v]).max());assert vv>.17 and np.ptp(bx[v].values)>.5
    sealed(bx,v)
    error="rectilinear grid|at least four source samples per axis|single-epoch raster|single raster|raster axes|two-dimensional|single labelled raster time"
    for up in ((s,a),(s,a,step("unit","units.harmonize",["A"],{"target_unit":"cm"}))):
        with pytest.raises(ValueError,match=error):
            run(req,graph(*up,step("B",CUBIC,[up[-1][0]])))
    with pytest.raises(ValueError,match=error):
        run(replace(sep,sources=(EcoDataBundle(ar),)),graph(side))
    select=step("one_actual_hour","bridge.select_time",["A"],{"timestamps":[str(current.time.values[11])]})
    with pytest.raises(ValueError,match=error):
        run(req,graph(s,a,select,step("B",CUBIC,["one_actual_hour"])))
    # Even resolving the old clock representation using the known, actually
    # selected hour leaves one station, not real spatial samples.
    clock_fixed=run(req,graph(s,a,select)).data.dataset
    assert clock_fixed.time.size==1 and clock_fixed.time.values.reshape(-1)[0]==current.time.values[11]
    if "time" in clock_fixed.dims:
        clock_fixed=clock_fixed.isel(time=0)
    with pytest.raises(ValueError,match="Finite 2D lat/lon field required"):
        run(replace(sep,sources=(EcoDataBundle(clock_fixed),)),graph(side))
    print("REM50C9 "+json.dumps(dict(original_id="10-012",alternate=alt,A_actual_utc_hours=count,A_repaired_point_hours=2,
        earlier_independent_original_hourly_gauge=len(old.time),B_separate_true_6_by_6_raster_change=vv,
        direct_bridge_persisted_scope_refused=True,actual_utc_no_physical_relabel=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[0,1])
def test_C9_real_pressure_epoch_EDK_cannot_predict_an_unavailable_time_series(alt):
    c,raw=freeze()
    if alt:
        observed=c.observations.copy(deep=True)
        stamp=raw.time.values+np.timedelta64(17,"h")
        raw=raw.assign_coords(time=stamp)
        raw.time.attrs.update(c.sources[0].dataset.time.attrs)
        observed["time"]=pd.Timestamp(stamp)
        observed.attrs.update(c.observations.attrs,source_id="alternate-real-pressure-cohort")
        observed["value"]+=0.13*np.sin(np.arange(len(observed)))
        c=replace(c,sources=(EcoDataBundle(raw),),observations=observed)
    p=pnode(id="plane")
    pre=(p["id"],p["algorithm"],p["parents"],p["parameters"])
    a=step("A",EDK,["plane"])
    actual=run(c,graph(pre,a)).data.dataset
    assert actual.time.ndim==0 and actual.time.values==raw.time.values and actual.pressure.item()==P
    assert actual.x.ndim==2 and np.ptp(actual.x.values)>.5
    a_nc=sealed(actual,"x")
    # The same registered B genuinely fills time before/after actual referents;
    # it is not permission to add empty clocks to the EDK raster.
    u=np.linspace(0.7,1.6,72);u[11]=np.nan
    by=_point_hour(len(u),u,alt,earlier=False)
    v="precipitation"
    observed=_point_hour(48,np.linspace(.3,1.7,48),alt,earlier=True)
    solo=AlgorithmContext((EcoDataBundle(by),),v,"continuous",parameters=dict(
        verified_station_target=station_target_from_dataset(observed,v)))
    b=step("B",NEAR,["source:0"])
    visible=step("visible","bridge.station_series",["source:0"],{"series_kind":"hourly"})
    out=run(solo,graph(visible,step("B",NEAR,["visible"]))).data.dataset
    assert bool(np.isfinite(out[v].values[11]).all())
    sealed(out,v)
    reason="Continuous per-entity time series|exact hourly|real UTC|dated|time series"
    with pytest.raises(ValueError,match=reason):
        run(c,graph(pre,a,step("B",NEAR,["A"])))
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(EcoDataBundle(a_nc),)),graph(b))
    with pytest.raises(ValueError,match=reason):
        run(c,graph(pre,a,step("unit","units.harmonize",["A"],{"target_unit":"1"}),step("B",NEAR,["unit"])))
    print("REM50C9 "+json.dumps(dict(original_id="10-016",alternate=alt,A_actual_pressure_epoch=str(actual.time.values),
        A_distinct_independent_stations=len(c.observations),spatial_numeric_range=float(np.ptp(actual.x.values)),
        B_actual_station_hours=len(by.time),B_own_filled_value=out[v].values[11].item(),
        direct_unit_reopened_hard_guard=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[0,1])
def test_C9_two_complete_independent_earlier_bias_methods_should_not_refit_same_target(alt):
    app,peer,history,peer_history,old_b=sample(alt)
    ctx=dynamics((app,peer),history,peer_history,old_b)
    cur=run(ctx,dynamic_path(alt))
    result=cur.data.dataset
    raw=run(ctx,dynamic_path(alt,no_b=True)).data.dataset
    amplitude=float(abs(result[T]-raw[T]).max());assert amplitude>.5
    assert not cur.report["resource_preparation"]["verified_primary_dynamic"]["used_application_values_for_fitting"]
    sealed(result,T)
    old_a=history.copy(deep=True)
    old_a_time=old_a.time.values-np.timedelta64(410,"D")
    old_a["time"]=old_a_time
    old_a.time_bounds.values[:]-=np.timedelta64(410,"D")
    old_a[T].values[:]+=.35
    first_before=old_a[T].values
    older_ref=first_before*1.012+.5+.23*np.cos(np.arange(len(old_a.time))*.22)[:,None,None]
    factor=float(older_ref.sum()/first_before.sum())
    assert old_a.time_bounds.values[-1,1]<history.time_bounds.values[0,0]<app.time_bounds.values[0,0]
    state=xr.Dataset(dict(mean_ratio=xr.DataArray(factor)),attrs=dict(calibration_source_id=app.attrs["source_id"],
         training_end=str(old_a.time.values[-1]),split="train",unit="K",independent_reanalysis_reference="independent-A-old-coverage"))
    axial=replace(ctx,sources=(EcoDataBundle(app),),parameters={"fitted_state":state})
    a=step("A",RATIO,["source:0"])
    actual=run(axial,graph(a)).data.dataset
    a_nc=sealed(actual,T)
    ee=float(abs(actual[T]-app[T]).max());assert ee>1.
    only_b=old_b.copy(deep=True)
    only_b[T].values[:,:2,1:3]+=1.
    b_alt=run(dynamics((app,peer),history,peer_history,only_b),dynamic_path(alt)).data.dataset
    delta=float(abs(b_alt[T]-result[T]).max())
    assert delta>.15
    opts={**axial.parameters,"prior_resources":ctx.parameters["prior_resources"]}
    joint=replace(axial,parameters=opts)
    guard="second bias correction"
    with pytest.raises(ValueError,match=guard):
        run(joint,graph(a,step("B",DYN,["A"])))
    with pytest.raises(ValueError,match=guard):
        run(joint,graph(a,step("preserve","units.harmonize",["A"],{"target_unit":"degC"}),step("B",DYN,["preserve"])))
    with pytest.raises(ValueError,match=guard):
        run(replace(joint,sources=(EcoDataBundle(a_nc),)),graph(step("B",DYN,["source:0"])))
    print("REM50C9 "+json.dumps(dict(original_id="10-019",alternate=alt,A_independent_earlier_fit_days=len(old_a.time),
       B_independent_earlier_fit_days=len(history.time),A_actual_change_K=ee,B_actual_change_K=amplitude,
       B_prior_measurement_only_K=delta,earlier_cohorts_do_not_overlap=True,direct_units_reopened_hard_guard=True,NC=True,registered=True)))
