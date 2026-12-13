"""C12 exact physical condition and actual registered-vs-cloud Desktop witnesses."""
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.exceptions import EcoDataError
from ecodata.core.schemas import EcoDataBundle as wrap
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation50_cycle003_series import read_artifact
from test_remediation50_cycle007_series import hourfixture,T
from test_remediation50_cycle008_series import raster_hours
from test_remediation50_cycle009_series import grid_file
from test_remediation50_cycle011_series import desktop

FAIL=(ValueError,EcoDataError)
BEFORE=os.getenv("C12_SERIES_BEFORE")=="1"
X="temporal.xclim_statistics"
SEM="temporal.semantic_resample"
RES="fusion.residual"
FF="baseline.temporal_ffill"
MED="baseline.temporal_hour_median"
KNN="baseline.temporal_calendar_knn"
SPIKE="quality.robust_spike_mask"
RANGE="constraint.declared_range_projection"
AREA="spatial.conservative"


def emit(i,**info):
    print("REM50C12 "+json.dumps(dict(original_id=i,**info),sort_keys=True))


def before(i,alt,c,route,v):
    try:
        z=run(c,route).data.dataset
        emit(i,alt=alt,entry="sealed_same_fixture",accepted=True,NetCDF=bool(read_artifact(z,v).sizes))
    except FAIL as exc:
        emit(i,alt=alt,entry="sealed_same_fixture",accepted=False,reason=str(exc))


def area_bounds(ds):
    z=ds.copy(deep=True)
    for k in ("lat","lon"):
        p=z[k].values;w=(p[1]-p[0])/2
        z[k+"_bounds"]=((k,"edge"),np.column_stack((p-w,p+w)))
        z[k].attrs["bounds"]=k+"_bounds"
    return z


@pytest.mark.parametrize("alt",[False,True])
def test_real_original_area_then_bounded_hourly_forward(tmp_path,alt):
    _,d,_,_,_,_,_=raster_hours("09-056",alt)
    d=d.copy(deep=True)
    i,j,k=np.indices(d[T].shape)
    d[T].values[:]=280.+.021*i+.41*j+.32*k+.25*np.sin(i*.18+alt)
    d[T].attrs["spatial_semantics"]="cell_mean"
    holes=np.array([4,12,13,28,29,30])+2*int(alt)
    d[T].values[holes]=np.nan
    d=area_bounds(d)
    geo=xr.Dataset(coords=dict(lat=d.lat.values.reshape(3,2).mean(1),lon=d.lon.values.reshape(3,2).mean(1)),
        attrs=dict(crs="EPSG:4326",source_id=f"independent actual larger areas {alt}",split="train",
                   ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
                   ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=T))
    geo=area_bounds(geo)

    def context(x=d,g=geo):
        return AlgorithmContext((wrap(x),),T,"continuous",tuple(g.lat.values),tuple(g.lon.values),parameters={"target_grid":g})

    a=("a",AREA,["source:0"],{});b=("b",FF,["a"],{});route=graph(a,b)
    if BEFORE:
        before("12-021",alt,context(),route,T)
        return
    r=run(context(),route);z=r.data.dataset
    wy,wx=(overlap_weights(grid_edges(d,k),grid_edges(geo,k),latitude=k=="lat") for k in ("lat","lon"))
    e=np.stack([wy @ x @ wx.T.toarray() for x in d[T].values]);e[holes[0]]=e[holes[0]-1];e[holes[1:3]]=e[holes[1]-1]
    np.testing.assert_allclose(z[T],e,atol=1e-9,rtol=0,equal_nan=True)
    changed=d.copy(deep=True);changed[T].values[holes[0]-1,2:4,2:4]+=.73
    a_only=run(context(changed),route).data.dataset
    da=float((a_only[T]-z[T]).values[holes[0],1,1]);assert da==pytest.approx(.73)
    assert int(z[z[T].attrs["recovery_mask"]].sum())==27 and np.isnan(z[T].values[holes[3:]]).sum()==27
    assert z[T].attrs["spatial_semantics"]=="cell_mean" and z[T].attrs["source_role"]=="model_estimate"
    disk=read_artifact(z,T)
    np.testing.assert_array_equal(disk.time,d.time);np.testing.assert_array_equal(disk[T],z[T])
    for ax in ("lat","lon"):np.testing.assert_array_equal(disk[ax+"_bounds"],geo[ax+"_bounds"])
    for wrong in (d.assign_attrs(split="holdout"),d.assign_attrs(time_basis="local")):
        with pytest.raises(FAIL):run(context(wrong),route)
    with pytest.raises(FAIL,match="(?i)live"):
        run(replace(context(),sources=(wrap(disk),)),graph(("b",FF,["source:0"],{})))
    emit("12-021",alt=alt,entry="registered",A_only_at_B=da,new_cells=27,long_gap_cells=27,NetCDF=True)
    files=[("a-native.nc",d,T),("b-bounded-target.nc",grid_file(geo),"target_mesh")]
    desktop(tmp_path/"area",files,("a",AREA,[files[0][0]],{}),b,z,T)
    emit("12-021",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("ident","op","bop"),[("11-084",SPIKE,MED),("11-089",RANGE,KNN)])
def test_actual_hourly_qc_accepts_only_unchanged_earlier_measured_values(tmp_path,alt,ident,op,bop):
    c,d,h,_,_=hourfixture("07-085",alt,fully_covered=True)
    recipe={"k_sigma":8.5,"clip_mode":"nan"} if op==SPIKE else {"target_valid_range":[265.,302.]}
    d[T].values[19+int(alt)]=327.
    h[T].values[7]=344.
    a=("a",op,["source:0"],recipe);b=("b",bop,["a"],{});route=graph(a,b)

    def context(app=d,earlier=h):
        return replace(c,sources=(wrap(app),),parameters=dict(c.parameters,prior_resources={"training_reference":earlier}))

    if BEFORE:
        before(ident,alt,context(),route,T)
        return
    A=run(context(),graph(a)).data.dataset;full=run(context(),route);z=full.data.dataset
    is_new=np.isnan(A[T].values)
    assert is_new.any() and np.isfinite(z[T]).all()
    np.testing.assert_array_equal(z[T].values[~is_new],A[T].values[~is_new])
    q=d.copy(deep=True);q[T].values[15]+=.71
    only_a=run(context(q),route).data.dataset
    np.testing.assert_array_equal((only_a[T]-z[T]).values[is_new],0.)
    assert float((only_a[T]-z[T]).values[15])==pytest.approx(.71)
    other=h.copy(deep=True);other[T].values[:]+=.57
    only_b=run(context(earlier=other),route).data.dataset
    np.testing.assert_allclose((only_b[T]-z[T]).values[is_new],.57,atol=1e-8,rtol=0)
    np.testing.assert_array_equal(only_b[T].values[~is_new],z[T].values[~is_new])
    verified=backend_report(full,bop)["verified_same_QC_earlier_hourly_replay"]
    assert verified["excluded_earlier_nonoriginal_or_flagged_hours"]==1 and not verified["used_clipped_measurements_for_fit"]
    for bad in (h.assign_coords(lon=h.lon+.04),h.assign_attrs(split="holdout"),
                h.assign_attrs(source_id=d.attrs["source_id"])):
        with pytest.raises(FAIL):run(context(earlier=bad),route)
    blank=d.copy(deep=True);blank[T].values[:]=279.+.55*np.sin(np.arange(len(blank.time))*.28)
    with pytest.raises(FAIL) as done:run(context(blank),route)
    assert done.value.details["kind"]=="no_new_information"
    nc=read_artifact(z,T);np.testing.assert_array_equal(nc[T],z[T]);np.testing.assert_array_equal(nc.time_bounds,d.time_bounds)
    emit(ident,alt=alt,entry="registered",A_only_on_new_B_K=0.,A_only_retained_K=.71,B_only_at_gaps_K=.57,
         new_gaps=int(is_new.sum()),QC_earlier_excluded=1,NetCDF=True,no_repeat_complete=True)
    files=[("a-actual-hourly-station.nc",d,T),("b-independent-earlier-gauge.nc",h,T)]
    desktop(tmp_path/"qc",files,("a",op,[files[0][0]],recipe),b,z,T)
    emit(ident,alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_native_original_station_interval_residual_then_actual_time_aggregation(tmp_path,alt):
    from test_fix50_cycle011_fusion_pairs import intervals,station_peer
    from test_remediation011_station_routes import instrument

    d,_,_,c,v,width=intervals(int(alt))
    attrs=dict(d.time.attrs)
    original=d.time_bounds.values.copy()
    original-=(pd.Timestamp(original[0,0]).hour%width)*np.timedelta64(1,"h")
    d=d.assign_coords(time=xr.DataArray(original[:,1],dims="time",attrs=attrs))
    d.time_bounds.values[:]=original
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    rows=[]
    for j,(lo,hi) in enumerate(original):
        frame=instrument(d.isel(time=j,drop=False),hi,int(alt))
        frame.latitude=np.linspace(float(d.lat[0])+.005,float(d.lat[-1])-.005,4).repeat(4)
        frame.longitude=np.tile(np.linspace(float(d.lon[0])+.005,float(d.lon[-1])-.005,4),4)
        frame["interval_start"]=lo;frame["interval_end"]=hi
        frame.value=280.+.27*j+.018*np.arange(len(frame))
        rows.append(frame)
    obs=pd.concat(rows,ignore_index=True)
    obs.attrs.update(rows[0].attrs,crs="EPSG:4326",source_id=f"independent actual native interval sensors {alt}",
                     temporal_semantics="interval_mean",physical_definition=d[v].attrs["physical_definition"],
                     ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=v)

    def context(model=d,measured=obs):
        return replace(c,sources=(wrap(model),wrap(station_peer(measured))),parameters={})

    a=("a",RES,["source:0","source:1"],{});b=("b",SEM,["a"],dict(target_time_frequency=f"{width}h"));route=graph(a,b)
    if BEFORE:
        before("11-076",alt,context(),route,v)
        return
    r=run(context(),route);z=r.data.dataset
    assert backend_report(r,SEM)["verified_actual_residual_native_intervals"]==len(d.time)
    assert backend_report(r,RES)["original_measured_and_modeled_native_intervals"]
    np.testing.assert_array_equal(z.time_bounds,original.reshape(-1,width,2)[:,[0,width-1],[0,1]])
    changed=d.copy(deep=True);changed[v].values[2,2,2]+=1.4
    A=run(context(model=changed),route).data.dataset
    da=float(abs(A[v]-z[v]).max());assert da>.07
    np.testing.assert_array_equal(A[v].values[1:],z[v].values[1:])
    g=obs.copy(deep=True);g.value+=.42
    B=run(context(measured=g),route).data.dataset
    np.testing.assert_allclose(B[v]-z[v],.42,atol=1e-9,rtol=0)
    for bad in (obs.assign(interval_start=obs.interval_start+pd.Timedelta(minutes=7)),obs.assign(split="holdout")):
        with pytest.raises(FAIL):run(context(measured=bad),route)
    nc=read_artifact(z,v);np.testing.assert_array_equal(nc[v],z[v]);np.testing.assert_array_equal(nc.time_bounds,z.time_bounds)
    emit("11-076",alt=alt,entry="registered",A_only_at_B=da,independent_measured_only_K=.42,
         original_windows=len(d.time),new_windows=len(z.time),NetCDF=True)
    obs_nc=station_peer(obs).assign_attrs(split="train",ecodata_resource_role="observations",
                                       ecodata_resource_provenance="measured")
    files=[("a-native-interval-model.nc",d,v),("b-original-measured-intervals.nc",obs_nc,"value")]
    _,desk=desktop(tmp_path/"residual",files,("a",RES,[files[0][0]],{}),b,z,v)
    assert desk.get("formal_acceptance",{}).get("score",{}).get("status")!="scored"
    emit("11-076",alt=alt,entry="ordinary_desktop",NetCDF=True,formal_scored=False)


@pytest.mark.parametrize("alt",[False,True])
def test_actual_daily_cressman_then_complete_calendar_samples(tmp_path,alt):
    from ecodata.algorithms import native_metpy_daily as native
    from ecodata.io.structures import table_dataset
    from test_remediation010_train_stations import daily,V

    start=pd.Timestamp("2025-03-01" if alt else "2024-01-01")
    days=pd.date_range(start,start+pd.offsets.MonthBegin(4),inclusive="left",freq="D")+pd.Timedelta(hours=8+int(alt))
    d,obs,g,_=daily(alt,native.CRESSMAN,app_days=len(days))
    d=d.assign_coords(time=days)
    d.time.attrs["time_basis"]="UTC";d.attrs["time_basis"]="UTC"
    obs.time=np.repeat(days.values,len(obs)//len(days))
    obs.attrs.update(ecodata_resource_role="observations",split="train",ecodata_resource_for=d.attrs["source_id"],
                     ecodata_resource_variable=V,ecodata_resource_provenance="measured")
    g.attrs.update(split="train",ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
                   ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=V)
    a=("a",native.CRESSMAN,["source:0"],{})
    b=("b",X,["a"],dict(statistic="mean",target_frequency="MS",temporal_semantics="state"));route=graph(a,b)

    def ctx(d0=d,station=obs):
        return AlgorithmContext((wrap(d0),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),
              observations=station,parameters=dict(target_grid=g,observation_crs="EPSG:4326"))

    if BEFORE:
        before("11-096",alt,ctx(),route,V)
        return
    rr=run(ctx(),route);z=rr.data.dataset
    assert backend_report(rr,native.CRESSMAN)[native.RECEIPT]["times"]==len(days)
    assert backend_report(rr,X)["full_day_interval_mean"] is False
    assert z[V].attrs["temporal_semantics"]=="period_statistic" and "time_bounds" not in z
    assert z[V].attrs["source_role"]=="model_estimate"
    one=days[8]
    q=obs.copy(deep=True);q.loc[q.time==one,"value"]+=.89
    A=run(ctx(station=q),route).data.dataset
    expect=np.where(z.time.dt.month.values==one.month,.89/one.days_in_month,0.)
    np.testing.assert_allclose(A[V]-z[V],expect[:,None,None]*np.ones(z[V].shape),atol=1e-8,rtol=0)
    for bad in (obs.assign(split="holdout"),obs.loc[obs.time!=days[2]].copy()):
        with pytest.raises(FAIL):run(ctx(station=bad),route)
    nc=read_artifact(z,V)
    np.testing.assert_array_equal(nc[V],z[V]);np.testing.assert_array_equal(nc.daily_state_sample_utc,days)
    emit("11-096",alt=alt,entry="registered",A_only_at_B=float(expect.max()),state_days=len(days),calendar_months=4,
         no_day_mean_claim=True,NetCDF=True)
    table=table_dataset(obs.assign(time=pd.to_datetime(obs.time,utc=True).map(lambda x:x.isoformat())),crs="EPSG:4326").assign_attrs(obs.attrs)
    files=[("a-original-model-grid.nc",d,V),("b-independent-stations.nc",table,"value"),("c-real-target.nc",grid_file(g),"target_mesh")]
    desktop(tmp_path/"native",files,("a",a[1],[files[0][0]],{}),b,z,V)
    emit("11-096",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_real_current_station_affine_mixed_month_means_keep_day_provenance(alt):
    from test_station_grid_fusion import fixture

    c,_=fixture("affine",rectilinear=True)
    v=c.variable
    now,grid=(s.dataset for s in c.sources)
    prior=c.parameters["prior_resources"]
    st=366 if alt else 0
    n=90 if alt else 91
    now,grid=(a.isel(time=slice(st,st+n)).copy(deep=True) for a in (now,grid))
    now[v].values[:]=(3.5+.11*np.arange(n)+np.sin(np.arange(n)*.8))[:,None,None]
    holes=(8,41,63)
    now[v].values[list(holes)]=np.nan
    now.attrs.update(source_role="measured",entity_id="verified one daily water gauge")
    prior["training_reference"].attrs.update(source_role="measured",entity_id=now.attrs["entity_id"])
    grid.attrs.update(source_role="forecast")
    prior["historical_simulation"].attrs.update(source_role="forecast")
    for d in (now,grid,*prior.values()):
        d.attrs["time_basis"]="UTC";d.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 1900-01-01"
    def ctx(g=grid,p=prior,point=now):
        return replace(c,sources=(wrap(g),wrap(point)),parameters=dict(c.parameters,sampling="bilinear",prior_resources=p))
    a=("a","fusion.station_grid_affine",["source:0","source:1"],dict(sampling="bilinear"))
    b=("b",X,["a"],dict(statistic="mean",target_frequency="MS",temporal_semantics="interval_mean",ape_complete_periods=True))
    route=graph(a,b)
    if BEFORE:
        before("11-071",alt,ctx(),route,v)
        return
    r=run(ctx(),route);z=r.data.dataset
    parent=run(ctx(),graph(a)).data.dataset
    np.testing.assert_allclose(z[v],parent[v].resample(time="MS").mean(),atol=1e-10,rtol=0)
    assert z[v].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
    assert backend_report(r,X)["modeled_affine_days_are_not_original_measurements"]
    np.testing.assert_array_equal(z.station_grid_estimated_day_count.values[:,0,0],[1,1,1])
    np.testing.assert_array_equal(parent[v].values[np.isfinite(now[v].values)],now[v].values[np.isfinite(now[v].values)])
    q=grid.copy(deep=True);q[v].values[holes[0]]+=1.
    A=run(ctx(q),route).data.dataset
    da=float((A[v]-z[v]).values[0,0,0]);assert da==pytest.approx(2./pd.Timestamp(now.time.values[0]).days_in_month)
    measured=prior["training_reference"].copy(deep=True);measured[v].values[:]+=.57
    B=run(ctx(p=dict(prior,training_reference=measured)),route).data.dataset
    np.testing.assert_allclose((B[v]-z[v]).values[:,0,0],.57/z.time.dt.days_in_month.values,atol=1e-9,rtol=0)
    with pytest.raises(FAIL):run(ctx(g=grid.isel(time=slice(1,None)),point=now.isel(time=slice(1,None))),route)
    with pytest.raises(FAIL):run(ctx(p=dict(prior,training_reference=measured.assign_attrs(split="holdout"))),route)
    nc=read_artifact(z,v);np.testing.assert_array_equal(nc[v],z[v]);np.testing.assert_array_equal(nc.time_bounds,z.time_bounds)
    emit("11-071",alt=alt,entry="registered",A_only_at_B=da,calendar_months=3,earlier_gauge_only_daily=.57,NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_actual_qp_complete_coarse_supported_hours_skip_forward(alt):
    from test_qp_prior_affine_fixed_original_coarse import declared,ALAT
    from test_qp_explicit_station_time_bounds import fixture,V,QP,X as fine_x,Y as fine_y
    from ecodata.algorithms.qp_conservative_area import prepare

    c=fixture()
    # A separately generated native-instant scene; never re-label actual interval measurements.
    raw=c.sources[0].dataset
    t=pd.date_range("2025-09-15T02:00" if not alt else "2025-10-21T19:00",periods=len(raw.time),freq="h")
    d=xr.Dataset({V:(("time","lat","lon"),raw[V].values+.12*alt,
        {**raw[V].attrs,"temporal_semantics":"instantaneous","physical_definition":"actual instantaneous surface aerosol spatial area mean"})},
        coords=dict(time=t,lat=raw.lat.values,lon=raw.lon.values),
        attrs={**raw.attrs,"source_role":"measured","split":"train"})
    d.time.attrs["time_basis"]="UTC"
    d=declared(d,ALAT[::2],(110.+ALAT-30.)[::2])
    g=declared(xr.Dataset(coords=dict(lat=fine_y,lon=fine_x),
        attrs=dict(crs="EPSG:4326",source_id="separately authorized actual fine bounds")),ALAT,110.+ALAT-30.)
    rows=[]
    for j,stamp in enumerate(t):
        for k,(lat,lon) in enumerate(zip(fine_y[[0,0,2,3]],fine_x[[0,3,1,2]])):
            rows.append(dict(time=stamp.isoformat()+"Z",station_id=f"actual independent PM instrument {k}",
                latitude=lat,longitude=lon,value=5.16+.26*j+.17*k+.4*alt,
                variable=d[V].attrs["physical_variable"],unit=d[V].attrs["units"],split="train",qc_flag="VALID",
                source_role="measured"))
    obs=pd.DataFrame(rows)
    obs.attrs.update(source_id="separate true surface PM sensor network",source_role="measured",crs="EPSG:4326",
                     time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(c,sources=(wrap(d),),observations=obs,parameters=dict(target_grid=g,coarse_reference=d.copy(deep=True),observation_crs="EPSG:4326"))
    a=("a",QP,["source:0"],{});b=("b",FF,["a"],{});route=graph(a,b)
    trusted=prepare(c)
    from ecodata.algorithms.platform_search import platform_registry

    solver=platform_registry().get(QP)
    A=solver.run(trusted).data.dataset
    assert np.isfinite(A[V]).all() and A.attrs["coarse_consistency_operator"]=="verified_spherical_cell_area"
    nc=read_artifact(A,V);np.testing.assert_array_equal(nc.time,d.time);assert "time_bounds" not in nc
    for axis in ("lat","lon"):np.testing.assert_array_equal(grid_edges(nc,axis),grid_edges(g,axis))
    change=obs.copy(deep=True);change.loc[3,"value"]+=.66
    aa=solver.run(replace(trusted,observations=change)).data.dataset
    da=float(abs(aa[V]-A[V]).max());assert da>.1
    if BEFORE:
        before("11-081",alt,c,route,V)
        return
    with pytest.raises(FAIL) as done:run(c,route)
    assert done.value.details["kind"]=="no_new_information",done.value
    proof=done.value.details["no_operation"]
    assert not proof["executed"] and proof["actual_verified_hours"]==len(t) and proof["actual_coarse_error"]<1e-6
    with pytest.raises(FAIL):
        run(replace(c,parameters=dict(c.parameters,coarse_reference=d.assign_attrs(split="holdout"))),route)
    emit("11-081",alt=alt,entry="registered_typed_noop",A_actual_perturbation=da,B_executed=False,
         actual_original_hours=len(t),area_error=proof["actual_coarse_error"],NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_actual_independent_hourly_coarse_constraints_emit_not_repeated_by_hour_median(alt):
    from test_remediation50_cycle003_series import spatial_setup

    c,raw,_,_,_=spatial_setup(int(alt),coarse=True)
    v=c.variable;ref=c.parameters["coarse_reference"]
    clocks=pd.date_range("2025-09-12" if alt else "2025-06-27",periods=6+int(alt),freq="h")

    def cube(d,role):
        native=d[v].values
        x=d.drop_vars([v,"time"]).assign_coords(time=clocks)
        x[v]=(("time","lat","lon"),np.stack([native+.31*j for j in range(len(clocks))]),
              dict(d[v].attrs,temporal_semantics="interval_mean"))
        x["time_bounds"]=(("time","edge"),np.c_[clocks.values,(clocks+pd.Timedelta(hours=1)).values])
        x.time.attrs.update(bounds="time_bounds",time_basis="UTC")
        x.time.encoding["units"]=x.time_bounds.encoding["units"]="hours since 2000-01-01"
        x.attrs.update(source_role=role,time_basis="UTC")
        return x
    raw=cube(raw,"simulation");ref=cube(ref,"measured")
    c=replace(c,sources=(wrap(raw),),parameters=dict(c.parameters,coarse_reference=ref))
    a=("a","raster_task.coarse_consistency",["source:0"],{});b=("b",MED,["a"],{});route=graph(a,b)
    if BEFORE:
        before("11-099",alt,c,route,v)
        return
    from ecodata.algorithms.native_complete_constrained_hours import KEY
    from ecodata.algorithms.platform_search import platform_registry

    plug=platform_registry().get(a[1])
    qualified=replace(c,parameters={**c.parameters,KEY:True})
    r=plug.run(qualified);z=r.data.dataset
    assert r.report["native_hourly_solves"]==len(clocks)
    nc=read_artifact(z,v);np.testing.assert_array_equal(nc.time_bounds,raw.time_bounds)
    independent=ref.copy(deep=True);independent[v].values[2,0,0]+=.67
    A=plug.run(replace(qualified,parameters=dict(qualified.parameters,coarse_reference=independent))).data.dataset
    da=float(abs(A[v]-z[v]).max());assert da>.3
    with pytest.raises(FAIL) as done:run(c,route)
    assert done.value.details["kind"]=="no_new_information",done.value
    proof=done.value.details["no_operation"]
    assert not proof["executed"] and proof["actual_verified_hours"]==len(clocks) and proof["actual_coarse_error"]<1e-6
    with pytest.raises(FAIL):
        run(replace(c,parameters=dict(c.parameters,coarse_reference=ref.assign_attrs(split="holdout"))),route)
    emit("11-099",alt=alt,entry="registered_typed_noop",A_actual_perturbation=da,B_executed=False,
         actual_original_hours=len(clocks),area_error=proof["actual_coarse_error"],NetCDF=True)
