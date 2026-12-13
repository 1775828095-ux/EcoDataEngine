"""C10: exact causal numeric scope, protected historical resources, independent fill."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop
from test_remediation50_cycle009_series import series_layout,target_descriptor,grid_file,context,stat,VAR

CUBIC="spatial.xarray_cubic"
LOC="bridge.station_series"
RATIO="bias.prior_series_ratio"
LINEAR="reconstruction.daily_linear"
MEDIAN="spatial.xarray_median"


def emit(i,**w):print("REM50C10 "+json.dumps(dict(original_id=i,**w),sort_keys=True))


@pytest.mark.parametrize("alt",[False,True])
def test_own_cubic_rain_donor_and_real_earlier_paired_fixed_ratio(tmp_path,alt):
    from test_batch009_station_affine_history import fixture,runtime,LAT,LON,GEO
    d,h,m,_=fixture()
    d,h,m=(a.assign_coords(lat=a.lat+.55*alt,lon=a.lon+.37*alt) for a in (d,h,m))
    y,x=np.asarray(LAT)+.55*alt,np.asarray(LON)+.37*alt
    geo=GEO.assign_coords(lat=y,lon=x).assign_attrs(crs="EPSG:4326",source_id=f"independent cubic rain geometry {alt}",
                         ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
                         ecodata_resource_variable=VAR,ecodata_resource_for=d.attrs["source_id"],split="train")
    for ds,k in ((d,1.),(h,1.4)):
        r,c=np.indices(ds[VAR].shape[1:])
        ts=np.arange(len(ds.time))
        ds[VAR].values[:]+=(.078*r*c**2+.03*(r-2)**3)*k*(1.+.21*np.sin(ts*.29+alt))[:,None,None]
    if alt:
        h,m=(a.isel(time=slice(8,None)) for a in (h,m))
    a=("a",CUBIC,["source:0"],{});loc=("loc",LOC,["a"],dict(series_kind="daily_precipitation"))
    b=("b",RATIO,["loc"],dict(replay_training_prefix=True))
    def ctx(app=d,old=h,gauge=m):
        q=runtime(app,m,old,target_grid=geo)
        return replace(q,target_lat=tuple(y),target_lon=tuple(x),
                       parameters={**q.parameters,"prior_resources":dict(historical_simulation=old,training_reference=gauge)})
    def site(ds):return ds[VAR].interp(lat=y[1],lon=x[1],method="cubic").values
    rr=float(m[VAR].sum())/site(h).sum()
    r=run(ctx(),graph(a,loc,b));z=r.data.dataset
    np.testing.assert_allclose(z[VAR].values[:,0,0],rr*site(d),rtol=0,atol=1e-9)
    assert r.report["resource_preparation"]["prior_graph_replay"]["operations"]==[CUBIC,LOC]
    assert np.max(abs(site(d)-d[VAR].sel(lat=y[1],lon=x[1],method="nearest")))> .1
    q=d.copy(deep=True);q[VAR].values[7,3,3]+=1.4
    A=run(ctx(app=q),graph(a,loc,b)).data.dataset
    av=float(abs(A[VAR]-z[VAR]).max());assert av>.5
    mm=m.copy(deep=True);mm[VAR].values[:]*=1.09
    B=run(ctx(gauge=mm),graph(a,loc,b)).data.dataset
    np.testing.assert_allclose(B[VAR],1.09*z[VAR],rtol=0,atol=1e-9)
    for fake,msg in [(m.assign_coords(lat=m.lat+.05),"station|location"),(m.assign_attrs(split="holdout"),"held|protected|train")]:
        with pytest.raises(ValueError,match="(?i)"+msg):
            run(ctx(gauge=fake),graph(a,loc,b))
    bad=h.copy(deep=True);bad[VAR].values[3,2,2]=np.nan
    with pytest.raises(ValueError,match="(?i)finite"):
        run(ctx(old=bad),graph(a,loc,b))
    p=read_artifact(z,VAR)
    np.testing.assert_array_equal(p.time_bounds,d.time_bounds);np.testing.assert_array_equal(p[VAR],z[VAR])
    assert z[VAR].attrs["source_role"]=="model_estimate"
    emit("10-054",alt=alt,entry="registered",A_only_at_new_B=av,B_only_ratio=1.09,earlier_daily=len(h.time),NetCDF=True)
    files=[("a-model.nc",d,VAR),("b-grid.nc",grid_file(geo),"target_mesh"),("c-earlier-simulation.nc",h,VAR),("d-earlier-gauge.nc",m,VAR)]
    s,row=station_desktop(tmp_path/"cubic",files,("a",CUBIC,[files[0][0]],{}),("b",RATIO,["a"],{}),selected=[files[0][0]])
    x,report=reopen_desktop(s,row)
    np.testing.assert_allclose(x[VAR],z[VAR],rtol=0,atol=1e-9);assert report["output_read_back"]
    emit("10-054",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_native_median_surrounds_the_actual_missing_station_days(tmp_path,alt):
    gaps=(7,13,14,32) if not alt else (8,18,19,31,38)
    d,_h,g,geo=series_layout(alt,gaps)
    if alt:
        d=d.assign_coords(time=xr.DataArray(d.time_bounds.values[:,1],dims="time",attrs=dict(d.time.attrs)))
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
    g=target_descriptor(g)
    a=("a",MEDIAN,["source:0"],{});loc=("loc",LOC,["a"],dict(series_kind="daily_precipitation"))
    b=("b",LINEAR,["loc"],{})
    c=context(d,g,geo)
    r=run(c,graph(a,loc,b));z=r.data.dataset
    expected=pd.Series(stat(d,MEDIAN)).interpolate(limit_area="inside").values
    np.testing.assert_allclose(z[VAR].values[:,0,0],expected,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(np.flatnonzero(z[z[VAR].attrs["recovery_mask"]]),gaps)
    q=d.copy(deep=True);q[VAR].values[gaps[0]-1,2:4,2:4]+=1.62
    out=run(context(q,g,geo),graph(a,loc,b)).data.dataset
    change=float((out[VAR]-z[VAR]).values[gaps[0],0,0]);assert change==pytest.approx(.81)
    p=read_artifact(z,VAR)
    np.testing.assert_array_equal(p[VAR],z[VAR]);np.testing.assert_array_equal(p.time_bounds,d.time_bounds)
    with pytest.raises(ValueError,match="(?i)site|centre"):
        run(context(d,g.assign_coords(lon=g.lon+.03),geo),graph(a,loc,b))
    copied=d.copy(deep=True);copied.time_bounds.values[12,1]+=np.timedelta64(15,"m")
    with pytest.raises(ValueError,match="(?i)bounds|interval"):
        run(context(copied,g,geo),graph(a,loc,b))
    emit("10-081",alt=alt,entry="registered",A_only_at_new_B=change,real_new_B_days=len(gaps),NetCDF=True)
    files=[("a-model.nc",d,VAR),("b-grid.nc",grid_file(geo),"target_mesh"),("c-real-site-locator.nc",g,VAR)]
    s,row=station_desktop(tmp_path/"med-lin",files,("a",MEDIAN,[files[0][0]],{}),("b",LINEAR,["a"],{}),selected=[files[0][0]])
    y,report=reopen_desktop(s,row)
    np.testing.assert_allclose(y[VAR],z[VAR],rtol=0,atol=1e-9);assert report["output_read_back"]
    emit("10-081",alt=alt,entry="ordinary_desktop",NetCDF=True)

BARNES="station.metpy_barnes"
CRESSMAN="station.metpy_cressman"
FILL="fusion.series_missing_fallback"


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","method"),[("10-048",BARNES),("10-093",CRESSMAN)])
def test_same_native_clock_and_centre_interpolation_donor(tmp_path,i,method,alt):
    from test_remediation50_cycle009_series import snapshot_fallback,IDW

    c,d,peer,obs,_holes,v=snapshot_fallback(alt,IDW)
    peer[v].attrs["spatial_semantics"]="point_estimate"
    c=replace(c,sources=(wrap(d),wrap(peer)))
    a=("a",method,["source:0"],{});b=("b",FILL,["source:1","a"],dict(primary_index=0))
    h=np.isnan(peer[v].values)
    # Use the same real observed cohort and full authorized finite centre geometry.
    live=run(c,graph(a)).data.dataset
    assert np.isfinite(live[v]).all()
    got=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(got[v],np.where(h,live[v],peer[v]))
    np.testing.assert_array_equal(got[got[v].attrs["modeled_fallback_mask"]].astype(bool),h)
    more=c.observations.copy(deep=True);more["value"]+=.77
    onlya=run(replace(c,observations=more),graph(a,b)).data.dataset
    np.testing.assert_allclose((onlya[v]-got[v]).values[h],.77,rtol=0,atol=1e-8)
    np.testing.assert_array_equal((onlya[v]-got[v]).values[~h],0.)
    other=peer.copy(deep=True);other[v].values[np.isfinite(peer[v].values)]+=.44
    onlyb=run(replace(c,sources=(wrap(d),wrap(other))),graph(a,b)).data.dataset
    np.testing.assert_allclose((onlyb[v]-got[v]).values[~h],.44,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(onlyb[v].values[h],got[v].values[h])
    with pytest.raises(ValueError,match="(?i)primary snapshot already has all") as no:
        run(c,graph(a,("b",FILL,["a","source:1"],dict(primary_index=0))))
    assert no.value.details["kind"]=="no_new_information" and not no.value.details["no_operation"]["executed"]
    bad=peer.copy(deep=True);bad[v].attrs["physical_definition"]="another native height"
    with pytest.raises(ValueError,match="(?i)same physical definition"):
        run(replace(c,sources=(wrap(d),wrap(bad))),graph(a,b))
    wrong=peer.assign_coords(time=peer.time+np.timedelta64(17,"m"))
    with pytest.raises(ValueError,match="(?i)same actual.*time|UTC"):
        run(replace(c,sources=(wrap(d),wrap(wrong))),graph(a,b))
    q=read_artifact(got,v)
    np.testing.assert_array_equal(q[v],got[v]);np.testing.assert_array_equal(q.time,peer.time)

    # Check the original A-primary suggestion in a physically real radius case.
    # The smaller supported radius genuinely leaves four centre queries without
    # observations; no NaN is planted in the algorithm output.
    short=("a",method,["source:0"],dict(minimum_neighbors=1,search_radius=18000.))
    native=peer.copy(deep=True)
    iy,ix=np.indices(native[v].shape)
    native[v].values[:]=284.7+.31*iy+.48*ix+.4*alt
    coverage=run(c,graph(short)).data.dataset
    blank=np.isnan(coverage[v].values)
    assert blank.sum()==4
    gaps=("b",FILL,["a","source:1"],dict(primary_index=0))
    actual=run(replace(c,sources=(wrap(d),wrap(native))),graph(short,gaps)).data.dataset
    np.testing.assert_array_equal(actual[v],np.where(blank,native[v],coverage[v]))
    np.testing.assert_array_equal(actual[actual[v].attrs["modeled_fallback_mask"]].astype(bool),blank)
    read_artifact(actual,v)
    emit(i,alt=alt,entry="registered_modeled_donor",A_only_at_new_B=.77,B_only_at_retained=.44,B_recovered=int(h.sum()),
         real_primary_radius_gaps=int(blank.sum()),NetCDF=True)
    files=[("a-original-query-geometry.nc",d,v),("b-distinct-raw-model-gaps.nc",peer,v),("c-at-the-actual-epoch-measured.nc",obs,"value")]
    s,row=station_desktop(tmp_path/"metpy",files,("a",method,[files[0][0]],{}),("b",FILL,["a"],{}),selected=[files[0][0]])
    v2,rep=reopen_desktop(s,row)
    np.testing.assert_allclose(v2[v],got[v],rtol=0,atol=1e-9);assert rep["output_read_back"]
    emit(i,alt=alt,entry="ordinary_desktop",no_complete_primary_rerun=True,NetCDF=True)

SCALING="bias.xsdba_scaling"


def scale_cases(alt):
    from test_batch010_station_ratio_and_daily_scaling import station_fixture,daily_scaling_context
    from test_batch011_unit_affine_daily_dqm import repaired
    d,h,m,_held=station_fixture()
    for f in (d,h,m):
        if alt:
            f["lat"]=f.lat+.31
            f["lon"]=f.lon+.42
            f.attrs["entity_id"]="independent alternate surveyed native rain plot"
    for ds in (d,h):
        ds.attrs["source_role"]="forecast"
    h=h.assign({VAR:repaired(h)})
    if alt:m[VAR].values[:]+=.39
    # Complete disjoint histories; authentic gaps in the application only.
    def registered(x,prior,gauge):
        w=daily_scaling_context(x,prior,gauge)
        return replace(w,parameters={**w.parameters,"calibration_source_id":x.attrs["source_id"],
              "training_reference":gauge[VAR].assign_attrs(split="train"),
              "historical_simulation":prior[VAR].assign_attrs(split="train")})
    return d,h,m,registered


@pytest.mark.parametrize("alt",[False,True])
def test_same_utc_calibrated_model_retained_and_used_in_new_daily_fill(tmp_path,alt):
    d,h,m,ctx=scale_cases(alt)
    a=("a",SCALING,["source:0"],dict(adjustment_kind="+"));b=("b",LINEAR,["a"],{})
    delta=float((m[VAR]-h[VAR]).mean())
    one=run(ctx(d,h,m),graph(a)).data.dataset
    holes=np.isnan(d[VAR].values[:,0,0])
    assert np.array_equal(np.isnan(one[VAR].values[:,0,0]),holes)
    assert np.isfinite(one[VAR].values[~holes]).all() and delta>.8
    r=run(ctx(d,h,m),graph(a,b));out=r.data.dataset
    expected=pd.Series(d[VAR].values[:,0,0]+delta).interpolate(limit_area="inside").values
    np.testing.assert_allclose(out[VAR].values[:,0,0],expected,rtol=0,atol=1e-9)
    assert out[VAR].attrs["source_role"]=="model_estimate" and out[VAR].attrs["spatial_semantics"]=="point_estimate"
    np.testing.assert_array_equal(np.flatnonzero(out[out[VAR].attrs['recovery_mask']]),np.flatnonzero(holes))
    moved=d.copy(deep=True);moved[VAR].values[2,0,0]+=1.38
    q=run(ctx(moved,h,m),graph(a,b)).data.dataset
    assert float((q[VAR]-out[VAR]).values[3,0,0])==pytest.approx(.69)
    gauge=m.copy(deep=True);gauge[VAR].values[:]+=.51
    z=run(ctx(d,h,gauge),graph(a,b)).data.dataset
    np.testing.assert_allclose(z[VAR]-out[VAR],.51,rtol=0,atol=1e-9)
    for bad,msg in [(m.assign_attrs(split="holdout"),"reserved|holdout|train"),(m.assign_coords(lat=m.lat+.09),"site|coordinates|spatial|station"),
                    (m.assign_attrs(source_id=d.attrs["source_id"]),"independent")]:
        with pytest.raises((ValueError,SchemaError),match="(?i)"+msg):
            run(ctx(d,h,bad),graph(a,b))
    reopened=read_artifact(out,VAR);np.testing.assert_array_equal(reopened.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(reopened[VAR],out[VAR])
    with pytest.raises(ValueError,match="(?i)verified modeled"):
        run(ctx(reopened,h,m),graph(("b",LINEAR,["source:0"],{})))
    emit("10-056",alt=alt,entry="registered",A_only_at_new_B=.69,earlier_A_fit_only=.51,holes=int(holes.sum()),NetCDF=True)
    files=[("a-model.nc",d,VAR),("b-older-original-model.nc",h,VAR),("c-independent-older-model-site-gauge.nc",m,VAR)]
    s,row=station_desktop(tmp_path/"scale",files,("a",SCALING,[files[0][0]],a[3]),b,selected=[files[0][0]])
    p,report=reopen_desktop(s,row)
    np.testing.assert_allclose(p[VAR],out[VAR],rtol=0,atol=1e-9)
    assert report["output_read_back"]
    emit("10-056",alt=alt,entry="ordinary_desktop",NetCDF=True)

KNN="baseline.temporal_calendar_knn"
MED_HOUR="baseline.temporal_hour_median"


def hourly_pair(alt):
    from test_remediation50_cycle007_series import hourly,hourfixture,T
    x,d,h,_a,_b=hourfixture("07-085",alt,fully_covered=True)
    t=pd.DatetimeIndex(d.time.values)
    replacement=279.8+.61*np.sin(np.arange(len(t))*.38)
    peer=hourly(t,replacement,alt=alt).assign_attrs(source_id=f"independent raw modeled hourly keeper {alt}")
    long=[51,319,1607]
    peer[T].values[long]=np.nan
    if alt:
        def right(a):
            time=xr.DataArray(a.time_bounds.values[:,1],dims="time",attrs=dict(a.time.attrs))
            d=a.assign_coords(time=time)
            d[T].attrs["physical_definition"]="Native original UTC hour-end air temperature mean at the surveyed station"
            d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
            return d
        d,peer,h=(right(a) for a in (d,peer,h))
    return d,peer,h,long,T


@pytest.mark.parametrize("alt",[False,True])
def test_actual_two_earlier_native_output_roles_leave_only_independent_long_backup(tmp_path,alt):
    from ecodata.core.exceptions import SchemaError
    d,peer,early,long,v=hourly_pair(alt)
    a=("a",FILL,["source:0","source:1"],dict(primary_index=0));b=("b",KNN,["a"],{})
    def ctx(primary=d,secondary=peer,old=early):
        return AlgorithmContext((wrap(primary),wrap(secondary)),v,"continuous",parameters=dict(allow_training=True,
                 verified_station_target=station_target_from_dataset(early,v),prior_resources={"training_reference":old}))
    c=ctx()
    passed=run(c,graph(a,b));out=passed.data.dataset
    short=np.isnan(d[v].values)&np.isfinite(peer[v].values)
    assert short.sum()==4
    np.testing.assert_array_equal(np.flatnonzero(out["short_hour_recovery_mask"]),np.flatnonzero(short))
    np.testing.assert_array_equal(np.flatnonzero(out["prior_hour_backup_mask"]),long)
    modeled=np.where(np.isfinite(d[v]),d[v],peer[v])
    retained=np.isfinite(modeled)
    np.testing.assert_array_equal(out[v].values[retained],modeled[retained])
    assert out[v].notnull().all() and out[v].attrs["source_role"]=="model_estimate"
    new=peer.copy(deep=True);new[v].values[short]+=.82
    A=run(ctx(secondary=new),graph(a,b)).data.dataset
    np.testing.assert_array_equal(A[v].values[long],out[v].values[long])
    np.testing.assert_allclose((A[v]-out[v]).values[short],.82,rtol=0,atol=1e-9)
    old=early.copy(deep=True);old[v].values[:]+=.74
    B=run(ctx(old=old),graph(a,b)).data.dataset
    np.testing.assert_array_equal(B[v].values[retained],out[v].values[retained])
    np.testing.assert_allclose((B[v]-out[v]).values[long],.74,rtol=0,atol=1e-9)
    with pytest.raises((ValueError,SchemaError),match="(?i)distinct|independent"):
        run(ctx(secondary=peer.assign_attrs(source_id=d.attrs["source_id"])),graph(a,b))
    with pytest.raises((ValueError,SchemaError),match="(?i)protected|independent measured"):
        run(ctx(old=early.assign_attrs(split="holdout")),graph(a,b))
    with pytest.raises((ValueError,SchemaError),match="(?i)native intervals|time interval|UTC"):
        wrong=peer.copy(deep=True);wrong.time_bounds.values[13,1]+=np.timedelta64(5,"m")
        run(ctx(secondary=wrong),graph(a,b))
    p=read_artifact(out,v)
    np.testing.assert_array_equal(p[v],out[v]);np.testing.assert_array_equal(p.time_bounds,d.time_bounds)
    emit("10-084",alt=alt,entry="registered",A_retained_only=.82,A_on_B_new=0.,B_only_gap=.74,short_days=int(short.sum()),long_hours=len(long),NetCDF=True)
    files=[("a-forecast.nc",d,v),("b-independent-forecast.nc",peer,v),("c-independent-older-measured.nc",early,v)]
    s,row=station_desktop(tmp_path/"hourly",files,("a",FILL,[files[0][0],files[1][0]],a[3]),b,
                            selected=[files[0][0],files[1][0]])
    z,r=reopen_desktop(s,row)
    np.testing.assert_allclose(z[v],out[v],rtol=0,atol=1e-9);assert r["output_read_back"]
    emit("10-084",alt=alt,entry="ordinary_desktop",NetCDF=True)

AFFINE="bias.prior_series_affine"
XCLIM="temporal.xclim_statistics"
XOP=dict(statistic="sum",target_frequency="MS",temporal_semantics="interval_total",ape_complete_periods=True)


def month_fixture(alt):
    def src(start,n,id,prior=False,measured=False):
        t=pd.date_range(start,periods=n,freq="D")
        i=np.arange(n)
        x=3.55+.214*np.sin(i*.11)+.62*np.cos(i*.027)+.003*i+.17*alt
        if measured:
            days=t.days_in_month.to_numpy()
            x=1.13*x+.8/days
        f=xr.Dataset({VAR:("time",x,dict(units="mm",physical_variable="precipitation_amount",
                physical_definition="Native surveyed 24-hour precipitation in each UTC interval",
                temporal_semantics="interval_total",spatial_semantics="point" if measured else "point_estimate",data_kind="continuous",
                time_basis="UTC"))},coords=dict(time=xr.DataArray(t,dims="time",attrs={"time_basis":"UTC","bounds":"time_bounds"}),
                lat=37.27+.46*alt,lon=112.32+.63*alt),
                attrs=dict(source_role="measured" if measured else "forecast",station_id=f"actual alternative month gauge {alt}",
                source_id=id,crs="EPSG:4326",time_basis="UTC"))
        f["time_bounds"]=(("time","bound"),np.column_stack((t.values,(t+pd.Timedelta(days=1)).values)))
        f.time.encoding["units"]=f.time_bounds.encoding["units"]="days since 2000-01-01"
        if prior:
            f.attrs.update(split="train",ecodata_resource_role="training_reference" if measured else "historical_simulation",
                ecodata_resource_for=f"known original direct monthly forecast source {alt}",ecodata_resource_variable=VAR,
                ecodata_resource_provenance="measured" if measured else "forecast")
        return f
    early="2020-01-01" if not alt else "2023-01-01"
    current="2025-03-01" if not alt else "2026-02-01"
    end=pd.Timestamp(current)+pd.DateOffset(months=8)
    id=f"known original direct monthly forecast source {alt}"
    return src(current,(end-pd.Timestamp(current)).days,id),src(early,731,id,True),src(early,731,"different independent monthly rain instrument",True,True)


@pytest.mark.parametrize("alt",[False,True])
def test_xclim_monthly_rain_replays_two_independent_whole_years_for_same_monthly_fit(tmp_path,alt):
    d,h,m=month_fixture(alt)
    a=("a",XCLIM,["source:0"],XOP);b=("b",AFFINE,["a"],dict(replay_training_prefix=True))
    def ctx(model=d,past=h,gauge=m):
        return AlgorithmContext((wrap(model),),VAR,"continuous",parameters=dict(prior_resources=dict(
             historical_simulation=past,training_reference=gauge)))
    c=ctx()
    r=run(c,graph(a,b));y=r.data.dataset
    months=d[VAR].resample(time="MS").sum()
    expect=1.13*months+.8
    np.testing.assert_allclose(y[VAR],expect,rtol=0,atol=1e-8)
    np.testing.assert_array_equal(y.time_bounds.values,np.column_stack((months.time.values,(pd.DatetimeIndex(months.time.values)+pd.offsets.MonthBegin()).values)))
    proof=r.report["resource_preparation"]["prior_graph_replay"]
    assert proof["training_records"]==24 and not proof["used_application_values_for_fitting"]
    moved=d.copy(deep=True);moved[VAR].values[40]+=1.5
    x=run(ctx(model=moved),graph(a,b)).data.dataset
    assert float((x[VAR]-y[VAR]).values[1])==pytest.approx(1.695)
    gauge=m.copy(deep=True);gauge[VAR].values[:]*=1.04
    z=run(ctx(gauge=gauge),graph(a,b)).data.dataset
    np.testing.assert_allclose(z[VAR],1.04*y[VAR],rtol=0,atol=1e-8)
    with pytest.raises(ValueError,match="(?i)strictly earlier|before|must have"):
        run(ctx(past=h.assign_coords(time=h.time+np.timedelta64(2500,"D")),gauge=m),graph(a,b))
    with pytest.raises(ValueError,match="(?i)skip its same earlier|earlier .*replay"):
        run(c,graph(a,("b",AFFINE,["a"],dict(replay_training_prefix=False))))
    q=read_artifact(y,VAR)
    assert q[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(q[VAR],y[VAR]);np.testing.assert_array_equal(q.time_bounds,y.time_bounds)
    emit("10-069",alt=alt,entry="registered",A_only_at_new_B=1.695,B_only_multiplier=1.04,matched_earlier_months=24,NetCDF=True)
    files=[("a-rain-model.nc",d,VAR),("b-earlier-native-model.nc",h,VAR),("c-earlier-measured-depth.nc",m,VAR)]
    s,row=station_desktop(tmp_path/"calendar",files,("a",XCLIM,[files[0][0]],XOP),("b",AFFINE,["a"],{}),selected=[files[0][0]])
    out,report=reopen_desktop(s,row)
    np.testing.assert_allclose(out[VAR],y[VAR],rtol=0,atol=1e-8)
    plan=s["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])]
    from ecodata.algorithms.monthly_xclim_station_affine import month_blocks
    assert len(month_blocks(plan.days))>=2 and report["formal_acceptance"]["score"]["status"]=="not_scored"
    from ecodata.desktop.workflow_sampling import prepare,SamplePlanError
    from ecodata.algorithms.platform_search import platform_registry

    invalid=replace(plan,days=plan.days[1:],window=replace(plan.window,members=plan.days[1:]))
    with pytest.raises(SamplePlanError,match="不完整的已锁窗口"):
        prepare(s,row,platform_registry(),locked=invalid)
    assert s["_workflow_sample_locks"][(row["task"],row["scope"]["variable"])].signature==plan.signature
    emit("10-069",alt=alt,entry="ordinary_desktop",locked_full_months=len(month_blocks(plan.days)),NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_two_properly_fitted_qdm_monthly_are_parallel_alternatives(alt):
    from hashlib import sha256
    from test_remediation50_cycle004_history_control import histories,VAR as v
    c,d,old,held,clock,hsh=histories(alt,False)
    daily=c.parameters["training_reference"]
    factors=(daily.groupby("time.month").sum()/old[v].groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    state=xr.Dataset(dict(monthly_ratio=factors),attrs=dict(calibration_source_id=d.attrs["source_id"],
                     training_end=str(old.time_bounds.values[-1,1])))
    c=replace(c,parameters={**c.parameters,"fitted_state":state})
    qdm=("a","bias.xsdba_qdm",["source:0"],dict(adjustment_kind="+",nquantiles=12))
    monthly=("b","bias.prior_series_monthly_ratio",["source:0"],{})
    a=run(c,graph(qdm)).data.dataset
    b=run(c,graph(monthly)).data.dataset
    da,db=(float(abs(f[v]-d[v]).max()) for f in (a,b))
    assert min(da,db)>.3 and len(factors.month)==12
    for f in (a,b):np.testing.assert_array_equal(read_artifact(f,v)[v],f[v])
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(c,graph(qdm,("b",monthly[1],["a"],{})))
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(c,graph(qdm,("id","units.harmonize",["a"],dict(target_unit="cm/day")),("b",monthly[1],["id"],{})))
    with pytest.raises(ValueError,match="(?i)second bias correction|already calibrated"):
        run(replace(c,sources=(wrap(read_artifact(a,v)),)),graph(monthly))
    assert hsh==sha256(held[v].values.tobytes()).hexdigest()
    np.testing.assert_array_equal(held.time,clock)
    emit("10-074",alt=alt,entry="registered_independent_alternatives_and_repetition_guard",
         A_change=da,B_change=db,earlier_complete_daily_pairs=len(old.time),NetCDF=True)

DYNAMIC="bias.dynamic_regime"


@pytest.mark.parametrize("alt",[False,True])
def test_single_site_hour_climatology_cannot_act_as_spatial_dynamic_regime(alt):
    from test_remediation50_cycle007_series import hourfixture
    from test_remediation005_train_dynamic import sample,VAR as TGRID

    c,d,h,_a,_b=hourfixture("07-085",alt,fully_covered=True)
    v=next(k for k in d if k!="time_bounds")
    a=("a",MED_HOUR,["source:0"],{})
    x=run(c,graph(a)).data.dataset
    gaps=np.isnan(d[v].values)
    assert gaps.sum()==7 and x[v].notnull().all()
    earlier=h.copy(deep=True);earlier[v].values[:]+=.67
    y=run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":earlier}}),graph(a)).data.dataset
    np.testing.assert_allclose((y[v]-x[v]).values[gaps],.67,rtol=0,atol=1e-9)
    proof=read_artifact(x,v)
    np.testing.assert_array_equal(proof.time_bounds,d.time_bounds)
    assert proof[v].dims==("time",) and all(proof[k].ndim==0 for k in ("lat","lon"))

    hours=pd.DataFrame(dict(latitude=float(h.lat),longitude=float(h.lon),value=h[v].values[:144],
                       time=h.time.values[:144],unit="K",split="train",variable="air_temperature"))
    hours.attrs.update(source_role="measured",crs="EPSG:4326",time_basis="UTC",source_id=h.attrs["source_id"])
    with pytest.raises(ValueError,match="动态订正需要可定位|有效训练配对样本不足|背景场恒定"):
        run(replace(c,observations=hours,parameters={**c.parameters,"observation_crs":"EPSG:4326"}),
            graph(a,("b",DYNAMIC,["a"],{})))

    _late,_peer,old,_same,observed=sample(int(alt))
    model=old.isel(time=3).copy(deep=True)
    z=observed.isel(time=3)
    lon,lat=np.meshgrid(z.lon.values,z.lat.values)
    lo,la=lon.ravel(),lat.ravel()
    physical=pd.DataFrame(dict(latitude=la,longitude=lo,value=z[TGRID].values.ravel(),
          time=np.repeat(z.time.values,la.size),unit="K",split="train",variable="air_temperature"))
    physical.attrs.update(source_role="measured",crs="EPSG:4326",time_basis="UTC",source_id=z.attrs["source_id"])
    cc=AlgorithmContext((wrap(model),),TGRID,"continuous",observations=physical,parameters=dict(observation_crs="EPSG:4326"))
    earlier_fit=run(cc,graph(("b",DYNAMIC,["source:0"],{}))).data.dataset
    delta=float(abs(earlier_fit[TGRID]-model[TGRID]).max());assert delta>.2
    np.testing.assert_array_equal(read_artifact(earlier_fit,TGRID)[TGRID],earlier_fit[TGRID])
    emit("10-039",alt=alt,entry="registered_independent_controls_and_spatial_refusal",
         A_earlier_fit_changes_true_hour_slots=.67,A_new_hours=int(gaps.sum()),B_spatial_control_changes=delta,
         true_earlier_survey_sites=len(la),NetCDF=True)
