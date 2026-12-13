"""Exact C11 native values, live parent, independent inputs and NetCDF witnesses."""
from dataclasses import replace
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.core.exceptions import EcoDataError
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop
from test_remediation50_cycle008_series import raster_hours,cube_graph,T
from test_remediation50_cycle009_series import context,series_layout,grid_file,target_descriptor,VAR
from test_batch024_prior_exact_spatial import backend_report

CUBIC="spatial.xarray_cubic"
LOC="bridge.station_series"
MONTHLY="bias.prior_series_monthly_ratio"
NEAREST="spatial.regrid.nearest"
MAX="spatial.xarray_max"
MIN="spatial.xarray_min"
MEAN="spatial.xarray_mean"
FORWARD="baseline.temporal_ffill"
HOUR_MEDIAN="baseline.temporal_hour_median"
REG="station.pykrige_regression"
FALLBACK="fusion.series_missing_fallback"
AFFINE="bias.station_affine"
SEALED=os.getenv("C11_SERIES_BEFORE")=="1"


def emit(i,**w):print("REM50C11 "+json.dumps(dict(original_id=i,**w),sort_keys=True))


def desktop(path,files,a,b,out,v,atol=1e-9,**opts):
    s,r=station_desktop(path,files,a,b,selected=[files[0][0]],**opts)
    x,log=reopen_desktop(s,r)
    np.testing.assert_allclose(x[v],out[v],rtol=0,atol=atol)
    if "time" in out.coords: np.testing.assert_array_equal(x.time,out.time)
    assert log["output_read_back"]
    return x,log


@pytest.mark.parametrize("alt",[False,True])
def test_10_099_cubic_same_recipe_on_all_earlier_months(tmp_path,alt):
    from test_batch009_station_affine_history import GEO,runtime
    from test_batch015_monthly_site_ratio_and_weighted import monthly_fixture
    d,h,m=monthly_fixture()
    if alt:
        d,h,m=(x.assign_coords(lat=x.lat+.27,lon=x.lon-.31) for x in (d,h,m))
        h,m=(x.isel(time=slice(365,None)) for x in (h,m))
    yd,xd=GEO.lat.values+.27*alt,GEO.lon.values-.31*alt
    geo=GEO.assign_coords(lat=yd,lon=xd).assign_attrs(crs="EPSG:4326",source_id=f"distinct earlier cubic target {alt}",
                         ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",
                         ecodata_resource_variable=VAR,ecodata_resource_for=d.attrs["source_id"],split="train")
    for x in (h,d):
        y,z=np.indices(x[VAR].shape[1:])
        x[VAR].values[:]+=(.117*y*z*z)[None,:,:]*(1+.11*np.cos(.07*np.arange(len(x.time)))[:,None,None])
    def site(ds):return ds[VAR].interp(lat=yd[1],lon=xd[1],method="cubic").values
    def c(app=d,old=h,gauge=m):
        q=runtime(app,m,old,target_grid=geo,verified_station_target=station_target_from_dataset(m,VAR))
        return replace(q,target_lat=tuple(yd),target_lon=tuple(xd),
            parameters={**q.parameters,"prior_resources":dict(historical_simulation=old,training_reference=gauge)})
    a=("a",CUBIC,["source:0"],{});l=("loc",LOC,["a"],dict(series_kind="daily_precipitation"))
    b=("b",MONTHLY,["loc"],dict(replay_training_prefix=True)); route=graph(a,l,b)
    if SEALED:
        with pytest.raises((ValueError,EcoDataError),match="(?i)cubic|monthly|replay") as err:
            run(c(),route)
        emit("10-099",alt=alt,entry="sealed_exact_same_fixture",reason=str(err.value))
        return
    r=run(c(),route);z=r.data.dataset
    ht=h.time.dt.month.values;lt=d.time.dt.month.values
    factors=np.array([float(m[VAR].values[ht==k].sum())/site(h)[ht==k].sum() for k in range(1,13)])
    np.testing.assert_allclose(z[VAR].values[:,0,0],factors[lt-1]*site(d),rtol=0,atol=1e-9)
    proof=r.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[CUBIC,LOC] and proof["confirmed_calendar_months"]==list(range(1,13))
    q=d.copy(deep=True);q[VAR].values[7,3,3]+=.74
    A=run(c(app=q),route).data.dataset; da=float(abs(A[VAR]-z[VAR]).max());assert da>.3
    assert np.count_nonzero(abs(A[VAR].values-z[VAR].values)>1e-9)==1
    mm=m.copy(deep=True);mm[VAR].values[ht==lt[7]]*=1.08
    B=run(c(gauge=mm),route).data.dataset
    np.testing.assert_allclose(B[VAR].values[:,0,0],z[VAR].values[:,0,0]*np.where(lt==lt[7],1.08,1.),rtol=0,atol=1e-9)
    for bad_h,bad_m,match in ((h.isel(time=slice(-330,None)),m.isel(time=slice(-330,None)),"complete|month"),
                              (h,m.assign_attrs(split="holdout"),"protect|hold|train"),
                              (h,m.assign_coords(lon=m.lon+.04),"site|location|station")):
        with pytest.raises((ValueError,EcoDataError),match="(?i)"+match):
            run(c(old=bad_h,gauge=bad_m),route)
    snap=read_artifact(z,VAR);np.testing.assert_array_equal(snap.time_bounds,d.time_bounds)
    emit("10-099",alt=alt,entry="registered",A_only_at_new_B=da,B_only_matching_month_factor=1.08,earlier_days=len(h.time),NetCDF=True)
    files=[("a-native.nc",d,VAR),("b-actual-grid.nc",grid_file(geo),"target_mesh"),("c-original-earlier.nc",h,VAR),
           ("d-independent-gauge.nc",m,VAR)]
    desktop(tmp_path/"cubic-monthly",files,("a",CUBIC,[files[0][0]],{}),("b",MONTHLY,["a"],{}),z,VAR)
    emit("10-099",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op","method"),[("11-006",MIN,"ffill"),("11-051",MAX,"nearest")])
def test_verified_center_extremum_not_a_station_measurement(tmp_path,alt,i,op,method):
    start=8 if not alt else 11
    gaps=(start,start+8,start+17)
    d,_h,g,geo=series_layout(alt,gaps)
    if alt:
        d=d.assign_coords(time=xr.DataArray(d.time_bounds.values[:,1],dims="time",attrs=dict(d.time.attrs)))
        d.time.encoding["units"]=d.time_bounds.encoding["units"]="days since 2000-01-01"
    g=target_descriptor(g); B="reconstruction.daily_"+method
    a=("a",op,["source:0"],{});l=("loc",LOC,["a"],dict(series_kind="daily_precipitation"));b=("b",B,["loc"],{})
    c=context(d,g,geo);route=graph(a,l,b)
    if SEALED:
        try:
            out=run(c,route).data.dataset
        except ValueError as err:
            emit(i,alt=alt,entry="sealed_exact_same_fixture",correct_support=False,reason=str(err))
        else:
            emit(i,alt=alt,entry="sealed_exact_same_fixture",correct_support=True,NetCDF=bool(read_artifact(out,VAR).sizes))
        return
    r=run(c,route);z=r.data.dataset
    f=(np.min if op==MIN else np.max)(d[VAR].values[:,2:4,2:4],axis=(1,2))
    expected=pd.Series(f).ffill().to_numpy()
    np.testing.assert_allclose(z[VAR].values[:,0,0],expected,rtol=0,atol=1e-9)
    q=d.copy(deep=True);q[VAR].values[start-1,2:4,2:4]+=.82
    a_only=run(context(q,g,geo),route).data.dataset
    da=float((a_only[VAR]-z[VAR]).values[start,0,0]);assert da==pytest.approx(.82)
    np.testing.assert_array_equal(np.flatnonzero(z[z[VAR].attrs["recovery_mask"]]),gaps)
    assert not backend_report(r,op)["destination_area_statistic_verified"]
    s=read_artifact(z,VAR);np.testing.assert_array_equal(s.time_bounds,d.time_bounds)
    assert z[VAR].attrs["source_role"]=="model_estimate"
    for bad,lg in [(d,g.assign_coords(lat=g.lat+.034)),(d.assign_attrs(time_basis="CST"),g)]:
        with pytest.raises((ValueError,EcoDataError),match="(?i)clock|UTC|station|centre|time_basis"):
            run(context(bad,lg,geo),route)
    holes=d.copy(deep=True);holes[VAR].values[start+1,0,0]=np.nan
    with pytest.raises((ValueError,EcoDataError),match="(?i)complete original"):
        run(context(holes,g,geo),route)
    missing=d.copy(deep=True);missing[VAR].values[0]=np.nan;missing[VAR].values[-1]=np.nan
    missing[VAR].values[start+3:start+6]=np.nan
    bounded=run(context(missing,g,geo),route).data.dataset
    assert np.isnan(bounded[VAR].values[[0,start+3,start+4,start+5,-1]]).all()
    emit(i,alt=alt,entry="registered",A_only_at_new_B=da,new_original_days=len(gaps),NetCDF=True)
    files=[("a-native.nc",d,VAR),("b-actual-grid.nc",grid_file(geo),"target_mesh"),("c-actual-site.nc",g,VAR)]
    desk,_=desktop(tmp_path/"day-recovery",files,("a",op,[files[0][0]],{}),("b",B,["a"],{}),z,VAR)
    np.testing.assert_array_equal(desk.time_bounds,z.time_bounds)
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_11_012_daily_nearest_station_stays_a_station(tmp_path,alt):
    from test_remediation50_cycle010_series import scale_cases

    d,h,m,c0=scale_cases(alt)
    A="reconstruction.daily_nearest";a=("a",A,["source:0"],{})
    d=d.copy(deep=True)
    pos=np.arange(len(d.time))
    d[VAR].values[:,0,0]=4.1+.6*np.cos(pos*.57+.23*alt)+.16*pos
    gaps=(5,11) if not alt else (6,12)
    d[VAR].values[list(gaps),0,0]=np.nan
    c=c0(d,h,m)
    field=run(c,graph(a)).data.dataset
    disk=read_artifact(field,VAR); assert field[VAR].notnull().all()
    np.testing.assert_array_equal(disk.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(disk[disk[VAR].attrs["recovery_mask"]].values[:,0,0]),gaps)
    q=d.copy(deep=True);q[VAR].values[gaps[0]-1,0,0]+=.64
    got=run(c0(q,h,m),graph(a)).data.dataset
    assert float((got[VAR]-field[VAR]).values[gaps[0],0,0])==pytest.approx(.64)

    ctx=replace(c,target_lat=(d.lat.item()-.04,d.lat.item()+.04),target_lon=(d.lon.item()-.04,d.lon.item()+.04))
    with pytest.raises((ValueError,EcoDataError),match="(?i)station|point.*raster") as refusal:
        run(ctx,graph(a,("b",NEAREST,["a"],{})))
    cube,_,_,_,_,_,_=raster_hours("09-056",alt)
    good=cube.sources[0].dataset.isel(time=1,drop=False)
    g=replace(cube,sources=(wrap(good),),parameters={})
    r=run(g,graph(("b",NEAREST,["source:0"],{}))).data.dataset
    assert r[T].dims==("lat","lon") and r[T].notnull().all() and read_artifact(r,T).time==good.time
    emit("11-012",alt=alt,entry="registered",reason=str(refusal.value),same_actual_UTC=True,A_own_numeric=.64,separate_real_grid=True,NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_11_034_hourly_max_then_separate_older_same_station_median(tmp_path,alt):
    c,d,g,h,holes,_a,_b=raster_hours("09-046",alt)
    g=g.assign_coords(lat=d.lat.values.reshape(3,2).mean(1),lon=d.lon.values.reshape(3,2).mean(1))
    g.attrs.update(ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",split="train",
                   ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=T)
    h=h.assign_coords(lat=float(g.lat[1]),lon=float(g.lon[1]))
    c=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
              parameters=dict(c.parameters,target_grid=g,verified_station_target=station_target_from_dataset(h,T),
                              prior_resources={"training_reference":h}))
    a=("a",MAX,["source:0"],{});b=("b",HOUR_MEDIAN,["a"],{});route=cube_graph(a,b)
    if SEALED:
        try: run(c,route)
        except ValueError as err: emit("11-034",alt=alt,entry="sealed_exact_same_fixture",reason=str(err))
        else: emit("11-034",alt=alt,entry="sealed_exact_same_fixture",worked=True)
        return
    r=run(c,route);z=r.data.dataset
    idx=np.flatnonzero(z[T+"__recovered"]);assert idx.tolist()==holes
    anchor=np.max(d[T].values[:,2:4,2:4],axis=(1,2))
    keep=np.isfinite(anchor);np.testing.assert_allclose(z[T].values[keep],anchor[keep],rtol=0,atol=1e-9)
    measured=pd.Series(h[T].values,index=h.time.values)
    expect=np.array([measured[measured.index.hour==k].median() for k in z.time.dt.hour.values[~keep]])
    np.testing.assert_allclose(z[T].values[~keep],expect,rtol=0,atol=1e-9)
    u=d.copy(deep=True);u[T].values[holes[0]-1,2:4,2:4]+=.76
    da=run(replace(c,sources=(wrap(u),)),route).data.dataset[T]-z[T]
    assert float(abs(da).max())==pytest.approx(.76)
    assert np.all(da.values[~keep]==0)
    train=h.assign({T:h[T]+.54});train[T].attrs=dict(h[T].attrs)
    def hist(old):return replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":old}))
    db=run(hist(train),route).data.dataset[T]-z[T]
    np.testing.assert_allclose(db.values[~keep],.54,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(db.values[keep],0.)
    for bad in (h.assign_attrs(split="holdout"),h.assign_coords(time=h.time+np.timedelta64(375,"D")),h.assign_coords(lat=h.lat+.07)):
        with pytest.raises((ValueError,EcoDataError),match="(?i)earlier|site|location|protect|hold|train"):
            run(hist(bad),route)
    np.testing.assert_array_equal(read_artifact(z,T)[T],z[T])
    assert not backend_report(r,MAX)["destination_area_statistic_verified"]
    emit("11-034",alt=alt,entry="registered",A_retained_K=.76,A_only_at_new_B=0.,B_only_gap_K=.54,B_gaps=len(idx),NetCDF=True)
    f=[("a-native.nc",d,T),("b-target.nc",grid_file(g),"target_mesh"),("c-earlier-thermometer.nc",h,T)]
    desktop(tmp_path/"max-hour",f,("a",MAX,[f[0][0]],{}),b,z,T)
    emit("11-034",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_11_041_forward_applies_on_same_actual_center_clock_only(tmp_path,alt):
    c,d,g,h,holes,_a,_b=raster_hours("09-056",alt)
    d=d.copy(deep=True)
    gap=np.array([6,16,17,41,42,43])+(int(alt)*2)
    # Two bounded cases and a genuine long outage which must stay unknown.
    for hole in holes:
        d[T].values[hole]=d[T].values[hole-1]+.04
    d[T].values[gap]=np.nan
    g.attrs.update(ecodata_resource_role="target_grid",ecodata_resource_provenance="geometry",split="train",
                   ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=T)
    def context(src=d, geo=g):
        return replace(c,sources=(wrap(src),),parameters={"target_grid":geo})
    a=("a",MEAN,["source:0"],{});b=("b",FORWARD,["a"],{});route=graph(a,b)
    if SEALED:
        with pytest.raises((ValueError,EcoDataError),match="(?i)time series|cell mean|clock") as err:
            run(context(),route)
        emit("11-041",alt=alt,entry="sealed_exact_same_fixture",reason=str(err.value))
        return
    r=run(context(),route);z=r.data.dataset
    expected=d[T].values.reshape(len(d.time),3,2,3,2).mean(axis=(2,4))
    expected[gap[0]]=expected[gap[0]-1];expected[gap[1:3]]=expected[gap[1]-1]
    np.testing.assert_allclose(z[T],expected,rtol=0,atol=1e-9,equal_nan=True)
    assert int(z[z[T].attrs["recovery_mask"]].sum())==27
    assert z[T].values[gap[3:]].size and np.isnan(z[T].values[gap[3:]]).all()
    other=d.copy(deep=True);other[T].values[gap[0]-1,2:4,2:4]+=.92
    A=run(context(other),route).data.dataset[T]-z[T]
    assert float(A.values[gap[0],1,1])==pytest.approx(.92)
    assert not backend_report(r,MEAN)["destination_area_statistic_verified"]
    for side,geometry in ((d.assign_attrs(time_basis="local"),g),(d,g.assign_coords(lat=g.lat+.011))):
        with pytest.raises((ValueError,EcoDataError),match="(?i)center|centre|UTC|native|time_basis"):
            run(context(side,geometry),route)
    s=read_artifact(z,T)
    np.testing.assert_array_equal(s.time,d.time);np.testing.assert_array_equal(s[T],z[T])
    with pytest.raises((ValueError,EcoDataError),match="(?i)live"):
        run(replace(context(),sources=(wrap(s),)),graph(("b",FORWARD,["source:0"],{})))
    emit("11-041",alt=alt,entry="registered",A_only_at_new_B=.92,new_cells=27,long_gap_retained=27,NetCDF=True)
    f=[("a-native.nc",d,T),("b-target.nc",grid_file(g),"target_mesh")]
    desktop(tmp_path/"mean-hour",f,("a",MEAN,[f[0][0]],{}),b,z,T)
    emit("11-041",alt=alt,entry="ordinary_desktop",NetCDF=True)


def snapshot(alt):
    raw=raster_hours("09-056",alt)[1].isel(time=1,drop=False).copy(deep=True)
    raw=raw.assign_attrs(source_id=f"original native snapshot {alt}")
    raw[T].attrs["physical_definition"]="Instantaneous screen-level air temperature at 2 m AGL"
    epoch=pd.Timestamp(raw.time.values)
    y,x=np.meshgrid(raw.lat.values,raw.lon.values,indexing="ij")
    def measured(yy,xx,group):
        size=len(yy)
        return pd.DataFrame(dict(station_id=[f"{group}{i}" for i in range(size)],
            time=[epoch.isoformat()+"Z"]*size,latitude=yy,longitude=xx,value=np.ones(size)*280.,
            variable=["air_temperature"]*size,unit=["K"]*size,qc_flag=["VALID"]*size,
            split=["train"]*size,source_role=["measured"]*size))
    def file(frame,role):
        return table_dataset(frame,crs="EPSG:4326").assign_attrs(crs="EPSG:4326",source_role="measured",time_basis="UTC",
             temporal_semantics="instantaneous",source_id=role+str(alt),ecodata_resource_role=role,
             ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=T,ecodata_resource_provenance="measured",split="train",
             physical_definition=raw[T].attrs["physical_definition"])
    def fit(z,frame):
        used=z[T].interp(lat=xr.DataArray(frame.latitude,dims="station"),lon=xr.DataArray(frame.longitude,dims="station"))
        other=frame.copy(deep=True);other["value"]=.83*used.values+48.
        return other
    yy=raw.lat.values[0];xx=raw.lon.values[0]
    a=measured(yy+np.array([.03,.04,.04,.48,.47,.32,.18,.29,.16,.47,.08,.41]),
               xx+np.array([.03,.24,.46,.03,.46,.43,.08,.23,.41,.22,.30,.36]),"A-from-survey-")
    a.value=278.0+3.2*(a.latitude-yy)+1.7*(a.longitude-xx)+.29*np.sin(np.arange(len(a))*1.47)
    b=measured(yy+np.array([.125,.285,.345,.185,.325,.295]),
               xx+np.array([.155,.225,.345,.105,.345,.295]),"B-independent-survey-")
    return raw,epoch,a,b,file,fit,y,x


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize(("i","op"),[("11-005",REG),("11-050",FALLBACK)])
def test_distinct_same_utc_fit_uses_live_A_background(tmp_path,alt,i,op):
    d,epoch,obs,b,file,fit,y,x=snapshot(alt)
    original=d.attrs["source_id"]
    if op==REG:
        aux=xr.Dataset(dict(elevation=(("lat","lon"),125+22*np.sin(y*2.1+x*.7)+48*(y-y.min())+33*(x-x.min()),
                    dict(units="m",physical_variable="altitude",data_kind="continuous"))),
              coords=dict(lat=d.lat.values,lon=d.lon.values),attrs=dict(crs="EPSG:4326",source_id="independent original terrain DEM",
                    ecodata_resource_role="auxiliary",ecodata_resource_for=original,ecodata_resource_variable=T,
                    ecodata_resource_provenance="geometry",source_role="geometry",split="train"))
        train=obs.assign(time=pd.to_datetime(obs.time,utc=True))
        train.attrs=dict(file(obs,"observations").attrs)
        current=AlgorithmContext((wrap(d),),T,"continuous",tuple(d.lat.values),tuple(d.lon.values),
                    observations=train,auxiliaries=(aux,),parameters=dict(observation_crs="EPSG:4326"))
        a=("a",REG,["source:0"],{})
    else:
        aux=None
        donor=d.copy(deep=True).assign_attrs(source_id=f"native same-height donor {alt}",source_role="forecast",
             ecodata_resource_role="native_affine_fallback_donor",ecodata_resource_for=original,ecodata_resource_variable=T,
             ecodata_resource_provenance="forecast",split="application")
        donor[T].values[:]+=.37
        d[T].values[0:2,3]=np.nan
        current=AlgorithmContext((wrap(d),wrap(donor)),T,"continuous",parameters=dict(observation_crs="EPSG:4326"))
        a=("a",FALLBACK,["source:0","source:1"],dict(primary_index=0))
    B=("b",AFFINE,["a"],{})
    live=run(current,graph(a)).data.dataset
    obs_b=fit(live,b)
    cal=file(obs_b,"calibration_observations")
    def withcal(ctx=current,meas=cal):return replace(ctx,parameters=dict(ctx.parameters,calibration_observations=meas))
    try:
        r=run(withcal(),graph(a,B))
    except ValueError as err:
        if not SEALED:raise
        emit(i,alt=alt,entry="sealed_exact_same_fixture",reason=str(err))
        return
    z=r.data.dataset
    np.testing.assert_allclose(z[T],.83*live[T]+48,rtol=0,atol=1e-8)
    if op==REG:
        changed=train.copy(deep=True);changed.loc[[4,9],"value"]+=[2.35,-1.52]
        new=replace(current,observations=changed)
        position=(4,5)
    else:
        changed=donor.copy(deep=True);changed[T].values[0,3]+=.84
        new=replace(current,sources=(wrap(d),wrap(changed)))
        position=(0,3)
    A=run(withcal(new),graph(a,B)).data.dataset
    aa=float(abs(A[T]-z[T]).max()) if op==REG else float(abs(A[T]-z[T]).values[position])
    assert aa>(.04 if op==REG else .12)
    obs_b.value+=.52
    BB=run(withcal(meas=file(obs_b,"calibration_observations")),graph(a,B)).data.dataset
    np.testing.assert_allclose(BB[T]-z[T],.52,rtol=0,atol=1e-8)
    q=read_artifact(z,T);assert q.time==d.time
    if SEALED:
        emit(i,alt=alt,entry="sealed_exact_same_fixture",A_only_at_new_B=aa,B_only=.52,NetCDF=True)
        return
    alias=current.observations.attrs["source_id"] if op==REG else donor.attrs["source_id"]
    for bad in (cal.assign_attrs(source_id=alias),cal.assign_attrs(split="holdout"),
                file(obs_b.assign(time=[(epoch+pd.Timedelta(minutes=17)).isoformat()+"Z"]*len(obs_b)),"calibration_observations")):
        with pytest.raises((ValueError,EcoDataError),match="(?i)independent|differ|epoch|protect|UTC|train|own|station|covariate"):
            run(withcal(meas=bad),graph(a,B))
    if op==REG:
        wrong=aux.assign_attrs(source_id=cal.attrs["source_id"])
        with pytest.raises((ValueError,EcoDataError),match="(?i)auxiliary|elevation|distinct|cohort"):
            run(withcal(replace(current,auxiliaries=(wrong,))),graph(a,B))
    else:
        assert backend_report(r,AFFINE)["actual_native_same_utc_fallback"]==2
        with pytest.raises((EcoDataError,ValueError),match="(?i)native|independent"):
            run(withcal(meas=cal.assign_attrs(physical_definition="temperature at 4 metres")),graph(a,B))
        bad=donor.assign_coords(time=donor.time+np.timedelta64(1,"h"))
        with pytest.raises((ValueError,EcoDataError),match="(?i)actual|UTC|native"):
            run(withcal(replace(current,sources=(wrap(d),wrap(bad)))),graph(a,B))
    emit(i,alt=alt,entry="registered",A_only_at_new_B=aa,B_only=.52,NetCDF=True)
    files=[("a-native.nc",d,T),("b-independent-B.nc",cal,"value")]
    if op==REG:
        files += [("c-original-fit-A.nc",file(obs,"observations"),"value"),("d-original-dem.nc",aux,"elevation")]
    else:
        files += [("c-original-model-donor.nc",donor,T)]
    desktop(tmp_path/"affine",files,("a",op,[files[0][0]],{}),B,z,T,atol=1e-8)
    emit(i,alt=alt,entry="ordinary_desktop",NetCDF=True)
