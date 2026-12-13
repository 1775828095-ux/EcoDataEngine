"""C8 exact guarded station workflow execution and auditable denominators."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle as wrap
from ecodata.core.exceptions import SchemaError,ValidationError
from ecodata.algorithms.station_series import station_target_from_dataset
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle003_series import read_artifact,station_desktop,reopen_desktop
from test_remediation50_cycle007_series import prior_pair,hourly,hourfixture,trace,T,VAR,PEER
from test_remediation50_station_double_guard import old_fit,with_state
from test_remediation50_cycle006_series import rainprior


SELECT="bridge.select_time"
SEM="temporal.semantic"
MEDIAN="baseline.temporal_hour_median"
KNN="baseline.temporal_calendar_knn"
MONTHLY="bias.prior_series_monthly_ratio"
BILINEAR="spatial.bilinear"
LOCATED="bridge.station_series"
NONNEG="raster_task.nonnegative"
FORWARD="baseline.temporal_ffill"
IDW="raster_task.fusion.idw"
SPATIAL_MEDIAN="spatial.xarray_median"
CONS="spatial.conservative"
DAILY_NEAR="reconstruction.daily_nearest"

def emit(i,**p): print("REM50C8 "+json.dumps(dict(original_id=i,**p),sort_keys=True))

@pytest.mark.parametrize("alt",[False,True])
def test_weighted_two_originals_independent_earlier_months_lead_to_real_ratio(tmp_path,alt):
    c,x,y,(h,j),m,held,a,_=prior_pair("08-052",alt)
    a=(*a[:3],dict(a[3],primary_share=.71 if alt else .75))
    b=("b",MONTHLY,["a"],{})
    earlier=run(replace(c,sources=tuple(map(wrap,(h,j)))),graph(a)).data.dataset
    m[VAR].values[:]=earlier[VAR].values*(1.10+.035*m.time.dt.month.values[:,None,None])
    live=run(c,graph(a)).data.dataset
    z=run(c,graph(a,b));out=z.data.dataset
    factors=1.10+.035*x.time.dt.month.values
    np.testing.assert_allclose(out[VAR].values[:,0,0],live[VAR].values[:,0,0]*factors,rtol=0,atol=1e-10)
    receipts=trace(z)["verified_actual_two_model_station_ratio"]
    assert receipts["calibration"]==MONTHLY and receipts["earlier_UTC_pairs"]==len(h.time)
    altered=[d.copy(deep=True) for d in (x,y)]
    altered[1-a[3]["primary_index"]][VAR].values[7,0,0]+=.8
    aa=run(replace(c,sources=tuple(map(wrap,altered))),graph(a,b)).data.dataset
    da=float(abs(aa[VAR]-out[VAR]).max());assert da>.2
    other=m.copy(deep=True); month=int(x.time.dt.month.values[7])
    other[VAR].values[other.time.dt.month==month]*=1.12
    def inputs(h,j,m):
        prior=dict(historical_simulation=h,training_reference=m,**{PEER:j})
        return replace(c,parameters=dict(c.parameters,prior_resources=prior))
    bb=run(inputs(h,j,other),graph(a,b)).data.dataset
    np.testing.assert_allclose(bb[VAR].values[:,0,0],out[VAR].values[:,0,0]*np.where(x.time.dt.month==month,1.12,1.),rtol=0,atol=1e-9)
    with pytest.raises(ValueError,match="complete earlier UTC calendar"):
        run(inputs(*(d.isel(time=slice(32,None)) for d in (h,j,m))),graph(a,b))
    for altered_m in (held,m.assign_attrs(source_id=y.attrs['source_id'].upper())):
        with pytest.raises(ValueError,match="(?i)independent|train|validation"):
            run(inputs(h,j,altered_m),graph(a,b))
    with pytest.raises(ValueError,match="(?i)already calibrated"):
        run(with_state(read_artifact(live,VAR),VAR,old_fit(live,VAR,MONTHLY,alt=alt)),
            graph(("b",MONTHLY,["source:0"],{})))
    saved=read_artifact(out,VAR)
    np.testing.assert_array_equal(saved.time_bounds,x.time_bounds)
    np.testing.assert_array_equal(saved[VAR],out[VAR])
    emit("08-080",alt=alt,entry="registered",A_only=da,B_only_month_factor=1.12,prior_days=len(h.time),NetCDF=True)
    files=[("a-live-one.nc",x,VAR),("b-live-two.nc",y,VAR),("c-prior-primary.nc",h,VAR),
           ("d-prior-secondary.nc",j,VAR),("e-independent-gauge.nc",m,VAR)]
    scan,row=station_desktop(tmp_path/"weighted",files,("a",a[1],[files[0][0],files[1][0]],a[3]),b,
                            selected=[files[0][0],files[1][0]])
    q,report=reopen_desktop(scan,row)
    np.testing.assert_allclose(q[VAR],out[VAR],rtol=0,atol=1e-10);assert report["output_read_back"]
    emit("08-080",alt=alt,entry="ordinary_desktop",NetCDF=True)


def rain_bilinear(alt):
    from test_batch015_monthly_site_ratio_and_weighted import monthly_fixture
    from test_batch009_station_affine_history import GEO, VAR
    x,h,m=monthly_fixture()
    if alt:
        # Two distinct calendar/product windows with actual locations; no new
        # dates will be inserted during either registered or Desktop execution.
        y,z=x.lat.values+.57,x.lon.values-.43
        fixed=GEO.assign_coords(lat=GEO.lat.values+.57,lon=GEO.lon.values-.43)
        x=x.assign_coords(lat=y,lon=z)
        h=h.assign_coords(lat=h.lat.values+.57,lon=h.lon.values-.43)
        m=m.assign_coords(lat=m.lat.values+.57,lon=m.lon.values-.43)
        x[VAR].values[:]+=.72;h[VAR].values[:]+=.31;m[VAR].values[:]+=.51
        h=h.isel(time=slice(365,None));m=m.isel(time=slice(365,None))
    else:fixed=GEO.copy(deep=True)
    return x,h,m,fixed,VAR

@pytest.mark.parametrize("alt",[False,True])
def test_named_legacy_bilinear_converts_at_exact_target_and_refits_monthly(tmp_path,alt):
    from test_batch009_station_affine_history import runtime,REG
    from test_batch017_sampled_station_histories import proposed,assert_real_desktop
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    x,h,m,g,v=rain_bilinear(alt)
    def context(app=x,old=h,gauge=m):
        q=runtime(app,gauge,old,target_grid=g,verified_station_target=station_target_from_dataset(m,v))
        return replace(q,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    new=proposed(BILINEAR,MONTHLY)
    def via(c):return UnifiedAlgorithmPipeline(REG).run_graph(c,new,auto_bridge=False)
    q=via(context());out=q.data.dataset
    y=float(g.lat.values[np.argmin(abs(g.lat.values-m.lat.item()))])
    w=float(g.lon.values[np.argmin(abs(g.lon.values-m.lon.item()))])
    def sample(d):return d[v].interp(lat=y,lon=w).values
    factors=np.array([float(m[v].where(m.time.dt.month==k).sum())/np.sum(sample(h)[h.time.dt.month.values==k])
                       for k in range(1,13)])
    want=sample(x)*factors[x.time.dt.month.values-1]
    np.testing.assert_allclose(out[v].values[:,0,0],want,rtol=0,atol=1e-10)
    assert q.report["resource_preparation"]["prior_graph_replay"]["operations"]==[BILINEAR,LOCATED]
    shifted=x.copy(deep=True);shifted[v].values[7,3,3]+=1.43
    alt_out=via(context(app=shifted)).data.dataset
    av=float(abs(alt_out[v]-out[v]).max());assert av>.18
    cal=m.copy(deep=True);cal[v].values[:]*=1.05
    vb=via(context(gauge=cal)).data.dataset
    np.testing.assert_allclose(vb[v],1.05*out[v],rtol=0,atol=1e-10)
    for faulty in (m.assign_coords(lon=m.lon+.07),m.assign_attrs(split="holdout")):
        with pytest.raises((ValueError,SchemaError),match="(?i)site|station|coord|train|held|protected"):
            via(context(gauge=faulty))
    saved=read_artifact(out,v)
    np.testing.assert_array_equal(saved[v],out[v]);np.testing.assert_array_equal(saved.time_bounds,x.time_bounds)
    emit("09-061",alt=alt,entry="registered",A_only=av,B_only_factor=1.05,old_days=len(h.time),NetCDF=True)
    assert_real_desktop(tmp_path,x,h,m,BILINEAR,MONTHLY,g,None,want)
    emit("09-061",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_selector_is_only_coverage_not_new_numeric_and_prior_is_independent(tmp_path,alt):
    c,d,h,_a,_b=hourfixture("07-085",alt,fully_covered=True)
    region=slice(24,24*79)
    times=d.time.values[region]
    a=("a",SELECT,["source:0"],dict(timestamps=[pd.Timestamp(t).isoformat() for t in times]))
    b=("b",MEDIAN,["a"],{})
    child=run(c,graph(a)).data.dataset
    out=run(c,graph(a,b)).data.dataset
    old=h.copy(deep=True);old[T].values[:]+=.67
    new=run(replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":old})),graph(a,b)).data.dataset
    selected=d.isel(time=region); missing=selected[T].isnull().values
    assert missing.any() and np.isfinite(out[T]).all()
    np.testing.assert_array_equal(child[T],selected[T]);np.testing.assert_array_equal(out.time_bounds,selected.time_bounds)
    np.testing.assert_array_equal(out[T].values[~missing],child[T].values[~missing])
    np.testing.assert_allclose(new[T].values[missing]-out[T].values[missing],.67,rtol=0,atol=1e-10)
    bypass=run(replace(c,sources=(wrap(selected),)),graph(("b",MEDIAN,["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(bypass[T],out[T])
    unchanged=d.copy(deep=True);unchanged[T].values[0]+=.7
    np.testing.assert_array_equal(run(replace(c,sources=(wrap(unchanged),)),graph(a,b)).data.dataset[T],out[T])
    saved=read_artifact(out,T);np.testing.assert_array_equal(saved.time_bounds,selected.time_bounds);np.testing.assert_array_equal(saved[T],out[T])
    emit("08-066",alt=alt,entry="registered",selection_changes_no_values=True,B_only_gap_K=.67,added=int(missing.sum()),NetCDF=True)
    files=[("a-original-hourly-model.nc",d,T),("b-older-independent-thermometer.nc",h,T)]
    scan,row=station_desktop(tmp_path/"selector",files,("a",SELECT,[files[0][0]],a[3]),b,selected=[files[0][0]])
    z,report=reopen_desktop(scan,row)
    np.testing.assert_array_equal(z[T],out[T])
    np.testing.assert_array_equal(z.time_bounds,out.time_bounds)
    assert report["output_read_back"]
    emit("08-066",alt=alt,entry="ordinary_desktop",NetCDF=True)


def semantic_hour(alt):
    c,d,h,a,b=hourfixture("07-046",alt,fully_covered=True)
    dates=pd.date_range(pd.Timestamp(d.time.values[0]),periods=len(d.time)*2,freq="30min")
    vals=d[T].values
    dots=np.stack([vals-.31,vals+.31],axis=1).ravel()
    native=hourly(dates,dots,alt=alt)
    native.time_bounds.values[:,1]=dates.values+np.timedelta64(30,"m")
    native.time.encoding["units"]=native.time_bounds.encoding["units"]="minutes since 2000-01-01"
    return replace(c,sources=(wrap(native),)),native,d,h,("a",SEM,["source:0"],dict(target_time_frequency="1h")),("b",MEDIAN,["a"],{})

@pytest.mark.parametrize("alt",[False,True])
def test_true_halfhour_aggregate_and_independent_later_coverage_not_one_joint_estimate(tmp_path,alt):
    c,x,d,h,a,b=semantic_hour(alt)
    p=run(c,graph(a)).data.dataset
    q=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(p[T],d[T],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(q.time_bounds,d.time_bounds)
    missing=p[T].isnull().values
    assert missing.any() and q[T].notnull().all()
    update=x.copy(deep=True);update[T].values[30]+=.80
    onlya=run(replace(c,sources=(wrap(update),)),graph(a,b)).data.dataset
    np.testing.assert_array_equal(onlya[T].values[missing],q[T].values[missing])
    da=float((onlya[T]-q[T]).values[15]);assert da==pytest.approx(.4)
    m=h.copy(deep=True);m[T].values[:]+=.59
    onlyb=run(replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":m})),graph(a,b)).data.dataset
    np.testing.assert_allclose((onlyb[T]-q[T]).values[missing],.59,rtol=0,atol=1e-10)
    np.testing.assert_array_equal((onlyb[T]-q[T]).values[~missing],0.)
    saved=read_artifact(q,T);np.testing.assert_array_equal(saved[T],q[T]);np.testing.assert_array_equal(saved.time_bounds,q.time_bounds)
    emit("08-078",alt=alt,entry="registered",A_retained_K=da,A_on_filled_K=0.,B_only_missing_K=.59,NetCDF=True)
    files=[("a-native-30-minute.nc",x,T),("b-independent-older-60-minute-gauge.nc",h,T)]
    scan,row=station_desktop(tmp_path/"aggregate",files,("a",SEM,[files[0][0]],a[3]),b,selected=[files[0][0]])
    snap,rep=reopen_desktop(scan,row)
    np.testing.assert_allclose(snap[T],q[T],rtol=0,atol=1e-10);assert rep["output_read_back"]
    emit("08-078",alt=alt,entry="ordinary_desktop",NetCDF=True)

def axes_bounds(ds):
    for k in ("lat","lon"):
        c=ds[k].values
        delta=(c[1]-c[0])/2
        ds[k+"_bounds"]=((k,"edge"),np.column_stack((c-delta,c+delta)))
        ds[k].attrs["bounds"]=k+"_bounds"
    return ds

def raster_hours(ident,alt):
    A,B={"09-046":(IDW,MEDIAN),"09-056":(SPATIAL_MEDIAN,KNN),
         "09-063":(NONNEG,FORWARD),"09-066":(NONNEG,KNN)}[ident]
    pm=A==NONNEG
    st=pd.Timestamp("2025-02-17" if alt else "2025-06-22")
    t=pd.date_range(st,periods=19*24,freq="h")
    xl=(33.2,117.3) if alt else (30.0,109.0)
    lat,lon=(b+.1*np.arange(6) for b in xl)
    if A==IDW: gy,gx=(b+np.array([.06,.24,.44]) for b in xl)
    elif A==SPATIAL_MEDIAN: gy,gx=(b+np.array([.05,.25,.45]) for b in xl)
    else:gy,gx=lat,lon
    site=(gy[1],gx[1])
    yy,xx=np.indices((6,6))
    vals=(284. if not pm else 5.)+yy[None]**1.4*.26+xx[None]*.31+np.sin(np.arange(len(t))[:,None,None]*.24)*.75
    vals=np.asarray(vals).copy()
    holes=([6,104,198,292,386] if B!=FORWARD else [7,111,213,315,420])
    if B==FORWARD:
        vals[holes,1,1]=np.nan
    else:
        vals[holes]=np.nan
    if pm:
        vals[holes[0]-1,1,1]=-1.2-.25*alt
    unit="ug m-3" if pm else "K"
    physical="mass_concentration_of_pm2p5_ambient_aerosol_in_air" if pm else "air_temperature"
    defn="Native instantaneous surface " + ("PM2.5 concentration" if pm else "model screen-level air temperature")
    attrs=dict(units=unit,physical_variable=physical,physical_definition=defn,temporal_semantics="instantaneous",
               spatial_semantics="cell_mean" if pm else "grid_estimate",time_basis="UTC",data_kind="continuous")
    raw=xr.Dataset({T:(("time","lat","lon"),vals,attrs)},coords=dict(time=t,lat=lat,lon=lon),
          attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="untouched identified source of hourly native model",
                     source_role="simulation"))
    raw.time.attrs["time_basis"]="UTC"
    if pm:raw=axes_bounds(raw)
    geo=xr.Dataset(coords=dict(lat=gy,lon=gx),attrs=dict(crs="EPSG:4326",source_id="separate approved native query geometry"))
    old_times=pd.date_range(st-pd.Timedelta(days=366+int(alt)),periods=32*24,freq="h")
    old_value=(4.7 if pm else 283.)+.43*np.cos(.28*old_times.hour)+.36*np.sin(np.arange(len(old_times))*.29)
    old=xr.Dataset({T:("time",old_value,{**attrs,"spatial_semantics":"point","source_role":"measured"})},
                 coords=dict(time=old_times,lat=site[0],lon=site[1]),
                 attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id="different genuine earlier gauge",
                    station_id="original located station alternate" if alt else "original located primary station",
                    source_role="measured",split="train",ecodata_resource_role="training_reference",
                    ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=T,
                    ecodata_resource_provenance="measured"))
    old.time.attrs["time_basis"]="UTC"
    params=dict(target_grid=geo,verified_station_target=station_target_from_dataset(old,T),allow_training=True,
                prior_resources={"training_reference":old}) if B!=FORWARD else {}
    x=AlgorithmContext((wrap(raw),),T,"continuous",tuple(gy),tuple(gx),parameters=params,
                       model_constraints=dict(nonnegative=True,unit=unit) if pm else dict(unit=unit))
    return x,raw,geo,old,holes,("a",A,["source:0"],{}),("b",B,["a"],{})


def cube_graph(a,b):
    return graph(a,("location",LOCATED,["a"],dict(series_kind="hourly")),("b",b[1],["location"],{}))

@pytest.mark.parametrize("ident",["09-046","09-056","09-066"])
@pytest.mark.parametrize("alt",[False,True])
def test_actual_native_hourly_rasters_feed_independent_station_backup_not_fake_gauge(tmp_path,ident,alt):
    c,d,g,h,holes,a,b=raster_hours(ident,alt)
    q=run(c,cube_graph(a,b));out=q.data.dataset
    saved=read_artifact(out,T)
    assert out[T].dims==("time",) and out[T].attrs["spatial_semantics"]=="point_estimate"
    assert out[T].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(out.time,d.time);np.testing.assert_array_equal(saved[T],out[T])
    np.testing.assert_array_equal(np.flatnonzero(saved[T+"__recovered"]),holes)
    receipt=q.report["trace"][-3]["outputs"]["field"]["metadata"]["report"]
    if ident=="09-046":
        assert receipt["native_hourly_idw_original_clock"] and receipt["whole_original_gap_hours"]==len(holes)
        flat=d.isel(time=1,drop=False)
        ctrl=replace(c,sources=(wrap(flat),))
        snap=run(ctrl,graph(a)).data.dataset
        assert float(out[T].isel(time=1))==pytest.approx(float(snap[T].isel(lat=1,lon=1)),abs=1e-11)
    elif ident=="09-056":
        assert receipt["native_hourly_median_original_clock"] and not receipt["destination_area_statistic_verified"]
    else:
        assert receipt["native_hourly_pm_projection_original_clock"] and float(out[T].isel(time=holes[0]-1))==0.
    m=d.copy(deep=True);m[T].values[holes[0]-1]+=.77
    if ident=="09-066":m[T].values[holes[0]-1,1,1]=1.51
    o=run(replace(c,sources=(wrap(m),)),cube_graph(a,b)).data.dataset
    da=float(abs(o[T]-out[T]).max())
    assert da>.70 and np.array_equal((o[T]-out[T]).values[holes],np.zeros(len(holes)))
    hm=h.assign({T:h[T].copy(data=np.asarray(h[T],dtype=float)+.55)})
    newer=run(replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":hm})),cube_graph(a,b)).data.dataset
    np.testing.assert_allclose((newer[T]-out[T]).values[holes],.55,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(np.flatnonzero(abs(newer[T]-out[T])>1.e-10),holes)
    fake={**c.parameters["verified_station_target"],"lon":c.parameters["verified_station_target"]["lon"]+.05}
    with pytest.raises(ValueError,match="(?i)location|station|centre"):
        run(replace(c,parameters=dict(c.parameters,verified_station_target=fake)),cube_graph(a,b))
    locked=h.assign_attrs(split="holdout")
    with pytest.raises(ValueError,match="(?i)hold|train|protect"):
        run(replace(c,parameters=dict(c.parameters,prior_resources={"training_reference":locked})),cube_graph(a,b))
    emit(ident,alt=alt,entry="registered",A_only_retained=da,A_only_on_B_new=0.,B_only_at_gaps=.55,gaps=len(holes),NetCDF=True)
    geo=g.assign(geometry=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),dict(units="1")))
    files=[("a-original-model.nc",d,T),("b-separate-earlier-station.nc",h,T)]
    meta={}
    if ident!="09-066":
        files.append(("g-approved-target.nc",geo,"geometry"));meta=dict(explicit={"target_grid":files[-1][0]})
    scan,row=station_desktop(tmp_path/"hourly-grid",files,("a",a[1],[files[0][0]],{}),b,
                             selected=[files[0][0]]+([files[-1][0]] if meta else []),**meta)
    z,r=reopen_desktop(scan,row)
    np.testing.assert_allclose(z[T],out[T],rtol=0,atol=1e-10); assert r["output_read_back"]
    emit(ident,alt=alt,entry="ordinary_desktop",NetCDF=True)

@pytest.mark.parametrize("alt",[False,True])
def test_nonnegative_original_pm_grid_reaches_forward_fills_with_real_cell_bounds(tmp_path,alt):
    c,d,g,h,holes,a,b=raster_hours("09-063",alt)
    q=run(c,graph(a,b));out=q.data.dataset
    evidence=q.report["trace"][-2]["outputs"]["field"]["metadata"]["report"]
    assert evidence["negative_projection_count"]==1 and evidence["original_unfilled_cells"]==len(holes)
    assert trace(q)["actual_projected_hourly_parent"] and trace(q)["filled"]==len(holes)
    finite=np.isfinite(d[T].values)
    np.testing.assert_array_equal(out[T].values[finite],np.maximum(d[T].values[finite],0))
    np.testing.assert_array_equal(out[T].values[holes,1,1],np.maximum(d[T].values[np.array(holes)-1,1,1],0))
    mod=d.copy(deep=True);mod[T].values[holes[0]-1,1,1]=.81
    moved=run(replace(c,sources=(wrap(mod),)),graph(a,b)).data.dataset
    da=float((moved[T]-out[T]).values[holes[0],1,1]);assert da==pytest.approx(.81)
    # Raw B is not allowed to borrow measurements/other cells; independent later
    # B-only observation of a different original hour/cell should not alter the gap.
    later=d.copy(deep=True);later[T].values[holes[0]+1,1,1]+=1.2
    future=run(replace(c,sources=(wrap(later),)),graph(a,b)).data.dataset
    np.testing.assert_array_equal(future[T].values[holes,1,1],out[T].values[holes,1,1])
    for bad,reason in ((d.assign_attrs(source_role="measured"),"original|measured"),
                       (d.drop_vars("lat_bounds"),"bounds|footprint"),
                       (d.assign_attrs(time_basis="LOCAL"),"UTC|clock|time_basis")):
        with pytest.raises((ValueError,ValidationError),match="(?i)"+reason):run(replace(c,sources=(wrap(bad),)),graph(a,b))
    saved=read_artifact(out,T)
    np.testing.assert_array_equal(saved[T],out[T])
    for k in ("time","lat_bounds","lon_bounds"):
        np.testing.assert_array_equal(saved[k],d[k])
    emit("09-063",alt=alt,entry="registered",A_only_on_B_new=da,B_uses_only_earlier_same_cell=True,
         actual_filled=len(holes),NetCDF=True)
    files=[("a-original-pm-model.nc",d,T)]
    scan,row=station_desktop(tmp_path/"nonnegative",files,("a",NONNEG,[files[0][0]],{}),b,selected=[files[0][0]])
    z,r=reopen_desktop(scan,row)
    np.testing.assert_allclose(z[T],out[T],rtol=0,atol=1.e-9);assert r["output_read_back"]
    emit("09-063",alt=alt,entry="ordinary_desktop",NetCDF=True)


@pytest.mark.parametrize("alt",[False,True])
def test_conservative_area_and_valid_separate_station_nearest_never_forge_a_station(alt):
    from test_workflow_monthly_station_replay import rain
    times=pd.date_range("2025-02-17" if alt else "2025-06-22",periods=18)
    pt=rain(times,2.+.17*np.arange(len(times)),grid=False,measured=True,source="separate actual daily rain gauge")
    yy,xx=np.meshgrid(np.arange(6),np.arange(6),indexing="ij")
    lat,lng=((30.7,112.4) if alt else (29.3,111.5))
    pts=pt.copy(deep=True).assign_coords(lat=[lat+.25],lon=[lng+.25])
    d=xr.Dataset({"time_bounds":pt.time_bounds},coords=dict(time=pt.time,
        lat=lat+.1*np.arange(6),lon=lng+.1*np.arange(6)),attrs=dict(pt.attrs))
    d[VAR]=(("time","lat","lon"),pt[VAR].values+.33*yy+.22*xx,dict(pt[VAR].attrs,spatial_semantics="cell_mean"))
    d.attrs.update(source_role="simulation",source_id="true independent original precipitation areal means")
    d=axes_bounds(d)
    g=axes_bounds(xr.Dataset(coords=dict(lat=lat+.05+.20*np.arange(3),lon=lng+.05+.20*np.arange(3)),
                attrs=dict(crs="EPSG:4326",source_id="separate original requested target area edges")))
    pts[VAR].values[7]=np.nan
    ver=station_target_from_dataset(pts,VAR)
    A=("a",CONS,["source:0"],{});B=("b",DAILY_NEAR,["a"],{"max_gap_days":1})
    c=AlgorithmContext((wrap(d),),VAR,"continuous",tuple(g.lat.values),tuple(g.lon.values),parameters={
         "target_grid":g,"verified_station_target":ver},model_constraints={"unit":"mm/day","nonnegative":True})
    areal=run(c,graph(A)).data.dataset
    assert areal[VAR].shape==(18,3,3) and areal[VAR].attrs["spatial_semantics"]=="cell_mean"
    np.testing.assert_array_equal(read_artifact(areal,VAR).time_bounds,areal.time_bounds)
    for body in (graph(A,B),graph(A,("located",LOCATED,["a"],{"series_kind":"daily_precipitation"}),
                                  ("b",DAILY_NEAR,["located"],B[3]))):
        with pytest.raises(ValueError,match="(?i)conservative|area|actual station"):
            run(c,body)
    side=run(AlgorithmContext((wrap(pts),),VAR,"continuous",parameters={"verified_station_target":ver}),
                  graph(("b",DAILY_NEAR,["source:0"],B[3]))).data.dataset
    assert side[VAR].values[7,0,0]==pts[VAR].values[6,0,0]
    np.testing.assert_array_equal(read_artifact(side,VAR)[VAR],side[VAR])
    emit("09-058",alt=alt,entry="registered_independent_controls",known_true_grid_shape=[18,3,3],
         verified_separate_point_gap_filled=True,refused_raw_and_station_bridge=True,NetCDF=True)


@pytest.mark.parametrize("consumer",[MEDIAN,KNN])
def test_start_labelled_selection_still_enforces_disjoint_actual_earlier_archive(consumer):
    c,d,h,_a,_b=hourfixture("07-085",False,fully_covered=True)
    selected=slice(240,24*79)
    a=("a",SELECT,["source:0"],dict(timestamps=[pd.Timestamp(t).isoformat() for t in d.time.values[selected]]))
    b=("b",consumer,["a"],{})
    q=run(c,graph(a,b)).data.dataset
    missing=np.isnan(d[T].values[selected])
    np.testing.assert_array_equal(q["prior_hour_backup_mask"],missing)
    np.testing.assert_array_equal(q.time_bounds,d.time_bounds.isel(time=selected))
    assert missing.any() and q[T].notnull().all()

    # Earlier than the selected window, but not earlier than the original
    # modeled application clock. An independent-looking label cannot fix it.
    copied=d.isel(time=slice(0,200)).copy(deep=True)
    copied[T].values[:]=280.
    copied.attrs.update(h.attrs)
    fake=replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":copied},
                               "station_history_application_start":str(d.time.values[240])})
    with pytest.raises(ValueError,match="earlier complete true measured history"):
        run(fake,graph(a,b))

    locked=h.assign(split=("time",np.where(np.arange(len(h.time))==3,"holdout","train")))
    held=replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":locked}})
    with pytest.raises(ValueError,match="held data"):
        run(held,graph(a,b))

    # Clock has a UTC heading but the labels are not bounds starts/mids/ends.
    mismatched=d.copy(deep=True)
    mismatched.time_bounds.values[:]+=np.timedelta64(10,"m")
    wrong=replace(c,sources=(wrap(mismatched),))
    with pytest.raises(ValueError,match="(?i)bounds|start, middle, or end"):
        run(wrong,graph(a,b))
