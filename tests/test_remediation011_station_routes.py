"""Exact C11 model, measured cohort, metre and daily-support causal controls."""
from dataclasses import replace
from io import BytesIO
import json,os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.metpy_measured_residual import (
    RESOURCE, RESULT_TARGET, ORDINARY_RESOURCE, ORDINARY_TARGET,
)
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import run,graph
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation008_station_routes import V, original, gap_scene
from test_remediation009_station_routes import fixture as c9

RLINEAR="raster_task.station.metpy_linear"
O3="station.pykrige_ordinary3d"
VRT="vertical.metpy"
LIN="station.metpy_linear"
EXT="bias.xsdba_extreme"
DQM="bias.xsdba_dqm"
TL="baseline.temporal_linear"
REG="station.pykrige_regression"
ORD="station.pykrige_ordinary"
CUB="raster_task.spatial.xarray_cubic"
CRESS="station.metpy_cressman"
NAT="station.metpy_natural_neighbor"
BAR="station.metpy_barnes"
KNN="baseline.temporal_calendar_knn"
DAILY="extreme_original_independent_daily_observations"
PROFILE="ordinary3d_independent_native_metre_profile"
OBS3="ordinary3d_distinct_raw_measurements"
G3="ordinary3d_independent_metre_target"
BASE=os.getenv("BASELINE011")=="1"
PAIRS={"10-095":(RLINEAR,CRESS),"11-010":(TL,REG),"11-015":(DQM,ORD),"11-055":(CUB,BAR)}


def emit(tag,**kw):print(tag+" "+json.dumps(kw))


def disk(ds,v=V):
    (name,raw),_=artifact(ds,"c11-actual-readback.nc",v)
    with xr.open_dataset(BytesIO(raw)) as fd:return fd.load()


def reports(ds,i):
    c,z,m,mid,dst,*_=c9("10-015",i)
    return dst


def instrument(ds,t,i,*,interval=False):
    y,x=ds.lat.values,ds.lon.values
    pts=np.array([.085,.30,.69,.91])
    l,w=np.meshgrid(pts,pts,indexing="ij")
    j,k=np.indices(l.shape)
    lat=y[0]+(l+.002*np.sin(j+k))*(y[-1]-y[0])
    lon=x[0]+(w+.002*np.cos(j-k))*(x[-1]-x[0])
    val=280.35+4.*l+3.1*w+1.22*w*l+.14*np.cos(j+k+i)
    m=pd.DataFrame(dict(station_id=[f"C11 independent measured {i}-{j}" for j in range(l.size)],
          latitude=lat.ravel(),longitude=lon.ravel(),split="train",qc_flag="VALID",
          value=val.ravel(),time=pd.Timestamp(t),unit="K",variable="air_temperature"))
    m.attrs.update(crs="EPSG:4326",source_role="measured",source_id=f"C11 spatial measured network {i}",
                   temporal_semantics="interval_mean" if interval else "instantaneous",time_basis="UTC")
    if interval:
        m["time_end"]=m.time+pd.Timedelta(days=1);m.attrs["interval_label"]="start"
    return m


def interior(ds,t,i):
    axes=[np.linspace(float(ds[k].min()+.26*(ds[k].max()-ds[k].min())),
                      float(ds[k].min()+.72*(ds[k].max()-ds[k].min())),4) for k in ("lat","lon")]
    out=geometry(*axes,f"approved independent C11 reporting geometry {i}",t)
    out.attrs["source_role"]="target_geometry"
    return out


def scene(rid,i):
    a,b=PAIRS[rid]
    c,z,m,mid,dst,*_=c9("10-015",i)
    args={}
    bound_role=RESOURCE
    if a==TL:
        c,z,m,dst,*_=gap_scene("09-057",i)
        p={k:q for k,q in c.parameters.items() if k not in {ORDINARY_TARGET,ORDINARY_RESOURCE}}
        c=replace(c,parameters={**p,RESOURCE:m,RESULT_TARGET:dst})
    elif a==DQM:
        from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR
        d1="2025-05-01T11" if i else "2025-07-01T08"
        d0="2021-04-01T11" if i else "2022-06-14T08"
        aa,h,r=[physical_grid(t,n,instantaneous=True,reference=m).rename({VAR:V})
              for t,n,m in ((d1,1,False),(d0,240,False),(d0,240,True))]
        for q in (aa,h,r):
            q[V].attrs["data_kind"]="continuous"
        epoch=aa.time.values[0]
        dst=interior(aa,epoch,i);m=instrument(aa,epoch,i)
        arr=lambda d:d[V].assign_attrs(split="train",source_id=d.attrs["source_id"],source_role=d.attrs["source_role"])
        p={ORDINARY_RESOURCE:m,ORDINARY_TARGET:dst,"target_grid":dst,"observation_crs":"EPSG:4326",
            "training_reference":arr(r),"historical_simulation":arr(h),"calibration_source_id":aa.attrs["source_id"]}
        c=AlgorithmContext((EcoDataBundle(aa),),V,"continuous",tuple(dst.lat.values),tuple(dst.lon.values),
                   parameters=p,model_constraints={"unit":"K"})
        z=aa;args={"adjustment_kind":"+","nquantiles":10};bound_role=ORDINARY_RESOURCE
    else:
        c=replace(c,parameters={**c.parameters,RESOURCE:m,RESULT_TARGET:dst})
    A=("A",a,["source:0"],args)
    B=("B",b,["A"],{"search_radius":65000,"minimum_neighbors":3} if b in {BAR,CRESS} else {})
    return c,z,m,dst,A,B,bound_role


def perturb(c,raw,A):
    r=raw.copy(deep=True)
    a=A[1]
    if a in {TL,DQM}:
        if a==TL:r[V].values[0,3:5,3:5]+=2.18
        else:r[V].values[0,1:4,1:4]+=.8
    else:r[V].values[2:5,2:5]+=2.04
    return replace(c,sources=(EcoDataBundle(r),))


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_exact_surface_producer_and_new_independent_B_numbers(rid,i):
    c,z,m,dst,A,B,role=scene(rid,i); d=graph(A,B)
    r=run(c,d);out=disk(r.data.dataset)
    proof=backend_report(r,B[1])
    assert proof["verified_independent_measured_residual_parent"]==A[1] and proof["parent_numeric_values_used"]
    assert proof["training_count"]==len(m) and out[V].attrs["areal_support_status"]
    for k in ("lat","lon","time"):np.testing.assert_array_equal(out[k],dst[k])
    a=run(perturb(c,z,A),d).data.dataset
    other=m.copy(deep=True);other.loc[1:8,"value"]+=1.23
    b=run(replace(c,parameters={**c.parameters,role:other}),d).data.dataset
    da,db=[float(abs(y[V]-out[V]).max()) for y in (a,b)]
    assert min(da,db)>.06,(rid,da,db)
    if A[1]==TL:
        assert out.attrs["actual_original_model_cells_linear_filled_at_b_utc"]==4
    emit("C11_NUMERIC",rid=rid,variant=i,A_only=da,B_only=db,NC=True,unit="K",
         actual_A=A[1],actual_B=B[1],actual_UTC=str(out.time.values))


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("bad",["wrong_clock","held","detached"])
def test_surface_scope_refuses_wrong_clock_protected_or_detached(rid,bad):
    c,z,m,dst,A,B,role=scene(rid,0)
    m=m.copy(deep=True)
    if bad=="wrong_clock":m.time+=pd.Timedelta(minutes=7)
    if bad=="held":m.loc[0,"split"]="holdout"
    d=graph(A,B)
    if bad=="detached":
        p=disk(run(c,graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(p),))
        d=graph(("B",B[1],["source:0"],B[3]))
    with pytest.raises((SchemaError,ValueError),match={"wrong_clock":"times differ|one actual matching|true UTC",
        "held":"protected station|split=train","detached":"supported actual live background"}[bad]):
        run(replace(c,parameters={**c.parameters,role:m}),d)


def profile(i):
    from test_remediation001_measured_and_vertical_routing import real3d
    c,profile,obs,*_=real3d(i)
    g=c.parameters["target_grid"]
    c=replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    return c,profile,obs,g,("A",O3,["source:0"],{})


@pytest.mark.parametrize("i",[0,1])
def test_verified_existing_metre_vertical_never_turns_into_pressure(i):
    c,z,m,g,A=profile(i)
    B=("B",VRT,["A"],{"vertical_coordinate":"z","target_levels":[303.,512.],"target_vertical_unit":"m"})
    actual=run(c,graph(A)).data.dataset
    r=run(c,graph(A,B));out=disk(r.data.dataset,c.variable)
    expected=actual[c.variable].interp(z=B[3]["target_levels"])
    np.testing.assert_allclose(out[c.variable],expected,atol=1e-9,rtol=0)
    assert out.z.attrs["units"]=="m" and out.z.attrs["vertical_datum"]==z.z.attrs["vertical_datum"]
    np.testing.assert_array_equal(out.time,z.time)
    altered=m.copy(deep=True);altered.loc[12:19,"value"]+=1.29
    a=run(replace(c,observations=altered),graph(A,B)).data.dataset
    only_b=run(c,graph(A,(*B[:3],{**B[3],"target_levels":[320.,545.]}))).data.dataset
    da=float(abs(out[c.variable]-a[c.variable]).max())
    db=float(np.max(abs(out[c.variable].values-only_b[c.variable].values)))
    np.testing.assert_allclose(only_b[c.variable],actual[c.variable].interp(z=[320.,545.]),atol=1e-9,rtol=0)
    assert da>.025 and db>1e-5  # Direct independently checked metre interpolation, not a physical effect threshold.
    for options,why in (({"target_vertical_unit":"hPa"},"Only declared pressure"),
                        ({"target_levels":[170.,750.]},"extrapolation")):
        with pytest.raises(ValueError,match=why):
            run(c,graph(A,(*B[:3],{**B[3],**options})))
    emit("C11_NUMERIC",rid="10-097",variant=i,A_only=da,B_only=db,B_change="known_metre_query",NC=True,
         unit="K",actual_A=A[1],actual_B=B[1],vertical_unit=out.z.attrs["units"],datum=out.z.attrs["vertical_datum"])


def regression_profile(i):
    c,q,rows,terminal,*_=profile(i)
    v=c.variable;height=420.
    y,x=q.lat.values,q.lon.values
    lat=np.linspace(y[0]+.065,y[-1]-.054,7)
    lon=np.linspace(x[0]+.058,x[-1]-.051,7)
    tf=geometry(lat,lon,f"approved actual planar centres for Regression {i}")
    g=q.interp(lat=lat,lon=lon).assign_attrs(source_id=f"distinct original genuinely surveyed model profile {i}")
    g[v].attrs["physical_definition"]="air temperature at a surveyed ellipsoidal metre coordinate"
    raw=q.sel(z=height,drop=True).assign_attrs(reference_height_m=height,source_id=f"distinct original site carrier model {i}")
    raw[v].attrs.update(g[v].attrs)
    m=instrument(q,q.time.values,i)
    m.latitude=y.mean()+1.18*(m.latitude-y.mean())
    m.longitude=x.mean()+1.18*(m.longitude-x.mean())
    m.attrs.update(source_id=f"separate A known metre elevation instruments {i}",vertical_datum=q.z.attrs["vertical_datum"])
    m["z"]=height;m["elevation_unit"]="m"
    w,z=np.indices((len(y),len(x)))
    dem=geometry(y,x,f"separate physical static DEM {i}")
    dem["DEM"]=(("lat","lon"),210+5.1*w+7.93*z+15*np.sin(w*.51+z*.34),
         dict(units="m",physical_variable="altitude",data_kind="continuous"))
    # Broaden measured support beyond all approved queried positions, while
    # keeping it comfortably inside the real independent native profile.
    rows=rows.copy(deep=True)
    rows.longitude=lon.mean()+.89*(rows.longitude-lon.mean())
    rows.latitude=lat.mean()+.89*(rows.latitude-lat.mean())
    p={**c.parameters,"target_grid":tf,PROFILE:g,OBS3:rows,G3:terminal}
    c=replace(c,sources=(EcoDataBundle(raw),),observations=m,auxiliaries=(dem,),parameters=p,
             target_lat=tuple(lat),target_lon=tuple(lon))
    return c,g,m,rows,terminal,("A",REG,["source:0"],{}),("B",O3,["A"],{})


@pytest.mark.parametrize("i",[0,1])
def test_live_regression_replaces_one_true_metre_plane_only_and_B_actual_independent_3D(i):
    c,q,m,n,term,A,B=regression_profile(i)
    d=graph(A,B);r=run(c,d);out=disk(r.data.dataset,c.variable)
    p=backend_report(r,B[1])
    assert p["verified_live_regression_metre_plane"]==420 and p["remaining_heights_use_independent_native_profile"]
    for k in [240.,590.]:
        np.testing.assert_allclose(out.ordinary3d_live_background.sel(z=k),
            q[c.variable].sel(z=k).interp(lat=term.lat,lon=term.lon),atol=1e-9,rtol=0)
    ma=m.copy(deep=True);ma.loc[3:10,"value"]+=1.8
    mb=n.copy(deep=True);mb.loc[5:22,"value"]+=.91
    y=run(replace(c,observations=ma),d).data.dataset
    z=run(replace(c,parameters={**c.parameters,OBS3:mb}),d).data.dataset
    a,b=[float(abs(o[c.variable]-out[c.variable]).max()) for o in (y,z)]
    assert min(a,b)>.04
    np.testing.assert_array_equal(out.ordinary3d_live_background.sel(z=[240.,590.]),y.ordinary3d_live_background.sel(z=[240.,590.]))
    assert out.z.attrs["vertical_datum"]==q.z.attrs["vertical_datum"] and out.z.attrs["units"]=="m"
    emit("C11_NUMERIC",rid="11-020",variant=i,A_only=a,B_only=b,NC=True,unit="K",actual_A=A[1],actual_B=B[1],
         only_one_genuine_A_plane_m=420,otherelevations_from_independent_native_profile=True)


@pytest.mark.parametrize("bad",["wrong_datum","no_plane","reused_location","mixed_hgt","held","detached"])
def test_regression_cannot_fabricate_vertical_or_duplicate_measured_stations(bad):
    c,q,m,n,target,A,B=regression_profile(0)
    if bad=="wrong_datum":q=q.copy(deep=True);q.z.attrs["vertical_datum"]="Chart datum";q.attrs["vertical_datum"]="Chart datum"
    if bad=="no_plane":q=q.sel(z=[130.,240.,590.,810.])
    if bad=="reused_location":n=n.copy(deep=True);n.loc[0,["latitude","longitude"]]=m.loc[2,["latitude","longitude"]].values
    if bad=="mixed_hgt":m=m.copy(deep=True);m.loc[5,"z"]=440.
    if bad=="held":m=m.copy(deep=True);m.loc[0,"split"]="holdout"
    d=graph(A,B)
    if bad=="detached":
        unscoped=replace(c,parameters={k:v for k,v in c.parameters.items() if k not in {PROFILE,OBS3,G3}})
        out=disk(run(unscoped,graph(A)).data.dataset,c.variable)
        c=replace(c,sources=(EcoDataBundle(out),));d=graph(("B",O3,["source:0"],{}))
    with pytest.raises((SchemaError,ValueError),match={"wrong_datum":"same datum","no_plane":"actual A metre layer",
        "reused_location":"physically disjoint","mixed_hgt":"one actual measured metre height",
        "held":"one actual measured metre height","detached":"not a detached estimate"}[bad]):
        run(replace(c,observations=m,parameters={**c.parameters,PROFILE:q,OBS3:n}),d)


@pytest.mark.parametrize("rid,b",[("11-030",NAT),("11-035",BAR)])
@pytest.mark.parametrize("i",[0,1])
def test_complete_calendar_knn_fills_one_station_but_not_new_spatial_measurements(rid,b,i):
    from ecodata.algorithms.station_series import station_target_from_dataset
    from test_remediation50_cycle007_series import hourfixture,T
    from test_remediation50_cycle003_series import read_artifact

    c,x,h,_,_=hourfixture("07-085",bool(i),fully_covered=True)
    def instantaneous(d):
        d=d.drop_vars("time_bounds")
        d.time.attrs.pop("bounds",None)
        d[T].attrs.update(temporal_semantics="instantaneous",physical_definition="documented real same-station hourly UTC temperature")
        return d
    x,h=map(instantaneous,(x,h))
    p={**c.parameters,"prior_resources":{"training_reference":h},
                    "verified_station_target":station_target_from_dataset(h,T)}
    c=replace(c,sources=(EcoDataBundle(x),),parameters=p)
    A=("A",KNN,["source:0"],{})
    a=run(c,graph(A)).data.dataset
    missing=x[T].isnull()
    assert a[T].dims==("time",) and np.isfinite(a[T]).all() and int(missing.sum())==7
    h2=h.copy(deep=True);h2[T].values+=1.24
    alt=run(replace(c,parameters={**p,"prior_resources":{"training_reference":h2}}),graph(A)).data.dataset
    np.testing.assert_allclose((alt[T]-a[T]).values[missing],1.24,atol=1e-9,rtol=0)
    snap=a.time.values[np.flatnonzero(missing)[0]]
    z=original(i).assign_coords(time=snap)
    z.time.attrs["time_basis"]="UTC"
    z=z.assign_coords(lat=z.lat-z.lat.mean()+x.lat,lon=z.lon-z.lon.mean()+x.lon)
    obs=instrument(z,snap,i);dst=interior(z,snap,i)
    q={"observation_crs":"EPSG:4326","target_grid":dst}
    shape=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(dst.lat.values),tuple(dst.lon.values),observations=obs,parameters=q)
    B=("B",b,["source:0"],{"search_radius":80000,"minimum_neighbors":3} if b==BAR else {})
    measured=disk(run(shape,graph(B)).data.dataset)
    assert np.isfinite(measured[V]).all() and np.array_equal(measured.time,dst.time)
    changed=obs.copy(deep=True);changed.value+=1.33
    diff=float(abs(run(replace(shape,observations=changed),graph(B)).data.dataset[V]-measured[V]).max())
    assert diff>1.32
    np.testing.assert_array_equal(read_artifact(a,T)[T],a[T])
    try_all=replace(c,observations=obs,target_lat=tuple(dst.lat.values),target_lon=tuple(dst.lon.values),
                    parameters={**p,**q})
    with pytest.raises(ValueError,match="two-dimensional rectilinear grid") as exc:
        run(try_all,graph(A,("B",b,["A"],B[3])))
    emit("C11_GUARD",rid=rid,variant=i,A_single_station_only=1.24,B_independent_only=diff,
        original_earlier_hours=len(h.time),actual_A_gaps=int(missing.sum()),NC=True,reason=str(exc.value))


def extreme(i):
    from test_remediation010_train_extreme_and_fallback import genuine_grid
    from test_remediation009_train_median_extreme import VAR
    from test_remediation002_spatial_quantile import setup

    d,h,r,g=genuine_grid(i)
    d,h,r=(x.isel(lat=slice(0,3),lon=slice(0,3)).copy(deep=True) for x in (d,h,r))
    peak=int(np.argmax(d[VAR].values[:,1,1]))
    t=d.time.values[peak]
    stations=instrument(d,t,i,interval=True)
    # The A/observation campaigns each cover the same physical quantity and
    # selected date but none of the B stations were a training datum for A.
    g=interior(d,t,i).drop_vars("time")
    c=setup(d,h,r,g,**{DAILY:stations})
    A=("A",EXT,["source:0"],dict(cluster_thresh="290 K",q_thresh=.74,frac=.30,power=1.,nquantiles=10))
    return c,d,h,r,stations,g,A,("B",LIN,["A"],{}),peak


@pytest.mark.parametrize("i",[0,1])
def test_exact_earlier_per_centre_xsdba_extreme_to_untouched_daily_measured_residual(i):
    c,d,h,orig,m,g,A,B,peak=extreme(i)
    q=graph(A,B)
    f=run(c,q);out=disk(f.data.dataset,c.variable);p=backend_report(f,B[1])
    assert p["parent_numeric_values_used"] and p["actual_matched_daily_intervals"]==1 and not p["invented_instant"]
    assert out[c.variable].attrs["temporal_semantics"]=="interval_mean" and out[c.variable].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(out.time.values,d.time.values[peak:peak+1])
    np.testing.assert_array_equal(out.time_bounds.values,d.time_bounds.values[peak:peak+1])
    np.testing.assert_allclose(out[c.variable],out.extreme_day_live_background+out.extreme_day_measured_residual,rtol=0,atol=1e-9)
    z=d.copy(deep=True);z[c.variable].values[peak,1,1]+=2.28
    a=run(replace(c,sources=(EcoDataBundle(z),)),q).data.dataset
    y=m.copy(deep=True);y.loc[4:8,"value"]+=1.6
    b=run(replace(c,parameters={**c.parameters,DAILY:y}),q).data.dataset
    da,db=[float(abs(v[c.variable]-out[c.variable]).max()) for v in (a,b)]
    assert min(da,db)>.11
    # Recheck the old actual Extreme helper's exact output on unrelated, non-
    # observed routing to confirm the new stage consumes the real A values.
    old=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=DAILY})
    reference=run(old,graph(A,("older","spatial.bilinear",["A"],{}))).data.dataset
    np.testing.assert_allclose(reference[c.variable].isel(time=peak),out.extreme_day_live_background.isel(time=0),atol=1e-9,rtol=0)
    emit("C11_NUMERIC",rid="10-100",variant=i,A_only=da,B_only=db,NC=True,unit="K",actual_A=A[1],actual_B=B[1],
         independent_prior_days=len(h.time),live_application_days=len(d.time),one_real_day=str(out.time.values[0]))


@pytest.mark.parametrize("bad",["detached","wrong_day","held","borrow_prior","wrong_bounds"])
def test_extreme_daily_does_not_use_old_labels_forecast_values_as_observations_or_reload(bad):
    c,d,h,ref,m,g,A,B,peak=extreme(0)
    y=m.copy(deep=True);o=graph(A,B)
    if bad=="detached":
        o=graph(("B",B[1],["source:0"],{}))
        c=replace(c,sources=(EcoDataBundle(disk(d,c.variable)),))
    if bad=="wrong_day":y=y.assign(time=m.time+pd.Timedelta(days=1900),time_end=m.time_end+pd.Timedelta(days=1900))
    if bad=="held":y.loc[0,"split"]="test"
    if bad=="borrow_prior":y.attrs["source_id"]=ref.attrs["source_id"]
    if bad=="wrong_bounds":y.loc[0,"time_end"]+=pd.Timedelta(minutes=14)
    with pytest.raises((ValueError,SchemaError),match={"detached":"not a detached interpreted archive",
        "wrong_day":"exactly one actual output UTC day","held":"independently measured daily",
        "borrow_prior":"separate original same-interval observations","wrong_bounds":"24-hour interval boundaries"}[bad]):
        run(replace(c,parameters={**c.parameters,DAILY:y}),o)


@pytest.mark.parametrize("rid",["10-095","11-055"])
@pytest.mark.parametrize("i",[0,1])
def test_desktop_two_real_geometries_and_original_B_observations(tmp_path,rid,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset

    c,z,m,dst,A,B,role=scene(rid,i)
    mid=c.parameters["target_grid"]
    for axis in ("lat","lon"):
        p=z[axis].values;dx=p[1]-p[0]
        z=z.reindex({axis:np.r_[p,p[-1]+dx,p[-1]+2*dx]},method="nearest")
    stage="centre_intermediate_target_grid"
    saved=[]
    for scenario,change,change_meas,carrier in (("base",0,0,0),("A_only",1.87,0,0),("B_only",0,.91,0),("geometry_only",0,0,19)):
        root=tmp_path/scenario;root.mkdir()
        zz=z.copy(deep=True);zz[V].values[2:5,2:5]+=change
        zz.to_netcdf(root/"independent_source.nc")
        for role,g in ((stage,mid),("target_grid",dst)):
            q=g.copy().assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
              ecodata_resource_for=z.attrs["source_id"],ecodata_resource_variable=V,split="development")
            q["geometry_carrier"]=(("lat","lon"),np.full((g.lat.size,g.lon.size),1.+carrier),dict(units="1"))
            q.to_netcdf(root/(role+".nc"))
        obs=m.copy(deep=True);obs.loc[4:10,"value"]+=change_meas
        tab=table_dataset(obs.assign(time=obs.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")),crs="EPSG:4326").assign_attrs(
             {**m.attrs,"ecodata_resource_role":"observations","ecodata_resource_provenance":"measured",
             "ecodata_resource_for":z.attrs["source_id"],"ecodata_resource_variable":V,"split":"development"})
        tab.to_netcdf(root/"original_observed.nc")
        scan,_=Scanner().scan(root)
        ids={};approved={}
        for ri,row in enumerate(scan["rows"],1):
            field={"independent_source.nc":V,"original_observed.nc":"value"}.get(row["name"],"geometry_carrier")
            for fi,info in enumerate(row["fields"],1):
                if info["name"]==field:
                    fid=f"D{ri}.F{fi}";ids[row["name"]]=fid;approved[fid]={"variable_name":field}
        p=make_field_workflow_protocol(scan,{"fields":[ids["independent_source.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,p,approved)
        d=graph(("A",A[1],[ids["independent_source.nc"]],{}),B)
        entry=field_workflow_option({"graph":d},{"id":"c11-explicit-two-stage-background-residual","field_workflow_protocol":p})
        assert entry["resource_bindings"]=={stage:ids[stage+".nc"],"target_grid":ids["target_grid.nc"],
                                           "observations":ids["original_observed.nc"]}
        assert any(x["node"]=="B" and x["role"]=="observations" for x in entry["automatic_connections"])
        verify(scan,[entry]);assert entry["field_trial_passed"],entry["field_trials"]
        result=selected_result(scan,entry)
        report,=result["original_report"]
        assert report["output_read_back"] and [n["algorithm"] for n in report["executed_graph"]["nodes"]]==[A[1],B[1]]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as out:
            for key in ("lat","lon","time"):
                np.testing.assert_array_equal(out[key],dst[key])
            assert out[V].attrs.get("areal_support_status")
            saved.append(out[V].values.copy())
    a=float(abs(saved[0]-saved[1]).max());b=float(abs(saved[0]-saved[2]).max())
    assert min(a,b)>.3
    np.testing.assert_array_equal(saved[0],saved[3])
    emit("C11_DESKTOP",rid=rid,variant=i,NC=True,A_only=a,B_only=b,separate_auto_resources=3,
         conditioned_graph=True,automatic_recommendation=False)


@pytest.mark.parametrize("i",[0,1])
def test_auto_metre_axis_uses_only_actually_executed_height_receipt(i):
    c,z,obs,g,A=profile(i)
    B=("B",VRT,["A"],{"target_levels":[299.,486.],"target_vertical_unit":"m"})
    if BASE:
        with pytest.raises(ValueError,match="explicit vertical coordinate") as err:
            run(c,graph(A,B))
        emit("C11_METRE_BASE",rid="10-097",variant=i,previous_auto_missing=True,reason=str(err.value))
        return
    live=run(c,graph(A));prior=live.data.dataset
    f=disk(run(c,graph(A,B)).data.dataset,c.variable)
    np.testing.assert_allclose(f[c.variable],prior[c.variable].interp(z=B[3]["target_levels"]),atol=1e-9,rtol=0)
    assert f.z.attrs["units"]=="m" and f.z.attrs["vertical_datum"]==z.z.attrs["vertical_datum"]
    c2=replace(c,sources=(EcoDataBundle(disk(prior,c.variable)),))
    with pytest.raises(ValueError,match="explicit vertical coordinate"):
        run(c2,graph(("B",VRT,["source:0"],B[3])))
    emit("C11_AUTO_METRE",rid="10-097",variant=i,verified_automatic_native_axis=True,NC=True)


def test_dqm_current_station_file_cannot_be_earlier_measured_training_data():
    c,z,m,dst,A,B,role=scene("11-015",0)
    m=m.copy(deep=True)
    m.attrs["source_id"]=c.parameters["training_reference"].attrs["source_id"]
    with pytest.raises(ValueError,match="must be distinct from both"):
        run(replace(c,parameters={**c.parameters,role:m}),graph(A,B))


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_original_complete_sealed_geometry_controls_and_no_recount(rid,i):
    c,z,m,dst,A,B,role=scene(rid,i)
    stage=run(c,graph(A)).data.dataset
    stage2=run(perturb(c,z,A),graph(A)).data.dataset
    if "time" in stage[V].dims:
        stage=stage.sel(time=dst.time.values)
        stage2=stage2.sel(time=dst.time.values)
    assert float(abs(stage[V]-stage2[V]).max())>.10
    if BASE:
        with pytest.raises(ValueError,match="requires a supported actual live background") as why:
            run(c,graph(A,B))
        emit("C11_SEALED_EXACT",rid=rid,variant=i,verified_rejection=str(why.value))
    obs=m.copy(deep=True)
    dem=()
    if B[1]==REG:
        y,x=np.indices((z.lat.size,z.lon.size))
        elev=geometry(z.lat,z.lon,f"orthogonal real ordinary DEM role for {i}")
        elev["dem"]=(("lat","lon"),101+2.6*y+9.2*x+17.1*np.sin(.42*y+.23*x),
            dict(units="m",data_kind="continuous",physical_variable="altitude"))
        dem=(elev,)
    params={"target_grid":dst,"observation_crs":"EPSG:4326"}
    raw=replace(c,sources=(EcoDataBundle(stage),),parameters=params,observations=obs,
                auxiliaries=dem,target_lat=tuple(dst.lat.values),target_lon=tuple(dst.lon.values))
    step=graph(("B",B[1],["source:0"],B[3]))
    v0=disk(run(raw,step).data.dataset)
    v1=run(replace(raw,sources=(EcoDataBundle(stage2),)),step).data.dataset
    np.testing.assert_array_equal(v0[V],v1[V])
    alt=obs.copy(deep=True);alt.value+=1.28
    v2=run(replace(raw,observations=alt),step).data.dataset
    db=float(abs(v0[V]-v2[V]).max());assert db>1.26
    if B[1]==REG:
        with_role=replace(raw,parameters={**params,RESOURCE:obs.assign(value=obs.value+20),RESULT_TARGET:dst})
        shadow=run(with_role,step).data.dataset
        np.testing.assert_array_equal(shadow[V],v0[V])
    emit("C11_BEFORE_GEOMETRY",rid=rid,variant=i,A_only=0.,B_only=db,NC=True,
          separate_conventional_dem_port=B[1]==REG)


@pytest.mark.parametrize("i",[0,1])
def test_old_regression_3d_different_original_ports_are_not_numerical_unless_both_bind(i):
    c,g,m,n,target,A,B=regression_profile(i)
    p={k:v for k,v in c.parameters.items() if k not in {PROFILE,OBS3,G3}}
    once=replace(c,parameters=p)
    one=run(once,graph(A)).data.dataset
    a=m.copy(deep=True);a.loc[4:12,"value"]+=1.81
    two=run(replace(once,observations=a),graph(A)).data.dataset
    va=c.variable
    da=float(abs(one[va]-two[va]).max());assert da>.35
    # Older Ordinary3D still uses only genuine B stations, not arbitrary
    # background states. Test the earlier bypass with A's actual plane numbers
    # on declared centre geometry and a genuinely separately specified B fit.
    def separate(value,cohort):
        modified=g.copy(deep=True);modified[va].loc[{"z":420.}]=value[va]
        direct=replace(c,sources=(EcoDataBundle(modified),),observations=cohort,auxiliaries=(),
             target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
             parameters={**p,"target_grid":target})
        return run(direct,graph(("B",O3,["source:0"],{}))).data.dataset
    old=disk(separate(one,n),va);new=separate(two,n)
    np.testing.assert_array_equal(old[va],new[va])
    b=n.copy(deep=True);b.value+=.76
    db=float(abs(old[va]-separate(one,b)[va]).max());assert db>.74
    emit("C11_BEFORE_GEOMETRY",rid="11-020",variant=i,A_only=0.,B_only=db,
         separate_old_fit_and_no_plane_numeric_dependency=True,NC=True)


@pytest.mark.parametrize("i",[0,1])
def test_legacy_actual_extreme_source_works_only_in_its_other_reviewed_scope(i):
    c,z,h,r,m,g,A,B,j=extreme(i)
    if BASE:
        # Real xsdba old grid fitting was scoped to the different bilinear
        # successor; the linear station graph had no real native fit receipt.
        with pytest.raises(ValueError,match="ExtremeValues needs one-dimensional time series") as denied:
            run(c,graph(A,B))
        old=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=DAILY})
        alt=disk(run(old,graph(A,("other","spatial.bilinear",["A"],{}))).data.dataset,c.variable)
        assert np.isfinite(alt[c.variable]).all() and np.array_equal(alt.time_bounds,z.time_bounds)
        emit("C11_BEFORE_EXTREME",rid="10-100",variant=i,old_distinct_bilinear_runs_NC=True,reason=str(denied.value))
    else:
        q=m.copy(deep=True);q.attrs["temporal_semantics"]="instantaneous";q=q.drop(columns=["time_end"])
        with pytest.raises(ValueError,match="independently measured daily"):
            run(replace(c,parameters={**c.parameters,DAILY:q}),graph(A,B))
