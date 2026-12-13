"""C12 exact station directions: actual B numbers, portable NetCDF, and true input roles."""
from dataclasses import replace
from io import BytesIO
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation011_station_routes import V,disk,instrument,interior,emit
from test_remediation008_station_routes import original

BASE=os.getenv("BASELINE012")=="1"
BAR="station.metpy_barnes";LIN="station.metpy_linear";CR="station.metpy_cressman";UNI="station.pykrige_universal"
REG="station.pykrige_regression";VERT="vertical.metpy";SEM="temporal.semantic_resample";MEAN="spatial.xarray_mean"
MED="spatial.median_filter";NATIVE_CUB="spatial.xarray_cubic";RASTER_CUB="raster_task.spatial.xarray_cubic"
RBI="raster_task.spatial.bilinear";IDW="raster_task.fusion.idw"
INTERVAL="barnes_original_independent_measured_window_means"
ISO="cressman_independent_original_isobaric_measurements"
REG_PROFILE="regression_original_independent_measured_isobaric_network"
SURFACE={"11-065":(MEAN,LIN),"11-075":(RASTER_CUB,LIN),"11-100":(MED,UNI),
         "12-010":(RBI,BAR),"12-015":(IDW,LIN),"12-025":(NATIVE_CUB,CR)}
DESK=("11-065","11-075","12-010","12-015","12-025")


def surface(rid,i):
    op,b=SURFACE[rid];z=original(i);epoch=z.time.values
    z[V].values[2:4,3:5]+=2.9;z[V].values[5,2]-=2.1
    xy=[]
    for k in ("lat","lon"):
        p=z[k].values
        xy.append(p.reshape(-1,2).mean(axis=1) if op==MEAN else p if op==MED else
                  p[0]+(p[1]-p[0])*np.array([.31,1.28,2.17,3.40,4.58,5.49,6.72]))
    mid=geometry(*xy,f"C12 independent intermediate geometry {rid} {i}")
    m=instrument(mid,epoch,i);m.attrs.update(source_id=f"C12 independent original B station cohort {rid} {i}")
    g=interior(mid,epoch,i);g.attrs.update(source_id=f"C12 independent final geometry {rid} {i}")
    c=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
                 parameters={"target_grid":mid,RESOURCE:m,RESULT_TARGET:g},model_constraints={"unit":"K"})
    A=("A",op,["source:0"],{});B=("B",b,["A"],{"search_radius":65000,"minimum_neighbors":3} if b in {BAR,CR} else {})
    return c,z,mid,m,g,A,B


def change(x):
    y=x.copy(deep=True);y[V].values[2:5,2:5]+=2.36;return y


@pytest.mark.parametrize("rid",SURFACE)
@pytest.mark.parametrize("i",[0,1])
def test_real_surface_values(rid,i):
    c,z,mid,m,g,A,B=surface(rid,i);edge=graph(A,B)
    if BASE:
        with pytest.raises((ValueError,SchemaError),match="actual live background") as err:
            run(c,edge)
        aa=[run(replace(c,parameters={"target_grid":mid},sources=(EcoDataBundle(input),)),graph(A)).data.dataset
            for input in (z,change(z))]
        assert float(abs(aa[0][V]-aa[1][V]).max())>.12
        outputs=[]
        for j,p in enumerate((*aa,aa[0])):
            q=m.copy(deep=True)
            if j==2:q.loc[1:8,"value"]+=1.24
            case=replace(c,sources=(EcoDataBundle(p),),observations=q,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                         parameters={"target_grid":g.drop_vars("time"),"observation_crs":"EPSG:4326"})
            outputs.append(disk(run(case,graph(("B",B[1],["source:0"],B[3]))).data.dataset))
        assert float(abs(outputs[2][V]-outputs[0][V]).max())>.05
        np.testing.assert_array_equal(outputs[0][V],outputs[1][V])
        emit("C12_BEFORE",rid=rid,i=i,reason=str(err.value),A_only=0.,B_only=float(abs(outputs[2][V]-outputs[0][V]).max()),NC=True)
        return
    r=run(c,edge);q=disk(r.data.dataset);proof=backend_report(r,B[1])
    assert proof["parent_numeric_values_used"] and proof["verified_independent_measured_residual_parent"]==A[1]
    assert proof["training_count"]==len(m) and q[V].attrs["areal_support_status"]=="unverified_centre_estimate"
    for k in ("lat","lon","time"):np.testing.assert_array_equal(q[k],g[k])
    a=run(replace(c,sources=(EcoDataBundle(change(z)),)),edge).data.dataset
    more=m.copy(deep=True);more.loc[1:8,"value"]+=1.24
    b=run(replace(c,parameters={**c.parameters,RESOURCE:more}),edge).data.dataset
    da,db=[float(abs(o[V]-q[V]).max()) for o in (a,b)]
    assert min(da,db)>.035,(rid,da,db)
    emit("C12_NUMERIC",rid=rid,i=i,NC=True,A_only=da,B_only=db,actual_A=A[1],actual_B=B[1],clock=str(q.time.values))


@pytest.mark.parametrize("rid",SURFACE)
@pytest.mark.parametrize("bad",["held","wrong_clock","pretend_measured","saved_parent","wrong_geometry"])
def test_guard_surface(rid,bad):
    c,z,mid,m,g,A,B=surface(rid,0);d=graph(A,B)
    if bad=="held":m.loc[0,"split"]="holdout"
    if bad=="wrong_clock":m["time"]+=pd.Timedelta(minutes=31)
    if bad=="pretend_measured":m.attrs["source_role"]="model_estimate"
    if bad=="saved_parent":
        saved=disk(run(replace(c,parameters={"target_grid":mid}),graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(saved),));d=graph(("B",B[1],["source:0"],B[3]))
    if bad=="wrong_geometry":g=g.assign_coords(time=g.time+np.timedelta64(39,"m"));g.time.attrs["time_basis"]="UTC"
    with pytest.raises((ValueError,SchemaError),match={"held":"protected|valid unique|measured","wrong_clock":"matching physical quantity, unit and UTC|true UTC",
             "pretend_measured":"measured","saved_parent":"actual live background","wrong_geometry":"same-UTC"}[bad]):
        run(replace(c,parameters={**c.parameters,RESOURCE:m,RESULT_TARGET:g}),d)


@pytest.mark.parametrize("rid",DESK)
@pytest.mark.parametrize("i",[0,1])
def test_ordinary_desktop(tmp_path,rid,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset

    c,z,mid,m,g,A,B=surface(rid,i);mid=mid.assign_coords(time=z.time);mid.attrs["source_role"]="target_geometry"
    # Supply a genuinely valued additional exterior; don't consume an outer region
    # or truncate either member of a centre-mean bin during development.
    axes={}
    for k in ("lat","lon"):
        p=z[k].values;d=p[1]-p[0];axes[k]=np.r_[p,p[-1]+d,p[-1]+2*d]
    yy,xx=np.indices((10,10));q=280+.31*yy+.17*xx+.138*yy*xx+.22*np.sin(.6*yy+1.1*xx+i)
    q[:8,:8]=z[V].values
    raw=z.drop_vars(V).reindex(axes);raw[V]=(("lat","lon"),q,dict(z[V].attrs))
    roles=("centre_intermediate_target_grid","target_grid","observations")
    out=[]
    for j in range(5):
        folder=tmp_path/str(j);folder.mkdir()
        (change(raw) if j==1 else raw).to_netcdf(folder/"model.nc")
        for role,geom in zip(roles,(mid,g)):
            if j==4 and role==roles[0]:
                geom=geom.assign_coords(time=geom.time+np.timedelta64(16,"m"));geom.time.attrs["time_basis"]="UTC"
            geom=geom.copy().assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=V,split="development")
            geom["inert_carrier"]=(("lat","lon"),np.full((geom.lat.size,geom.lon.size),19.8 if j==3 else 0.),dict(units="1"))
            geom.to_netcdf(folder/(role+".nc"))
        obs=m.copy(deep=True)
        if j==2:obs.loc[3:10,"value"]+=1.12
        table_dataset(obs.assign(time=obs.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ")),crs="EPSG:4326").assign_attrs(
             {**m.attrs,"ecodata_resource_role":"observations","ecodata_resource_provenance":"measured",
              "ecodata_resource_for":raw.attrs["source_id"],"ecodata_resource_variable":V,"split":"development"}).to_netcdf(folder/"observations.nc")
        scan,_=Scanner().scan(folder);ids={};approved={}
        for k,row in enumerate(scan["rows"],1):
            want={"model.nc":V,"observations.nc":"value"}.get(row["name"],"inert_carrier")
            for h,f in enumerate(row["fields"],1):
                if f["name"]==want:
                    name=f"D{k}.F{h}";ids[row["name"]]=name;approved[name]={"variable_name":want}
        p=make_field_workflow_protocol(scan,{"fields":[ids["model.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,p,approved)
        edge=graph(("A",A[1],[ids["model.nc"]],A[3]),B)
        entry=field_workflow_option({"graph":edge},{"id":"c12-exact-two-stage","field_workflow_protocol":p})
        assert entry["resource_bindings"]=={k:ids[k+".nc"] for k in roles}
        assert {k["node"] for k in entry["automatic_connections"] if k["role"]=="observations"}=={"B"}
        verify(scan,[entry]);
        if j==4:
            assert not entry["field_trial_passed"] and "different verified UTC instant" in repr(entry["field_trials"])
            continue
        assert entry["field_trial_passed"],entry["field_trials"]
        selected=selected_result(scan,entry);receipt,=selected["original_report"]
        assert receipt["output_read_back"] and [k["algorithm"] for k in receipt["executed_graph"]["nodes"]]==[A[1],B[1]]
        with xr.open_dataset(BytesIO(selected["files"][0][1])) as ds:
            for k in ("lat","lon","time"):np.testing.assert_array_equal(ds[k],g[k])
            assert ds[V].attrs["areal_support_status"]=="unverified_centre_estimate"
            out.append(ds[V].values.copy())
    a,b=[float(abs(out[j]-out[0]).max()) for j in (1,2)]
    assert min(a,b)>.04,(rid,a,b)
    np.testing.assert_array_equal(out[3],out[0])
    emit("C12_DESKTOP",rid=rid,i=i,A_only=a,B_only=b,NC=True,three_separate_auto_resources=True,wrong_geom_UTC_refused=True)


def interval_case(i):
    u=original(i);t=np.datetime64("2025-11-14T00","ns")+np.timedelta64(10*i,"D");width=2+i
    starts=t+np.arange(4*width)*np.timedelta64(1,"h");ends=starts+np.timedelta64(1,"h")
    raw=u.drop_vars([V,"time"]).assign_coords(time=ends)
    z=u[V].values;yy,xx=np.indices(z.shape)
    raw[V]=(("time","lat","lon"),np.stack([z+k*.38+.07*k*np.sin(yy-.53*xx) for k in range(len(starts))]),
            {**u[V].attrs,"temporal_semantics":"interval_mean"})
    raw["time_bounds"]=(("time","bounds"),np.c_[starts,ends]);raw.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    raw.attrs["source_id"]=f"C12 modeled original 1h bounds {i}"
    windows=np.c_[starts[::width],ends[width-1::width]]
    rows=[]
    for j,(a,b) in enumerate(windows):
        q=instrument(raw,b,i);q.value+=.61*j
        rows.append(q.assign(interval_start=pd.Timestamp(a),interval_end=pd.Timestamp(b)))
    m=pd.concat(rows,ignore_index=True)
    m.attrs.update(rows[0].attrs,source_id=f"C12 independent original interval network {i}",interval_label="end",
                   temporal_semantics="interval_mean",physical_definition=raw[V].attrs["physical_definition"])
    g=interior(raw,ends[-1],i).drop_vars("time");g.attrs["source_id"]=f"C12 independent interval geometry {i}"
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),
         model_constraints={"unit":"K"},parameters={"target_grid":g,INTERVAL:m})
    A=("A",SEM,["source:0"],{"target_time_frequency":f"{width}h"})
    B=("B",BAR,["A"],{"search_radius":65000,"minimum_neighbors":3})
    return c,raw,m,g,windows,A,B


@pytest.mark.parametrize("i",[0,1])
def test_measured_same_interval(i):
    c,z,m,g,w,A,B=interval_case(i);d=graph(A,B)
    if BASE:
        prev=disk(run(replace(c,parameters={"target_grid":g}),graph(A)).data.dataset)
        np.testing.assert_array_equal(prev.time_bounds,w)
        with pytest.raises((ValueError,SchemaError),match="observation") as why:run(c,d)
        emit("C12_BEFORE",rid="11-060",i=i,reason=str(why.value),A_actual_windows_in_NC=len(w),NC=True)
        return
    r=run(c,d);q=disk(r.data.dataset);v=q[V];p=backend_report(r,B[1])
    assert p["actual_matched_independent_B_windows"]==len(w) and p["parent_numeric_values_used"]
    assert not p["invented_instant"] and v.attrs["temporal_semantics"]=="interval_mean"
    np.testing.assert_array_equal(q.time_bounds,w);np.testing.assert_array_equal(q.time,w[:,1])
    move=z.copy(deep=True);move[V].values[:2+i,2:5,2:5]+=2.52
    a=run(replace(c,sources=(EcoDataBundle(move),)),d).data.dataset
    n=m.copy(deep=True);n.loc[17:24,"value"]+=1.10
    b=run(replace(c,parameters={**c.parameters,INTERVAL:n}),d).data.dataset
    np.testing.assert_array_equal(a[V][1:],v[1:]);np.testing.assert_array_equal(b[V].values[[0,2,3]],v.values[[0,2,3]])
    da,db=[float(abs(y[V]-v).max()) for y in (a,b)];assert min(da,db)>.09
    emit("C12_NUMERIC",rid="11-060",i=i,A_only=da,B_only=db,NC=True,actual_A=A[1],actual_B=B[1],
         four_independent_windows=True,window_hours=2+i,exact_bounds=w.astype(str).tolist())


@pytest.mark.parametrize("bad",["shift_bound","false_instant","held","reuse_A","detached"])
def test_interval_guards(bad):
    c,z,m,g,w,A,B=interval_case(0);d=graph(A,B)
    if bad=="shift_bound":m.loc[3,"interval_start"]+=pd.Timedelta(minutes=11)
    if bad=="false_instant":m.attrs["temporal_semantics"]="instantaneous"
    if bad=="held":m.loc[5,"split"]="acceptance"
    if bad=="reuse_A":m.attrs["source_id"]=z.attrs["source_id"]
    if bad=="detached":
        prior=disk(run(replace(c,parameters={"target_grid":g}),graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(prior),));d=graph(("B",B[1],["source:0"],B[3]))
    with pytest.raises((ValueError,SchemaError),match={"shift_bound":"exact same UTC starting","false_instant":"independent|instantaneous",
          "held":"quality-approved","reuse_A":"independent unscored","detached":"actual live semantic"}[bad]):
        run(replace(c,parameters={**c.parameters,INTERVAL:m}),d)


def pressure_case(i,regression=False):
    from test_remediation009_station_routes import isobaric

    c,z,m,g,_,B=isobaric(i)
    definition="air temperature at independently measured isobaric levels"
    z[V].attrs["physical_definition"]=definition;m.attrs["physical_definition"]=definition
    if regression:
        j,k=np.indices((len(z.lat),len(z.lon)))
        terrain=geometry(z.lat.values,z.lon.values,f"C12 separate original static terrain {i}")
        terrain["terrain"]=(("lat","lon"),200+7.1*j+8*k+16*np.sin(j*.51+k*.67),
                             dict(units="m",physical_variable="altitude",data_kind="continuous"))
        return replace(c,parameters={"target_grid":g,REG_PROFILE:m},auxiliaries=(terrain,)),z,m,g,("A",REG,["source:0"],{}),B
    p=B[3]["target_levels"][1];epoch=z.time.values;g=interior(z,epoch,i)
    m=instrument(z,epoch,i);m.attrs.update(vertical_sampling="measured_isobaric_sample",physical_definition=definition,
                source_id=f"C12 independent original isobaric instruments {i}")
    m["pressure"]=p*100 if not i else p;m["pressure_unit"]="Pa" if not i else "hPa"
    c=replace(c,parameters={"target_grid":g,ISO:m},target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    return c,z,m,g,("A",VERT,["source:0"],{**B[3],"target_levels":[p]}),("B",CR,["A"],{"search_radius":62000,"minimum_neighbors":3})


@pytest.mark.parametrize("i",[0,1])
def test_real_isobaric_A_independent_B(i):
    c,z,m,g,A,B=pressure_case(i);d=graph(A,B)
    alter=z.copy(deep=True);alter[V].values[1:3,2:5,2:5]+=2.52
    if BASE:
        old=[]
        for raw in (z,alter):
            opt=replace(c,sources=(EcoDataBundle(raw),),parameters={"target_grid":g})
            native=disk(run(opt,graph(A)).data.dataset)
            assert native.pressure.size==1
            sampled=m.drop(columns=["pressure","pressure_unit"]);sampled.attrs.update(m.attrs)
            mixed=replace(opt,sources=(EcoDataBundle(native.isel(pressure=0,drop=True)),),observations=sampled,
                      parameters={"target_grid":g.drop_vars("time"),"observation_crs":"EPSG:4326"})
            old.append(disk(run(mixed,graph(("B",B[1],["source:0"],B[3]))).data.dataset))
        np.testing.assert_array_equal(old[0][V],old[1][V])
        with pytest.raises((ValueError,SchemaError),match="observation") as why:run(c,d)
        emit("C12_BEFORE",rid="11-085",i=i,reason=str(why.value),A_only=0.,NC=True)
        return
    r=run(c,d);q=disk(r.data.dataset);p=backend_report(r,B[1]);v=q[V]
    assert p["parent_numeric_values_used"] and p["actual_pressure_unit"]=="hPa"
    assert q.pressure.item()==A[3]["target_levels"][0] and q.pressure.attrs["standard_name"]=="air_pressure"
    np.testing.assert_array_equal(q.time,z.time)
    a=run(replace(c,sources=(EcoDataBundle(alter),)),d).data.dataset
    moved=m.copy(deep=True);moved.loc[3:9,"value"]+=1.27
    b=run(replace(c,parameters={**c.parameters,ISO:moved}),d).data.dataset
    da,db=[float(abs(w[V]-v).max()) for w in (a,b)];assert min(da,db)>.08
    emit("C12_NUMERIC",rid="11-085",i=i,A_only=da,B_only=db,NC=True,actual_A=A[1],actual_B=B[1],
         result_pressure_hPa=q.pressure.item(),actual_measured_pressure_unit=m.pressure_unit.iloc[0])


@pytest.mark.parametrize("bad",["other_pressure","metres","wrong_UTC","held","archive"])
def test_isobaric_guards(bad):
    c,z,m,g,A,B=pressure_case(0);d=graph(A,B)
    if bad=="other_pressure":m["pressure"]+=110
    if bad=="metres":m["pressure_unit"]="m"
    if bad=="wrong_UTC":m["time"]+=pd.Timedelta(seconds=20)
    if bad=="held":m.loc[3,"split"]="test"
    if bad=="archive":
        prev=disk(run(replace(c,parameters={"target_grid":g}),graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(prev),));d=graph(("B",B[1],["source:0"],B[3]))
    with pytest.raises((ValueError,SchemaError),match={"other_pressure":"same explicitly measured pressure","metres":"declared pressure unit",
           "wrong_UTC":"exactly the actual grid epoch","held":"matching-physics","archive":"actual live vertical"}[bad]):
        run(replace(c,parameters={**c.parameters,ISO:m}),d)


@pytest.mark.parametrize("i",[0,1])
def test_per_level_regression_and_vertical(i):
    c,z,m,g,A,B=pressure_case(i,True);d=graph(A,B)
    def first(k):
        h=z.pressure.values[k]
        return replace(c,sources=(EcoDataBundle(z.isel(pressure=k,drop=True)),),
                observations=m[m.pressure==h/100].drop(columns=["pressure","pressure_unit"]),
                parameters={"target_grid":g,"observation_crs":"EPSG:4326"})
    explicit=first(0);surf=disk(run(explicit,graph(A)).data.dataset)
    assert surf[V].dims==("lat","lon")
    if BASE:
        with pytest.raises((ValueError,SchemaError),match="one explicit vertical coordinate") as x:run(explicit,d)
        with pytest.raises((ValueError,SchemaError),match="observation") as y:run(c,d)
        emit("C12_BEFORE",rid="11-087",i=i,reason=str(y.value),original_2D_fit_real=True,removed_profile_refusal=str(x.value),NC=True)
        return
    r=run(c,d);q=disk(r.data.dataset);p=backend_report(r,A[1]);v=q[V]
    assert p["actual_original_independent_measured_pressure_strata"]==4 and p["static_elevation_covariate_used"]
    assert v.dims==("pressure","lat","lon") and q.pressure.attrs["units"]=="hPa"
    target=np.log(q.pressure.values);native=np.log(z.pressure.values/100.)
    estimates=np.stack([run(first(k),graph(A)).data.dataset[V].values for k in range(4)])
    oracle=np.stack([np.interp(target,native,estimates[:,j,k]) for j,k in np.ndindex(estimates.shape[-2:])],1).reshape(v.shape)
    np.testing.assert_allclose(v.values,oracle,atol=1e-9,rtol=0)
    n=m.copy(deep=True)
    n.loc[(n.pressure==z.pressure.values[1]/100.) & n.index.to_series().mod(16).between(1,8),"value"]+=1.26
    a=run(replace(c,parameters={**c.parameters,REG_PROFILE:n}),d).data.dataset
    np.testing.assert_array_equal(a[V].values[-1],v.values[-1])
    latter=list(B[3]["target_levels"]);latter[0]+=13.10
    b=run(c,graph(A,(*B[:3],{**B[3],"target_levels":latter}))).data.dataset
    da=float(abs(a[V].values-v.values).max());db=float(abs(b[V].values[0]-v.values[0]).max())
    assert min(da,db)>.08
    emit("C12_NUMERIC",rid="11-087",i=i,A_only=da,B_only=db,NC=True,actual_A=A[1],actual_B=B[1],
         B_only_role="independent true in-range pressure query",native_pressures_Pa=z.pressure.values.tolist(),measured_strata=4)


@pytest.mark.parametrize("bad",["missing_level","fake_metres","held","reused_DEM","wrong_UTC","surface_only"])
def test_regression_pressure_guards(bad):
    c,z,m,g,A,B=pressure_case(0,True);d=graph(A,B)
    if bad=="missing_level":m=m.loc[m.pressure!=m.pressure.iloc[0]].copy()
    if bad=="fake_metres":m["pressure_unit"]="m"
    if bad=="held":m.loc[4,"split"]="holdout"
    if bad=="reused_DEM":m.attrs["source_id"]=c.auxiliaries[0].attrs["source_id"]
    if bad=="wrong_UTC":m["time"]+=pd.Timedelta(hours=1)
    if bad=="surface_only":c=replace(c,sources=(EcoDataBundle(z.isel(pressure=0,drop=True)),))
    with pytest.raises((ValueError,SchemaError),match={"missing_level":"match a genuine native pressure","fake_metres":"not a metre",
           "held":"unscored measured samples","reused_DEM":"separate original static terrain","wrong_UTC":"actual UTC","surface_only":"not a surface network"}[bad]):
        run(replace(c,parameters={**c.parameters,REG_PROFILE:m}),d)
