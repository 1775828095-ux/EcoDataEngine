"""Exact C10 station numeric and original-resource controls."""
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
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation003_physical_centre_routes import bins
from test_remediation008_station_routes import V, disk, original, independent, gap_scene
from test_remediation009_station_routes import fixture as c9

BARNES="station.metpy_barnes"
CRESS="station.metpy_cressman"
LIN="station.metpy_linear"
UNI="station.pykrige_universal"
REG="station.pykrige_regression"
U="units.harmonize"
BIL="spatial.regrid.bilinear"
T="baseline.temporal_nearest"
C="spatial.conservative"
R="fusion.residual"
O="raster_task.station.pykrige_ordinary"
X="temporal.xclim_statistics"
CAL="barnes_measured_daily_calendar_rows"
BASE=os.getenv("BASELINE010")=="1"
PAIRS={"10-030":(U,BARNES),"10-035":(BIL,CRESS),"10-040":(T,BARNES),"10-045":(C,LIN),
       "10-055":(R,REG),"10-070":(T,UNI),"10-090":(O,UNI)}

def emit(kind,**kw):print(kind+" "+json.dumps(kw))


def scene(rid,i):
    a,b=PAIRS[rid]
    c,z,m,mid,target,*_=c9("10-005",i) if a==O else c9("10-015",i)
    p={**c.parameters}
    arg={}
    orig=(EcoDataBundle(z),)
    if a==U:
        z=z.copy(deep=True);z[V].values-=273.15;z[V].attrs["units"]="degC"
        p["target_grid"]=geometry(z.lat,z.lon,"unused original-unit geometry")
        arg={"target_unit":"K"}
    elif a==T:
        c,z,m,target,*_=gap_scene("09-057",i)
        p={k:q for k,q in c.parameters.items() if k not in {ORDINARY_TARGET,ORDINARY_RESOURCE}}
        p.update({RESOURCE:m,RESULT_TARGET:target})
    elif a==C:
        # True bounded cell means on exact nested 8x8 -> 4x4 areas.
        z=bins(z.copy(deep=True));z[V].attrs.update(spatial_semantics="cell_mean",cell_methods="area: mean")
        mid=bins(geometry(z.lat.values.reshape(-1,2).mean(1),z.lon.values.reshape(-1,2).mean(1),
                          "independent request for double-sized bounded cells "+str(i)))
        p["target_grid"]=mid
        c=replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values))
    elif a==R:
        from ecodata.algorithms.workflow_station_ports import checked_observation_parent
        y,x=np.meshgrid(z.lat.values[[0,2,5,7]],z.lon.values[[0,2,5,7]],indexing="ij")
        yy,xx=np.indices(y.shape)
        measured=pd.DataFrame(dict(station_id=[f"physical_A_training_site_{i}_{j}" for j in range(y.size)],
              latitude=y.ravel(),longitude=x.ravel(),value=(280.5+1.41*yy+1.23*xx+.41*xx*yy+.13*np.sin(xx+yy)).ravel(),
              qc_flag="VALID",split="train",variable="air_temperature",unit="K",time=pd.Timestamp(z.time.values)))
        measured.attrs.update(crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous",source_role="measured",
                     source_id=f"separate earlier-in-graph actual original measured cohort {i}")
        raw=table_dataset(measured,crs="EPSG:4326").assign_attrs(measured.attrs)
        config=checked_observation_parent(raw,field_metadata={})
        orig=(EcoDataBundle(z),EcoDataBundle(config));arg={"outside_hull":"nan"}
    if a!=R:orig=(EcoDataBundle(z),)
    c=replace(c,sources=orig,parameters=p)
    A=("A",a,[f"source:{k}" for k in range(len(orig))],arg)
    B=("B",b,["A"],{"search_radius":63000,"minimum_neighbors":3} if b in {BARNES,CRESS} else {})
    return c,z,m,target,A,B


def change_a(c,z,A):
    alt=z.copy(deep=True)
    if A[1]==T:
        alt[V].values[0,3:5,3:5]+=2.14
    else:
        alt[V].values[2:5,2:5]+=2.1
    return replace(c,sources=(EcoDataBundle(alt),*c.sources[1:]))


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_numeric_A_and_independent_station_B_use_complete_original_inputs(rid,i):
    c,z,m,target,A,B=scene(rid,i)
    d=graph(A,B)
    r=run(c,d);out=disk(r.data.dataset)
    report=backend_report(r,B[1])
    assert report["parent_numeric_values_used"] and report["point_measurements_created"] is False
    assert report["training_count"]==len(m)
    assert out[V].attrs["source_role"]=="model_estimate" and out[V].attrs["areal_support_status"]
    for k in ("lat","lon","time"):np.testing.assert_array_equal(out[k],target[k])
    if B[1] in {REG,UNI}:
        assert report["auxiliary_used"] and "live_native_modeled_covariate" in out
    else:
        np.testing.assert_allclose(out[V],out.metpy_live_background+out.metpy_measured_residual,atol=1e-9,rtol=0)
    got_a=run(change_a(c,z,A),d).data.dataset
    b=m.copy(deep=True);b.loc[3:9,"value"]+=1.36
    got_b=run(replace(c,parameters={**c.parameters,RESOURCE:b}),d).data.dataset
    da,db=[float(abs(q[V]-out[V]).max()) for q in (got_a,got_b)]
    assert min(da,db)>.045,(rid,da,db)
    if A[1]==T:
        assert out.attrs["actual_original_model_cells_nearest_filled_at_b_utc"]==4
    if A[1]==U:
        converted=run(c,graph(A)).data.dataset
        np.testing.assert_allclose(converted[V],z[V]+273.15,atol=1e-9,rtol=0)
    if A[1]==C:
        after=run(c,graph(A)).data.dataset
        from test_remediation007_original_measured_areas import operators
        np.testing.assert_allclose(after[V].values.ravel(),operators(z,c.parameters["target_grid"])@z[V].values.ravel(),atol=1e-9,rtol=0)
    emit("C10_STATIONS",rid=rid,variant=i,A_only=da,B_only=db,NC=True,unit=out[V].attrs["units"],
         time=str(out.time.values),actual_A=A[1],actual_B=B[1],B_role=report["parent_input_role"])


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("fault",["held","clock","detached"])
def test_wrong_station_role_clock_and_netCDF_replacement_are_refused(rid,fault):
    c,z,m,target,A,B=scene(rid,0)
    obs=m.copy(deep=True)
    if fault=="held":obs.loc[2,"split"]="holdout"
    if fault=="clock":obs.time+=pd.Timedelta(minutes=9)
    if fault=="detached":
        a=disk(run(c,graph(A)).data.dataset)
        d=graph(("B",B[1],["source:0"],B[3]))
        c=replace(c,sources=(EcoDataBundle(a),))
    else:d=graph(A,B)
    with pytest.raises((SchemaError,ValueError),match={"held":"protected station",
          "clock":"matching selected UTC|same-UTC|actual variable, unit and UTC|true UTC|same actual UTC",
          "detached":"supported actual live background"}[fault]):
        run(replace(c,parameters={**c.parameters,RESOURCE:obs}),d)


def month(i):
    z=original(i)
    time=pd.date_range("2024-02-01" if i else "2025-06-01",periods=29 if i else 30,freq="D")
    y,x=np.indices(z[V].shape)
    imgs=np.stack([z[V].values+.071*j+.25*np.sin(y*.91+x*.6+j*.26) for j,_ in enumerate(time)])
    raw=z.drop_vars([V,"time"]).assign_coords(time=time)
    raw[V]=(("time","lat","lon"),imgs,{**z[V].attrs,"temporal_semantics":"interval_mean"})
    raw["time_bounds"]=(("time","bounds"),np.c_[time.values,(time+pd.Timedelta(days=1)).values])
    raw.time.attrs.update(time_basis="UTC",bounds="time_bounds")
    raw.time.encoding["units"]=raw.time_bounds.encoding["units"]="hours since 2000-01-01"
    ms=[]
    for j,t in enumerate(time):
        row=independent(raw,t,i)
        row["time_end"]=t+pd.Timedelta(days=1)
        row["value"]+=.053*j+.27*np.cos(np.arange(len(row))*.2+j*.31)
        ms.append(row)
    rows=pd.concat(ms,ignore_index=True)
    rows.attrs.update(ms[0].attrs,temporal_semantics="interval_mean",interval_label="start")
    dst=geometry(z.lat.values[2:6],z.lon.values[2:6],f"original approved monthly reporting spot {i}")
    dst.attrs["source_role"]="target_geometry"
    c=AlgorithmContext((EcoDataBundle(raw),),V,"continuous",tuple(dst.lat.values),tuple(dst.lon.values),
         parameters={"target_grid":dst,CAL:rows},model_constraints={"unit":"K"})
    A=("A",X,["source:0"],{"statistic":"mean","target_frequency":"MS","ape_complete_periods":True})
    B=("B",BARNES,["A"],{"search_radius":65000,"minimum_neighbors":3})
    return c,raw,rows,dst,A,B


@pytest.mark.parametrize("i",[0,1])
def test_actual_Xclim_calendar_and_real_daily_stations_support_Barnes_without_faking_epoch(i):
    c,z,m,g,A,B=month(i);d=graph(A,B)
    r=run(c,d);out=disk(r.data.dataset)
    report=backend_report(r,B[1])
    assert report["parent_numeric_values_used"] and report["actual_matched_daily_intervals"]==len(z.time)
    assert report["invented_instant"] is False and out[V].attrs["temporal_semantics"]=="interval_mean"
    assert out[V].attrs["areal_support_status"] and out[V].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(out.time_bounds.values,[[z.time_bounds.values[0,0],z.time_bounds.values[-1,1]]])
    expected=z[V].mean("time").interp(lat=g.lat,lon=g.lon)
    np.testing.assert_allclose(out.barnes_calendar_live_background.isel(time=0),expected,atol=1e-9,rtol=0)
    np.testing.assert_allclose(out[V],out.barnes_calendar_live_background+out.barnes_calendar_measured_residual,atol=1e-9,rtol=0)
    m2=m.copy(deep=True);m2.loc[m2.index.to_series().mod(16).between(3,9),"value"]+=1.25
    new_b=run(replace(c,parameters={**c.parameters,CAL:m2}),d).data.dataset
    xx=z.copy(deep=True);xx[V].values[:,3:5,3:5]+=2.1
    new_a=run(replace(c,sources=(EcoDataBundle(xx),)),d).data.dataset
    da,db=[float(abs(q[V]-out[V]).max()) for q in (new_a,new_b)]
    assert min(da,db)>.3
    emit("C10_STATIONS",rid="10-065",variant=i,A_only=da,B_only=db,NC=True,unit="K",
         actual_A=A[1],actual_B=B[1],complete_24h_days=len(z.time),time_bounds=np.datetime_as_string(out.time_bounds.values).tolist())


@pytest.mark.parametrize("bad",["not_month","missing_original_day","held","fake_model_measurements","detached"])
def test_calendar_route_refuses_malformed_measurements_or_fake_month(bad):
    c,z,m,g,A,B=month(0)
    obs=m.copy(deep=True)
    d=graph(A,B)
    if bad=="not_month":obs.time_end+=pd.Timedelta(minutes=31)
    if bad=="missing_original_day":obs=obs.iloc[1:].copy()
    if bad=="held":obs.loc[7,"split"]="acceptance"
    if bad=="fake_model_measurements":obs.attrs["source_role"]="model_estimate"
    if bad=="detached":
        a=run(replace(c,parameters={k:v for k,v in c.parameters.items() if k!=CAL}),graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(disk(a)),));d=graph(("B",B[1],["source:0"],B[3]))
    with pytest.raises((SchemaError,ValueError),match={"not_month":"24-hour interval boundaries","missing_original_day":"every actual UTC day",
           "held":"held rows","fake_model_measurements":"independently measured daily","detached":"not a detached monthly raster"}[bad]):
        run(replace(c,parameters={**c.parameters,CAL:obs}),d)


@pytest.mark.parametrize("i",[0,1])
def test_full_hour_median_single_location_still_not_independent_spatial_linear_inputs(i):
    from ecodata.algorithms.station_series import station_target_from_dataset
    from test_remediation50_cycle007_series import hourfixture,T as series_var
    from test_remediation50_cycle003_series import read_artifact

    c,x,h,_,_=hourfixture("07-085",bool(i),fully_covered=True)
    def instant(d):
        d=d.drop_vars("time_bounds")
        d.time.attrs.pop("bounds",None)
        d[series_var].attrs.update(temporal_semantics="instantaneous",physical_definition="real UTC hourly screen temperature snapshot")
        return d
    x,h=map(instant,(x,h))
    c=replace(c,sources=(EcoDataBundle(x),),parameters={**c.parameters,"prior_resources":{"training_reference":h},
                                     "verified_station_target":station_target_from_dataset(h,series_var)})
    A=("A","baseline.temporal_hour_median",["source:0"],{})
    a=run(c,graph(A)).data.dataset
    missing=x[series_var].isnull()
    a2=h.copy(deep=True);a2[series_var].values+=1.14
    switched=replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":a2}})
    out=run(switched,graph(A)).data.dataset
    np.testing.assert_allclose((out[series_var]-a[series_var]).values[missing],1.14,atol=1e-10,rtol=0)
    assert a[series_var].dims==("time",) and int(missing.sum())==7
    stamp=a.time.values[np.flatnonzero(missing)[0]]
    z=original(i).assign_coords(time=stamp)
    z.time.attrs["time_basis"]="UTC"
    z=z.assign_coords(lat=z.lat-z.lat.mean()+x.lat,lon=z.lon-z.lon.mean()+x.lon)
    m=independent(z,stamp,i)
    dst=geometry(z.lat.values[2:6],z.lon.values[2:6],f"real independently specified separate B grid {i}",stamp)
    p={"observation_crs":"EPSG:4326","target_grid":dst}
    f=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(dst.lat.values),tuple(dst.lon.values),observations=m,parameters=p)
    B=("B",LIN,["source:0"],{})
    proof=disk(run(f,graph(B)).data.dataset)
    assert np.isfinite(proof[V]).all() and np.array_equal(proof.time,dst.time)
    m2=m.copy(deep=True);m2.value+=1.28
    bs=run(replace(f,observations=m2),graph(B)).data.dataset
    difference=float(abs(bs[V]-proof[V]).max());assert difference>1.26
    np.testing.assert_array_equal(read_artifact(a,series_var)[series_var],a[series_var])
    # Even after supplying actual UTC, adequate spatial geometry, and an
    # independent measured table, the point-series parent is not a model field.
    coupled=replace(c,observations=m,target_lat=tuple(dst.lat.values),target_lon=tuple(dst.lon.values),
                    parameters={**c.parameters,**p})
    with pytest.raises(ValueError,match="two-dimensional rectilinear grid") as denied:
        run(coupled,graph(A,("B",LIN,["A"],{})))
    emit("C10_GUARD",rid="10-050",variant=i,A_single_station_changed_K=1.14,B_observed_only_changed_K=difference,
         real_A_recoveries=int(missing.sum()),NC=True,reason=str(denied.value))


def conventional_context(c,src,m,target,B):
    aux=()
    if B[1]==REG:
        raw=c.sources[0].dataset
        g=geometry(raw.lat,raw.lon,"independent original elevation DEM")
        yy,xx=np.indices((raw.lat.size,raw.lon.size))
        g["elevation"]=(("lat","lon"),135+yy*.9+xx*4.7+np.cos(yy*.31+xx*.1)*21.,
                         dict(data_kind="continuous",units="m",physical_variable="altitude"))
        aux=(g,)
    return replace(c,sources=(EcoDataBundle(src),),observations=m,auxiliaries=aux,
             target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
             parameters={**{k:v for k,v in c.parameters.items() if k not in {RESOURCE,RESULT_TARGET}},
                         "target_grid":target,"observation_crs":"EPSG:4326"})


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_sealed_legacy_geometry_still_has_zero_A_dependence_with_original_station_data(rid,i):
    c,z,m,target,A,B=scene(rid,i)
    a=run(c,graph(A)).data.dataset
    alter=run(change_a(c,z,A),graph(A)).data.dataset
    # The time-series producer must be given its actual sample label for a
    # valid comparison; this is not pretending that old routing found it.
    if A[1]==T:
        a=a.sel(time=target.time.values)
        alter=alter.sel(time=target.time.values)
    assert float(abs(a[V]-alter[V]).max())>.1
    target=target.assign_attrs(source_role="target_geometry")
    d=graph(("B",B[1],["source:0"],B[3]))
    old=conventional_context(c,a,m,target,B)
    new=conventional_context(c,alter,m,target,B)
    output=disk(run(old,d).data.dataset)
    np.testing.assert_array_equal(output[V],run(new,d).data.dataset[V])
    m2=m.copy(deep=True);m2.value+=1.24
    out=run(replace(old,observations=m2),d).data.dataset
    delta=float(abs(output[V]-out[V]).max())
    assert delta>1.2
    emit("C10_BEFORE_GEOMETRY",rid=rid,variant=i,A_only=0.,B_only=delta,NC=True,
         typed_conventional_ports_only=True,separate_direct_geometry_control=True)


@pytest.mark.parametrize("i",[0,1])
def test_conventional_regression_keeps_its_own_measured_and_terrain_ports(i):
    c,z,m,target,_,B=scene("10-055",i)
    old=conventional_context(c,z,m,target,B)
    d=graph(("B",REG,["source:0"],{}))
    out=disk(run(old,d).data.dataset)
    other=m.copy(deep=True)
    other.loc[0,"value"]+=9
    unrelated=target.assign_attrs(source_id="different role belonging to a possible other branch")
    shadow=replace(old,parameters={**old.parameters,RESOURCE:other,RESULT_TARGET:unrelated})
    val=disk(run(shadow,d).data.dataset)
    np.testing.assert_array_equal(val[V],out[V])
    assert "live_native_modeled_covariate" not in val and np.array_equal(val.lat,target.lat)
    emit("C10_CONVENTIONAL",rid="10-055",variant=i,NC=True,own_station_and_terrain_ports_preserved=True)


@pytest.mark.parametrize("i",[0,1])
def test_legacy_actual_calendar_runs_A_but_no_instantaneous_substitution_for_B(i):
    c,z,m,target,A,B=month(i)
    unscoped=replace(c,parameters={k:v for k,v in c.parameters.items() if k!=CAL})
    after=run(unscoped,graph(A)).data.dataset
    assert after[V].attrs["temporal_semantics"]=="interval_mean" and after["time_bounds"].size==2
    if BASE:
        with pytest.raises(ValueError,match="observations|station|no.*epoch") as old:
            run(c,graph(A,B))
    else:
        # A raw measured daily file from a different amount is not eligible.
        alternate=m.copy(deep=True);alternate.unit="degC"
        with pytest.raises(ValueError,match="independently measured daily") as old:
            run(replace(c,parameters={**c.parameters,CAL:alternate}),graph(A,B))
    emit("C10_BEFORE_MONTH",rid="10-065",variant=i,baseline=BASE,actual_A_days=len(z.time),reason=str(old.value))


@pytest.mark.parametrize("i",[0,1])
def test_desktop_bilinear_measured_cressman_binds_distinct_roles_and_genuine_A_values(tmp_path,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset

    c,z,m,dst,A,B=scene("10-035",i)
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
        d=graph(("A",BIL,[ids["independent_source.nc"]],{}),B)
        entry=field_workflow_option({"graph":d},{"id":"c10-bilinear-to-measured-cressman","field_workflow_protocol":p})
        assert entry["resource_bindings"]=={stage:ids[stage+".nc"],"target_grid":ids["target_grid.nc"],
                                           "observations":ids["original_observed.nc"]}
        assert any(x["node"]=="B" and x["role"]=="observations" for x in entry["automatic_connections"])
        verify(scan,[entry]);assert entry["field_trial_passed"],entry["field_trials"]
        result=selected_result(scan,entry)
        report,=result["original_report"]
        assert report["output_read_back"] and [n["algorithm"] for n in report["executed_graph"]["nodes"]]==[BIL,CRESS]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as out:
            for key in ("lat","lon","time"):
                np.testing.assert_array_equal(out[key],dst[key])
            assert out[V].attrs.get("areal_support_status")
            saved.append(out[V].values.copy())
    a=float(abs(saved[0]-saved[1]).max());b=float(abs(saved[0]-saved[2]).max())
    assert min(a,b)>.3
    np.testing.assert_array_equal(saved[0],saved[3])
    emit("C10_DESKTOP",rid="10-035",variant=i,NC=True,A_only=a,B_only=b,separate_auto_resources=3,
         conditioned_graph=True,automatic_recommendation=False)


@pytest.mark.parametrize("bad",["deceptive_area","changed_unit","non_recovered_epoch","shared_station_identity","outside_sites"])
def test_new_exact_routes_do_not_open_bypasses_to_modelled_or_wrong_support(bad):
    rid={"deceptive_area":"10-045","changed_unit":"10-030","non_recovered_epoch":"10-070",
         "shared_station_identity":"10-055","outside_sites":"10-035"}[bad]
    c,z,m,dst,A,B=scene(rid,0)
    p={**c.parameters}
    if bad=="deceptive_area":
        z[V].attrs["areal_support_status"]="unverified_centre_estimate"
    if bad=="changed_unit":
        m.loc[:,"unit"]="degC"
    if bad=="non_recovered_epoch":
        m=m.assign(time=pd.Timestamp(z.time.values[0]))
        dst=dst.assign_coords(time=z.time.values[0]);dst.time.attrs["time_basis"]="UTC"
        p[RESULT_TARGET]=dst
    if bad=="shared_station_identity":
        m=m.copy(deep=True);m.attrs["source_id"]=c.sources[1].dataset.attrs["source_id"]
    if bad=="outside_sites":
        m=m.copy(deep=True);m.loc[3,"latitude"]=float(z.lat.max())+.5
    c=replace(c,sources=(EcoDataBundle(z),*c.sources[1:]),parameters={**p,RESOURCE:m})
    with pytest.raises((SchemaError,ValueError),match={
         "deceptive_area":"centre|support|area|areal","changed_unit":"one matching physical quantity",
         "non_recovered_epoch":"actual modeled filled cells","shared_station_identity":"disjoint actual",
         "outside_sites":"actual native coverage"}[bad]):
        run(c,graph(A,B))
