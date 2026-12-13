"""Exact Cycle 9 old/current causal controls for model drifts and independent pressure cohorts."""
from dataclasses import replace
from io import BytesIO
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.metpy_measured_residual import RESOURCE, RESULT_TARGET
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation008_station_routes import V, disk, original, independent as _independent

U="station.pykrige_universal"
G="station.pykrige_regression"
N="station.metpy_natural_neighbor"
M="station.metpy_barnes"
C="station.metpy_cressman"
P="raster_task.pchip"
O="raster_task.station.pykrige_ordinary"
Z="raster_task.nonnegative"
S="raster_task.spatial.nearest"
H="raster_task.spatial.xarray_cubic"
Q="spatial.regrid.nearest"
VRT="vertical.metpy"
PA="barnes_original_pressure_profiles"
PAIRS={"09-082":(S,U),"09-087":(Q,C),"09-092":(P,G),"10-005":(O,M),"10-010":(U,N),
       "10-015":(H,C),"10-025":(Z,C)}
BASE=os.getenv("BASELINE009")=="1"


def log(tag,**kw):print(tag+" "+json.dumps(kw))


def temp(t):
    return pd.Timestamp(t).isoformat()


def fixture(rid,i):
    a,b=PAIRS[rid]
    z=original(i)
    y,x=z.lat.values,z.lon.values;dy=y[1]-y[0];dx=x[1]-x[0];t=z.time.values
    mid=geometry(y[0]+dy*np.array([.21,1.08,2.37,3.43,4.62,5.74,6.82]),
                 x[0]+dx*np.array([.25,1.12,2.28,3.45,4.53,5.85,6.77]),f"legitimate first grid {i}")
    if a==Z:mid=geometry(y,x,f"legitimate same source constraint grid {i}")
    dst=geometry(y[0]+dy*np.array([1.74,3.32,4.50,5.43]),x[0]+dx*np.array([1.71,3.37,4.54,5.31]),
                 f"independent final reporting centres {i}",t)
    dst.attrs.update(source_role="target_geometry")
    measured=_independent(z,t,i)
    measured.value+=.4*np.sin(np.arange(len(measured))*.47)
    source_obs=None
    if a==U:
        nums=np.array([.07,1.03,2.81,5.84,6.98]);Y,X=np.meshgrid(nums,nums,indexing="ij")
        yval=y[0]+dy*(Y+.004*np.cos(X));xval=x[0]+dx*(X+.004*np.sin(Y))
        values=280+.34*Y+.67*X+.093*Y*X+.32*np.sin(.56*X+Y)
        source_obs=pd.DataFrame(dict(station_id=[f"real original A source {i} group {n}" for n in range(Y.size)],
           value=values.ravel(),time=pd.Timestamp(t),latitude=yval.ravel(),longitude=xval.ravel(),
           variable="air_temperature",unit="K",split="train",qc_flag="VALID"))
        source_obs.attrs.update(source_id=f"original A independent instrument deployment {i}",source_role="measured",
                    crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    if a==Z:
        label="surface_downwelling_shortwave_flux_in_air"
        z[V].attrs.update(units="W m-2",physical_definition="instantaneous downward shortwave flux",
                          physical_variable=label)
        Y,X=np.indices((8,8));z[V].values[:]=156+2.2*Y+3.8*X+.4*Y*X
        z[V].values[1,1]=-1.7
        measured.unit="W m-2";measured.variable=label
        measured.value=162+(measured.value-280)*3
    c=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
           observations=source_obs,
           model_constraints={"unit":z[V].attrs["units"],"nonnegative":a==Z},
           parameters={"observation_crs":"EPSG:4326","target_grid":mid,RESOURCE:measured,RESULT_TARGET:dst})
    arg=({"search_radius":65000,"minimum_neighbors":3} if b in {M,C} else {})
    A=("A",a,["source:0"],{})
    B=("B",b,["A"],arg)
    return c,z,measured,mid,dst,A,B


def move_a(c,z,A,i):
    if A[1]==U:
        obs=c.observations.copy(deep=True)
        obs.loc[7:15,"value"]+=1.71
        return replace(c,observations=obs)
    z2=z.copy(deep=True)
    z2[V].values[2:5,2:5]+=(8.2 if A[1]==Z else 1.87)
    return replace(c,sources=(EcoDataBundle(z2),))


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_exact_station_residual_or_drift_uses_live_A_and_separate_original_rows(rid,i):
    c,z,meas,mid,dst,A,B=fixture(rid,i)
    d=graph(A,B)
    r=run(c,d);o=disk(r.data.dataset)
    report=backend_report(r,B[1])
    assert report["parent_numeric_values_used"] and report["verified_independent_measured_residual_parent"]==A[1]
    assert report["training_count"]==len(meas) and not report["point_measurements_created"]
    assert o[V].attrs["source_role"]=="model_estimate" and o[V].attrs["areal_support_status"]
    for axis in ("lat","lon","time"):np.testing.assert_array_equal(o[axis],dst[axis])
    if B[1] in {U,G}:
        assert report["independent_measured_covariate_fit"] and report["auxiliary_used"]
        assert "live_native_modeled_covariate" in o
    else:
        np.testing.assert_allclose(o[V],o.metpy_live_background+o.metpy_measured_residual,atol=1e-9,rtol=0)
    moved_a=run(move_a(c,z,A,i),d).data.dataset
    m=meas.copy(deep=True);m.loc[4:10,"value"]+=.91
    moved_b=run(replace(c,parameters={**c.parameters,RESOURCE:m}),d).data.dataset
    da=float(abs(o[V]-moved_a[V]).max());db=float(abs(o[V]-moved_b[V]).max())
    assert min(da,db)>.04,(rid,da,db)
    log("C9_STATIONS",rid=rid,variant=i,A_only=da,B_only=db,NC=True,unit=o[V].attrs["units"],
        clock=temp(o.time.values),actual_B=B[1],actual_A=A[1],role=report["parent_input_role"])


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("fault",["held","wrong_clock","detached"])
def test_station_never_promotes_held_wrong_clock_or_detached(rid,fault):
    c,z,meas,mid,dst,A,B=fixture(rid,0)
    m=meas.copy(deep=True)
    if fault=="held":m.loc[2,"split"]="holdout"
    if fault=="wrong_clock":m.time+=pd.Timedelta(minutes=11)
    if fault=="detached":
        driftless=replace(c,parameters={k:v for k,v in c.parameters.items() if k not in {RESOURCE,RESULT_TARGET}})
        prior=run(driftless,graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(disk(prior)),));d=graph(("B",B[1],["source:0"],B[3]))
    else:d=graph(A,B)
    with pytest.raises(ValueError,match={"held":"protected station|development station",
              "wrong_clock":"B's true UTC|exact UTC|same actual UTC",
              "detached":"supported actual live background"}[fault]):
        run(replace(c,parameters={**c.parameters,RESOURCE:m}),d)


def test_conventional_regression_does_not_consume_later_natural_neighbor_resources():
    from test_remediation001_measured_and_vertical_routing import case
    c,_,_,measured,_,A,B=case(G)
    original=run(c,graph(A)).data.dataset
    later=measured.copy(deep=True)
    later["time"]+=pd.Timedelta(minutes=17)
    later["value"]+=8.
    edited=replace(c,parameters={**c.parameters,RESOURCE:later})
    xr.testing.assert_identical(original,run(edited,graph(A)).data.dataset)
    with pytest.raises(ValueError,match="must match"):
        run(edited,graph(A,B))


def isobaric(i):
    s=original(i)
    pa=np.array([74000.,82500.,90000.,97000.])+i*100
    y,x=np.indices(s[V].shape)
    data=np.stack([s[V].values+3.7*k+.05*k*y for k in range(len(pa))])
    old=s.drop_vars(V).assign_coords(pressure=("pressure",pa,dict(standard_name="air_pressure",units="Pa")))
    old[V]=(("pressure","lat","lon"),data,s[V].attrs)
    parts=[]
    for k,h in enumerate(pa):
        q=_independent(s,s.time.values,i)
        q["pressure"]=h/100
        q["pressure_unit"]="hPa"
        q.value+=k*3.4+.14*k*np.sin(np.arange(len(q))+.37)
        q.longitude+=.0006*k
        parts.append(q)
    obs=pd.concat(parts,ignore_index=True)
    obs.attrs.update(parts[0].attrs,vertical_sampling="measured_isobaric_sample",
             source_id=f"separate same-UTC isobaric observing network {i}")
    mid=geometry(np.linspace(s.lat.values[2],s.lat.values[4],4),np.linspace(s.lon.values[2],s.lon.values[4],4),
                 f"independent permit for reporting pressure centre grid {i}")
    mid.attrs["source_role"]="target_geometry"
    wanted=[781.+i,866.+i,943.+i]
    c=AlgorithmContext((EcoDataBundle(old),),V,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
              model_constraints={"unit":"K"},parameters={"target_grid":mid,PA:obs})
    A=("A",M,["source:0"],{"search_radius":60000,"minimum_neighbors":3})
    B=("B",VRT,["A"],{"vertical_coordinate":"pressure","target_levels":wanted,
                    "target_vertical_unit":"hPa","log_vertical":True})
    return c,old,obs,mid,A,B


@pytest.mark.parametrize("i",[0,1])
def test_actual_barnes_same_utc_measured_levels_then_vertical_metpy(i):
    c,original,obs,mid,A,B=isobaric(i)
    fit=run(c,graph(A,B));out=disk(fit.data.dataset)
    assert out[V].dims==("pressure","lat","lon") and out.pressure.attrs["units"]=="hPa"
    np.testing.assert_array_equal(out.pressure,B[3]["target_levels"])
    np.testing.assert_array_equal(out.time,original.time)
    assert out[V].attrs["areal_support_status"] and out[V].attrs["source_role"]=="model_estimate"
    exact=[]
    for index,pa in enumerate(original.pressure.values):
        sub=obs.loc[obs.pressure==pa/100].copy().drop(columns=["pressure","pressure_unit"])
        p={k:v for k,v in c.parameters.items() if k!=PA};p["observation_crs"]="EPSG:4326"
        frame=replace(c,sources=(EcoDataBundle(original.isel(pressure=index,drop=True)),),observations=sub,parameters=p)
        exact.append(run(frame,graph(A)).data.dataset[V].values)
    actual=np.stack(exact)
    assert max(np.abs(actual[0]-actual[1]).ravel())>3
    target=np.log(out.pressure.values); native=np.log(original.pressure.values/100.)
    expect=np.stack([np.interp(target,native,actual[:,y,x]) for y,x in np.ndindex(actual.shape[1:])],axis=1).reshape(out[V].shape)
    np.testing.assert_allclose(out[V],expect,atol=1e-10,rtol=0)
    more=obs.copy(deep=True);more.loc[(more.pressure==original.pressure.values[1]/100)&more.index.to_series().mod(16).between(2,10),"value"]+=1.61
    moved=run(replace(c,parameters={**c.parameters,PA:more}),graph(A,B)).data.dataset
    diff=float(abs(moved[V]-out[V]).max())
    np.testing.assert_array_equal(moved[V].values[-1],out[V].values[-1])
    revised=[790.+i,*B[3]["target_levels"][1:]]
    downstream=run(c,graph(A,(*B[:3],{**B[3],"target_levels":revised}))).data.dataset
    db=float(abs(downstream[V].values[0]-out[V].values[0]).max())
    assert diff>.12 and db>.12
    log("C9_STATIONS",rid="10-002",variant=i,A_only=diff,B_only=db,NC=True,unit="K",
        actual_A=A[1],actual_B=B[1],pressure_values=out.pressure.values.tolist(),pressure_unit="hPa",actual_fits=len(actual),
        actual_Pa_origins=original.pressure.values.tolist(),clock=temp(out.time.values))


@pytest.mark.parametrize("bad",["missing_level","meter","wrong_clock","held","surface"])
def test_barnes_will_not_invent_pressure_or_let_held_stations_into_fit(bad):
    c,d,obs,mid,A,B=isobaric(0)
    if bad=="missing_level":obs=obs.loc[obs.pressure!=obs.pressure.iloc[0]].copy()
    if bad=="meter":obs["pressure_unit"]="m"
    if bad=="wrong_clock":obs["time"]+=pd.Timedelta(minutes=11)
    if bad=="held":obs.loc[8,"split"]="holdout"
    if bad=="surface":d=d.isel(pressure=0,drop=True)
    with pytest.raises(ValueError,match={"missing_level":"match a genuine native pressure","meter":"not a metre",
         "wrong_clock":"actual UTC","held":"held measurement","surface":"not a surface network"}[bad]):
        run(replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,PA:obs}),graph(A,B))


@pytest.mark.parametrize("reuse",["raw_id","station_id","real_location","held_upstream"])
def test_two_stage_real_station_cohorts_must_be_disjoint(reuse):
    c,z,obs,g,dst,A,B=fixture("10-010",0)
    bad=obs.copy(deep=True)
    upstream=c.observations.copy(deep=True)
    if reuse=="raw_id":bad.attrs["source_id"]=upstream.attrs["source_id"]
    if reuse=="station_id":bad.loc[0,"station_id"]=upstream.loc[0,"station_id"]
    if reuse=="real_location":bad.loc[0,["latitude","longitude"]]=upstream.loc[6,["latitude","longitude"]].values
    if reuse=="held_upstream":upstream.loc[0,"split"]="holdout"
    c=replace(c,observations=upstream,parameters={**c.parameters,RESOURCE:bad})
    with pytest.raises(ValueError,match="disjoint|protected station"):
        run(c,graph(A,B))


@pytest.mark.parametrize("i",[0,1])
def test_complete_station_hour_median_remains_one_location_and_cannot_supply_a_spatial_training_network(i):
    from ecodata.algorithms.station_series import station_target_from_dataset
    from test_remediation50_cycle007_series import hourfixture,T
    from test_remediation50_cycle003_series import read_artifact

    c,x,h,_,_=hourfixture("07-085",bool(i),fully_covered=True)
    def instantaneous(d):
        d=d.drop_vars("time_bounds")
        d.time.attrs.pop("bounds",None)
        d[T].attrs.update(temporal_semantics="instantaneous",physical_definition="native hourly timestamp screen air temperature")
        return d
    x,h=map(instantaneous,(x,h))
    c=replace(c,sources=(EcoDataBundle(x),),parameters={**c.parameters,"verified_station_target":station_target_from_dataset(h,T),
                                                       "prior_resources":{"training_reference":h}})
    A=("A","baseline.temporal_hour_median",["source:0"],{})
    a=run(c,graph(A)).data.dataset
    assert a[T].dims==("time",) and np.isfinite(a[T]).all()
    mask=x[T].isnull()
    assert int(mask.sum())==7
    h2=h.copy(deep=True);h2[T].values+=1.13
    modified=run(replace(c,parameters={**c.parameters,"prior_resources":{"training_reference":h2}}),graph(A)).data.dataset
    np.testing.assert_allclose((modified[T]-a[T]).values[mask],1.13,atol=1e-10,rtol=0)
    snap=a.time.values[np.flatnonzero(mask)[0]]
    z=original(i).assign_coords(time=snap)
    z.time.attrs["time_basis"]="UTC"
    z=z.assign_coords(lat=z.lat-z.lat.mean()+x.lat,lon=z.lon-z.lon.mean()+x.lon)
    m=_independent(z,snap,i)
    g=geometry(z.lat.values[2:6],z.lon.values[2:6],f"separate verified B target {i}",snap)
    d=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(g.lat.values),tuple(g.lon.values),observations=m,
                 parameters={"observation_crs":"EPSG:4326","target_grid":g})
    B=("B",N,["source:0"],{})
    b=disk(run(d,graph(B)).data.dataset)
    assert np.isfinite(b[V]).all() and b[V].attrs["source_role"]=="model_estimate"
    mb=m.copy(deep=True);mb["value"]+=1.21
    diff=float(abs(run(replace(d,observations=mb),graph(B)).data.dataset[V]-b[V]).max())
    assert diff>1.19
    checked=read_artifact(a,T);np.testing.assert_array_equal(checked[T],a[T])
    errors=[]
    with pytest.raises(ValueError,match="rectilinear|geometry|lat|grid|coordinates") as denied:
        run(replace(c,observations=m,parameters={**c.parameters,"observation_crs":"EPSG:4326"}),
            graph(A,("B",N,["A"],{})))
    errors.append(str(denied.value))
    # Merely loading approved B geometry permits a fit (where it passes), but
    # the independent B numerical kernel has no A effect. This distinct-clock
    # point series must never be substituted for the original measured cohort.
    try:
        scoped=replace(c,observations=m,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
             parameters={**c.parameters,"observation_crs":"EPSG:4326","target_grid":g})
        external=run(scoped,graph(A,("B",N,["A"],{}))).data.dataset
        rs=run(replace(scoped,parameters={**scoped.parameters,"prior_resources":{"training_reference":h2}}),
               graph(A,("B",N,["A"],{}))).data.dataset
        np.testing.assert_array_equal(external[T],rs[T])
        errors.append("separate geometry-only path did not use hourly estimates")
    except ValueError as blocked:
        errors.append(str(blocked))
    log("C9_GUARD",rid="09-072",variant=i,NC=True,old_median_actual_single_station_recovered=int(mask.sum()),
        actual_A_history_change=1.13,independent_B_only=diff,geometry_only_not_counted=True,
        issue=errors,clock=temp(snap))


@pytest.mark.parametrize("i",[0,1])
def test_desktop_nearest_measured_cressman_binds_distinct_roles_and_genuine_A_values(tmp_path,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import make_field_workflow_protocol,field_workflow_option
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset

    c,z,m,mid,dst,A,B=fixture("09-087",i)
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
        d=graph(("A",Q,[ids["independent_source.nc"]],{}),B)
        entry=field_workflow_option({"graph":d},{"id":"c9-native-nearest-to-measured-cressman","field_workflow_protocol":p})
        assert entry["resource_bindings"]=={stage:ids[stage+".nc"],"target_grid":ids["target_grid.nc"],
                                           "observations":ids["original_observed.nc"]}
        assert any(x["node"]=="B" and x["role"]=="observations" for x in entry["automatic_connections"])
        verify(scan,[entry]);assert entry["field_trial_passed"],entry["field_trials"]
        result=selected_result(scan,entry)
        report,=result["original_report"]
        assert report["output_read_back"] and [n["algorithm"] for n in report["executed_graph"]["nodes"]]==[Q,C]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as out:
            for key in ("lat","lon","time"):
                np.testing.assert_array_equal(out[key],dst[key])
            assert out[V].attrs.get("areal_support_status")
            saved.append(out[V].values.copy())
    a=float(abs(saved[0]-saved[1]).max());b=float(abs(saved[0]-saved[2]).max())
    assert min(a,b)>.3
    np.testing.assert_array_equal(saved[0],saved[3])
    log("C9_DESKTOP",rid="09-087",variant=i,NC=True,A_only=a,B_only=b,separate_auto_resources=3,
         conditioned_graph=True,automatic_recommendation=False)


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_legacy_complete_geometry_route_does_not_make_independent_B_consume_A(rid,i):
    c,z,m,mid,dst,A,B=fixture(rid,i)
    # Actual older alternatives, with standard model-independent elevation for
    # Regression Kriging and a separately provided original B station table.
    target=mid if A[1] in {Z,U} else dst.drop_vars("time")
    q={"target_grid":target,"observation_crs":"EPSG:4326"}
    aux=()
    if B[1]==G:
        elev=geometry(z.lat,z.lon,"separate verified physical elevation model")
        jj,kk=np.indices(z[V].shape)
        elev["actual_elevation"]=(("lat","lon"),137+2.1*jj+7.2*kk+3.9*np.sin(jj-kk),
               dict(data_kind="continuous",units="m",physical_variable="altitude"))
        aux=(elev,)
    simple=replace(c,observations=m,parameters=q,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),auxiliaries=aux)
    more=m.copy(deep=True);more["value"]+=1.25
    if A[1]==U:
        # Legacy two-stage path has no port for both independently measured
        # cohorts in one registered A→B graph. Give B the actual complete live A
        # result as a geometry control; native B still ignores A's values.
        a0=replace(simple,observations=c.observations)
        a1=move_a(a0,z,A,i)
        p0=run(a0,graph(A)).data.dataset
        p1=run(a1,graph(A)).data.dataset
        raw_delta=float(abs(p0[V]-p1[V]).max())
        p=replace(simple,sources=(EcoDataBundle(p0),))
        qalt=replace(simple,sources=(EcoDataBundle(p1),))
        dag=graph(("B",B[1],["source:0"],B[3]))
    else:
        p,qalt=simple,move_a(simple,z,A,i)
        a0=run(p,graph(A)).data.dataset
        a1=run(qalt,graph(A)).data.dataset
        raw_delta=float(abs(a0[V]-a1[V]).max())
        dag=graph(A,B)
    verify=disk(run(p,dag).data.dataset)
    changed=run(qalt,dag).data.dataset
    bd=run(replace(p,observations=more),dag).data.dataset
    np.testing.assert_array_equal(changed[V],verify[V])
    db=float(abs(verify[V]-bd[V]).max())
    assert raw_delta>.1 and db>1.
    log("C9_BEFORE_GEOMETRY",rid=rid,variant=i,A_only=0.,A_changes_own_values=raw_delta,B_only=db,NC=True,
        separate_fit_control=A[1]==U)


@pytest.mark.parametrize("i",[0,1])
def test_original_multi_pressure_gap_and_candidate_detachment(i):
    c,raw,obs,g,A,B=isobaric(i)
    if BASE:
        # Raw full original pressure dataset is complete, as is the independent
        # station file. Old Barnes still has no per-pressure measured fitter.
        with pytest.raises(ValueError,match="observations|measured|pressure") as exc:
            run(c,graph(A,B))
        one=obs.loc[obs.pressure==obs.pressure.iloc[0]].drop(columns=["pressure","pressure_unit"])
        a=replace(c,sources=(EcoDataBundle(raw.isel(pressure=0,drop=True)),),observations=one,
                  parameters={"target_grid":g,"observation_crs":"EPSG:4326"})
        assert np.isfinite(run(a,graph(A)).data.dataset[V]).all()
    else:
        out=disk(run(c,graph(A,B)).data.dataset)
        with pytest.raises(SchemaError,match="not detached pressure grids") as exc:
            run(replace(c,sources=(EcoDataBundle(out),)),graph(("B",VRT,["source:0"],B[3])))
    log("C9_BEFORE_PROFILE",rid="10-002",variant=i,baseline=BASE,reason=str(exc.value))
