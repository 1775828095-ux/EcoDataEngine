"""C8 registered station paths with physically scoped reader/oracle evidence."""
from dataclasses import replace
import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation005_measured_natural_routes import scene as native_scene
from test_remediation007_original_measured_areas import (
    PAIRS as AREA_PAIRS, scene as area_scene, operators, move_only_a, configure,
)

V="field"
N="station.metpy_natural_neighbor"
R="raster_task.spatial.nearest"
M="spatial.median_filter"
C="spatial.conservative"


def disk(z):
    (_,payload),_=artifact(z,"C8-stations.nc",V)
    with xr.open_dataset(BytesIO(payload)) as fd:return fd.load()


def log(**kw):print("STATION50V8 "+json.dumps(kw))


@pytest.mark.parametrize("rid,b",[("08-096",R),("08-097",M)])
@pytest.mark.parametrize("i",[0,1])
def test_natural_nearest_and_median_use_actual_original_measured_estimate(rid,b,i):
    c,raw,measured,_,mid,g,A=native_scene(i)
    raw=raw.rename({c.variable:V});c=replace(c,variable=V,sources=(EcoDataBundle(raw),))
    c=replace(c,parameters={**c.parameters,"target_grid":g if b==R else mid},
              target_lat=tuple((g if b==R else mid).lat.values),target_lon=tuple((g if b==R else mid).lon.values))
    B=("B",b,["A"],{})
    actual=run(c,graph(A)).data
    expect=actual.dataset[V]
    y=run(c,graph(A,B));out=disk(y.data.dataset)
    if b==M:
        np.testing.assert_allclose(out[V],median_filter(expect.values,size=3,mode="reflect"),atol=1e-8,rtol=0)
    else:
        np.testing.assert_allclose(out[V],expect.reindex(lat=g.lat,lon=g.lon,method="nearest"),atol=1e-8,rtol=0)
    m2=measured.copy(deep=True);m2.loc[5:14,"value"]+=1.81
    p=run(replace(c,observations=m2),graph(A,B)).data.dataset
    d=float(abs(out[V]-p[V]).max())
    assert d>.35 and np.array_equal(out.time,raw.time)
    d0=float(abs(out[V].values-expect.values).max()) if b==M else len(g.lon)
    assert d0>0
    log(rid=rid,variant=i,A_only=d,NC=True,verified_utc=str(out.time.values),B_nontrivial=d0)


@pytest.mark.parametrize("i",[0,1])
def test_natural_is_only_a_soft_estimated_area_before_conservative(i,monkeypatch):
    monkeypatch.setitem(AREA_PAIRS,"09-033",(N,C))
    c,A,I,B,raw,fine,coarse,target=area_scene("09-033",i)
    d=graph(A,I,B)
    native=run(configure(c,fine),graph(A,I)).data.dataset
    y=run(c,d);z=disk(y.data.dataset)
    a=run(move_only_a(c,A),d).data.dataset
    m=coarse.copy(deep=True);m[V].values[1,1]+=.71
    b=run(replace(c,parameters={**c.parameters,"coarse_reference":m}),d).data.dataset
    np.testing.assert_allclose(operators(fine,target)@native[V].values.ravel(),z[V].values.ravel(),atol=1e-9,rtol=0)
    np.testing.assert_allclose(operators(fine,coarse)@native[V].values.ravel(),coarse[V].values.ravel(),atol=1e-8,rtol=0)
    da=float(abs(a[V]-z[V]).max());db=float(abs(b[V]-z[V]).max())
    assert min(da,db)>.05
    assert z[V].attrs["source_role"]=="model_estimate" and np.array_equal(z.time,raw.time)
    log(rid="09-033",variant=i,A_only=da,B_only=db,NC=True,existing_intermediate=I[1],verified_utc=str(z.time.values))


from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.metpy_measured_residual import (
    RESOURCE, RESULT_TARGET, ORDINARY_RESOURCE, ORDINARY_TARGET,
)
SELECT="bridge.select_time"
BILINEAR_ALIAS="spatial.regrid.bilinear"
BILINEAR="spatial.bilinear"
LINEAR="station.metpy_linear"
CRESSMAN="station.metpy_cressman"
FFILL="baseline.temporal_ffill"
ORDINARY="station.pykrige_ordinary"
RASTER="raster_task.station.metpy_linear"
PAIRS={RASTER:FFILL,ORDINARY:"baseline.temporal_linear"}
from ecodata.algorithms.raster_linear_baseline_successor import TARGETS
from test_remediation003_physical_centre_routes import bins

RESIDUAL={
    "09-047":(SELECT,LINEAR), "09-057":(FFILL,ORDINARY),
    "09-062":(BILINEAR_ALIAS,LINEAR), "09-067":(BILINEAR,CRESSMAN),
}


def original(i=0,*,hourly=False,area=False):
    y=29.2+.54*i+np.arange(8)*(.11+.023*i)
    x=111.7+.71*i+np.arange(8)*(.116+.011*i)
    t=np.datetime64("2025-08-07T04:15","ns")+np.timedelta64(i*27,"m")
    z=geometry(y,x,f"verified distinct physical model {i}",t)
    z.attrs.update(source_role="simulation",time_basis="UTC")
    j,k=np.indices((8,8))
    vals=280+.31*j+.17*k+.138*j*k+.22*np.sin(.6*j+1.1*k+i)
    if hourly:
        dates=t+np.arange(4)*np.timedelta64(1,"h")
        z=z.drop_vars("time").assign_coords(time=dates)
        axes=("time","lat","lon")
        vals=np.stack([vals+g*.44+(.11*g)*np.sin(j+k*.7) for g in range(len(dates))])
    else:
        axes=("lat","lon")
    z.time.attrs.update(time_basis="UTC",timezone="UTC")
    z[V]=(axes,vals,dict(units="K",physical_variable="air_temperature",physical_definition="screen air temperature in K",
        temporal_semantics="instantaneous",source_role="simulation",data_kind="continuous",spatial_semantics="cell_mean" if area else "grid_estimate"))
    if area:
        z=bins(z)
        z[V].attrs["cell_methods"]="area: mean"
    return z


def independent(z,epoch,i):
    grid=np.array([1.15,2.07,4.92,5.95])+i*.019
    yd,xd=np.meshgrid(grid,grid,indexing="ij")
    sy,sx=np.indices(yd.shape)
    xx=z.lon.values[0]+(xd+.017*np.sin(sy+sx))*(z.lon.values[1]-z.lon.values[0])
    yy=z.lat.values[0]+(yd+.014*np.cos(sy-sx))*(z.lat.values[1]-z.lat.values[0])
    value=281.4+.16*yd+.31*xd+.10*xd*yd+.231*np.sin(xd+yd*.37)+i*.184
    tab=pd.DataFrame(dict(station_id=[f"independent-c8-{i}-{n}" for n in range(xx.size)],
      value=value.ravel(),latitude=yy.ravel(),longitude=xx.ravel(),time=pd.Timestamp(epoch),
      variable="air_temperature",unit="K",split="train",qc_flag="VALID"))
    tab.attrs.update(source_id=f"C8 original same-time measured {i}",source_role="measured",
                     crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
    return tab


def gap_scene(rid,i):
    a,b=RESIDUAL[rid]
    z=original(i,hourly=a in {SELECT,FFILL},area=a==FFILL)
    epoch=z.time.values[1] if z.time.ndim else z.time.values
    if a==FFILL:
        z[V].values[1,3:5,3:5]=np.nan
    dy=z.lat.values[1]-z.lat.values[0];dx=z.lon.values[1]-z.lon.values[0]
    p=z.lat.values[0];q=z.lon.values[0]
    mid=geometry(p+dy*np.array([.32,1.12,2.31,3.49,4.52,5.91,6.77]),
                 q+dx*np.array([.28,1.13,2.17,3.48,4.57,5.93,6.72]),f"approved original mode centre resource {i}")
    target=geometry(p+dy*np.array([1.85,3.38,4.40,5.28]),q+dx*np.array([1.67,3.41,4.18,5.18]),
                    f"approved independent B surface target {i}",epoch)
    target.attrs.update(source_role="target_geometry")
    measured=independent(z,epoch,i)
    obsrole,trole=(ORDINARY_RESOURCE,ORDINARY_TARGET) if b==ORDINARY else (RESOURCE,RESULT_TARGET)
    p={"target_grid":mid,obsrole:measured,trole:target}
    c=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(mid.lat.values),tuple(mid.lon.values),
                       model_constraints={"unit":"K"},parameters=p)
    A=("A",a,["source:0"],{"timestamps":[pd.Timestamp(epoch).isoformat()]} if a==SELECT else {})
    B=("B",b,["A"],{"search_radius":54000,"minimum_neighbors":3} if b==CRESSMAN else {})
    return c,z,measured,target,obsrole,trole,A,B


@pytest.mark.parametrize("rid",RESIDUAL)
@pytest.mark.parametrize("i",[0,1])
def test_live_A_matrix_values_change_independent_station_residual(rid,i):
    c,z,meas,target,obsrole,trole,A,B=gap_scene(rid,i)
    d=graph(A,B)
    r=run(c,d);out=disk(r.data.dataset)
    report=backend_report(r,B[1])
    assert report["parent_numeric_values_used"] and report["verified_independent_measured_residual_parent"]==A[1]
    assert report["training_count"]==len(meas) and not report["test_used_for_fitting"]
    assert out[V].attrs["source_role"]=="model_estimate" and np.array_equal(out.time,target.time)
    dst="ordinary" if B[1]==ORDINARY else "metpy"
    np.testing.assert_allclose(out[V],out[dst+"_live_background"]+out[dst+"_measured_residual"],atol=1e-9,rtol=0)
    za=z.copy(deep=True)
    xs={0:slice(3,5),1:slice(3,6)}
    pos=xs[i]
    if z.time.ndim:
        za[V].values[0 if A[1]==FFILL else 1,pos,pos]+=1.77
    else:
        za[V].values[pos,pos]+=1.77
    aa=run(replace(c,sources=(EcoDataBundle(za),)),d).data.dataset
    mb=meas.copy(deep=True);mb.loc[4:9,"value"]+=.91
    bb=run(replace(c,parameters={**c.parameters,obsrole:mb}),d).data.dataset
    da=float(abs(out[V]-aa[V]).max());db=float(abs(out[V]-bb[V]).max())
    assert min(da,db)>.12
    if A[1]==FFILL:
        q=run(c,graph(A)).data.dataset
        mask=q[q[V].attrs["recovery_mask"]].sel(time=target.time)
        assert int(mask.sum())==4
        np.testing.assert_array_equal(q[V].values[1,3:5,3:5],z[V].values[0,3:5,3:5])
        assert out.attrs["actual_original_model_cells_forward_filled_at_b_utc"]==4
        assert "ordinary_residual_variance" in out and "not total" in out.ordinary_residual_variance.attrs["variance_scope"]
    log(rid=rid,variant=i,A_only=da,B_only=db,NC=True,verified_utc=str(out.time.values),backend=report["backend"])


@pytest.mark.parametrize("rid",RESIDUAL)
@pytest.mark.parametrize("bad",["utc","unit","held","same_origin","detached"])
def test_wrong_cohort_does_not_feed_stations(rid,bad):
    c,z,m,t,obsrole,trole,A,B=gap_scene(rid,0)
    p={**c.parameters}
    m=m.copy(deep=True)
    if bad=="unit":m.unit="degC"
    if bad=="utc":m.time+=pd.Timedelta(hours=1 if A[1]==FFILL else 0,minutes=0 if A[1]==FFILL else 7)
    if bad=="held":m.loc[3,"split"]="acceptance"
    if bad=="same_origin":m.attrs["source_id"]=z.attrs["source_id"]
    p[obsrole]=m
    if bad=="detached":
        prev=run(c,graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(disk(prev)),));d=graph(("B",B[1],["source:0"],B[3]))
    else:
        d=graph(A,B)
    with pytest.raises(ValueError,match={
        "utc":"B's true UTC|one actual matching|actual modeled filled cells",
        "unit":"one matching physical quantity",
        "held":"excludes protected stations|unique development stations",
        "same_origin":"independent from all A originals",
        "detached":"supported actual live background",
    }[bad]):
        run(replace(c,parameters=p),d)


TEMP={"09-043":RASTER,"09-048":ORDINARY}


def hourly(rid,i):
    a=TEMP[rid];b=PAIRS[a]
    z=original(i,hourly=True)
    epoch=z.time.values[0];dy=z.lat.values[1]-z.lat.values[0];dx=z.lon.values[1]-z.lon.values[0]
    target=geometry(z.lat.values[0]+dy*np.array([2.58,3.51,4.49]),
                    z.lon.values[0]+dx*np.array([2.31,3.41,4.63]),f"C8 actual separate bounded hourly grid {i}")
    target.attrs.update(source_role="target_geometry")
    args={}
    obs=None
    if a==ORDINARY:
        pieces=[]
        for n,t in enumerate(z.time.values):
            o=independent(z,t,i)
            o.value+=n*.27+.084*n*np.sin(np.arange(len(o)))
            pieces.append(o)
        obs=pd.concat(pieces,ignore_index=True);obs.attrs.update(pieces[0].attrs)
        args={"observation_crs":"EPSG:4326","variogram_model":"linear"}
    query=[str(epoch+np.timedelta64(int(m),"m")) for m in (12,40,65,110,143,179)]
    c=AlgorithmContext((EcoDataBundle(z),),V,"continuous",tuple(target.lat.values),tuple(target.lon.values),
                       observations=obs,model_constraints={"unit":"K"},
                       parameters={"target_grid":target,TARGETS:query,**args})
    A=("A",a,["source:0"],{})
    B=("B",b,["A"],{})
    return c,z,obs,target,A,B


@pytest.mark.parametrize("rid",TEMP)
@pytest.mark.parametrize("i",[0,1])
def test_real_hourly_A_then_actual_distinct_temporal_B(rid,i):
    c,z,obs,target,A,B=hourly(rid,i)
    r=run(c,graph(A,B));out=disk(r.data.dataset)
    coords=pd.DatetimeIndex(out.time.values)
    dates=pd.DatetimeIndex(z.time.values)
    frames=[]
    for j,t in enumerate(dates):
        o=None if obs is None else obs.loc[obs.time.eq(t)].copy()
        cl=replace(c,sources=(EcoDataBundle(z.isel(time=j)),),observations=o,
                  parameters={k:v for k,v in c.parameters.items() if k!=TARGETS})
        actual=run(cl,graph(A)).data.dataset
        frames.append(actual[V].values)
    v=np.stack(frames)
    np.testing.assert_array_equal(out.original_spatial_fit_utc,z.time)
    if B[1]==FFILL:
        pos=dates.searchsorted(coords,side="right")-1
        np.testing.assert_allclose(out[V],v[pos],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(out.baseline_ffill_anchor_time,dates.values[pos])
        perturb=z.copy(deep=True);perturb[V].values[1,2:6,2:6]+=1.87
        ca=replace(c,sources=(EcoDataBundle(perturb),))
        affected=pos==1
    else:
        right=dates.searchsorted(coords,side="left");left=right-1
        w=np.asarray((coords-dates.take(left))/(dates.take(right)-dates.take(left)))
        np.testing.assert_allclose(out[V],(1-w)[:,None,None]*v[left]+w[:,None,None]*v[right],atol=1e-9,rtol=0)
        np.testing.assert_array_equal(out.baseline_linear_right_utc_anchor,dates.values[right])
        o=obs.copy(deep=True);sel=(o.time.eq(dates[1]) & o.index.to_series().mod(16).between(3,10))
        o.loc[sel,"value"]+=1.8
        ca=replace(c,observations=o)
        affected=(left==1)|(right==1)
    different=run(ca,graph(A,B)).data.dataset
    da=float(abs(out[V]-different[V]).max());assert da>.27
    np.testing.assert_array_equal(out[V].values[~affected],different[V].values[~affected])
    assert out.attrs["temporal_successor_producer"]==A[1] and out[V].attrs["source_role"]=="model_estimate"
    assert out[V].attrs["areal_support_status"] and out[V].attrs["spatial_semantics"]=="grid_estimate"
    # Changing only the B query (not A's fit data or any geometry) must select
    # the expected different UTC donors or interpolation weights. Exercise the
    # public B-node clock parameters rather than only the context option.
    revised=list(c.parameters[TARGETS]);revised[1]=str(dates[1]+pd.Timedelta(minutes=2))
    changed_B=run(replace(c,parameters={k:x for k,x in c.parameters.items() if k!=TARGETS}),
        graph(A,(*B[:3],{TARGETS:revised}))).data.dataset
    if B[1]==FFILL:
        np.testing.assert_allclose(changed_B[V].values[1],v[1],atol=1e-9,rtol=0)
    else:
        np.testing.assert_allclose(changed_B[V].values[1],v[1]*(58/60)+v[2]*(2/60),atol=1e-9,rtol=0)
    db=float(abs(changed_B[V].values[1]-out[V].values[1]).max())
    assert db>.02
    np.testing.assert_array_equal(np.delete(changed_B[V].values,1,axis=0),np.delete(out[V].values,1,axis=0))
    log(rid=rid,variant=i,A_only=da,B_query_only=db,NC=True,actual_A_fits=len(v),actual_output_timestamps=len(coords),B_kind=B[1])


@pytest.mark.parametrize("rid",TEMP)
@pytest.mark.parametrize("fault",["single","nonhour","out_of_range","held","profile"])
def test_hourly_A_does_not_fake_station_or_clock_support(rid,fault):
    c,z,obs,t,A,B=hourly(rid,0)
    p={**c.parameters};d=graph(A,B)
    if fault=="single":z=z.isel(time=[0])
    if fault=="nonhour":z=z.assign_coords(time=z.time.values+np.array([0,0,10,0])*np.timedelta64(1,"m"));z.time.attrs["time_basis"]="UTC"
    if fault=="out_of_range":p[TARGETS]=[str(z.time.values[-1]+np.timedelta64(32,"m"))]
    if fault=="held":
        if obs is None:z.attrs["split"]="holdout"
        else:obs=obs.copy(deep=True);obs.loc[3,"split"]="holdout"
    if fault=="profile":
        z=z.expand_dims(level=[800,950]);z.level.attrs.update(units="hPa",standard_name="air_pressure")
    with pytest.raises(ValueError,match="real finite hourly|model.*UTC|needs actual|requires|supported UTC|bracketed|unique development|protected stations"):
        run(replace(c,sources=(EcoDataBundle(z),),observations=obs,parameters=p),d)


@pytest.mark.parametrize("i",[0,1])
def test_desktop_natural_to_nearest_auto_binds_distinct_two_geometries_and_measured_cohort(tmp_path,i):
    from ecodata.desktop.field_workflows import selected_result,verify
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.io.structures import table_dataset

    c,raw,measured,_,mid,g,A=native_scene(i)
    raw=raw.rename({c.variable:V})
    raw.attrs["source_role"]="simulation";raw[V].attrs["source_role"]="simulation"
    for axis in ("lat","lon"):
        vals=raw[axis].values;step=vals[-1]-vals[-2]
        raw=raw.reindex({axis:np.r_[vals,vals[-1]+step,vals[-1]+2*step]},method="nearest")
    stage="centre_intermediate_target_grid"
    impacts=[]
    for k,shift,inert in (("baseline",0.,0.),("measured-only",1.68,0.),("geometry-numbers-only",0.,13.4)):
        folder=tmp_path/k;folder.mkdir()
        model=raw.copy(deep=True);model[V].values+=inert
        model.to_netcdf(folder/"original.nc")
        for role,obj in ((stage,mid),("target_grid",g)):
            item=obj.copy(deep=True).assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=V,split="development")
            item["geometry_carrier"]=(("lat","lon"),np.full((obj.lat.size,obj.lon.size),1.+inert),dict(units="1"))
            item.to_netcdf(folder/(role+".nc"))
        o=measured.copy(deep=True);o.loc[7:14,"value"]+=shift
        m=o.assign(time=o.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        table=table_dataset(m,crs="EPSG:4326").assign_attrs({**o.attrs,
                 "ecodata_resource_role":"observations","ecodata_resource_provenance":"measured",
                 "ecodata_resource_for":raw.attrs["source_id"],"ecodata_resource_variable":V,"split":"development"})
        table.to_netcdf(folder/"observed.nc")
        scan,_=Scanner().scan(folder)
        ids={};profile={}
        for j,row in enumerate(scan["rows"],1):
            name={"original.nc":V,"observed.nc":"value"}.get(row["name"],"geometry_carrier")
            for f,meta in enumerate(row["fields"],1):
                if meta["name"]==name:
                    label=f"D{j}.F{f}"
                    ids[row["name"]]=label;profile[label]={"variable_name":name}
        spec=make_field_workflow_protocol(scan,{"fields":[ids["original.nc"]]},{"target_unit":"K"},profile)
        include_training_resources(scan,spec,profile)
        d=graph(("A",N,[ids["original.nc"]],{}),("B",R,["A"],{}))
        opt=field_workflow_option({"graph":d},{"id":"c8-natural-measured-raster-nearest","field_workflow_protocol":spec})
        assert opt["resource_bindings"]=={stage:ids[stage+".nc"],"target_grid":ids["target_grid.nc"],
             "observations":ids["observed.nc"]}
        verify(scan,[opt]);assert opt["field_trial_passed"],opt["field_trials"]
        result=selected_result(scan,opt);rec,=result["original_report"]
        assert rec["output_read_back"] and [x["algorithm"] for x in rec["executed_graph"]["nodes"]]==[N,R]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as d:
            assert d[V].attrs.get("areal_support_status") and d[V].attrs["source_role"]=="model_estimate"
            for axis in ("lat","lon","time"):np.testing.assert_array_equal(d[axis],g[axis])
            impacts.append(d[V].values.copy())
    np.testing.assert_array_equal(impacts[0],impacts[2])
    da=float(abs(impacts[0]-impacts[1]).max());assert da>.5
    print("STATIONC8DESKTOP "+json.dumps(dict(rid="08-096",variant=i,A_only=da,verified_resources=3,
           latest_graph_was_given=True,automatic_recommendation=False,NC=True)))


@pytest.mark.parametrize("rid",["09-047","09-062","09-067"])
@pytest.mark.parametrize("i",[0,1])
def test_legacy_geometry_only_never_claims_A_values(rid,i):
    c,z,meas,target,obsrole,trole,A,B=gap_scene(rid,i)
    # Same complete physical resources, but classic station interpolation is
    # deliberately geometry-only: it reads the supplied measured table, not A.
    p={"observation_crs":"EPSG:4326","target_grid":target}
    cl=replace(c,observations=meas,parameters=p,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values))
    a=run(cl,graph(A)).data.dataset
    y=run(cl,graph(A,B));zz=disk(y.data.dataset)
    src=z.copy(deep=True);src[V].values+=3.4
    a2=run(replace(cl,sources=(EcoDataBundle(src),)),graph(A)).data.dataset
    o2=run(replace(cl,sources=(EcoDataBundle(src),)),graph(A,B)).data.dataset
    np.testing.assert_allclose(a2[V].values-a[V].values,3.4,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(zz[V].values,o2[V].values)
    assert np.isfinite(zz[V]).all() and not backend_report(y,B[1])["parent_numeric_values_used"]
    b=meas.copy(deep=True);b.value+=1.08
    out=run(replace(cl,observations=b),graph(A,B)).data.dataset
    d=float(abs(out[V]-zz[V]).max());assert d>1
    print("C8_BEFORE_GEOMETRY "+json.dumps(dict(rid=rid,variant=i,A_only=0.,B_only=d,NC=True)))


@pytest.mark.parametrize("i",[0,1])
def test_direct_natural_point_predictions_are_not_physical_areas(i,monkeypatch):
    monkeypatch.setitem(AREA_PAIRS,"09-033",(N,C))
    c,A,_,B,raw,fine,_,g=area_scene("09-033",i)
    p={k:v for k,v in configure(c,fine,scoped=False).parameters.items() if k!="coarse_reference"}
    cc=replace(c,parameters={**p,"target_grid":g,"station_interpolation_target_grid":
        geometry(fine.lat,fine.lon,"same actual MetPy point prediction geometry")})
    actual=run(cc,graph(A)).data.dataset
    assert np.isfinite(actual[V]).all() and actual[V].attrs["spatial_semantics"]=="point_estimate"
    with pytest.raises(ValueError,match="centre|Conservative regridding|cell_mean"):
        run(cc,graph(A,("B",C,["A"],{})))
    exported=disk(actual);exported[V].attrs.update(spatial_semantics="cell_mean",cell_methods="area: mean")
    with pytest.raises(ValueError,match="centre|areal|provenance"):
        run(replace(cc,sources=(EcoDataBundle(exported),)),graph(("B",C,["source:0"],{})))


@pytest.mark.parametrize("rid",["09-043","09-048","09-057"])
@pytest.mark.parametrize("i",[0,1])
def test_complete_baseline_blocker_or_current_unsupported_separate_query(rid,i):
    import os

    before=os.getenv("BASELINE008")=="1"
    if rid=="09-057":
        c,z,obs,target,orole,trole,A,B=gap_scene(rid,i)
        if before:
            cl=replace(c,parameters={"target_grid":target,"observation_crs":"EPSG:4326"},
                       target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),observations=obs)
            y=run(cl,graph(A,B));first=disk(y.data.dataset)
            other=z.copy(deep=True);other[V].values[0,3:5,3:5]+=1.62
            p2=replace(cl,sources=(EcoDataBundle(other),))
            x1=run(cl,graph(A)).data.dataset;x2=run(p2,graph(A)).data.dataset
            assert float(abs(x2[V].isel(time=1)-x1[V].isel(time=1)).max())>1.6
            out=run(p2,graph(A,B)).data.dataset
            np.testing.assert_array_equal(first[V],out[V])
            assert np.isfinite(first[V]).all()
            b=obs.copy(deep=True);b.value+=.96
            out=run(replace(cl,observations=b),graph(A,B)).data.dataset
            control=float(abs(out[V]-first[V]).max());assert control>.9
            print("C8_BEFORE_GEOMETRY "+json.dumps(dict(rid=rid,variant=i,A_only=0.,B_only=control,NC=True)))
            return
        else:
            obs=obs.assign(time=obs.time+pd.Timedelta(hours=2))
            with pytest.raises(ValueError,match="actual modeled filled cells") as err:
                run(replace(c,parameters={**c.parameters,orole:obs}),graph(A,B))
    else:
        c,z,obs,target,A,B=hourly(rid,i)
        if before:
            with pytest.raises(ValueError,match="Explicit single labelled raster time|Select a single observation time") as err:
                run(c,graph(A,B))
            # A's exact implementation was callable at every actual hour.
            for j in range(len(z.time)):
                when=pd.Timestamp(z.time.values[j])
                d=replace(c,sources=(EcoDataBundle(z.isel(time=j)),),
                          observations=None if obs is None else obs.loc[obs.time.eq(when)].copy(),
                          parameters={k:v for k,v in c.parameters.items() if k!=TARGETS})
                assert np.isfinite(run(d,graph(A)).data.dataset[V]).all()
        else:
            fit=run(c,graph(A,B)).data.dataset
            cleaned=disk(fit)
            detached=replace(c,sources=(EcoDataBundle(cleaned),),parameters={**c.parameters,TARGETS:c.parameters[TARGETS]})
            with pytest.raises(ValueError,match="requires its actual verified") as err:
                run(detached,graph(("B",B[1],["source:0"],{})))
    print("C8_BEFORE_OR_NEGATIVE "+json.dumps(dict(rid=rid,variant=i,baseline=before,reason=str(err.value))))
