"""Exact C7 endpoint evidence, with and without a verified independent original area anchor."""
from dataclasses import replace
from io import BytesIO
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from ecodata.desktop.pair_processing import artifact
from ecodata.io.structures import table_dataset
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import geometry
from test_remediation003_physical_centre_routes import bins

P="bridge.points_to_grid"
R="fusion.residual"
N="station.metpy_natural_neighbor"
E="fusion.kriging_edk"
O="raster_task.station.pykrige_ordinary"
C="raster_task.coarse_consistency"
S1="spatial.conservative"
S2="spatial.regrid.conservative"
F="measured_area_prior_fine_grid"
V="field"
EST="estimated_cell_mean_constrained_to_verified_coarse_area"
PAIRS={"07-047":(P,S1),"07-056":(P,S2),"07-089":(R,S2),"07-092":(N,C),
       "08-022":(E,S2),"08-049":(E,S1),"08-053":(O,C)}
BASE=bool(os.getenv("BASELINE007"))


def log(kind,**data):print(kind+" "+json.dumps(data))


def scene(rid,i=0):
    a,b=PAIRS[rid]
    t=np.datetime64("2025-07-06T10:00:00","ns")+np.timedelta64(37*i,"m")
    ay=30.2+i*12.4+np.arange(8)*(.12+i*.019)
    ax=113.6-i*4.7+np.arange(8)*(.115+i*.024)
    y,x=ay[1:-1],ax[1:-1]
    fine=bins(geometry(y,x,"approved independent fine geometry "+str(i)))
    coarse_grid=bins(geometry(y.reshape(3,2).mean(1),x.reshape(3,2).mean(1),
                 "independent surveyed coarse measurements "+str(i),t))
    goal=bins(geometry(y.reshape(2,3).mean(1),x.reshape(2,3).mean(1),
                    "independent conservative reporting edges "+str(i)))
    temperature=a!=P
    unit="K" if temperature else "W m-2"
    var="air_temperature" if temperature else "surface_downwelling_shortwave_flux_in_air"
    definition="Instantaneous screen height air temperature" if temperature else "Instantaneous downwelling shortwave radiative flux density"
    m=dict(units=unit,physical_variable=var,physical_definition=definition,temporal_semantics="instantaneous",
           time_basis="UTC",data_kind="continuous")
    off=281. if temperature else 190.
    scale=1. if temperature else 4.
    j,k=np.indices((3,3))
    coarse_grid.attrs.update(time_basis="UTC",source_role="measured")
    coarse_grid[V]=(("lat","lon"),off+scale*(.77*j+1.10*k+.087*j*k+1.1+.16*i),
                    {**m,"source_role":"measured","spatial_semantics":"cell_mean","cell_methods":"area: mean"})
    yl,xl=(y,x) if a==R else (ay,ax)
    h,w=np.meshgrid(yl,xl,indexing="ij")
    Y,X=(h-ay[0])/(ay[1]-ay[0]),(w-ax[0])/(ax[1]-ax[0])
    profile=lambda z,w: off+scale*(.43*z+.68*w+.081*z*w+.255*np.sin(z*.73+w*.19)+.071*w*w+.24*i)
    raw=geometry(yl,xl,"original native model "+str(i),t)
    raw.attrs.update(source_role="simulation",time_basis="UTC")
    raw[V]=(("lat","lon"),profile(Y,X),
         {**m,"spatial_semantics":"cell_mean" if a==R else "grid_estimate","source_role":"simulation"})
    if a==R:
        raw=bins(raw)
        raw[V].attrs.update(cell_methods="area: mean")
    origin=[EcoDataBundle(raw)]
    ob=None
    p={"observation_crs":"EPSG:4326"}
    if a in {N,E,R,P}:
        if a==R:
            obs_y=np.array([y[0],y[1],y[3],y[-1]])
            obs_x=np.array([x[0],x[1],x[4],x[-1]])
        else:
            obs_y=np.linspace(ay[0]+.010,ay[-1]-.007,5 if a in {N,P} else 4)
            obs_x=np.linspace(ax[0]+.009,ax[-1]-.012,5 if a in {N,P} else 4)
        L,G=np.meshgrid(obs_y,obs_x,indexing="ij")
        j,k=np.indices(L.shape)
        z,w=(L-ay[0])/(ay[1]-ay[0]),(G-ax[0])/(ax[1]-ax[0])
        ms=profile(z,w)+scale*(.55+.241*np.sin(.71*j-.83*k)+.093*j)
        ob=pd.DataFrame(dict(latitude=L.ravel(),longitude=G.ravel(),unit=unit,station_id=[
             f"original-independent-c7-measured-site-{i}-{a}-{n}" for n in range(ms.size)],
             qc_flag="VALID",variable=var,value=ms.ravel(),source_role="measured",split="train",
             time=pd.Timestamp(t).isoformat()+"Z"))
        ob.attrs.update(source_id=f"independent original measured station cohort {i} {a}",source_role="measured",
            time_basis="UTC",temporal_semantics="instantaneous",crs="EPSG:4326")
        if a==P:
            ds=xr.Dataset({V:("point",ob.value.values,{**m,"spatial_semantics":"flux","source_role":"measured"}),
             **{name:("point",ob[name].to_numpy()) for name in ("unit","station_id","qc_flag","variable","source_role","split")}},
             coords=dict(point=np.arange(len(ob)),time=raw.time,latitude=("point",ob.latitude.values),
                         longitude=("point",ob.longitude.values)),attrs=ob.attrs)
            origin=[EcoDataBundle(ds)];ob=None
        if a==R:
            table=table_dataset(ob,crs="EPSG:4326").assign_attrs({**ob.attrs,"ecodata_resource_role":"observations",
             "ecodata_resource_provenance":"measured","ecodata_resource_for":raw.attrs["source_id"],"ecodata_resource_variable":V})
            from ecodata.algorithms.workflow_station_ports import checked_observation_parent

            origin.append(EcoDataBundle(checked_observation_parent(table,field_metadata={})));ob=None
    tail=(goal if b!=C else fine)
    params={**p,"target_grid":tail,F:fine,"coarse_reference":coarse_grid}
    c=AlgorithmContext(tuple(origin),V,"continuous",tuple(tail.lat.values),tuple(tail.lon.values),
        observations=ob,model_constraints={"unit":unit,"nonnegative":True},parameters=params)
    A=("A",a,[f"source:{n}" for n in range(len(origin))],
       {"method":"linear"} if a==P else ({"minimum_drift_cv_r2":0.05} if a==E else {}))
    solve=("Projected",C,["A"],{})
    endpoint=("B",b,["Projected"],{}) if b!=C else solve
    return c,A,solve,endpoint,raw,fine,coarse_grid,tail


def operators(fine,target):
    y=overlap_weights(grid_edges(fine,"lat"),grid_edges(target,"lat"),latitude=True)
    x=overlap_weights(grid_edges(fine,"lon"),grid_edges(target,"lon"))
    return np.kron(y.toarray(),x.toarray())


def configure(c,fine,*,scoped=True,a=None):
    g=fine if scoped else geometry(fine.lat.values,fine.lon.values,fine.attrs["source_id"])
    params={k:v for k,v in c.parameters.items() if scoped or k!=F}
    params["target_grid"]=g
    if not scoped and a==R:params.update(outside_hull="nan")
    return replace(c,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),parameters=params)


def operations(A,S,B):
    return (A,S) if B==S else (A,S,B)


def move_only_a(c,A):
    key=A[1]
    if key in {N,E}:
        obs=c.observations.copy(deep=True)
        obs.loc[6:9,"value"]+=1.58 if key==N else .89
        return replace(c,observations=obs)
    sources=list(c.sources);i=1 if key==R else 0
    d=sources[i].dataset.copy(deep=True)
    if key==R:d.value.values[5:7]+=1.49
    elif key==P:d[V].values[6:14]+=3.81
    else:d[V].values[2:5,2:5]+=1.76
    sources[i]=EcoDataBundle(d)
    return replace(c,sources=tuple(sources))


def persist(d):
    (_,payload),_=artifact(d,"original-physical-support.nc",V)
    with xr.open_dataset(BytesIO(payload)) as loaded:return loaded.load()


@pytest.mark.parametrize("rid",PAIRS)
@pytest.mark.parametrize("i",[0,1])
def test_exact_original_endpoints_with_true_area_alternative(rid,i):
    c,A,S,B,raw,fine,coarse,goal=scene(rid,i)
    up=configure(c,fine,scoped=False,a=A[1])
    a_product=run(up,graph(A)).data.dataset
    revised=run(move_only_a(up,A),graph(A)).data.dataset
    da0=float(abs(revised[V]-a_product[V]).max());assert da0>.35
    assert np.isfinite(a_product[V]).all() and a_product[V].attrs["spatial_semantics"] in {"point_estimate","grid_estimate"}
    direct=("Direct",B[1],["A"],{})
    same=configure(c,fine,scoped=False,a=A[1])
    with pytest.raises(ValueError,match="cell_mean or flux|actual cell-average|same declared physical variable") as disallowed:
        run(same,graph(A,direct))
    reloaded=persist(a_product)
    xr.testing.assert_allclose(reloaded[V],a_product[V])
    solo=("Uncoupled",B[1],["source:0"],{})
    detached=replace(same,sources=(EcoDataBundle(reloaded),),observations=None)
    with pytest.raises(ValueError,match="cell_mean or flux|actual cell-average|same declared physical variable"):
        run(detached,graph(solo))
    if not BASE:
        swapped=reloaded.copy(deep=True)
        swapped[V].attrs["spatial_semantics"]="cell_mean"
        with pytest.raises(ValueError,match="centre-estimated"):
            run(replace(detached,sources=(EcoDataBundle(swapped),)),graph(solo))
    if BASE:
        with pytest.raises(ValueError,match="coarse|Coarse|Area|area|covers|Finite|same|hull|support|Projection input does not match target coordinate labels") as no_path:
            run(c,graph(*operations(A,S,B)))
        log("STATION50V7_BEFORE",rid=rid,case=i,A_only=da0,point_refused=str(disallowed.value),blocked=str(no_path.value))
        return
    projected=run(configure(c,fine),graph(A,S)).data.dataset
    product=run(c,graph(*operations(A,S,B)));out=product.data.dataset
    checked=backend_report(product,C)
    assert checked["actual_estimated_areas_from_independent_measured_anchors"]
    assert checked["actual_soft_centre_algorithm"]==A[1] and checked["original_coarse_measured_area_used"]
    M=operators(fine,coarse)
    data=a_product[V].values.ravel()
    vector=coarse[V].values.ravel()
    model=data+M.T@np.linalg.solve(M@M.T,vector-M@data)
    assert model.min()>0
    np.testing.assert_allclose(projected[V].values.ravel(),model,atol=1e-7,rtol=0)
    T=operators(fine,goal) if S!=B else np.eye(model.size)
    if S!=B:
        rb=backend_report(product,B[1])
        assert rb["actual_conservative_remap_of_anchored_estimated_areas"]
    np.testing.assert_allclose(out[V].values.ravel(),T@model,atol=1e-7,rtol=0)
    changed_a=run(move_only_a(c,A),graph(*operations(A,S,B))).data.dataset
    area2=coarse.copy(deep=True);area2[V].values[1,0]+=1.34
    changed_b=run(replace(c,parameters={**c.parameters,"coarse_reference":area2}),graph(*operations(A,S,B))).data.dataset
    da=float(abs(out[V]-changed_a[V]).max());db=float(abs(out[V]-changed_b[V]).max())
    assert min(da,db)>.025
    assert out[V].attrs["source_role"]=="model_estimate" and out[V].attrs["areal_support_status"]==EST
    for k in ("lat","lon","time"):np.testing.assert_array_equal(out[k],coarse.time if k=="time" else goal[k])
    saved=persist(projected);final=persist(out)
    np.testing.assert_allclose(M@saved[V].values.ravel(),coarse[V].values.ravel(),rtol=0,atol=1e-7)
    for ax in ("lat","lon"):np.testing.assert_allclose(grid_edges(final,ax),grid_edges(goal,ax),rtol=0,atol=1e-10)
    # With independent genuine areal values, the final kernel can operate
    # without using A at all. This is a control, not another A→B pass.
    comparison=fine.copy(deep=True).assign_coords(time=coarse.time).assign_attrs(
          source_id="separate true original fine cell areas control",source_role="measured",time_basis="UTC")
    j,k=np.indices((fine.lat.size,fine.lon.size))
    comparison[V]=(("lat","lon"),float(coarse[V].mean())+.17*j+.09*k+.02*j*k,dict(coarse[V].attrs))
    control_context=replace(c,sources=(EcoDataBundle(comparison),),observations=None,
                            parameters={k:v for k,v in c.parameters.items() if k!=F})
    control=run(control_context,graph(solo)).data.dataset
    assert control[V].attrs["spatial_semantics"]=="cell_mean" and np.isfinite(control[V]).all()
    netcdf(control,V)
    log("STATION50V7",rid=rid,case=i,parent_only=da0,A_only=da,B_only=db,NC=True,direct_scientific_guard=True,
        alias_after_reload_refused=True,unit=out[V].attrs["units"],utc=str(out.time.values),final_kernel=B[1],
        area_oracle=float(abs(M@saved[V].values.ravel()-vector).max()))


@pytest.mark.parametrize("fault,match",[
    ("missing","separate original measured"),("wrong hour","same actual UTC"),
    ("dimension","same actual UTC"),("forged model role","separate original measured"),
    ("false footprint","exactly partition"),("hard known anchor","no A centre variation"),
    ("held measured area","separate original measured"),("fake fine geometry","no second numerical field"),
    ("alias","must be distinct"),("undeclared sign","explicitly verified nonnegative"),
    ("detached","actual live point/centre producer"),("wrong B geometry","distinct independently"),
    ("explicit wrong operator","Observation operator shape"),("already estimated coarse","separate original measured"),
    ("conflicting CRS","same WGS84"),("conflicting geometry stages","Competing stage geometry"),
])
def test_true_area_constraints_are_not_silently_replaced(fault,match):
    c,A,S,B,raw,fine,coarse,goal=scene("07-047")
    p=dict(c.parameters)
    if fault=="missing":p.pop("coarse_reference")
    if fault=="wrong hour":coarse=coarse.assign_coords(time=coarse.time.values+np.timedelta64(13,"m"))
    if fault=="dimension":coarse[V].attrs["physical_definition"]="other field quantity"
    if fault=="forged model role":coarse=coarse.assign_attrs(source_role="model_estimate")
    if fault=="false footprint":coarse.lat_bounds.values[:]+=.003
    if fault=="hard known anchor":
        goal=coarse.drop_vars([V,"time"]).assign_attrs(source_id="independent requested but exact coarse anchor")
        c=replace(c,target_lat=tuple(goal.lat.values),target_lon=tuple(goal.lon.values))
    if fault=="held measured area":coarse["dataset_split"]=xr.DataArray("acceptance")
    if fault=="fake fine geometry":fine[V]=(("lat","lon"),np.full((fine.lat.size,fine.lon.size),100.))
    if fault=="alias":coarse=coarse.assign_attrs(source_id=c.sources[0].dataset.attrs["source_id"])
    if fault=="undeclared sign":c=replace(c,model_constraints={"unit":"W m-2"})
    if fault=="wrong B geometry":goal=bins(geometry(goal.lat.values+.001,goal.lon.values,goal.attrs["source_id"]))
    if fault=="explicit wrong operator":p["degradation_operator"]=np.eye(3)
    if fault=="conflicting CRS":p["target_crs"]="EPSG:32649"
    if fault=="conflicting geometry stages":p["centre_intermediate_target_grid"]=goal
    if fault=="already estimated coarse":coarse[V].attrs["areal_support_status"]="unverified_centre_estimate"
    G=graph(A,S,B)
    if fault=="detached":
        z=run(configure(c,fine,scoped=False,a=A[1]),graph(A)).data.dataset
        z=persist(z)
        c=replace(c,sources=(EcoDataBundle(z),))
        G=graph(("Projected",C,["source:0"],{}),B)
    p.update({F:fine,"target_grid":goal})
    if fault!="missing":p["coarse_reference"]=coarse
    with pytest.raises((SchemaError,ValueError),match=match):run(replace(c,parameters=p),G)
