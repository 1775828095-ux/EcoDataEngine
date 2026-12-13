"""Measured station MetPy output is a model prediction, not a new observation."""
from dataclasses import replace
import json
import os
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch046_independent_station_gp import setup
from test_batch059_preview_forests_as_qp_prior import aggregate
from test_remediation001_station_centre_handoffs import geometry,ref_linear,VAR
from test_remediation003_physical_centre_routes import bins

NAT="station.metpy_natural_neighbor"
L="raster_task.station.metpy_linear"
QP="downscale.qp"
OBS="qp_independent_station_observations"
STATION_MID="station_interpolation_target_grid"


def scene(variant=0):
    c,parents,obs,obs2,*_=setup(NAT)
    t=parents.time.values+np.timedelta64(variant*13,"m")
    src=parents.assign_coords(time=t).rename({"pm25":VAR})
    src.time.attrs["time_basis"]="UTC"
    ys=np.asarray(src.lat)+variant*.022;xs=np.asarray(src.lon)-variant*.013
    src=src.assign_coords(lat=ys,lon=xs)
    src[VAR].values[:]=285+.35*np.arange(src[VAR].size).reshape(src[VAR].shape)
    meta=dict(units="K",physical_variable="air_temperature",temporal_semantics="instantaneous",
              physical_definition="controlled same-UTC warm-air temperature")
    src[VAR].attrs.update(meta)
    src.attrs["source_id"]="checked original model geometry "+str(variant)
    for j,o in enumerate((obs,obs2)):
        y,x=np.indices((5,5)) if j==0 else np.indices((3,3))
        o["time"]=pd.Timestamp(t);o["latitude"]+=variant*.022;o["longitude"]-=variant*.013
        o["unit"]="K";o["variable"]="air_temperature"
        o["value"]=282.47+.318*y.ravel()+.63*x.ravel()+.13*np.sin(y.ravel()*.61+x.ravel())+variant*.43+j
    mid=geometry(ys,xs,"approved upstream geometry "+str(variant))
    g=geometry(np.linspace(ys[0]+.033,ys[-1]-.039,4),np.linspace(xs[0]+.036,xs[-1]-.036,4),
               "separate final centre geometry "+str(variant),t)
    p={"observation_crs":"EPSG:4326",STATION_MID:mid,"target_grid":g}
    c=replace(c,sources=(EcoDataBundle(src),),variable=VAR,observations=obs,parameters=p,
              model_constraints={"unit":"K"},target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    return c,src,obs,obs2,mid,g,("A",NAT,["source:0"],{})


@pytest.mark.parametrize("variant",[0,1])
def test_natural_to_raster_linear_actual_old_explicit_fit(variant):
    c,raw,measured,_,mid,g,A=scene(variant)
    B=("B",L,["A"],{})
    native=run(c,graph(A)).data.dataset
    assert native.time.values==raw.time.values and native[VAR].attrs["source_role"]=="model_estimate"
    out=run(c,graph(A,B)).data.dataset
    expected=ref_linear(native,g)
    np.testing.assert_allclose(out[VAR],expected,rtol=0,atol=1e-9)
    alt=measured.copy(deep=True);alt.loc[7:15,"value"]+=1.53
    root=raw.copy(deep=True);root[VAR].values[:]+=8.4
    changed=run(replace(c,observations=alt),graph(A,B)).data.dataset
    inert=run(replace(c,sources=(EcoDataBundle(root),)),graph(A,B)).data.dataset
    np.testing.assert_array_equal(out[VAR],inert[VAR])
    d=float(abs(out[VAR]-changed[VAR]).max())
    assert d>.55 and out.time.values==raw.time.values
    netcdf(out,VAR)
    print("STATION50V5 "+json.dumps(dict(rid="05-045",case=variant,A_only=d,NC=True,geometry_only_source_inert=True,
              verified_UTC=str(out.time.values),oracle=float(abs(out[VAR].values-expected).max()))))


def qp_case(variant):
    c,root,a,b,mid,g,A=scene(variant)
    fine=bins(mid.copy(deep=True).assign_attrs(source_id="independent approved native fine bounds "+str(variant)))
    y,x=mid.lat.values.reshape(3,2).mean(1),mid.lon.values.reshape(3,2).mean(1)
    yy,xx=np.indices((3,3))
    coarse=bins(xr.Dataset({VAR:(("lat","lon"),287+.63*yy+.71*xx+variant*.22,
                         {**root[VAR].attrs,"spatial_semantics":"cell_mean","source_role":"measured"})},
                         coords=dict(lat=y,lon=x,time=root.time),attrs=dict(crs="EPSG:4326",source_role="measured",
                         source_id="independent network of measured coarse areas "+str(variant),time_basis="UTC",data_kind="continuous")))
    params={**c.parameters,"target_grid":fine,"coarse_reference":coarse,OBS:b,"alpha":18.,"beta":3.5,"gamma":.47,
            "adaptive":False,"eps_abs":1e-8,"eps_rel":1e-8}
    c=replace(c,parameters=params,target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values))
    return c,root,a,b,coarse,fine,A,("B",QP,["A"],{})


def area(out,fine,coarse):
    from ecodata.algorithms.raster_reconstruction_task import grid_edges,overlap_weights

    y=overlap_weights(grid_edges(fine,"lat"),grid_edges(coarse,"lat"),True)
    x=overlap_weights(grid_edges(fine,"lon"),grid_edges(coarse,"lon"))
    return y@out[VAR].values.squeeze()@x.toarray().T


@pytest.mark.parametrize("variant",[0,1])
def test_real_metpy_only_informs_qp_soft_prior(variant):
    c,src,a,b,coarse,fine,A,B=qp_case(variant)
    dag=graph(A,B)
    r=run(c,dag);out=r.data.dataset
    rep=backend_report(r,QP)
    assert rep["actual_MetPy_used_only_as_soft_QP_prior"] and rep["independent_measured_coarse_area"]
    assert rep["coarse_consistency_operator"]=="verified_spherical_cell_area"
    assert out[VAR].attrs["spatial_semantics"]=="cell_mean" and out[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(out.time,np.atleast_1d(src.time.values))
    aa=a.copy(deep=True);aa.loc[6:13,"value"]+=1.73
    bb=b.copy(deep=True);bb.loc[3:7,"value"]+=1.38
    fl=coarse.copy(deep=True);fl[VAR].values[1,1]+=.67
    z1=run(replace(c,observations=aa),dag).data.dataset
    z2=run(replace(c,parameters={**c.parameters,OBS:bb}),dag).data.dataset
    z3=run(replace(c,parameters={**c.parameters,"coarse_reference":fl}),dag).data.dataset
    for z in (out,z1,z2):np.testing.assert_allclose(area(z,fine,coarse),coarse[VAR],rtol=0,atol=1e-7)
    np.testing.assert_allclose(area(z3,fine,fl),fl[VAR],rtol=0,atol=1e-7)
    impacts=[float(abs(out[VAR]-q[VAR]).max()) for q in (z1,z2,z3)]
    assert min(impacts)>.02
    netcdf(out,VAR)
    print("STATION50V5 "+json.dumps(dict(rid="05-090",case=variant,A_only=impacts[0],B_only=impacts[1],
          independent_area_only=impacts[2],verified_UTC=str(src.time.values),NC=True,
          area_oracle=float(abs(area(out,fine,coarse)-coarse[VAR].values).max()))))


@pytest.mark.parametrize("fault,match",[("missing-area","distinct original measured coarse area"),
    ("fake-area","distinct original measured coarse area"),("same-site","disjoint from A fitting"),
    ("alias-id","may not reuse"),("wrong-time","actual model UTC instant"),("holdout","protected measurement partitions"),
    ("detached","verified live model initial field"),("missing-bounds","original coarse cell bounds"),
    ("coarse-holdout","distinct original measured coarse area"),("wrong-unit","measured variable and unit")])
def test_qp_never_uses_model_centre_as_truth(fault,match):
    c,_,a,b,coarse,fine,A,B=qp_case(0)
    b=b.copy(deep=True)
    if fault=="alias-id":b.attrs["source_id"]=a.attrs["source_id"]
    if fault=="same-site":b.loc[0,["latitude","longitude"]]=a.loc[12,["latitude","longitude"]].values
    if fault=="wrong-time":b.time+=pd.Timedelta(minutes=23)
    if fault=="holdout":b["partition"]=["holdout"]+["train"]*(len(b)-1)
    if fault=="wrong-unit":b.unit="celsius"
    if fault=="missing-bounds":coarse=coarse.drop_vars("lat_bounds")
    if fault=="coarse-holdout":coarse["partition"]=xr.DataArray("acceptance")
    args={**c.parameters,OBS:b,"coarse_reference":coarse}
    if fault=="missing-area":args.pop("coarse_reference")
    if fault=="fake-area":
        learned=run(c,graph(A)).data.dataset
        args["coarse_reference"]=learned
    if fault=="detached":
        learned=run(c,graph(A)).data.dataset
        c=replace(c,sources=(EcoDataBundle(learned),))
        dag=graph(("B",QP,["source:0"],{}))
    else:dag=graph(A,B)
    with pytest.raises(ValueError,match=match):run(replace(c,parameters=args),dag)


@pytest.mark.parametrize("variant",[0,1])
def test_qp_exact_old_no_soft_model_or_current_no_missing_area(variant):
    c,d,a,b,w,g,A,B=qp_case(variant)
    z=run(c,graph(A)).data.dataset
    assert np.isfinite(z[VAR]).all()
    if os.getenv("BASELINE005")!="1":
        wrong=replace(c,parameters={k:v for k,v in c.parameters.items() if k!="coarse_reference"})
        with pytest.raises(ValueError,match="distinct original measured coarse area"):
            run(wrong,graph(A,B))
        return
    with pytest.raises(ValueError,match="verified live model initial field") as why:
        run(c,graph(A,B))
    print("STATION50V5_BEFORE "+json.dumps(dict(rid="05-090",case=variant,blocked=str(why.value))))


@pytest.mark.parametrize("variant",[0,1])
def test_natural_ordinary_desktop_auto_matches_two_targets_and_real_measured_file(tmp_path,variant):
    from contextlib import ExitStack
    from io import BytesIO
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs
    from ecodata.io.structures import table_dataset

    c,raw,obs,_,mid,g,A=scene(variant)
    c_role="centre_intermediate_target_grid"
    raw.attrs["source_role"]="simulation"
    raw[VAR].attrs["source_role"]="simulation"
    for axis in ("lat","lon"):
        ar=raw[axis].values;dv=ar[-1]-ar[-2]
        raw=raw.reindex({axis:np.r_[ar,ar[-1]+dv,ar[-1]+2*dv]},method="nearest")
    outs=[]
    for flavor in ("original","A measured change","numerical carrier change"):
        folder=tmp_path/flavor;folder.mkdir()
        model=raw.copy(deep=True)
        if flavor=="numerical carrier change":model[VAR].values[:]+=8.7
        model.to_netcdf(folder/"original_grid.nc")
        for role,temp in ((c_role,mid),("target_grid",g)):
            item=temp.copy(deep=True).assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            item["geometry_carrier"]=(("lat","lon"),np.full((item.lat.size,item.lon.size),
                     2.7 if flavor=="numerical carrier change" else 1.),dict(units="1"))
            item.to_netcdf(folder/(role+".nc"))
        table=obs.copy(deep=True)
        if flavor=="A measured change":table.loc[7:15,"value"]+=1.52
        table=table.assign(time=table.time.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        base=table_dataset(table,crs="EPSG:4326").assign_attrs({**obs.attrs,"ecodata_resource_role":"observations",
             "ecodata_resource_provenance":"measured","ecodata_resource_for":raw.attrs["source_id"],
             "ecodata_resource_variable":VAR,"split":"development"})
        base.to_netcdf(folder/"actual_observed.nc")
        scan,_=Scanner().scan(folder)
        ids={}; approved={}
        for i,row in enumerate(scan["rows"],1):
            name=VAR if row["name"]=="original_grid.nc" else "value" if row["name"]=="actual_observed.nc" else "geometry_carrier"
            for j,field in enumerate(row["fields"],1):
                if field["name"]==name:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]={"variable_name":name}
        spec=make_field_workflow_protocol(scan,{"fields":[ids["original_grid.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,spec,approved)
        dag=graph(("A",NAT,[ids["original_grid.nc"]],{}),("B",L,["A"],{}))
        proposal=field_workflow_option({"graph":dag},{"id":"exact-c005-station-measured-to-centre",
                                                   "field_workflow_protocol":spec})
        assert proposal["resource_bindings"]=={c_role:ids[c_role+".nc"],"target_grid":ids["target_grid.nc"],
                                     "observations":ids["actual_observed.nc"]}
        assert {item["role"] for item in proposal["automatic_connections"]}==set(proposal["resource_bindings"])
        if flavor=="original":
            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation"):
                bind_workflow_inputs(scan,proposal["field_bindings"],proposal["graph"],stack,resources=proposal["resource_bindings"],
                                     registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[proposal]);assert proposal["field_trial_passed"],proposal["field_trials"]
        picked=selected_result(scan,proposal);receipt,=picked["original_report"]
        assert receipt["output_read_back"] and [n["algorithm"] for n in receipt["executed_graph"]["nodes"]]==[NAT,L]
        with xr.open_dataset(BytesIO(picked["files"][0][1])) as disk:
            for ax in ("lat","lon","time"):np.testing.assert_array_equal(disk[ax],g[ax])
            assert disk[VAR].attrs["source_role"]=="model_estimate"
            outs.append(disk[VAR].values.copy())
    np.testing.assert_array_equal(outs[0],outs[2])
    diff=float(abs(outs[0]-outs[1]).max());assert diff>.55
    print("STATION50V5_DESKTOP "+json.dumps(dict(rid="05-045",case=variant,A_only=diff,NC=True,
                                                automatic_roles=3,geometry_carrier_inert=True,formal_acceptance=False)))


@pytest.mark.parametrize("fault,match",[("geometry-clock","different verified UTC"),("same-grid","strictly inside"),
       ("holdout-rows","must actually fit"),("source-alias","must actually fit"),("outside-measured-hull","lost approved grid"),
       ("no-observations","缺少训练观测|requires.*station|observations"),("wrong-station-clock","Natural Neighbor")])
def test_new_natural_centre_route_preserves_real_station_cohort(fault,match,monkeypatch):
    c,raw,obs,_,mid,g,A=scene(0)
    p={k:v for k,v in c.parameters.items() if k!=STATION_MID}
    raw.attrs["source_role"]="simulation"
    o=obs.copy(deep=True)
    if fault=="geometry-clock":g=g.assign_coords(time=g.time.values+np.timedelta64(5,"m"));g.time.attrs["time_basis"]="UTC"
    if fault=="same-grid":g=geometry(mid.lat,mid.lon,"independent ID same centres",raw.time.values)
    if fault=="holdout-rows":
        import metpy.interpolate
        o["partition"]=["holdout"]+["train"]*(len(o)-1)
        def cannot_fit(*args,**kwargs):
            pytest.fail("protected original rows reached the MetPy fitting kernel")
        monkeypatch.setattr(metpy.interpolate,"interpolate_to_points",cannot_fit)
    if fault=="source-alias":o.attrs["source_id"]=raw.attrs["source_id"]
    if fault=="outside-measured-hull":o=o.assign(latitude=raw.lat.mean().item()+.5*(o.latitude-raw.lat.mean().item()))
    if fault=="no-observations":o=None
    if fault=="wrong-station-clock":o["time"]+=pd.Timedelta(minutes=3)
    c=replace(c,observations=o,parameters={**p,"target_grid":g,"centre_intermediate_target_grid":mid},
              target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values))
    with pytest.raises(ValueError,match=match):
        run(c,graph(A,("B",L,["A"],{})))


def test_qp_route_refuses_protected_original_A_before_station_kernel(monkeypatch):
    import metpy.interpolate

    c,_,a,_,_,_,A,B=qp_case(0)
    o=a.copy(deep=True);o["dataset_split"]=["acceptance"]+["train"]*(len(o)-1)
    def cannot_fit(*args,**kwargs):
        pytest.fail("protected original rows reached the MetPy fitting kernel")
    monkeypatch.setattr(metpy.interpolate,"interpolate_to_points",cannot_fit)
    with pytest.raises(ValueError,match="must actually fit"):
        run(replace(c,observations=o),graph(A,B))
