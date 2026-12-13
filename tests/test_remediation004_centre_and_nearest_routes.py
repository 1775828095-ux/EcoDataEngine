"""Exact C004 raster-centre and model-plus-measurement connections."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.open_source_stations import station_inputs
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation001_station_centre_handoffs import VAR,geometry,ref_linear,shape
from test_remediation002_ordinary_centre_routes import kriging
from test_remediation002_surface_measured_residuals import (
    fixture as residual_fixture, independent_expected, NATURAL, NATURAL_PORT,
    NATURAL_TARGET,ORDINARY_PORT,ORDINARY_TARGET,
)
from metpy.interpolate import interpolate_to_points

M="raster_task.station.metpy_linear"
O="raster_task.station.pykrige_ordinary"
P="raster_task.pchip"
L="spatial.regrid.bilinear"
D="raster_task.fusion.idw"
NEAR="spatial.nearest"
CENTRES={"04-025":(M,O),"04-040":(P,O),"04-055":(L,M),"04-080":(D,M)}
ROLE="centre_intermediate_target_grid"


def centres(rid,phase=0,*,staged=True,explicit_old=False):
    a,b=CENTRES[rid]
    raw,mid,g=shape("spatial.regrid.nearest",phase)
    y,x=np.indices(raw[VAR].shape)
    raw[VAR].values[:]+=0.14*np.sin(.97*y+.56*x+.33*phase)
    if phase:
        g=geometry(g.lat.values+.0021,g.lon.values-.0053,"independently approved alternate target",raw.time.values)
    p={"target_grid":g}
    if staged:p[ROLE]=mid
    if explicit_old:p["raster_idw_target_grid"]=mid
    c=AlgorithmContext((EcoDataBundle(raw),),VAR,"continuous",tuple(g.lat.values),tuple(g.lon.values),
                        model_constraints={"unit":"K"},parameters=p)
    return c,raw,mid,g,("A",a,["source:0"],{}),("B",b,["A"],{})


def run_pair(rid,phase=0,*,staged=True,explicit_old=False):
    c,d,mid,g,a,b=centres(rid,phase,staged=staged,explicit_old=explicit_old)
    prior=run(replace(c,target_lat=tuple(mid.lat.values),target_lon=tuple(mid.lon.values),
                      parameters={"target_grid":mid}),graph(a)).data.dataset
    assert not np.array_equal(prior.lat,g.lat)
    f=run(c,graph(a,b));out=f.data.dataset
    proof=backend_report(f,b[1])
    assert proof["boundary_extended_pixels"]==0
    if staged:
        assert proof["destination_area_statistic_verified"] is False
        assert out[VAR].attrs["source_role"]=="model_estimate"
    oracle=kriging(prior,g) if b[1]==O else ref_linear(prior,g)
    np.testing.assert_allclose(out[VAR].values,oracle,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(out.lat,g.lat);np.testing.assert_array_equal(out.lon,g.lon)
    assert out.time.values==d.time.values
    d2=d.copy(deep=True);d2[VAR].values[2:6,2:6]+=1.3
    shifted=run(replace(c,sources=(EcoDataBundle(d2),)),graph(a,b)).data.dataset
    da=float(abs(out[VAR]-shifted[VAR]).max())
    assert da>.47
    netcdf(out,VAR)
    print("STATION50V4 "+json.dumps(dict(rid=rid,case=phase,A_only=da,verified_UTC=str(out.time.values),
        oracle=float(abs(out[VAR].values-oracle).max()),NC=True,explicit_old=explicit_old)))


@pytest.mark.parametrize("rid",list(CENTRES))
@pytest.mark.parametrize("phase",[0,1])
def test_actual_approved_intermediate_then_true_distinct_final_centres(rid,phase):
    run_pair(rid,phase)


@pytest.mark.parametrize("rid",list(CENTRES))
def test_ordinary_desktop_two_independent_approved_geometry_roles(rid,tmp_path):
    from contextlib import ExitStack

    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.field_workflows import verify,selected_result
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from ecodata.desktop.workflow_inputs import bind_workflow_inputs

    _,d,mid,g,a,b=centres(rid)
    for axis in ("lat","lon"):
        x=d[axis].values;dx=x[-1]-x[-2]
        d=d.reindex({axis:np.r_[x,x[-1]+dx,x[-1]+2*dx]},method="nearest")
    values=[]
    for case in ("original","model-input-change","geometry-carries-different-value"):
        folder=tmp_path/case;folder.mkdir()
        model=d.copy(deep=True)
        if case=="model-input-change":model[VAR].values[2:6,2:6]+=1.3
        model.to_netcdf(folder/"only-original-model.nc")
        for role,template in ((ROLE,mid),("target_grid",g)):
            spec=template.copy(deep=True).assign_attrs(ecodata_resource_role=role,ecodata_resource_provenance="geometry",
                                ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,split="development")
            spec["geometry_carrier"]=(("lat","lon"),np.full((spec.sizes["lat"],spec.sizes["lon"]),
                    2.9 if case=="geometry-carries-different-value" else 1.),dict(units="1"))
            spec.to_netcdf(folder/(role+".nc"))
        scan,_=Scanner().scan(folder)
        ids={};approved={}
        for i,row in enumerate(scan["rows"],1):
            x=VAR if row["name"]=="only-original-model.nc" else "geometry_carrier"
            for j,f in enumerate(row["fields"],1):
                if f["name"]==x:
                    fid=f"D{i}.F{j}";ids[row["name"]]=fid;approved[fid]={"variable_name":x}
        protocol=make_field_workflow_protocol(scan,{"fields":[ids["only-original-model.nc"]]},{"target_unit":"K"},approved)
        include_training_resources(scan,protocol,approved)
        dag=graph(("A",a[1],[ids["only-original-model.nc"]],{}),b)
        proposal=field_workflow_option({"graph":dag},{"id":"exact-c004-scientific-grid-pair","field_workflow_protocol":protocol})
        assert proposal["resource_bindings"]=={ROLE:ids[ROLE+".nc"],"target_grid":ids["target_grid.nc"]}
        assert {item["role"] for item in proposal["automatic_connections"]}=={ROLE,"target_grid"}
        if case=="original":
            with ExitStack() as stack,pytest.raises(ValueError,match="protected evaluation"):
                bind_workflow_inputs(scan,proposal["field_bindings"],proposal["graph"],stack,
                    resources=proposal["resource_bindings"],registry=platform_registry(),sample_phase="acceptance",variable=VAR)
        verify(scan,[proposal]);assert proposal["field_trial_passed"],proposal["field_trials"]
        result=selected_result(scan,proposal)
        selected,=result["original_report"]
        assert selected["output_read_back"]
        assert [n["algorithm"] for n in selected["executed_graph"]["nodes"]]==[a[1],b[1]]
        with xr.open_dataset(BytesIO(result["files"][0][1])) as check:
            np.testing.assert_array_equal(check.lat,g.lat);np.testing.assert_array_equal(check.lon,g.lon)
            assert check.time.values==d.time.values and check[VAR].attrs["source_role"]=="model_estimate"
            values.append(check[VAR].values.copy())
    np.testing.assert_array_equal(values[0],values[2])
    diff=float(abs(values[1]-values[0]).max());assert diff>.47
    print("STATION50V4_DESKTOP "+json.dumps(dict(rid=rid,A_only=diff,NC=True,automatic_roles=2,
                                                geometry_carriers_inert=True,formal_acceptance=False)))


@pytest.mark.parametrize("bad,reason",[("duplicate","strictly inside"),("held","geometry-only"),
   ("different UTC","different verified UTC"),("other unit","单位 K 与要求 ug m-3 不一致"),("additional IDW geometry","Cannot combine")])
def test_c004_raster_centre_controls_do_not_relabel_geometry_or_data_roles(bad,reason):
    c,d,mid,g,a,b=centres("04-080")
    if bad=="duplicate":g=geometry(mid.lat.values,mid.lon.values,"just different name",d.time.values)
    if bad=="held":mid=mid.assign_attrs(split="acceptance")
    if bad=="different UTC":
        g=g.assign_coords(time=g.time.values+np.timedelta64(8,"m"));g.time.attrs["time_basis"]="UTC"
    options={ROLE:mid,"target_grid":g}
    if bad=="additional IDW geometry":options["raster_idw_target_grid"]=g
    if bad=="other unit":c=replace(c,model_constraints={"unit":"ug m-3"})
    with pytest.raises(ValidationError if bad=="other unit" else ValueError,match=reason):
        run(replace(c,parameters=options,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values)),graph(a,b))


def near_natural(phase):
    c,raw,mid,g,obs,_,_,a,_=residual_fixture(NEAR,phase)
    opts={k:v for k,v in c.parameters.items() if k not in {ORDINARY_PORT,ORDINARY_TARGET}}
    opts.update({NATURAL_PORT:obs,NATURAL_TARGET:g})
    return replace(c,parameters=opts),raw,mid,g,obs,a,("B",NATURAL,["A"],{})


@pytest.mark.parametrize("phase",[0,1])
def test_actual_nearest_numeric_values_used_by_measured_natural_neighbor_residual(phase):
    c,d,mid,g,obs,A,B=near_natural(phase)
    native=run(c,graph(A)).data.dataset
    rr=run(c,graph(A,B));z=rr.data.dataset
    br=backend_report(rr,B[1])
    assert br["verified_independent_measured_residual_parent"]==A[1] and br["parent_numeric_values_used"]
    assert z.time.values==d.time.values and z[VAR].attrs["source_role"]=="model_estimate"
    true=independent_expected(native,g,obs,NATURAL)
    np.testing.assert_allclose(z.metpy_measured_residual,true,atol=1e-10,rtol=0)
    np.testing.assert_allclose(z[VAR],native[VAR].interp(lat=g.lat,lon=g.lon)+true,atol=1e-10,rtol=0)
    p=d.copy(deep=True);p[VAR].values[1:4,3:7]+=1.49
    x=run(replace(c,sources=(EcoDataBundle(p),)),graph(A,B)).data.dataset
    m=obs.copy(deep=True);m.loc[4:8,"value"]+=.93
    y=run(replace(c,parameters={**c.parameters,NATURAL_PORT:m}),graph(A,B)).data.dataset
    v=float(abs(x[VAR]-z[VAR]).max());w=float(abs(y[VAR]-z[VAR]).max())
    assert v>.39 and w>.30
    netcdf(z,VAR)
    print("STATION50V4 "+json.dumps(dict(rid="05-010",case=phase,A_only=v,B_only=w,NC=True,
          verified_UTC=str(z.time.values),oracle=float(abs(z.metpy_measured_residual.values-true).max()))))


@pytest.mark.parametrize("fault,why",[("alias","independent from all A originals"),
   ("wrong-unit","must match actual variable"),("wrong time","must match actual variable"),
   ("model","measured provenance"),("held","protected stations"),("out","actual native coverage"),
   ("detached","actual live background"),("hidden held","excludes protected model")])
def test_nearest_cannot_substitute_or_consume_unsuitable_measured_support(fault,why):
    c,d,mid,g,obs,a,b=near_natural(0)
    obs=obs.copy(deep=True)
    if fault=="alias":obs.attrs["source_id"]=d.attrs["source_id"]
    if fault=="wrong-unit":obs.unit="celsius"
    if fault=="wrong time":obs.time+=pd.Timedelta(minutes=19)
    if fault=="model":obs.attrs["source_role"]="model_estimate"
    if fault=="held":obs["partition"]="train";obs.loc[5,"partition"]="holdout"
    if fault=="out":g=g.assign_coords(lat=g.lat.values+.25)
    if fault=="hidden held":d["partition"]=xr.DataArray("acceptance")
    p={**c.parameters,NATURAL_TARGET:g,NATURAL_PORT:obs}
    if fault=="detached":
        got=run(c,graph(a)).data.dataset
        c=replace(c,sources=(EcoDataBundle(got),))
        g=graph(("B",b[1],["source:0"],{}))
    else:g=graph(a,b)
    with pytest.raises(ValueError,match=why):run(replace(c,parameters=p),g)
