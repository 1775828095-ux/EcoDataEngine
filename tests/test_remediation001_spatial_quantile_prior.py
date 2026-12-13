"""Two exact remediation routes with real prior A execution and distinct measured data."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import graph, netcdf, run, cell_bounds
from test_batch006_bilinear_quantile_replay import (data, run as bilinear_run, graph as bilinear_graph,
    test_actual_scanner_desktop_auto_replays_history_and_validates_locked_corrected_product as original_bilinear_desktop,
    geometry as bilinear_geometry)

AREA="spatial.regrid.conservative"
MEDIAN="spatial.xarray_median"
SCOPES={AREA:"bias.xsdba_eqm", MEDIAN:"bias.xsdba_dqm"}
VAR="temperature"
SIM="independent-native-model-REPAIR-001"
MET="independent-earlier-temperature-sensor-survey"
LAT=np.array([30.125,30.375,30.625,30.875,31.125,31.375])
LON=np.array([110.125,110.375,110.625,110.875,111.125,111.375])
TARGET=xr.Dataset(coords={"lat":LAT.reshape(-1,2).mean(1),"lon":LON.reshape(-1,2).mean(1)},attrs={"crs":"EPSG:4326"})


def weather(start,n,role,method,variant=0):
    times=pd.date_range(start,periods=n)
    gt=role=="training_reference"
    hold=role=="held"
    coarse=(hold or gt) and method==AREA
    lat,lon=(TARGET.lat.values,TARGET.lon.values) if coarse else (LAT,LON)
    x,y,t=np.meshgrid(lon-110,lat-30,np.arange(n),indexing="ij")
    y,x,t=(k.transpose(2,1,0) for k in (y,x,t))
    u=282.+1.2*np.sin(t*.48)+.27*np.cos(t*.23)+.013*t+.34*x+.9*y+.12*x*y
    if gt or hold:
        u=283.7+1.75*np.sin(t*.47+.3)+.29*np.cos(t*.14)+.019*t+.52*x+.74*y+.09*y*x
    if variant:
        u=u+.43*np.sin(t*.25-.79)+.23*np.cos(.94*x-.4*y+t*.37)
    f=dict(physical_variable="air_temperature",physical_definition="true daily UTC surface air temperature mean",
           units="K",data_kind="continuous",spatial_semantics=("cell_mean" if method==AREA else
                "point" if gt else "grid_estimate"),temporal_semantics="interval_mean",time_basis="UTC")
    ds=xr.Dataset({VAR:(("time","lat","lon"),u,f),
        "time_bounds":(("time","bounds"),np.c_[times.values,(times+pd.Timedelta(days=1)).values])},
        coords=dict(time=times,lat=lat,lon=lon),attrs=dict(crs="EPSG:4326",time_basis="UTC",
         source_id=MET if gt else "separate-held-valid-temperature" if hold else SIM,
         source_role="measured" if gt else "independent_validation" if hold else "forecast"))
    ds.time.attrs.update(bounds="time_bounds",standard_name="time",timezone="UTC")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    if role in ("training_reference","historical_simulation"):
        ds.attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    if gt:
        ds.attrs["ecodata_resource_provenance"]="measured"
    if hold:
        ds.attrs["split"]="holdout"
        if method==AREA:
            # Independent synthetic ground measurements used only for scoring.
            # A split declaration proves isolation, not measurement provenance.
            ds.attrs["ecodata_resource_provenance"]="measured"
        if method==MEDIAN:
            # Independent applications' ground labels must summarize those
            # same native centre samples, rather than a different area median.
            measured=np.median(ds[VAR].values.reshape(n,3,2,3,2),axis=(2,4))
            held_attrs=dict(ds[VAR].attrs,spatial_statistic="sample_median",
                            areal_support_status="unverified_centre_estimate")
            ds=xr.Dataset({VAR:(("time","lat","lon"),measured,held_attrs),
                "time_bounds":ds.time_bounds.variable},
                coords=dict(time=ds.time.variable,lat=TARGET.lat.values,lon=TARGET.lon.values),attrs=ds.attrs)
            ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    if method==AREA:
        ds=cell_bounds(ds,.5 if coarse else .25)
    return ds


def datasets(method,variant):
    return (weather("2025-05-17",40,"application",method,variant),
            weather("2022-06-16" if not variant else "2021-03-05",80,"historical_simulation",method,variant),
            weather("2022-06-16" if not variant else "2021-03-05",80,"training_reference",method,variant),
            weather("2025-05-17",40,"held",method,variant))


def setup(app,prior,ref,geometry=TARGET):
    return AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",
                target_lat=tuple(geometry.lat.values),target_lon=tuple(geometry.lon.values),
                parameters=dict(target_grid=geometry,prior_resources=dict(historical_simulation=prior,training_reference=ref)))


def route(method,replay=True,a_only=False):
    steps=[("A",method,["source:0"],{})]
    if not a_only:
        steps.append(("B",SCOPES[method],["A"],dict(nquantiles=10,adjustment_kind="+",
                   **({"replay_training_prefix":True} if replay else {}))))
    return graph(*steps)


@pytest.mark.parametrize("method",[AREA,MEDIAN])
@pytest.mark.parametrize("variant",[0,1])
def test_new_route_uses_both_earlier_independent_measurement_and_actual_a(method,variant):
    app,prior,ref,_=datasets(method,variant)
    ctx=setup(app,prior,ref)
    a=run(ctx,route(method,a_only=True)).data.dataset
    result=run(ctx,route(method))
    out=result.data.dataset
    receipt=result.report["resource_preparation"]["prior_graph_replay"]
    proof=receipt["verified_native_spatial_quantile"]
    assert receipt["operations"]==[method] and receipt["training_records"]==80
    assert not receipt["used_application_values_for_fitting"] and receipt["observed_source_id"]!=receipt["historical_source_id"]
    assert proof["source_members_per_output"]==4 and proof["complete_disjoint_native_tiles"]
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[method,SCOPES[method]]
    assert np.isfinite(out[VAR]).all() and float(abs(out[VAR]-a[VAR]).max())>.1
    delta_app=app.copy(deep=True);delta_app[VAR].values[7,:2,:2]+=.91
    delta_ref=ref.copy(deep=True);delta_ref[VAR].values[:]+=.55
    change_a=run(setup(delta_app,prior,ref),route(method)).data.dataset
    change_r=run(setup(app,prior,delta_ref),route(method)).data.dataset
    a_effect=float(abs(change_a[VAR]-out[VAR]).max())
    r_effect=float(abs(change_r[VAR]-out[VAR]).max())
    assert min(a_effect,r_effect)>.2
    if method==AREA:
        assert "lat_bnds" in out and "lon_bnds" in out and proof["exact_actual_cell_footprint"]
        np.testing.assert_array_equal(out.lat_bnds,ref.lat_bnds)
    else:
        assert out[VAR].attrs["spatial_statistic"]=="sample_median"
        assert proof["actual_observed_area"] is False
    netcdf(out,VAR)
    print(json.dumps(dict(method=method,variant=variant,a_effect_K=a_effect,independent_reference_effect_K=r_effect,
                          numerical_time_samples=40,earlier_daily_pairs=80,actual_A=True,netcdf=True)))


@pytest.mark.parametrize("method",[AREA,MEDIAN])
@pytest.mark.parametrize("fault,reason",[
    ("holdout","exclusively split=train"),("stale_state","pre-fitted state"),
    ("alternate_grid","exact disjoint 2x2"),("no_replay","actual same-operator earlier replay"),
    ("support","actual declared spatial support"),("interval","same duration|midnight-to-midnight|require explicit nonoverlapping"),
])
def test_scoped_replay_refuses_held_wrong_support_shift_and_stale_pair(method,fault,reason):
    app,prior,ref,_=datasets(method,0)
    if fault=="holdout":ref.attrs["split"]="holdout"
    if fault=="support":ref[VAR].attrs["spatial_semantics"]="grid_estimate"
    if fault=="interval":ref.time_bounds.values[:,1]-=np.timedelta64(1,"h")
    if fault=="alternate_grid":ref=ref.assign_coords(lon=ref.lon+.001)
    ctx=setup(app,prior,ref)
    if fault=="stale_state":
        ctx=replace(ctx,parameters=dict(ctx.parameters,fitted_state=xr.Dataset()))
    if fault=="no_replay":
        ctx=replace(ctx,parameters=dict(ctx.parameters,training_reference=ref[VAR].assign_attrs(split="train"),
                        historical_simulation=prior[VAR].assign_attrs(split="train")))
    with pytest.raises(Exception,match=reason):
        run(ctx,route(method,replay=fault!="no_replay"))


def checked_desktop(folder,app,prior,ref,held,method):
    geom=TARGET.assign(target_mesh=(("lat","lon"),np.ones((3,3)),dict(units="1")))
    for label,ds in dict(app=app,hist=prior,measured=ref,held=held,geometry=geom).items():
        ds.to_netcdf(folder/(label+".nc"))
    scan,_=Scanner().scan(folder)
    ids,checked={},{}
    for i,r in enumerate(scan["rows"],1):
        name="target_mesh" if r["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==name)
        fid=f"D{i}.F{j}";ids[r["name"]]=fid
        checked[fid]=dict(variable_name=name,header=f.get("original_header",name))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[k] for k in ("app.nc","geometry.nc","held.nc")]},
                                     {"target_unit":"K"},checked)
    include_training_resources(scan,proto,checked)
    g=route(method,replay=False)
    g["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=g,resource_bindings={"target_grid":ids["geometry.nc"]}),
                              dict(id="remediation-001-exact",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["measured.nc"])
    assert row["graph"]["nodes"][-1]["parameters"]["replay_training_prefix"] is True
    return scan,row


@pytest.mark.parametrize("method",[AREA,MEDIAN])
def test_public_desktop_binds_same_split_and_reads_back_actual_result(tmp_path,method):
    app,prev,ref,held=datasets(method,1)
    scan,row=checked_desktop(tmp_path,app,prev,ref,held,method)
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    product=field_workflows.selected_result(scan,row)
    receipt=product["original_report"][0]
    assert receipt["resources"]["prior_graph_replay"]["verified_native_spatial_quantile"]["complete_disjoint_native_tiles"]
    assert receipt["formal_acceptance"]["score"]["status"]=="scored"
    direct=run(setup(app,prev,ref),route(method)).data.dataset
    with xr.open_dataset(BytesIO(product["files"][0][1])) as reopened:
        xr.testing.assert_allclose(reopened[VAR],direct[VAR],atol=1e-9)
        np.testing.assert_array_equal(reopened.time_bounds,app.time_bounds)
    print(json.dumps(dict(method=method,automatic_desktop=True,locked_holdout_days=len(lock.days),netcdf=True)))


def test_existing_02_019_simple_bilinear_qdm_on_exact_desktop_and_second_window(tmp_path):
    a="spatial.bilinear"; b="bias.xsdba_qdm"
    original_bilinear_desktop(tmp_path,19,a,b)
    app=data("2026-05-09",36,"application")
    hist=data("2021-04-01",64,"historical_simulation")
    measured=data("2021-04-01",64,"training_reference")
    normal=bilinear_run(app,bilinear_graph(a,b,True),priors=(hist,measured)).data.dataset
    moved=app.copy(deep=True); moved[VAR].values[12,2,2]+=1.9
    shift=bilinear_run(moved,bilinear_graph(a,b,True),priors=(hist,measured)).data.dataset
    effect=float(abs(shift[VAR]-normal[VAR]).max())
    assert effect>.1
    netcdf(normal,VAR)
    bad=measured.copy(deep=True);bad.attrs["split"]="holdout"
    with pytest.raises(ValueError,match="exclusively split=train"):
        bilinear_run(app,bilinear_graph(a,b,True),priors=(hist,bad))
    print(json.dumps(dict(id="02-019",existing=True,alternate_earlier_daily_pairs=64,
                          a_only_K=effect,desktop=True,netcdf=True)))
