"""Actual fixed points → centres and independent earlier measurements."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run, graph, netcdf

VAR="temperature"; MODEL="timed-forecast-network-032"; A="bridge.points_to_grid"
SCALING="bias.xsdba_scaling"; QDM="bias.xsdba_qdm"
XY=np.array([(110.0,30.0),(111.0,30.04),(110.07,31.06),(111.12,31.0),(110.52,30.47),(110.37,30.67)])
LAT=(30.17,30.53,30.83); LON=(110.23,110.55,110.79)
DEFINITION="Actual instantaneous air temperature at named surveyed network points or represented mesh centres"

def data(start,n,role=None):
    time=pd.date_range(start,periods=n,freq="h")
    k=np.arange(n,dtype=float)
    reference=role in {"training_reference","holdout"}
    dy,dx=np.meshgrid(LAT,LON,indexing="ij")
    x,y=XY.T
    vals=(279.2+.011*k[:,None]+1.21*np.sin(k[:,None]*.217)+.61*np.cos(k[:,None]*.084)
          +.38*(x[None]-110)+.51*(y[None]-30)+.17*(x[None]-110)*(y[None]-30))
    z=(282.1+.008*k[:,None,None]+.89*np.sin(k[:,None,None]*.203+.25)+.75*np.cos(k[:,None,None]*.094)
          +.52*(dx[None]-110)+.38*(dy[None]-30)+.19*(dx[None]-110)**2)
    metadata=dict(timezone="UTC",time_basis="UTC",physical_variable="air_temperature",standard_name="air_temperature",
        physical_definition=DEFINITION,spatial_semantics="point" if reference else "point_estimate",
        temporal_semantics="instantaneous",units="K",data_kind="continuous")
    out=xr.Dataset({VAR:((("time","lat","lon") if reference else ("time","point")), z if reference else vals,metadata)},
                  coords=dict(**({"lat":list(LAT),"lon":list(LON)} if reference else
                              dict(point=[f"network-site-{n}" for n in range(len(x))],lat=("point",y),lon=("point",x))),time=time),
                  attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="measured" if reference else "simulation",
                             source_id=f"independent-{role}-gauges-032" if reference else MODEL))
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    if role in {"training_reference","historical_simulation"}:
        out.attrs.update(ecodata_resource_role=role,ecodata_resource_for=MODEL,ecodata_resource_variable=VAR,
            ecodata_resource_provenance="measured" if reference else "simulation",split="train")
    if role=="holdout":
        out.attrs.update(source_role="independent_validation",ecodata_resource_provenance="measured",split="holdout")
    return out

def geometry(fields=False):
    ds=xr.Dataset(coords=dict(lat=list(LAT),lon=list(LON)),attrs=dict(crs="EPSG:4326",source_id="static-target-centres"))
    if fields:
        ds["checked_grid"]=(("lat","lon"),np.zeros((3,3)),dict(units="1"))
    return ds

def C(d,p=None):
    return AlgorithmContext((EcoDataBundle(d),),VAR,"continuous",LAT,LON,
        model_constraints=dict(unit="K"),parameters=dict(target_grid=geometry(),**(p or {})))

def prior(h,r):
    return dict(historical_simulation=h,training_reference=r)

def g(op,*,root="source:0",replay=True):
    a=("map",A,[root],dict(method="linear"))
    b=("adjust",op,["map"],dict(nquantiles=10,**(dict(replay_training_prefix=True) if replay else {})))
    return graph(a,b)

def fixture(n=48):
    return data("2025-06-01",n),data("2022-06-01",96,"historical_simulation"),data("2022-06-01",96,"training_reference")

@pytest.mark.parametrize("method",[SCALING,QDM])
def test_019_059_actual_prior_and_later_points_grid_then_corrected_centres(method):
    app,old,earlier=fixture()
    ctx=C(app,dict(prior_resources=prior(old,earlier)))
    result=run(ctx,g(method))
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    final=result.data.dataset
    q=np.column_stack([x.ravel() for x in np.meshgrid(LON,LAT)])
    mapped=lambda d:LinearNDInterpolator(XY,d[VAR].values.T)(q).T.reshape(-1,3,3)
    current=mapped(app); history=mapped(old)
    assert proof["historical_source_id"]==MODEL!=proof["observed_source_id"]
    assert proof["training_records"]==96 and proof["verified_independent_centre_measurements"]
    assert final[VAR].shape==(48,3,3) and final.attrs["bias_adjustment_applied"]==method
    assert final[VAR].attrs["spatial_semantics"]=="grid_estimate"
    if method==SCALING:
        np.testing.assert_allclose(final[VAR],current+(earlier[VAR].values-history).mean(0),rtol=0,atol=1e-10)
    varied=app.copy(deep=True);varied[VAR].values[7,4]+=.81
    new=run(replace(ctx,sources=(EcoDataBundle(varied),)),g(method)).data.dataset
    assert np.max(abs(mapped(varied)-current))>.35
    assert np.max(abs(new[VAR]-final[VAR])).item()>.25
    extra=earlier.copy(deep=True);extra[VAR].values[:]+=.62
    fit_changed=run(C(app,dict(prior_resources=prior(old,extra))),g(method)).data.dataset
    np.testing.assert_allclose(fit_changed[VAR]-final[VAR],.62,rtol=0,atol=1e-9)
    assert np.array_equal(final.time,app.time)
    netcdf(final,VAR)

@pytest.mark.parametrize("bug,reason",[
    ("shift_points","support coordinates differ"),("shift_centres","support coordinates differ"),
    ("protected","train|Protected"),("lost_hour","complete increasing native UTC hourly"),("wrong_scale","matching units|Kelvin"),
    ("faux_grid_mean","original complete instantaneous UTC Kelvin"),("prebound","same-prefix earlier point-network replay"),
])
def test_points_grid_prior_rejects_unapproved_temporal_or_geometric_support(bug,reason):
    app,old,ref=fixture()
    if bug=="shift_points":old=old.assign_coords(lon=old.lon+.001)
    if bug=="shift_centres":ref=ref.assign_coords(lon=ref.lon+.001)
    if bug=="protected":ref.attrs["split"]="holdout"
    if bug=="lost_hour":app=app.isel(time=np.r_[0:14,15:len(app.time)])
    if bug=="wrong_scale":old[VAR].attrs["units"]="degC"
    if bug=="faux_grid_mean":ref[VAR].attrs["spatial_semantics"]="cell_mean"
    if bug=="prebound":
        earlier=run(C(old),graph(("map",A,["source:0"],dict(method="linear")))).data.dataset
        p=dict(training_reference=ref[VAR].assign_attrs(split="train"),historical_simulation=earlier[VAR].assign_attrs(split="train"),
               calibration_source_id=MODEL)
        with pytest.raises(ValueError,match=reason):
            run(C(app,p),g(SCALING,replay=False))
    else:
        with pytest.raises(ValueError,match=reason):
            run(C(app,dict(prior_resources=prior(old,ref))),g(SCALING))


@pytest.mark.parametrize("method",[SCALING,QDM])
def test_scanner_automatically_pairs_prior_point_network_with_independent_target_centres(tmp_path,method):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,old,ref=fixture(12*24)
    for name,ds in dict(app=app,model=old,obs=ref,geometry=geometry(True)).items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        needed="checked_grid" if row["name"]=="geometry.nc" else VAR
        j,field=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==needed)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        approved[fid]=dict(variable_name=needed,header=field.get("original_header",needed))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["geometry.nc"]]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    row=field_workflow_option(dict(graph=g(method,root=ids["app.nc"],replay=False),
                                  resource_bindings={"target_grid":ids["geometry.nc"]}),
                              dict(id="batch032-fixed-point-grid-prior",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]=={"historical_simulation":ids["model.nc"],"training_reference":ids["obs.nc"]}
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    product=field_workflows.selected_result(scan,row)
    report=product["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="not_scored"
    assert not report["resources"]["prior_graph_replay"]["used_application_values_for_fitting"]
    oracle=run(C(app,dict(prior_resources=prior(old,ref))),g(method)).data.dataset
    with xr.open_dataset(BytesIO(product["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[VAR],oracle[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.time,app.time)
