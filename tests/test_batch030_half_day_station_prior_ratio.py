"""Same true 12-hour precipitation depth and an independent earlier station profile."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run, graph, netcdf

VAR="rain"; A="temporal.semantic_resample"; B="bias.prior_series_ratio"; MODEL="native-12h-model-030"; LOC="fixed-same-station-030"

def source(start,days,kind):
    n=2*days
    starts=pd.date_range(start,periods=n,freq="12h").to_numpy()
    ends=starts+np.timedelta64(12,"h")
    x=np.arange(n)
    measured=kind in {"training_reference","holdout"}
    values=(5.1+1.4*np.sin(.14*x+.34)+.009*x if measured else 4.4+1.15*np.cos(.13*x)+.008*x)+.15*(x%2)
    role="measured" if measured else "simulation"
    d=xr.Dataset({VAR:(("time",),values,dict(units="mm",temporal_semantics="accumulation",data_kind="continuous",
                physical_variable="precipitation_amount",physical_definition="precipitation depth at the same fixed site over one 12h UTC interval",
                spatial_semantics="point" if measured else "point_estimate",time_basis="UTC")),
                "time_bounds":(("time","edges"),np.column_stack([starts,ends]))},
                coords=dict(time=starts,lat=30.12,lon=111.04),
                attrs=dict(time_basis="UTC",crs="EPSG:4326",entity_id=LOC,station_id=LOC,
                           source_role=role,source_id=f"independent-{kind}-030" if measured else MODEL))
    d.time.attrs.update(timezone="UTC",bounds="time_bounds")
    d.time.encoding["units"]=d.time_bounds.encoding["units"]="hours since 2000-01-01"
    if kind in {"training_reference","historical_simulation"}:
        d.attrs.update(ecodata_resource_role=kind,ecodata_resource_for=MODEL,ecodata_resource_variable=VAR,split="train",
                       ecodata_resource_provenance=role)
    return d

def context(app,history=None,ref=None):
    p=dict(prior_resources=dict(historical_simulation=history,training_reference=ref)) if history is not None else {}
    return AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",model_constraints=dict(unit="mm"),parameters=p)

def chain(root="source:0",replay=True):
    return graph(("day",A,[root],dict(target_time_frequency="1D")),
                 ("ratio",B,["day"],dict(replay_training_prefix=True) if replay else {}))

def test_054_real_independent_half_day_inputs_automatic_exact_daily_fit_and_reread():
    app,h,o=source("2025-07-01",42,"application"),source("2022-04-01",90,"historical_simulation"),source("2022-04-01",90,"training_reference")
    c=context(app,h,o)
    fit=run(c,chain())
    p=fit.report["resource_preparation"]["prior_graph_replay"]
    out=fit.data.dataset
    scalar=float(o[VAR].sum()/h[VAR].sum())
    assert out.attrs["calibration_signature"]=="prior_series_ratio" and p["training_records"]==90
    assert p["observed_source_id"]!=p["historical_source_id"] and p["replayed_both_independent_inputs"]
    np.testing.assert_allclose(out[VAR],app[VAR].values.reshape(-1,2).sum(1)*scalar,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(out.time_bounds,np.column_stack([app.time_bounds.values[::2,0],app.time_bounds.values[1::2,1]]))
    assert out[VAR].attrs["units"]=="mm" and out[VAR].attrs["spatial_semantics"]=="point_estimate"
    assert out.lat.item()==app.lat.item() and out.lon.item()==app.lon.item()
    moved=app.copy(deep=True);moved[VAR].values[19]+=.85
    changed=run(replace(c,sources=(EcoDataBundle(moved),)),chain()).data.dataset
    np.testing.assert_allclose(changed[VAR]-out[VAR],np.eye(42)[9]*.85*scalar,rtol=0,atol=1e-9)
    variant=o.copy(deep=True);variant[VAR].values[:]*=1.12
    earlier=run(context(app,h,variant),chain()).data.dataset
    np.testing.assert_allclose(earlier[VAR],out[VAR]*1.12,rtol=0,atol=1e-9)
    netcdf(out,VAR)

@pytest.mark.parametrize("fault,message",[
    ("missing","complete pairs"),("bad_unit","matching units|not a rate"),("station","different physical station|same station ID"),
    ("holdout","train|Protected"),("wrong_role","independent measured"),("overlap","end before"),("negative","finite nonnegative")])
def test_reject_noisy_or_invalid_halfday_claim_before_fitting(fault,message):
    app,h,o=source("2025-07-01",42,"application"),source("2022-04-01",90,"historical_simulation"),source("2022-04-01",90,"training_reference")
    if fault=="missing":h=h.isel(time=slice(1,None))
    if fault=="bad_unit":h[VAR].attrs["units"]="mm/day"
    if fault=="station":o=o.assign_coords(lon=o.lon+.00001)
    if fault=="holdout":o.attrs["split"]="final_test"
    if fault=="wrong_role":o.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if fault=="overlap":h=source("2025-07-01",90,"historical_simulation")
    if fault=="negative":o[VAR].values[3]=-5.
    with pytest.raises(ValueError,match=message):
        run(context(app,h,o),chain())

@pytest.mark.parametrize("wrong_acceptance",[None,"other_station"])
def test_054_scanner_locked_acceptance_keeps_exact_station_without_manual_binding(tmp_path,wrong_acceptance):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app=source("2025-07-01",42,"application")
    h=source("2022-04-01",90,"historical_simulation")
    o=source("2022-04-01",90,"training_reference")
    native=source("2025-07-01",42,"holdout")
    held=run(context(native),graph(("day",A,["source:0"],dict(target_time_frequency="1D")))).data.dataset
    held=held.assign_coords(lat=native.lat,lon=native.lon)
    held[VAR].attrs["physical_definition"]="Precipitation depth over one complete UTC calendar day at the verified station"
    held.attrs.update(source_role="independent_validation",split="holdout",ecodata_resource_provenance="measured")
    if wrong_acceptance:
        held=held.assign_coords(lon=held.lon+.02)
    held.time.encoding["units"]=held.time_bounds.encoding["units"]="hours since 2000-01-01"
    for name,ds in {"app":app,"old-model":h,"old-gauge":o,"holdout":held}.items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==VAR)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        approved[fid]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["holdout.nc"]]},
                                      {"target_unit":"mm","target_time_frequency":"1D"},approved)
    include_training_resources(scan,proto,approved)
    choice=field_workflow_option(dict(graph=chain(ids["app.nc"],False)),
                                dict(id="batch030-native-day-station-ratio",field_workflow_protocol=proto))
    assert choice["automatic_connections"][-1]["fields"]=={
        "historical_simulation":ids["old-model.nc"],"training_reference":ids["old-gauge.nc"]}
    field_workflows.verify(scan,[choice])
    assert choice["field_trial_passed"],choice["field_trials"]
    lock=scan["_workflow_sample_locks"][(choice["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    if wrong_acceptance:
        with pytest.raises(ValueError,match="同一真实站点"):
            field_workflows.selected_result(scan,choice)
        return
    product=field_workflows.selected_result(scan,choice)
    report=product["original_report"][0]
    proof=report["resources"]["prior_graph_replay"]
    assert proof["observed_source_id"]==o.attrs["source_id"]!=held.attrs["source_id"]
    assert proof["replayed_both_independent_inputs"]
    assert proof["training_records"]==90 and not proof["used_application_values_for_fitting"]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==len(lock.days)
    manual=run(context(app,h,o),chain()).data.dataset
    with xr.open_dataset(BytesIO(product["files"][0][1])) as reopened:
        np.testing.assert_array_equal(reopened.time_bounds,manual.time_bounds)
        np.testing.assert_allclose(reopened[VAR],manual[VAR],rtol=0,atol=1e-10)
        assert reopened.lat.item()==manual.lat.item() and reopened.lon.item()==manual.lon.item()
