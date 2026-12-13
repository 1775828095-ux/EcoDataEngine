"""Independent native point forecast history and genuine measured target centres."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import LinearNDInterpolator

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph,netcdf
from test_batch032_timed_point_grid_prior import C,A,MODEL,VAR,XY,LAT,LON,fixture,prior,geometry,data

DQM="bias.xsdba_dqm"

def route(root="source:0",replay=True):
    return graph(("grid",A,[root],dict(method="linear")),
           ("eqm",DQM,["grid"],dict(nquantiles=10,**({"replay_training_prefix":True} if replay else {}))))

def test_095_dqm_uses_true_fixed_point_history_replayed_to_independent_real_measured_centres():
    d,h,o=fixture()
    c=C(d,dict(prior_resources=prior(h,o)))
    result=run(c,route());y=result.data.dataset
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["training_records"]==96 and proof["historical_source_id"]==MODEL!=proof["observed_source_id"]
    assert proof["verified_centre_calibration"]==DQM and proof["verified_independent_centre_measurements"]
    assert proof["used_application_values_for_fitting"] is False and y[VAR].shape==(48,3,3)
    target=np.column_stack([x.ravel() for x in np.meshgrid(LON,LAT)])
    calc=lambda d:LinearNDInterpolator(XY,d[VAR].values.T)(target).T.reshape(-1,3,3)
    mapped=run(C(d),graph(("grid",A,["source:0"],dict(method="linear")))).data.dataset
    np.testing.assert_allclose(mapped[VAR],calc(d),rtol=0,atol=1e-10)
    altered=d.copy(deep=True);altered[VAR].values[7,4]+=.78
    chg=run(replace(c,sources=(EcoDataBundle(altered),)),route()).data.dataset
    true_move=float((chg[VAR]-y[VAR]).values[7,1,1]);assert true_move>.3
    independent=o.copy(deep=True);independent[VAR].values[:]+=.63
    z=run(C(d,dict(prior_resources=prior(h,independent))),route()).data.dataset
    np.testing.assert_allclose(z[VAR]-y[VAR],.63,rtol=0,atol=1e-9)
    assert y[VAR].attrs["spatial_semantics"]=="grid_estimate" and np.isfinite(y[VAR]).all()
    np.testing.assert_array_equal(y.time,d.time)
    netcdf(y,VAR)
    print(json.dumps(dict(case=95,verdict="N",actual_prior_measured_centre_pairs=864,current_values=432,only_A_moves_B_K=true_move,
        independently_varied_prior_measurement_B_K=.63,netcdf=True)))

@pytest.mark.parametrize("fault,error",[("shift","support coordinates differ"),("held","train|Protected"),
    ("stale","same-prefix earlier point-network replay"),("flat","genuine varied"),
    ("loss","complete increasing native UTC hourly"),("wrong_clock","complete instantaneous UTC Kelvin")])
def test_095_never_launders_held_or_shifted_inputs(fault,error):
    d,h,o=fixture();p=dict(prior_resources=prior(h,o))
    if fault=="shift":p=dict(prior_resources=prior(h,o.assign_coords(lon=o.lon+.001)))
    elif fault=="held":o.attrs["split"]="holdout"
    elif fault=="flat":o[VAR].values[:,1,1]=282.
    elif fault=="loss":h=h.isel(time=np.r_[0:12,13:96]);p=dict(prior_resources=prior(h,o))
    elif fault=="wrong_clock":o[VAR].attrs["temporal_semantics"]="interval_mean"
    elif fault=="stale":
        previous=run(C(h),graph(("grid",A,["source:0"],dict(method="linear")))).data.dataset
        p=dict(historical_simulation=previous[VAR].assign_attrs(split="train"),training_reference=o[VAR].assign_attrs(split="train"),
            calibration_source_id=MODEL)
    with pytest.raises(ValueError,match=error):
        run(C(d,p),route(replay=fault!="stale"))

@pytest.mark.parametrize("invalid",[False,True])
def test_095_scanner_automatically_refits_then_formal_locked_score_uses_only_held_same_location_ground_truth(tmp_path,invalid):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    d,h,o=fixture(12*24); held=data("2025-06-01",12*24,"holdout")
    if invalid: held=held.assign_coords(lon=held.lon+.002)
    for name,ds in dict(app=d,old=h,earlier=o,holdout=held,geometry=geometry(True)).items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,f in enumerate(scan["rows"],1):
        v="checked_grid" if f["name"]=="geometry.nc" else VAR
        j,x=next((j,x) for j,x in enumerate(f["fields"],1) if x["name"]==v)
        fid=f"D{i}.F{j}";ids[f["name"]]=fid;approved[fid]=dict(variable_name=v,header=x.get("original_header",v))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["geometry.nc"],ids["holdout.nc"]]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    row=field_workflow_option(dict(graph=route(ids["app.nc"],False),
        resource_bindings={"target_grid":ids["geometry.nc"]}),dict(id="B038-fixed-point-DQM-independent-real-centres",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]=={"historical_simulation":ids["old.nc"],
        "training_reference":ids["earlier.nc"]}
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    if invalid:
        with pytest.raises(ValueError,match="同一批时间和网格上配对"):
            field_workflows.selected_result(scan,row)
        return
    product=field_workflows.selected_result(scan,row)
    info=product["original_report"][0];p=info["resources"]["prior_graph_replay"]
    assert p["observed_source_id"]==o.attrs["source_id"]!=held.attrs["source_id"] and not p["used_application_values_for_fitting"]
    assert info["formal_acceptance"]["score"]["status"]=="scored"
    assert info["formal_acceptance"]["score"]["pairs"]==len(lock.days)*24*9
    control=run(C(d,dict(prior_resources=prior(h,o))),route()).data.dataset
    with xr.open_dataset(BytesIO(product["files"][0][1])) as actual:
        np.testing.assert_allclose(actual[VAR],control[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(actual.time,d.time)
        assert actual[VAR].attrs["spatial_semantics"]=="grid_estimate"
