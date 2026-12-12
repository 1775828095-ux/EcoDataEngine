"""Actual hourly point forecast, independent ground centres, same replay, no future data."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import run,graph,netcdf
from test_batch032_timed_point_grid_prior import C, A, MODEL, VAR, data, fixture, prior, geometry

B="bias.prior_series_affine"
def route(root="source:0",replay=True):
    return graph(("grid",A,[root],dict(method="linear")),
                 ("affine",B,["grid"],dict(replay_training_prefix=True) if replay else {}))

def test_094_real_earlier_matched_points_into_actual_positive_affine_and_readback():
    app,h,o=fixture()
    g=route(); c=C(app,dict(prior_resources=prior(h,o)))
    x=run(c,g)
    y=x.data.dataset
    proof=x.report["resource_preparation"]["prior_graph_replay"]
    corr=lambda d:run(C(d),dict(nodes=g["nodes"][:1],output="grid")).data.dataset
    old=corr(h); cur=corr(app)
    oo=o[VAR].values.ravel()
    a0,b0=np.polyfit(old[VAR].values.ravel(),oo,1)
    assert proof["matched_earlier_sample_pairs"]==96*9 and proof["training_records"]==96
    assert proof["historical_source_id"]==MODEL!=proof["observed_source_id"]
    assert proof["used_application_values_for_fitting"] is False
    assert y[VAR].attrs["spatial_semantics"]=="grid_estimate"
    np.testing.assert_allclose(y[VAR],cur[VAR]*a0+b0,rtol=0,atol=3e-10)
    change=app.copy(deep=True);change[VAR].values[7,4]+=.78
    m=run(replace(c,sources=(EcoDataBundle(change),)),g).data.dataset
    delta=(m[VAR]-y[VAR]).values[7,1,1]
    np.testing.assert_allclose(m[VAR]-y[VAR],(corr(change)[VAR]-cur[VAR])*a0,rtol=0,atol=1e-10)
    assert delta>.3
    ref=o.copy(deep=True);ref[VAR].values[:]+=.66
    independent=run(C(app,dict(prior_resources=prior(h,ref))),g).data.dataset
    np.testing.assert_allclose(independent[VAR]-y[VAR],.66,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(y.time,app.time)
    netcdf(y,VAR)
    print(json.dumps(dict(case=94,earlier_actual_pairs=864,app_values=432,A_only_moves_B_K=float(delta),
        independent_reference_only_moves_B_K=.66,NetCDF=True)))

@pytest.mark.parametrize("fault,error",[("shift","support coordinates differ"),("held","train|Protected"),
   ("flat","genuine varied"),("prebound","same-prefix earlier point-network replay"),("negative","positive identifiable"),
   ("raw_mean","original complete instantaneous UTC Kelvin")])
def test_094_rejects_scope_or_wrong_support_before_affine_fit(fault,error):
    app,h,o=fixture();g=route()
    p=dict(prior_resources=prior(h,o))
    if fault=="shift": p=dict(prior_resources=prior(h,o.assign_coords(lon=o.lon+.001)))
    if fault=="held": o.attrs["split"]="holdout"
    if fault=="flat": o[VAR].values[:,1,1]=280.
    if fault=="negative": o[VAR].values[:]=560.-o[VAR].values
    if fault=="raw_mean": o[VAR].attrs["temporal_semantics"]="interval_mean"
    if fault=="prebound":
        p=dict(fitted_state=xr.Dataset(dict(affine_slope=xr.DataArray(1.),affine_intercept=xr.DataArray(2.)),
            attrs=dict(calibration_source_id=MODEL,training_end=str(h.time.values[-1]),unit="K")))
        g=route(replay=False)
    with pytest.raises(ValueError,match=error):
        run(C(app,p),g)

@pytest.mark.parametrize("bad",[False,True])
def test_094_scanner_and_formal_ground_centres_are_never_relabelled(tmp_path,bad):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,h,o=fixture(12*24)
    held=data("2025-06-01",12*24,"holdout")
    if bad:held=held.assign_coords(lon=held.lon+.0002)
    for name,ds in dict(app=app,old=h,earlier=o,holdout=held,geometry=geometry(True)).items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,f in enumerate(scan["rows"],1):
        v="checked_grid" if f["name"]=="geometry.nc" else VAR
        j,item=next((j,z) for j,z in enumerate(f["fields"],1) if z["name"]==v)
        fid=f"D{i}.F{j}";ids[f["name"]]=fid
        approved[fid]=dict(variable_name=v,header=item.get("original_header",v))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["geometry.nc"],ids["holdout.nc"]]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    r=field_workflow_option(dict(graph=route(ids["app.nc"],replay=False),
                             resource_bindings={"target_grid":ids["geometry.nc"]}),
                             dict(id="Batch035-instant-centre-global-affine",field_workflow_protocol=proto))
    assert r["automatic_connections"][-1]["fields"]=={"historical_simulation":ids["old.nc"],"training_reference":ids["earlier.nc"]}
    field_workflows.verify(scan,[r]); assert r["field_trial_passed"],r["field_trials"]
    lock=scan["_workflow_sample_locks"][(r["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    if bad:
        with pytest.raises(ValueError,match="同一批时间和网格上配对"):
            field_workflows.selected_result(scan,r)
        return
    y=field_workflows.selected_result(scan,r)
    report=y["original_report"][0]; p=report["resources"]["prior_graph_replay"]
    assert p["observed_source_id"]==o.attrs["source_id"]!=held.attrs["source_id"] and not p["used_application_values_for_fitting"]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==len(lock.days)*24*9
    manual=run(C(app,dict(prior_resources=prior(h,o))),route()).data.dataset
    with xr.open_dataset(BytesIO(y["files"][0][1])) as actual:
        np.testing.assert_allclose(actual[VAR],manual[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(actual.time,app.time)
        assert actual[VAR].attrs["spatial_semantics"]=="grid_estimate"
