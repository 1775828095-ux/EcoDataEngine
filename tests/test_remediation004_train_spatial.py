"""Exact nearest/warp, centre statistics, and true bounded area scopes."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import netcdf,run
from test_remediation001_spatial_quantile_prior import datasets as area_inputs, TARGET, VAR
from test_remediation002_spatial_quantile import fixture as other_inputs, setup
from test_remediation003_train_spatial import new_fixture,path

MIN="spatial.xarray_min"
MED="spatial.xarray_median"
AREA="spatial.regrid.conservative"
OLD_AREA="spatial.conservative"
NEAR="spatial.regrid.nearest"
OLD_NEAR="spatial.nearest"
WARP="bridge.reproject_crs"
QDM="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"

CASES=[
 ("04-029",MIN,SCALING,"min"),
 ("04-049",NEAR,EQM,"nearest"),
 ("04-074",MIN,EQM,"min"),
 ("04-089",WARP,DQM,"warp"),
 ("04-094",MED,EQM,"median"),
 ("04-099",AREA,QDM,"area"),
 ("05-009",OLD_AREA,SCALING,"area"),
 ("05-019",OLD_NEAR,QDM,"nearest"),
]

def data(mode,variant):
    if mode in {"median","warp"}:
        return new_fixture(mode,variant)
    if mode=="area":
        return (*area_inputs(AREA,variant),TARGET)
    pair,g=other_inputs(mode,variant)
    return (*pair,g)


@pytest.mark.parametrize("case,a,b,mode",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_two_complete_alternatives_have_real_A_and_independent_reference_effects(case,a,b,mode,variant):
    app,hist,ref,_,g=data(mode,variant)
    c=setup(app,hist,ref,g)
    first=run(c,path(a)).data.dataset
    result=run(c,path(a,b));out=result.data.dataset
    assert out.attrs["bias_adjustment_applied"]==b and float(abs(first[VAR]-out[VAR]).max())>.1
    k=result.report["resource_preparation"]["prior_graph_replay"]
    evidence=k["verified_native_spatial_quantile"]
    assert k["operations"]==[a] and k["historical_source_id"]!=k["observed_source_id"]
    assert k["training_records"]==len(hist.time) and not k["used_application_values_for_fitting"]
    assert evidence["actual_application_and_earlier_kernels_checked"]
    if mode=="area":
        assert evidence["exact_actual_cell_footprint"] and evidence["actual_observed_area"]
        assert out[VAR].attrs["spatial_semantics"]=="cell_mean"
        for name in ("lat_bnds","lon_bnds"):
            np.testing.assert_array_equal(out[name],ref[name])
    else:
        assert evidence["actual_observed_area"] is False
        assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
        if mode in {"min","median"}:assert out[VAR].attrs["spatial_statistic"]=="sample_"+mode
        if mode=="warp":assert evidence["true_crs_warp"] and evidence["source_crs"]=="EPSG:3857" and evidence["target_crs"]=="EPSG:4326"
    moved=app.copy(deep=True);moved[VAR].values[8,:2,:2]+=.83
    changed=run(setup(moved,hist,ref,g),path(a,b)).data.dataset
    a_effect=float(abs(changed[VAR]-out[VAR]).max());assert a_effect>.25
    gauge=ref.copy(deep=True);gauge[VAR].values[:]+=.49
    actual_ref=run(setup(app,hist,gauge,g),path(a,b)).data.dataset
    obs_effect=float(abs(actual_ref[VAR]-out[VAR]).max())
    assert obs_effect==pytest.approx(.49,abs=1e-9)
    netcdf(out,VAR)
    reopened,_=artifact(out,"same-a-b-support.nc",VAR)
    with xr.open_dataset(BytesIO(reopened[1])) as nc:
        for p in ("lon_bnds","lat_bnds") if mode=="area" else ():
            np.testing.assert_array_equal(nc[p],out[p])
    print(json.dumps(dict(case=case,variant=variant,A_only_K=a_effect,independent_ref_K=obs_effect,
          matched_pairs=len(hist.time),application_days=len(app.time),readback=True,
          support=mode,not_using_application_to_fit=True)))


@pytest.mark.parametrize("case,a,b,mode",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("mis_support","actual declared spatial support"),
    ("wrong_grid","exact .*centres|exact disjoint 2x2"),("stale","pre-fitted state"),
    ("no_replay","actual same-operator earlier replay"),
])
def test_wrong_support_or_held_are_never_used(case,a,b,mode,fault,reason):
    app,hist,ref,_,g=data(mode,0)
    if fault=="held":ref.attrs["split"]="holdout"
    if fault=="wrong_grid":ref=ref.assign_coords(lon=ref.lon+.005)
    if fault=="mis_support":ref[VAR].attrs["spatial_semantics"]="point" if mode=="area" else "cell_mean"
    c=setup(app,hist,ref,g)
    if fault=="stale":c=replace(c,parameters=dict(c.parameters,fitted_state=xr.Dataset()))
    if fault=="no_replay":
        c=replace(c,parameters=dict(c.parameters,training_reference=ref[VAR].assign_attrs(split="train"),
                                    historical_simulation=hist[VAR].assign_attrs(split="train")))
    with pytest.raises(ValueError,match=reason):
        run(c,path(a,b,replay=fault!="no_replay"))


@pytest.mark.parametrize("step,consumer",[(AREA,QDM),(OLD_AREA,SCALING)])
def test_real_area_route_rejects_different_explicit_footprint(step,consumer):
    app,hist,ref,_,g=data("area",0)
    ref.lat_bnds.values[:]+=.006
    with pytest.raises(ValueError,match="Declared spatial bounds disagree"):
        run(setup(app,hist,ref,g),path(step,consumer))


@pytest.mark.parametrize("case,a,b,mode",CASES)
def test_ordinary_desktop_auto_binds_prior_on_given_graph_without_claiming_accuracy(tmp_path,case,a,b,mode):
    app,old,obs,_,g=data(mode,1)
    files=dict(app=app,earlier=old,observed=obs)
    if a!=WARP:
        files["geometry"]=g.assign(target_mesh=(("lat","lon"),np.ones((g.sizes["lat"],g.sizes["lon"])),dict(units="1")))
    for key,ds in files.items():ds.to_netcdf(tmp_path/(key+".nc"))
    scan,_=Scanner().scan(tmp_path);ids={};review={}
    for i,r in enumerate(scan["rows"],1):
        name="target_mesh" if r["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==name)
        ids[r["name"]]=q=f"D{i}.F{j}";review[q]=dict(variable_name=name,header=f.get("original_header",name))
    p=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"]]+([ids["geometry.nc"]] if a!=WARP else [])},
                                  {"target_unit":"K"},review)
    include_training_resources(scan,p,review)
    flow=path(a,b,replay=False);flow["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=flow,resource_bindings={"target_grid":ids["geometry.nc"]} if a!=WARP else {}),
              dict(id="cycle004-exact-desktop",field_workflow_protocol=p))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["earlier.nc"],training_reference=ids["observed.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)>=8 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    direct=run(setup(app,old,obs,g),path(a,b)).data.dataset
    with xr.open_dataset(BytesIO(final["files"][0][1])) as nc:
        xr.testing.assert_allclose(nc[VAR],direct[VAR],atol=1e-10)
        np.testing.assert_array_equal(nc.time_bounds,app.time_bounds)
    print(json.dumps(dict(case=case,desktop_autopair=True,locked_days=len(lock.days),formal_accuracy_not_scored=True,readback=True)))
