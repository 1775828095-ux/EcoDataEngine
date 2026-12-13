"""Exact finite cubic center, actual area, and native four-center statistics."""
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import run,netcdf
from test_remediation001_spatial_quantile_prior import datasets as area_data,TARGET,VAR
from test_remediation002_spatial_quantile import fixture,setup,route

QDM="bias.xsdba_qdm"
DQM="bias.xsdba_dqm"
LEGACY="spatial.conservative"
CUBIC="spatial.xarray_cubic"
MEAN="spatial.xarray_mean"
MEDIAN="spatial.xarray_median"
CASES=[("06-049",CUBIC,QDM,"cubic"),("06-079",MEAN,QDM,"mean"),
       ("07-004",LEGACY,DQM,"area"),("07-019",MEDIAN,QDM,"median")]


def full(mode,variant):
    if mode=="area":
        return (*area_data("spatial.regrid.conservative",variant),TARGET)
    (a,p,r,h),g=fixture("cubic" if mode=="cubic" else "min",variant)
    return a,p,r,h,g


@pytest.mark.parametrize("ident,a,b,mode",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_actual_spatial_changed_field_and_early_reference_each_drive_result(ident,a,b,mode,variant):
    app,hist,gauge,_,g=full(mode,variant)
    native=app.copy(deep=True)
    c=setup(app,hist,gauge,g)
    first=run(c,route(a)).data.dataset
    got=run(c,route(a,b));product=got.data.dataset
    proof=got.report["resource_preparation"]["prior_graph_replay"]
    support=proof["verified_native_spatial_quantile"]
    assert proof["operations"]==[a] and proof["training_records"]==len(hist.time)
    assert proof["observed_source_id"]!=proof["historical_source_id"]
    assert not support["used_acceptance_labels_for_fitting"] and support["uses_unlabeled_application_distribution_for_adjustment"]
    assert product.attrs["bias_adjustment_applied"]==b and float(abs(first[VAR]-product[VAR]).max())>.1
    if mode=="area":
        assert support["exact_actual_cell_footprint"] and support["actual_observed_area"]
        for dim in ("lat_bnds","lon_bnds"):np.testing.assert_array_equal(product[dim],gauge[dim])
        assert product[VAR].attrs["spatial_semantics"]=="cell_mean"
    elif mode=="cubic":
        assert support["centre_method"]=="cubic" and support["independent_spline_check_executed"]
        assert support["independent_direct_spline_max_error_K"]<.020
        assert support["no_extrapolation"] and support["actual_observed_area"] is False
    else:
        assert support["sample_statistic"]==mode and support["source_members_per_output"]==4
        assert not support["actual_observed_area"] and product[VAR].attrs["spatial_statistic"]=="sample_"+mode
        assert product[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    native[VAR].values[9,:2,:2]+=.86
    m=gauge.copy(deep=True);m[VAR].values[:]+=.46
    qa=run(setup(native,hist,gauge,g),route(a,b)).data.dataset
    pr=run(setup(app,hist,m,g),route(a,b)).data.dataset
    af=float(abs(qa[VAR]-product[VAR]).max());mf=float(abs(pr[VAR]-product[VAR]).max())
    assert min(af,mf)>.18
    netcdf(product,VAR)
    print(json.dumps(dict(case=ident,variant=variant,A_only_K=af,earlier_independent_K=mf,
        support=mode,earlier_paired_days=len(hist.time),later_days=len(app.time),readback=True)))


@pytest.mark.parametrize("ident,a,b,mode",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("shift","exact disjoint|centres"),
    ("wrong_footprint_type","actual declared spatial support"),
    ("stale","pre-fitted state"),("no_replay","actual same-operator earlier replay"),
])
def test_spatial_directories_do_not_establish_same_support(ident,a,b,mode,fault,reason):
    app,hist,ref,_,g=full(mode,0)
    more={}
    if fault=="held":ref.attrs["split"]="holdout"
    if fault=="shift":ref=ref.assign_coords(lon=ref.lon+.003)
    if fault=="wrong_footprint_type":ref[VAR].attrs["spatial_semantics"]="point" if mode=="area" else "cell_mean"
    if fault=="stale":more["fitted_state"]=xr.Dataset()
    with pytest.raises(ValueError,match=reason):
        run(setup(app,hist,ref,g,**more),route(a,b,replay=fault!="no_replay"))


def test_cubic_does_not_read_outside_original_points():
    a,h,m,_,g=full("cubic",0)
    g=g.assign_coords(lon=[109.0,*g.lon.values[1:]])
    m=m.assign_coords(lon=g.lon)
    with pytest.raises(ValueError,match="outside|inside|nonfinite"):
        run(setup(a,h,m,g),route(CUBIC,QDM))


@pytest.mark.parametrize("ident,a,b,mode",CASES)
def test_actual_desktop_prior_matching_uses_only_declared_geometry(tmp_path,ident,a,b,mode):
    app,hist,ref,_,g=full(mode,1)
    gm=g.assign(geom=(("lat","lon"),np.ones((len(g.lat),len(g.lon))),{"units":"1"}))
    for name,ds in dict(app=app,hist=hist,ref=ref,geometry=gm).items():ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path);ids,review={},{}
    for i,row in enumerate(scan["rows"],1):
        name="geom" if row["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        ids[row["name"]]=key=f"D{i}.F{j}";review[key]=dict(variable_name=name,header=f.get("original_header",name))
    p=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["geometry.nc"]]},{"target_unit":"K"},review)
    include_training_resources(scan,p,review)
    spec=route(a,b,replay=False);spec["nodes"][0]["parents"]=[ids["app.nc"]]
    x=field_workflow_option(dict(graph=spec,resource_bindings={"target_grid":ids["geometry.nc"]}),
                           dict(id="cycle006-exact-desktop",field_workflow_protocol=p))
    assert x["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["ref.nc"])
    field_workflows.verify(scan,[x]);assert x["field_trial_passed"],x["field_trials"]
    lock=scan["_workflow_sample_locks"][(x["task"],VAR)]
    assert len(lock.days)>=8 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    res=field_workflows.selected_result(scan,x)
    assert res["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    direct=run(setup(app,hist,ref,g),route(a,b)).data.dataset
    with xr.open_dataset(BytesIO(res["files"][0][1])) as read:
        xr.testing.assert_allclose(read[VAR],direct[VAR],atol=1e-9)
        np.testing.assert_array_equal(read.time_bounds,app.time_bounds)
    print(json.dumps(dict(case=ident,desktop_autopair=True,locked_days=len(lock.days),formal_accuracy_not_scored=True,readback=True)))
