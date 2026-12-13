"""C13 #12-029 and #12-039: actual current and chronological grid predictors."""
from hashlib import sha256
from io import BytesIO
import json,re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import verify,selected_result
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from test_batch021_history_output_directions import graph,run
from test_remediation50_cycle008_honest_points import step
from test_remediation50_cycle008_conservative_station import fixture,declare,V,APP,OLD,PRIOR,POINT,MODEL,GEOMETRY,DF

CASES={"12-029":"spatial.xarray_mean","12-039":"spatial.bilinear"}
RATIO="bias.prior_series_ratio"


def setup(folder,case,alt,only_a=0.,only_b=0.,fault=None,explicit=False):
    _,_,app,older,unused,gauge,g0=fixture(folder,alt=alt)
    app[V].attrs.update(spatial_semantics="grid_estimate")
    older[V].attrs.update(spatial_semantics="grid_estimate")
    def strip(d):
        d=d.drop_vars(["lat_bounds","lon_bounds"])
        for ax in ("lat","lon"):
            d[ax].attrs.pop("bounds",None)
            d[ax].encoding.pop("bounds",None)
        return d
    if case=="12-029":
        y=app.lat.values.reshape(3,2).mean(axis=1)
        x=app.lon.values.reshape(3,2).mean(axis=1)
        centre=dict(lat=y,lon=x)
        site=dict(lat=[y[1]+.015],lon=[x[1]+.011])
        target=declare(xr.Dataset({"geometry":(("lat","lon"),np.zeros((3,3)))},
           coords=centre,attrs=g0.attrs),centre,dict(lat=.8,lon=.8))
        app[V].values[8,2,2]+=only_a
        native_mode=lambda q:q[V].values.reshape(len(q.time),3,2,3,2).mean(axis=(2,4))[:,1,1]
    else:
        app,older=map(strip,(app,older))
        y0=float(app.lat.values[2])+.13
        x0=float(app.lon.values[2])+.12
        centre=dict(lat=[y0-.36,y0,y0+.36],lon=[x0-.38,x0,x0+.38])
        site=dict(lat=[y0],lon=[x0])
        target=xr.Dataset({"geometry":(("lat","lon"),np.zeros((3,3)))},coords=centre,attrs=g0.attrs)
        app[V].values[8,3,2]+=only_a
        native_mode=lambda q:q[V].interp(lat=y0,lon=x0,method="linear").values
    gauge=gauge.assign_coords(**site)
    x_train=native_mode(older)
    y_train=1.23*x_train+.51+.115*np.sin(.49*np.arange(len(x_train)))+only_b
    gauge[V].values[:,0,0]=y_train
    gauge.attrs.update(ecodata_resource_for=MODEL,ecodata_resource_variable=V)
    for d in (older,gauge):
        d.attrs["training_end"]=str(pd.Timestamp(d.time.values[-1]))
    predicted=native_mode(app)*float(y_train.sum()/x_train.sum())
    xy={k:float(gauge[k].item()) for k in ("lat","lon")}
    raw=lambda d:d[V].sel(**xy,method="nearest").values
    u=app.drop_dims(["lat","lon"]).assign_coords(**xy)
    u[V]=(("time",),raw(app),{**app[V].attrs,"spatial_semantics":"point_estimate","source_role":"model_estimate"})
    u.attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="model_estimate",source_id="original-native-point-bypass")
    state=xr.Dataset({"mean_ratio":xr.DataArray(y_train.sum()/raw(older).sum())},
        attrs=dict(calibration_source_id=u.attrs["source_id"],unit="mm/day",training_end=str(pd.Timestamp(older.time.values[-1]))))
    bc=AlgorithmContext((EcoDataBundle(u),),V,"continuous",parameters={"fitted_state":state})
    bypass=run(bc,graph(step("b",RATIO,["source:0"]))).data.dataset[V].values
    if fault=="alias-held":
        bound=older.time.attrs["bounds"]
        older=older.rename({bound:"linked_real_day_limits"})
        older.time.attrs["bounds"]="linked_real_day_limits"
        older.linked_real_day_limits.attrs["phase"]="holdout"
    if fault=="wrong-utc":
        tt=gauge.time.copy(deep=True);gauge.coords["time"]=tt+np.timedelta64(1,"D")
        gauge.time.attrs.update(tt.attrs);gauge.time_bounds.values[:]+=np.timedelta64(1,"D")
        gauge.attrs["training_end"]=str(pd.Timestamp(gauge.time.values[-1]))
    if fault=="wrong-role":
        gauge.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if fault=="wrong-site":
        gauge.coords["lat"]=[float(gauge.lat.item())+(.03 if case=="12-039" else 1.99)]
    if fault=="bin-broken":
        target.lat_bounds.values[0,1]+=.06
    if fault=="extrapolated":
        target.coords["lon"]=np.array(target.lon.values)+1.6
    for d,name in ((app,APP),(older,OLD),(gauge,PRIOR),(target,GEOMETRY)):
        if "time" in d.coords:
            d.time.encoding["units"]="days since 2000-01-01"
            d[d.time.attrs.get("bounds","time_bounds")].encoding["units"]="days since 2000-01-01"
        d.to_netcdf(folder/name)
    scan,_=Scanner().scan(folder)
    ids={r["name"]:next(f"D{i}.F{k}" for k,f in enumerate(r["fields"],1) if f["name"] in {V,"geometry"})
         for i,r in enumerate(scan["rows"],1) if r["name"] not in {POINT,DF}}
    protocol=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    opts=dict(graph=dict(nodes=[dict(id="A",algorithm=CASES[case],parents=[ids[APP]],parameters={}),
         dict(id="B",algorithm=RATIO,parents=["A"],parameters={})],output="B"))
    if explicit:
        opts["resource_bindings"]={"target_grid":ids[GEOMETRY]}
    row=field_workflow_option(opts,dict(id="C13-centres-to-independent-station-ratio",field_workflow_protocol=protocol))
    return scan,row,app,predicted,bypass


def observed(folder,case,alt,**edit):
    scan,recipe,app,expected,bypass=setup(folder,case,alt,**edit)
    before={p:sha256((folder/p).read_bytes()).hexdigest() for p in (DF,PRIOR)}
    verify(scan,[recipe]);assert recipe["field_trial_passed"],recipe["field_trials"][-1]
    made=selected_result(scan,recipe); proof,=made["original_report"]
    assert proof["output_read_back"] and (proof.get("formal_acceptance") or {}).get("score",{}).get("status")!="scored"
    report=proof["trace"][-1]["outputs"]["field"]["metadata"]["task_resources"]["prior_graph_replay"]
    assert report["operations"]==[CASES[case]] and not report["used_acceptance_labels_for_fitting"]
    label=report["verified_native_grid_statistic_station_covariate"]
    assert label["model_input_support"]==("center_sample_mean" if case=="12-029" else "bilinear_center_estimate")
    assert label["no_observation_manufactured"] and label["reused_same_earlier_native_operation"]
    with xr.open_dataset(BytesIO(made["files"][0][1])) as out:
        values=out[V].values[:,0,0].copy()
        np.testing.assert_allclose(values,expected,rtol=0,atol=2.e-8)
        np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
        assert out[V].attrs["spatial_semantics"]=="point_estimate" and out.attrs["source_role"]=="model_estimate"
    assert all(sha256((folder/p).read_bytes()).hexdigest()==h for p,h in before.items())
    return values,bypass


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize("case",CASES)
def test_C13_qualified_original_centre_predictor_moves_new_station_values(tmp_path,case,alt):
    base,raw=observed(tmp_path/"base",case,alt)
    a,ra=observed(tmp_path/"only_non_nearest_A_value",case,alt,only_a=1.31)
    b,_=observed(tmp_path/"only_earlier_B_gauge_values",case,alt,only_b=.54)
    np.testing.assert_allclose(raw,ra,rtol=0,atol=1.e-12)
    assert np.flatnonzero(abs(a-base)>1.e-9).tolist()==[8]
    results=[float(abs(z-base).max()) for z in (a,b,raw)]
    assert min(results)>.03
    print("REM50C13 "+json.dumps(dict(original_id=case,alt=alt,A_only=results[0],B_prior_gauge_only=results[1],
       actual_B_bypass=results[2],sample_bin_not_area=case=="12-029",true_same_survey_site=True,
       model_estimate_not_measured=True,locked_unchanged=True,NC=True,desktop=True)))


@pytest.mark.parametrize("case,fault,msg",[
    ("12-029","alias-held","evaluation"),("12-029","bin-broken","bound|bin|geometry"),
    ("12-029","wrong-utc","UTC|history"),("12-029","wrong-role","measured"),
    ("12-039","alias-held","evaluation"),("12-039","extrapolated","inside|interior"),
    ("12-039","wrong-site","unique actual bilinear target"),("12-039","wrong-utc","UTC|history"),
])
def test_C13_centres_never_replay_held_wrong_clock_support_or_site(tmp_path,case,fault,msg):
    data,row,*_=setup(tmp_path/"invalid",case,False,fault=fault)
    verify(data,[row]);assert not row["field_trial_passed"]
    assert re.search(msg,row["field_trials"][-1]["failure"]["reason"],re.I),row["field_trials"][-1]


def test_C13_mean_refuses_impossible_target_before_spatial_kernel(tmp_path):
    from ecodata.algorithms import native_grid_station_prior as native

    _,_,model,_,_,_,_=fixture(tmp_path/"actual-model",alt=False)
    model[V].attrs["spatial_semantics"]="grid_estimate"
    # A metadata-size contradiction without allocating a giant array or
    # probing memory exhaustion: each complete bin needs at least two
    # true originals per spatial axis. Six sources cannot support six bins.
    geo=model[["lat_bounds","lon_bounds"]].assign_attrs(crs="EPSG:4326")
    c=AlgorithmContext((EcoDataBundle(model),),V,"continuous",parameters={"target_grid":geo})
    with pytest.raises(ValueError,match="real nested-cell or bounded output budget"):
        native.stage(c,native.MEAN)
