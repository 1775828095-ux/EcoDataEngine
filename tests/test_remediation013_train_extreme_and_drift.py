"""C13 numerical tails on true measured support + checked live sample-mean drift."""
from dataclasses import replace
import json
import os
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_remediation002_spatial_quantile import setup
from test_remediation009_train_desktop import scan_graph
from test_remediation009_train_median_extreme import samples,VAR
from test_remediation010_train_desktop import check_result
from test_remediation012_station_routes import surface,change,disk,emit
from ecodata.algorithms.metpy_measured_residual import RESOURCE,RESULT_TARGET

BASE=os.getenv("C013_BASE")=="1"
MEAN="spatial.xarray_mean"
BIL="spatial.regrid.bilinear"
EXT="bias.xsdba_extreme"
UNI="station.pykrige_universal"
CASES={"12-054":MEAN,"12-084":BIL}

def measured_at_target(ds, geometry, alt):
    # Independent synthetic instruments sampled at their actual target
    # coordinates, not a transform of any forecast or gridded area average.
    j=np.arange(ds.time.size);rng=np.random.default_rng(23417+alt)
    h=.48+.76*np.sin(j*.37)+.51*np.cos(j*.12)
    for k in range(4,len(j)-4,7):
        h[k:k+4]+=np.array([.31,1.,.49,.23])*(7.+rng.weibull(1.6)*10.)
    lat,lon=np.meshgrid(geometry.lat.values,geometry.lon.values,indexing="ij")
    temp=286.53+h[:,None,None]+.3*(lon-lon.min())-.24*(lat-lat.min())+.11*np.cos(.15*j[:,None,None]+lat+lon)
    old=ds.drop_vars(VAR).drop_dims(("lat","lon")).assign_coords(lat=geometry.lat,lon=geometry.lon)
    return old.assign({VAR:(("time","lat","lon"),temp,{**ds[VAR].attrs,"spatial_semantics":"point"})})

def extreme_case(identifier,k,desktop=False):
    app,h,r,geometry=samples(k)
    if identifier=="12-084":
        geometry=xr.Dataset(coords={s:np.linspace(app[s].values[0]+.046,app[s].values[-1]-.066,2)
                                   for s in ("lat","lon")},attrs=dict(crs="EPSG:4326",source_id=f"real bilinear targets {k}"))
        r=measured_at_target(r,geometry,k)
    geometry=geometry.assign_attrs(source_id=f"unique physical targets {identifier}-{k}")
    if desktop:
        n=785+k
        t=app.time.values[0]+np.arange(n)*np.timedelta64(1,"D")
        old=app
        app=app.isel(time=np.arange(n)%app.time.size).assign_coords(time=t)
        app["time_bounds"]=(("time","bounds"),np.c_[t,t+np.timedelta64(1,"D")])
        app.time.attrs.update(old.time.attrs)
        app.time.encoding["units"]=app.time_bounds.encoding["units"]="days since 2000-01-01"
    return app,h,r,geometry

def extremes(identifier):
    return graph(("A",CASES[identifier],["source:0"],{}),
                 ("B",EXT,["A"],dict(replay_training_prefix=True,nquantiles=10,adjustment_kind="+",
                                   cluster_thresh="290 K",q_thresh=.75,frac=.30,power=1.)))

@pytest.mark.parametrize("identifier",CASES)
@pytest.mark.parametrize("k",[0,1])
def test_actual_supported_temperature_tails(identifier,k):
    d,h,r,g=extreme_case(identifier,k);edge=extremes(identifier)
    def run_result(app=d,truth=r):return run(setup(app,h,truth,g),edge)
    a=run(setup(d,h,r,g),graph(("A",CASES[identifier],["source:0"],{}))).data.dataset
    if BASE:
        netcdf(a,VAR)
        with pytest.raises(ValueError,match="ExtremeValues needs") as ex:run_result()
        print(json.dumps(dict(phase="old",id=identifier,k=k,refusal=str(ex.value),NC=True)))
        return
    result=run_result();o=result.data.dataset
    assert o[VAR].attrs["areal_support_status"]=="unverified_centre_estimate" and abs(o[VAR]-a[VAR]).max()>.17
    receipt=result.report["resource_preparation"]["prior_graph_replay"]
    p=receipt["verified_native_spatial_quantile"]
    assert receipt["operations"]==[CASES[identifier]] and receipt["historical_source_id"]!=receipt["observed_source_id"]
    assert p["actual_application_and_earlier_kernels_checked"] and not p["actual_observed_area"]
    assert not p["used_acceptance_labels_for_fitting"] and not receipt["used_application_values_for_fitting"]
    assert p["uses_unlabeled_application_distribution_for_adjustment"]
    if identifier=="12-054":
        assert p["sample_statistic"]=="mean" and p["source_members_per_output"]==4
        assert o[VAR].attrs["spatial_statistic"]=="sample_mean"
    else:
        assert p["centre_method"]=="linear" and p["independently_measured_at_exact_target_centres"] and p["no_extrapolation"]
        assert backend_report(result,EXT)["verified_per_centre_bilinear_estimate_tail"]
    pos=int(a[VAR].values[:,0,0].argmax())
    another=d.copy(deep=True);another[VAR].values[pos,:2,:2]+=2.1
    other_obs=r.copy(deep=True);w=2 if identifier=="12-054" else 1
    other_obs[VAR].values[:,:w,:w]+=.59
    ax=run_result(app=another).data.dataset[VAR]-o[VAR]
    bx=run_result(truth=other_obs).data.dataset[VAR]-o[VAR]
    da=float(abs(ax[pos,0,0]));db=float(abs(bx[:,0,0]).max())
    assert min(da,db)>.16
    for trace in [ax,bx]:
        np.testing.assert_allclose(trace[:,1:,:],0.,atol=1e-10,rtol=0)
        np.testing.assert_allclose(trace[:,:,1:],0.,atol=1e-10,rtol=0)
    netcdf(o,VAR)
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds)
    print(json.dumps(dict(phase="new",id=identifier,k=k,A=da,B=db,NC=True,daily_earlier=len(h.time),
                          daily_app=len(d.time),unchanged_unrelated=True)))

@pytest.mark.parametrize("identifier",CASES)
@pytest.mark.parametrize("error,why",[
    ("held","split=train"),
    ("model","independent|observ"),
    ("shift","support|centres"),
    ("overlap","before the original"),
    ("unit","physical|units|continuous K temperature"),
    ("kind","physical|declared spatial support"),
    ("detached","ExtremeValues needs|training pair"),
])
def test_extreme_historical_support_is_not_invented(identifier,error,why):
    d,h,r,g=extreme_case(identifier,0);edge=extremes(identifier)
    if error=="held":r.attrs["split"]="holdout"
    if error=="model":r.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if error=="shift":r=r.assign_coords(lat=r.lat+.005)
    if error=="unit":r[VAR].attrs["units"]="degC"
    if error=="kind":r[VAR].attrs["spatial_semantics"]="cell_mean"
    if error=="overlap":
        from test_remediation003_train_temporal import shift_time
        delta=d.time.values[0]-h.time.values[0]
        h,r=shift_time(h,delta),shift_time(r,delta)
    if error=="detached":
        a=run(setup(d,h,r,g),graph(("A",CASES[identifier],["source:0"],{}))).data.dataset
        p={**extremes(identifier)["nodes"][1]["parameters"],"training_reference":r[VAR].assign_attrs(split="train"),
           "historical_simulation":h[VAR].assign_attrs(split="train"),"calibration_source_id":d.attrs["source_id"]}
        c=replace(setup(d,h,r,g),sources=(EcoDataBundle(a),),parameters=p)
        edge=graph(("B",EXT,["source:0"],{}))
    else:c=setup(d,h,r,g)
    with pytest.raises(ValueError,match=why):run(c,edge)

@pytest.mark.parametrize("identifier",CASES)
def test_extreme_ordinary_desktop_matches_original_history_geometry(tmp_path,identifier):
    d,h,r,g=extreme_case(identifier,1,desktop=True)
    fg=g.assign(geometry=(("lat","lon"),np.zeros((len(g.lat),len(g.lon))),{"units":"1"})).assign_attrs(
        ecodata_resource_for=d.attrs["source_id"],ecodata_resource_variable=VAR,ecodata_resource_role="target_grid",
        ecodata_resource_provenance="geometry")
    files={"current.nc":(d,VAR),"earlier-actual.nc":(r,VAR),"earlier-model.nc":(h,VAR),"target.nc":(fg,"geometry")}
    scan,row=scan_graph(tmp_path,files,extremes(identifier)["nodes"],unit="K")
    assert set(row["resource_bindings"])=={"target_grid","historical_simulation","training_reference"}
    direct=run(setup(d,h,r,g),extremes(identifier)).data.dataset
    check_result(scan,row,VAR,direct,identifier,minimum=365)

def drift_case(k):
    c,z,m,q,g,A,pre=surface("11-065",k)
    return c,z,m,q,g,A,("B",UNI,["A"],{})

@pytest.mark.parametrize("k",[0,1])
def test_actual_mean_is_numerical_universal_drift_not_grid_only(k):
    c,z,m,q,g,A,B=drift_case(k);edge=graph(A,B)
    if BASE:
        with pytest.raises(ValueError,match="actual live background") as ex:run(c,edge)
        def before(raw,station):
            model=run(replace(c,sources=(EcoDataBundle(raw),),parameters={"target_grid":m}),graph(A)).data.dataset
            return disk(run(replace(c,sources=(EcoDataBundle(model),),observations=station,
                         target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
                         parameters={"target_grid":g.drop_vars("time"),"observation_crs":"EPSG:4326"}),
                graph(("B",UNI,["source:0"],{}))).data.dataset)
        a0=before(z,q);a1=before(change(z),q)
        np.testing.assert_array_equal(a0[c.variable],a1[c.variable])
        print(json.dumps(dict(phase="old",id="12-085",k=k,refusal=str(ex.value),grid_only=True,NC=True)))
        return
    result=run(c,edge);o=disk(result.data.dataset)
    proof=backend_report(result,UNI)
    assert proof["independent_measured_covariate_fit"] and proof["verified_independent_measured_residual_parent"]==MEAN
    fld=c.variable
    mid=run(replace(c,parameters={"target_grid":m}),graph(A)).data.dataset
    np.testing.assert_allclose(o.live_native_modeled_covariate,mid[fld].interp(lat=g.lat,lon=g.lon),atol=1e-9,rtol=0)
    q2=q.copy();q2.loc[1:8,"value"]+=1.19
    da=float(abs(run(replace(c,sources=(EcoDataBundle(change(z)),)),edge).data.dataset[fld]-o[fld]).max())
    db=float(abs(run(replace(c,parameters={**c.parameters,RESOURCE:q2}),edge).data.dataset[fld]-o[fld]).max())
    independent=run(replace(c,sources=(EcoDataBundle(z),),observations=q,parameters={"target_grid":g,"observation_crs":"EPSG:4326"},
                     target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values)),
                       graph(("B",UNI,["source:0"],{}))).data.dataset
    assert min(da,db,float(abs(independent[fld]-o[fld]).max()))>.030
    print(json.dumps(dict(phase="new",id="12-085",k=k,A=da,B=db,NC=True,genuine_external_drift=True)))

@pytest.mark.parametrize("fault,why",[("held","protected"),("units","quantity, unit and UTC"),
                   ("clock","quantity, unit and UTC|true UTC"),("modeled","independent|measured"),
                   ("wrong_geometry","same-UTC"),("detached","actual live background")])
def test_universal_mean_requires_a_real_physical_covariate_and_separate_current_truth(fault,why):
    c,z,m,q,g,A,B=drift_case(0);edge=graph(A,B)
    if fault=="held":q.loc[0,"split"]="holdout"
    if fault=="units":q["unit"]="degC"
    if fault=="clock":q.time+=pd.Timedelta(minutes=13)
    if fault=="modeled":q.attrs["source_role"]="model_estimate"
    if fault=="wrong_geometry":g=g.assign_coords(time=g.time+np.timedelta64(17,"m"))
    if fault=="detached":
        prior=disk(run(replace(c,parameters={"target_grid":m}),graph(A)).data.dataset)
        c=replace(c,sources=(EcoDataBundle(prior),))
        edge=graph(("B",UNI,["source:0"],{}))
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters={**c.parameters,RESOURCE:q,RESULT_TARGET:g}),edge)

@pytest.mark.parametrize("k",[0,1])
def test_desktop_mean_to_universal_owns_three_real_automatic_inputs(tmp_path,monkeypatch,k):
    import test_remediation012_station_routes as harness
    monkeypatch.setitem(harness.SURFACE,"12-085",(MEAN,UNI))
    harness.test_ordinary_desktop(tmp_path,"12-085",k)
