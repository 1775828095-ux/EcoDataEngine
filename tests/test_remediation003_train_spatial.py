"""Verified physical spatial support on both sides of same-method prior replay."""
import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from rasterio.warp import calculate_default_transform

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch006_bilinear_quantile_replay import geometry as original_geometry, data as original_grid
from test_batch017_sampled_station_histories import native_proj
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation002_spatial_quantile import measured_grid,VAR,MET,SIM,LAT,LON,TARGET,CENTRE_GEOM,setup,fixture

EQM="bias.xsdba_eqm"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"
WARP="bridge.reproject_crs"
NARROW=[
 ("03-059","spatial.xarray_mean",DQM,"mean"),
 ("03-069","spatial.xarray_median",SCALING,"median"),
 ("03-089",WARP,SCALING,"warp"),
 ("04-009","spatial.regrid.bilinear",EQM,"linear"),
]
LEGACY=("03-074","spatial.bilinear",SCALING,"earlier_legacy")


def new_fixture(mode,variant):
    (app,hist,ref,held),g=fixture("min" if mode in ("median","mean") else "linear",variant)
    if mode in ("median","mean"):
        independent=measured_grid(str(app.time.values[0])[:10],len(app.time),"training_reference","min",not variant)
        val=getattr(np,mode)(independent[VAR].values.reshape(len(app.time),3,2,3,2),axis=(2,4))
        mask=sha256(np.asarray(LAT,dtype="<f8").tobytes()+np.asarray(LON,dtype="<f8").tobytes()).hexdigest()
        held[VAR].values[:]=val
        held[VAR].attrs.update(spatial_statistic="sample_"+mode,ecodata_native_layout_sha256=mask)
        held.attrs["ecodata_resource_provenance"]="measured"
    if mode=="warp":
        # Make actual later and earlier model pixels in metres. Independently
        # generate different thermometer observations at each known WGS84 site.
        app,hist=native_proj(app),native_proj(hist)
        if variant:
            app,hist=(d.assign_coords(x=(d.x+2340.).assign_attrs(d.x.attrs),
                                      y=(d.y+1857.).assign_attrs(d.y.attrs)) for d in (app,hist))
        x,y=app.x.values,app.y.values
        t,w,h=calculate_default_transform("EPSG:3857","EPSG:4326",len(x),len(y),
            x[0]-3000,y[0]-3000,x[-1]+3000,y[-1]+3000)
        lon=t.c+(np.arange(w)+.5)*t.a; lat=(t.f+(np.arange(h)+.5)*t.e)[::-1]
        geom=xr.Dataset(coords={"lon":lon,"lat":lat},attrs={"crs":"EPSG:4326"})
        def observations(d):
            p,la,lo=np.meshgrid(np.arange(len(d.time)),lat-30.,lon-110.,indexing="ij")
            vv=284.28+.7*np.sin(.13*p)+.021*p+.35*lo+.56*la+.19*np.cos(lo*.6+la*.9+p*.37)
            if variant: vv+=.27*np.cos(p*.28+lo*.8)
            return xr.Dataset({VAR:(("time","lat","lon"),vv,d[VAR].attrs),
                "time_bounds":d.time_bounds.variable},coords=dict(time=d.time.variable,lon=lon,lat=lat),attrs=d.attrs)
        ref,held=observations(ref),observations(held)
        g=geom
    if mode=="earlier_legacy":
        g=original_geometry()
        app=original_grid("2025-10-04" if variant else "2024-10-01",42,"application")
        hist=original_grid("2022-11-05" if variant else "2021-09-13",78,"historical_simulation")
        ref=original_grid(str(hist.time.values[0])[:10],78,"training_reference")
        held=original_grid(str(app.time.values[0])[:10],42,"holdout")
        app[VAR].values[:]+=.2*variant
        ref[VAR].values[:]+=.1*variant
    return app,hist,ref,held,g


def path(a,b=None,replay=True,opts=None):
    aa=("A",a,["source:0"],opts if opts is not None else ({"target_crs":"EPSG:4326","resampling":"nearest"} if a==WARP else {}))
    if not b:
        return graph(aa)
    return graph(aa,("B",b,["A"],dict(nquantiles=10,adjustment_kind="+",**({"replay_training_prefix":True} if replay else {}))))


@pytest.mark.parametrize("case,a,b,mode",NARROW+[LEGACY])
@pytest.mark.parametrize("variant",[0,1])
def test_full_route_and_prior_sensitivity(case,a,b,mode,variant):
    app,hist,ref,_,geom=new_fixture(mode,variant)
    ca=setup(app,hist,ref,geom)
    upstream=run(ca,path(a)).data.dataset
    job=run(ca,path(a,b));out=job.data.dataset
    proof=job.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[a] and proof["training_records"]==78 and not proof["used_application_values_for_fitting"]
    assert proof["historical_source_id"]!=proof["observed_source_id"]
    assert float(abs(out[VAR]-upstream[VAR]).max())>.3 and out.attrs["bias_adjustment_applied"]==b
    if mode!="earlier_legacy":
        checked=proof["verified_native_spatial_quantile"]
        assert not checked["actual_observed_area"] and out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
        if mode in ("mean","median"):
            assert checked["sample_statistic"]==mode and out[VAR].attrs["spatial_statistic"]=="sample_"+mode
        if mode=="warp":
            assert checked["true_crs_warp"] and checked["source_crs"]=="EPSG:3857" and checked["target_crs"]=="EPSG:4326"
            assert upstream.attrs["crs"]!=app.attrs["crs"] and out.attrs["crs"]=="EPSG:4326"
    changed=app.copy(deep=True);changed[VAR].values[13,:2,:2]+=.92
    shifted=run(setup(changed,hist,ref,geom),path(a,b)).data.dataset
    a_effect=float(abs(shifted[VAR]-out[VAR]).max());assert a_effect>.15
    valid=ref.copy(deep=True);valid[VAR].values[:]+=.43
    other=run(setup(app,hist,valid,geom),path(a,b)).data.dataset
    r_effect=float(abs(other[VAR]-out[VAR]).max());assert r_effect>.25
    if b==SCALING:
        prior_A=run(setup(hist,hist,ref,geom),path(a)).data.dataset[VAR].values
        observations=ref[VAR].values
        if mode=="median":observations=np.median(observations.reshape(78,3,2,3,2),axis=(2,4))
        expected=upstream[VAR].values+(observations-prior_A).mean(axis=0)[None]
        np.testing.assert_allclose(out[VAR],expected,atol=1e-9,rtol=0)
    netcdf(out,VAR)
    print(json.dumps(dict(case=case,variant=variant,A_only_K=a_effect,independent_ref_K=r_effect,
          early_pair_count=78,later_days=42,readback=True,
          true_warp=mode=="warp",no_validation_fitting=True)))


@pytest.mark.parametrize("case,a,b,mode",NARROW)
@pytest.mark.parametrize("bad,reason",[
 ("grid","exact .*centres|exact disjoint 2x2"),("held","exclusively split=train"),
 ("stale","pre-fitted state"),("wrong_role","actual declared spatial support"),
 ("wrong_interval","contiguous complete UTC"),("without_replay","requires actual same-operator earlier replay"),
])
def test_sharp_physical_checks_and_held_independence(case,a,b,mode,bad,reason):
    app,hist,ref,_,geom=new_fixture(mode,0)
    if bad=="grid":ref=ref.assign_coords(lat=ref.lat+.004)
    if bad=="held":ref.attrs["split"]="holdout"
    if bad=="wrong_role":ref[VAR].attrs["spatial_semantics"]="cell_mean"
    if bad=="wrong_interval":ref.time_bounds.values[:]-=np.timedelta64(1,"h")
    c=setup(app,hist,ref,geom)
    if bad=="stale":c=replace(c,parameters=dict(c.parameters,fitted_state=xr.Dataset()))
    if bad=="without_replay":
        c=replace(c,parameters=dict(c.parameters,training_reference=ref[VAR].assign_attrs(split="train"),
            historical_simulation=hist[VAR].assign_attrs(split="train")))
    with pytest.raises(Exception,match=reason):
        run(c,path(a,b,replay=bad!="without_replay"))


def test_warp_wrong_method_and_identity_crs_cannot_pass_old_coefficients():
    app,hist,ref,_,geom=new_fixture("warp",0)
    for opts in ({"resampling":"bilinear","target_crs":"EPSG:4326"},
                 {"resampling":"nearest","target_crs":"EPSG:3857"}):
        with pytest.raises(ValueError,match="explicit projected-to-EPSG:4326 nearest warp"):
            run(setup(app,hist,ref,geom),path(WARP,SCALING,opts=opts))


def desk(tmp,app,hist,ref,held,geom,a,b):
    rows={"app":app,"hist":hist,"ref":ref,"held":held}
    if a!=WARP:
        rows["geometry"]=geom.assign(target_mesh=(("lat","lon"),np.ones((geom.sizes["lat"],geom.sizes["lon"])),dict(units="1")))
    for name,ds in rows.items():ds.to_netcdf(tmp/(name+".nc"))
    scan,_=Scanner().scan(tmp);ids={};checked={}
    for i,row in enumerate(scan["rows"],1):
        name="target_mesh" if row["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        ids[row["name"]]=g=f"D{i}.F{j}";checked[g]=dict(variable_name=name,header=f.get("original_header",name))
    needed=["app.nc","held.nc"]+(["geometry.nc"] if a!=WARP else [])
    p=make_field_workflow_protocol(scan,{"fields":[ids[n] for n in needed]},{"target_unit":"K"},checked)
    include_training_resources(scan,p,checked)
    flow=path(a,b,replay=False);flow["nodes"][0]["parents"]=[ids["app.nc"]]
    d=field_workflow_option(dict(graph=flow,resource_bindings={"target_grid":ids["geometry.nc"]} if a!=WARP else {}),
                            dict(id="cycle003-spatial",field_workflow_protocol=p))
    assert d["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["ref.nc"])
    return scan,d


@pytest.mark.parametrize("case,a,b,mode",NARROW+[LEGACY])
def test_matched_scanner_prior_roles_and_locked_product(case,a,b,mode,tmp_path):
    app,hist,ref,held,geom=new_fixture(mode,1)
    scan,row=desk(tmp_path,app,hist,ref,held,geom,a,b)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    report=field_workflows.selected_result(scan,row)
    assert report["original_report"][0]["formal_acceptance"]["score"]["status"]=="scored"
    independent=run(setup(app,hist,ref,geom),path(a,b)).data.dataset
    with xr.open_dataset(BytesIO(report["files"][0][1])) as opened:
        xr.testing.assert_allclose(opened[VAR],independent[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(opened.time_bounds,app.time_bounds)
    print(json.dumps(dict(case=case,desktop_same_roles=True,locked_days=9,readback=True)))
