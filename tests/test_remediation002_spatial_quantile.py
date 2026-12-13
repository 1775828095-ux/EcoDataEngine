"""True min/max centre samples or static centre estimation before held-safe quantile fitting."""
from dataclasses import replace
from io import BytesIO
from hashlib import sha256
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
from test_batch021_history_output_directions import graph, netcdf, run
from test_remediation001_spatial_quantile_prior import LAT,LON,VAR,TARGET,SIM,MET

CASES=[
 ("02-064","spatial.xarray_min","bias.xsdba_qdm","min"),
 ("03-004","spatial.bilinear","bias.xsdba_eqm","linear"),
 ("03-009","spatial.regrid.nearest","bias.xsdba_dqm","nearest"),
 ("03-029","spatial.xarray_max","bias.xsdba_qdm","max"),
]
TILES={"min":np.min,"max":np.max}
CENTRES={
  "lat":(30.22,30.58,31.20),
  "lon":(110.23,110.72,111.21),
}
CENTRE_GEOM=xr.Dataset(coords={k:list(v) for k,v in CENTRES.items()},attrs=dict(crs="EPSG:4326"))


def measured_grid(start,n,role,method,variant):
    t=pd.date_range(start,periods=n)
    is_ref=role in {"training_reference","held"}
    stat=method in TILES
    y,x=((LAT,LON) if stat or not is_ref else (CENTRE_GEOM.lat.values,CENTRE_GEOM.lon.values))
    i,la,lo=np.meshgrid(np.arange(n),y-30,x-110,indexing="ij")
    wave=(np.sin(i*.62)+(0.3 if variant else .47)*np.cos(i*.19))
    # Raw model and independent measured benchmark differ in both temporal and spatial behavior.
    z=(281.7+1.21*wave+.026*i+.34*lo+.47*la+.13*lo**2+
       .10*lo*np.cos(la*1.7+i*.24)-.07*la**2)
    if is_ref:
        z=(284.6+1.73*np.sin(i*.60+.61)+.62*np.cos(i*.17)+.018*i+
                    .44*lo+.57*la-.06*la**2+.29*np.cos(la*1.4+lo*.73))
    if variant:
        z+=.29*np.cos(i*.23+.63*la-1.08*lo)+.47*np.sin(.21*i)
    if stat and role=="held":
        # Held observations are genuinely the same statistic of the four
        # physically measured centre samples in each destination region.
        z=TILES[method](z.reshape(n,3,2,3,2),axis=(2,4))
        y,x=TARGET.lat.values,TARGET.lon.values
    fields=dict(units="K",data_kind="continuous",physical_variable="air_temperature",
          physical_definition="native midnight-to-midnight UTC surface temperature mean",
          temporal_semantics="interval_mean",time_basis="UTC",
          spatial_semantics="point" if role=="training_reference" or (role=="held" and not stat) else "grid_estimate")
    if stat and role=="held":
        fields.update(spatial_statistic="sample_"+method,areal_support_status="unverified_centre_estimate",
                      ecodata_native_layout_sha256=sha256(np.asarray(LAT,dtype="<f8").tobytes()+
                                                           np.asarray(LON,dtype="<f8").tobytes()).hexdigest())
    daypair=np.column_stack((t.values,(t+pd.Timedelta(days=1)).values))
    ds=xr.Dataset({VAR:(("time","lat","lon"),z,fields),"time_bounds":(("time","bounds"),daypair)},
             coords=dict(time=t,lat=y,lon=x),attrs=dict(crs="EPSG:4326",time_basis="UTC",
                  source_role="measured" if role=="training_reference" else "independent_validation" if role=="held" else "forecast",
                  source_id=MET if role=="training_reference" else "different-locked-holdout-thermometer-product" if role=="held" else SIM))
    if role in {"training_reference","historical_simulation"}:
        ds.attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    if role=="training_reference":
        ds.attrs["ecodata_resource_provenance"]="measured"
    if role=="held":
        ds.attrs.update(split="holdout",ecodata_resource_provenance="measured")
    ds.time.attrs.update(bounds="time_bounds",standard_name="time",timezone="UTC")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return ds


def fixture(method,variant):
    prior="2022-04-25" if not variant else "2021-09-03"
    later="2025-07-27" if not variant else "2026-02-17"
    return ((measured_grid(later,42,"application",method,variant),
             measured_grid(prior,78,"historical_simulation",method,variant),
             measured_grid(prior,78,"training_reference",method,variant),
             measured_grid(later,42,"held",method,variant)),
            TARGET if method in TILES else CENTRE_GEOM)


def setup(app,hist,ref,g,**extra):
    return AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",
            target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
            parameters=dict(target_grid=g,prior_resources=dict(historical_simulation=hist,training_reference=ref),**extra))


def route(a,b=None,*,replay=True):
    aa=("A",a,["source:0"],{})
    if b:
        bb=("B",b,["A"],dict(nquantiles=10,adjustment_kind="+",
                              **({"replay_training_prefix":True} if replay else {})))
        return graph(aa,bb)
    return graph(aa)


@pytest.mark.parametrize("ident,a,b,method",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_actual_spatial_method_receipt_and_two_independent_numeric_effects(ident,a,b,method,variant):
    (app,hist,ref,_),geom=fixture(method,variant)
    c=setup(app,hist,ref,geom)
    actual_a=run(c,route(a)).data.dataset
    normal=run(c,route(a,b))
    out=normal.data.dataset
    assert float(abs(out[VAR]-actual_a[VAR]).max())>.12
    assert normal.report["graph"]["nodes"][-1]["algorithm"]==b and out.attrs["bias_adjustment_applied"]==b
    evidence=normal.report["resource_preparation"]["prior_graph_replay"]
    detail=evidence["verified_native_spatial_quantile"]
    assert evidence["operations"]==[a] and evidence["training_records"]==78
    assert evidence["historical_source_id"]==SIM and evidence["observed_source_id"]==MET
    assert evidence["used_application_values_for_fitting"] is False and detail["actual_observed_area"] is False
    assert detail["actual_application_and_earlier_kernels_checked"]
    if method in TILES:
        assert detail["sample_statistic"]==method and detail["source_members_per_output"]==4
        assert out[VAR].attrs["spatial_statistic"]=="sample_"+method
    else:
        assert detail["centre_method"]==method and detail["independently_measured_at_exact_target_centres"]
    assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    redo=app.copy(deep=True)
    redo[VAR].values[13,:2,:2]+=1.15
    moved=run(setup(redo,hist,ref,geom),route(a,b)).data.dataset
    only_a=float(abs(moved[VAR]-out[VAR]).max());assert only_a>.12
    changed=ref.copy(deep=True);changed[VAR].values[:]+=.37
    compared=run(setup(app,hist,changed,geom),route(a,b)).data.dataset
    only_reference=float(abs(compared[VAR]-out[VAR]).max());assert only_reference>.20
    netcdf(out,VAR)
    print(json.dumps(dict(id=ident,method=method,alt=variant,actual_A_effect_K=only_a,
                    measured_earlier_effect_K=only_reference,earlier_pairs=78,later_days=42,netcdf=True)))


def desktop(folder,app,hist,ref,held,g,a,b):
    geom=g.assign(geometry=(("lat","lon"),np.ones((3,3)),dict(units="1")))
    for name,ds in dict(app=app,hist=hist,measured=ref,held=held,geometry=geom).items():
        ds.to_netcdf(folder/(name+".nc"))
    scan,_=Scanner().scan(folder)
    ids,checked={},{}
    for i,row in enumerate(scan["rows"],1):
        name="geometry" if row["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        ident=f"D{i}.F{j}"
        ids[row["name"]]=ident
        checked[ident]=dict(variable_name=name,header=f.get("original_header",name))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[i] for i in ("app.nc","geometry.nc","held.nc")]},
                                     {"target_unit":"K"},checked)
    include_training_resources(scan,proto,checked)
    workflow=route(a,b,replay=False)
    workflow["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=workflow,resource_bindings={"target_grid":ids["geometry.nc"]}),
                              dict(id="remediation-002-exact",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],training_reference=ids["measured.nc"])
    assert row["graph"]["nodes"][-1]["parameters"]["replay_training_prefix"] is True
    return scan,row


@pytest.mark.parametrize("ident,a,b,method",CASES)
def test_desktop_given_exact_graph_automatches_prior_and_reads_locked_product(tmp_path,ident,a,b,method):
    (app,hist,ref,held),g=fixture(method,1)
    scan,row=desktop(tmp_path,app,hist,ref,held,g,a,b)
    field_workflows.verify(scan,[row]);assert row.get("field_trial_passed"),row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    result=field_workflows.selected_result(scan,row)
    report=result["original_report"][0]
    assert report["resources"]["prior_graph_replay"]["verified_native_spatial_quantile"]["actual_observed_area"] is False
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    direct=run(setup(app,hist,ref,g),route(a,b)).data.dataset
    with xr.open_dataset(BytesIO(result["files"][0][1])) as reopened:
        xr.testing.assert_allclose(reopened[VAR],direct[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.time_bounds,app.time_bounds)
    print(json.dumps(dict(id=ident,auto_match_prior_roles=True,existing_graph_given=True,holdout_days=len(lock.days),netcdf=True)))

@pytest.mark.parametrize("ident,a,b,method",CASES)
def test_wrong_reference_support_refuses_only_formal_scoring_not_development(tmp_path,ident,a,b,method):
    (app,hist,ref,held),g=fixture(method,1)
    if method in TILES:
        held[VAR].attrs["spatial_statistic"]="sample_median"
        reason="同一组原始格心的同一统计量"
    else:
        held[VAR].attrs["spatial_semantics"]="grid_estimate"
        reason="目标格心实际读取的独立点位实测"
    scan,row=desktop(tmp_path,app,hist,ref,held,g,a,b)
    field_workflows.verify(scan,[row])
    assert row.get("field_trial_passed"),row["field_trials"]
    with pytest.raises(ValueError,match=reason):
        field_workflows.selected_result(scan,row)



@pytest.mark.parametrize("ident,a,b,method",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("held","exclusively split=train"),("wrong_ref","exact disjoint 2x2"),
    ("areal_ref","actual declared spatial support"),("mixed_clock","contiguous complete UTC"),
    ("stale","pre-fitted state"),("no_replay","actual same-operator earlier replay"),
    ("changed_recipe","reviewed one-step|Quantile history replay is verified only"),
])
def test_nonmatching_measurement_or_old_fit_rejected(ident,a,b,method,fault,reason):
    (app,hist,ref,_),g=fixture(method,0)
    if fault=="held":ref.attrs["split"]="holdout"
    if fault=="wrong_ref":ref=ref.assign_coords(lon=ref.lon+.015)
    if fault=="areal_ref":ref[VAR].attrs["spatial_semantics"]="cell_mean"
    if fault=="mixed_clock":ref.time_bounds.values[:]-=np.timedelta64(1,"h")
    ctx=setup(app,hist,ref,g)
    if fault=="stale":ctx=replace(ctx,parameters=dict(ctx.parameters,fitted_state=xr.Dataset()))
    flow=route(a,b,replay=fault!="no_replay")
    if fault=="no_replay":
        ctx=replace(ctx,parameters=dict(ctx.parameters,training_reference=ref[VAR].assign_attrs(split="train"),
                                        historical_simulation=hist[VAR].assign_attrs(split="train")))
    if fault=="changed_recipe":
        flow["nodes"].insert(0,dict(id="pre",algorithm="units.harmonize",parents=["source:0"],parameters=dict(target_unit="K")))
        flow["nodes"][1]["parents"]=["pre"]
    with pytest.raises(Exception,match=reason):
        run(ctx,flow)


@pytest.mark.parametrize("mode",["outside","tie"])
def test_nearest_requires_in_domain_actual_unique_donor(mode):
    _,a,b,method=CASES[2]
    (app,hist,ref,_),g=fixture(method,0)
    changed=g.lon.values.copy()
    changed[0]=110.02 if mode=="outside" else (LON[0]+LON[1])*.5
    g=g.assign_coords(lon=changed)
    ref=ref.assign_coords(lon=g.lon)
    with pytest.raises(Exception,match="distinct target inside|tie two nearest"):
        run(setup(app,hist,ref,g),route(a,b))
