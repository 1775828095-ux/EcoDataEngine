"""Keep actual time clocks, matched raw prior and protected extreme support."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch026_extreme_native_daily_history import build,node_e,closure,A_HOLES,H_HOLES,bound
from test_batch025_extreme_preserve_roles_and_real_fallback import node, V, SID, GAUGE, perturb

NEAREST="baseline.temporal_nearest"
LINEAR="baseline.temporal_linear"
SCALE="bias.xsdba_scaling"
EXTREME="bias.xsdba_extreme"
K="temperature"
HOST="site-thermal-model"
THERMOMETER="separate-earlier-thermometer"
LOC="same-measured-geometry-phenology-32"

def temp(day,n,consume,variant):
    t=pd.date_range(day,periods=n)
    z=np.arange(n)
    vals=282.+1.23*np.sin(.31*z+.17*variant)+.032*z+.41*np.cos(.18*z-.54*variant)
    if consume in {"training_reference","holdout"}:
        vals=285.+1.8*np.sin(.303*z+.34*variant)+.029*z+.37*np.cos(.171*z-.4)
    if consume in ("historical_simulation","application"):
        vals[np.array([7,18,35])+(consume=="historical_simulation")]=np.nan
    f=dict(units="K",physical_variable="air_temperature",spatial_semantics="point",
      physical_definition="midnight-to-midnight UTC air temperature mean at this one surveyed station",
      temporal_semantics="interval_mean",time_basis="UTC",data_kind="continuous")
    ds=xr.Dataset({K:(("time",),vals,f),
       "time_bounds":(("time","bounds"),np.c_[t.values,(t+pd.Timedelta(days=1)).values])},
       coords=dict(lat=31.2,lon=110.2,time=t),attrs=dict(crs="EPSG:4326",time_basis="UTC",
        entity_id=LOC,source_role="measured" if consume=="training_reference" else
             "independent_validation" if consume=="holdout" else "forecast",
        source_id=THERMOMETER if consume=="training_reference" else "held-actual-independent-temperature-reference" if consume=="holdout" else HOST))
    ds.time.attrs.update(timezone="UTC",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    if consume in ("historical_simulation","training_reference"):
        ds.attrs.update(split="train",ecodata_resource_role=consume,ecodata_resource_for=HOST,ecodata_resource_variable=K)
    if consume=="training_reference":ds.attrs["ecodata_resource_provenance"]="measured"
    if consume=="holdout":ds.attrs["split"]="holdout"
    return ds

def tctx(current,earlier,observed):
    return AlgorithmContext((EcoDataBundle(current),),K,"continuous",parameters=dict(
        prior_resources=dict(historical_simulation=earlier,training_reference=observed)))

def tgraph(b=True,replay=True):
    a=("A",NEAREST,["source:0"],{})
    return graph(a,("B",SCALE,["A"],dict(replay_training_prefix=True) if replay else {})) if b else graph(a)

def thermals(var):
    a="2025-07-01" if not var else "2026-02-11"
    h="2022-01-15" if not var else "2023-04-13"
    return temp(a,43,"application",var),temp(h,81,"historical_simulation",var),temp(h,81,"training_reference",var),temp(a,43,"holdout",var)


@pytest.mark.parametrize("variant",[0,1])
def test_existing_nearest_true_earlier_replay_and_interior_effect(variant):
    app,old,ref,_=thermals(variant)
    c=tctx(app,old,ref);g=tgraph()
    first=run(c,tgraph(False)).data.dataset
    past=run(tctx(old,old,ref),tgraph(False)).data.dataset
    actual=run(c,g); out=actual.data.dataset
    rec=actual.report["resource_preparation"]["prior_graph_replay"]
    assert rec["operations"]==[NEAREST] and rec["training_records"]==81 and not rec["used_application_values_for_fitting"]
    np.testing.assert_allclose(out[K].values,first[K].values+np.mean(ref[K].values-past[K].values),rtol=0,atol=1e-9)
    assert np.isfinite(out[K]).all() and np.flatnonzero(first[K+"__recovered"]).tolist()==[7,18,35]
    alternate=app.copy(deep=True);alternate[K].values[[6,8]]+=.85
    y=run(tctx(alternate,old,ref),g).data.dataset
    assert float(y[K].values[7]-out[K].values[7])==pytest.approx(.85,abs=1e-11)
    m=ref.copy(deep=True);m[K].values[:]+=.42
    measured=run(tctx(app,old,m),g).data.dataset
    np.testing.assert_allclose(measured[K].values-out[K].values,.42,rtol=0,atol=1e-10)
    for bad,reason in ((ref.assign_attrs(split="holdout"),"exclusively split=train"),
                       (ref.assign_coords(lat=32.0),"support coordinates")):
        with pytest.raises(ValueError,match=reason):
            run(tctx(app,old,bad),g)
    netcdf(out,K)
    print(json.dumps(dict(case="03-049",variant=variant,A_only_K=.85,independent_ref_K=.42,
                          early_pair_count=81,later_days=43,readback=True,no_validation_fitting=True)))


def test_existing_nearest_desktop_matches_history_and_locked_daily_reference(tmp_path):
    app,old,ref,held=thermals(1)
    for label,ds in dict(app=app,old=old,obs=ref,held=held).items():
        ds.to_netcdf(tmp_path/(label+".nc"))
    scan,_=Scanner().scan(tmp_path);ids={};checked={}
    for i,r in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==K)
        ids[r["name"]]=g=f"D{i}.F{j}";checked[g]=dict(variable_name=K,header=f.get("original_header",K))
    p=make_field_workflow_protocol(scan,{"fields":[ids[n] for n in ("app.nc","held.nc")]},{"target_unit":"K"},checked)
    include_training_resources(scan,p,checked)
    flow=tgraph(replay=False);flow["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=flow),dict(id="cycle003-thermal-nearest",field_workflow_protocol=p))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["old.nc"],training_reference=ids["obs.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    plan=scan["_workflow_sample_locks"][(row["task"],K)]
    result=field_workflows.selected_result(scan,row)
    assert result["original_report"][0]["formal_acceptance"]["score"]["status"]=="scored"
    expected=run(tctx(app,old,ref),tgraph()).data.dataset
    with xr.open_dataset(BytesIO(result["files"][0][1])) as ds:
        xr.testing.assert_allclose(ds[K],expected[K],atol=1e-10)
    print(json.dumps(dict(case="03-049",desktop_same_roles=True,locked_days=len(plan.days),readback=True)))


def shift_time(d,delta):
    d=d.copy(deep=True)
    d.time_bounds.values[:]+=delta
    return d.assign_coords(time=xr.DataArray(d.time.values+delta,dims="time",attrs=d.time.attrs))


def extreme_inputs(variant):
    ctx,app,hist,obs,_=build()
    if variant:
        hist,obs=(shift_time(d,np.timedelta64(-365,"D")) for d in (hist,obs))
        hist[V].values[:]+=.14+.10*np.cos(np.arange(len(hist.time))*.21)
        obs[V].values[:]+=.48+.15*np.sin(np.arange(len(obs.time))*.173)
        app[V].values[:]+=.17+.13*np.cos(np.arange(len(app.time))*.25)
    return ctx,app,hist,obs


def ectx(c,app,hist,obs):
    return replace(c,sources=(EcoDataBundle(app),),parameters=dict(c.parameters,
                                        prior_resources=dict(historical_simulation=hist,training_reference=obs)))

def eg(replay=True,only=False):
    a=node("A",LINEAR,["source:0"])
    e=node_e(["A"],**({"replay_training_prefix":True} if replay else {}))
    return dict(nodes=[a] if only else [a,e],output=a["id"] if only else e["id"])


@pytest.mark.parametrize("variant",[0,1])
def test_live_baseline_linear_then_extreme_never_trains_on_filled_gauge(variant):
    c,app,hist,obs=extreme_inputs(variant)
    source=ectx(c,app,hist,obs)
    untouched=obs[V].copy(deep=True)
    after_a=run(source,eg(only=True)).data.dataset
    base=run(source,eg());out=base.data.dataset
    proof=base.report["resource_preparation"]["prior_graph_replay"]
    exact=proof["baseline_linear_extreme"]
    assert proof["operations"]==[LINEAR] and proof["training_records"]==len(hist.time)
    assert proof["historical_source_id"]==SID and proof["observed_source_id"]==GAUGE
    assert exact["application_recovered_count"]==len(A_HOLES) and exact["historical_recovered_count"]==len(H_HOLES)
    assert exact["reconstructed_days_do_not_bridge_wet_clusters"] and exact["independent_measurements_unmodified"]
    assert not proof["used_application_values_for_fitting"]
    retained=np.isfinite(app[V].values)
    np.testing.assert_array_equal(after_a[V].values[retained],app[V].values[retained])
    assert float(abs(out[V]-after_a[V]).max())>.6 and out.attrs["bias_adjustment_applied"]==EXTREME
    moved_context=ectx(c,perturb(perturb(app,A_HOLES[0]-1,.42),A_HOLES[0]+1,.20),hist,obs)
    shifted_stage=run(moved_context,eg(only=True)).data.dataset
    assert float(shifted_stage[V].values[A_HOLES[0]]-after_a[V].values[A_HOLES[0]])==pytest.approx(.31,abs=1e-11)
    moved=run(moved_context,eg()).data.dataset
    a_only=float(moved[V].values[A_HOLES[0]]-out[V].values[A_HOLES[0]])
    assert .25<a_only<.4
    mod=obs.copy(deep=True);mod[V].values[:]*=1.08
    independent=run(ectx(c,app,hist,mod),eg()).data.dataset
    ref_effect=float(abs(out[V]-independent[V]).max());assert ref_effect>.2
    xr.testing.assert_identical(obs[V],untouched)
    checksum=closure(out,app);assert checksum
    print(json.dumps(dict(case="03-084",variant=variant,A_only_mm_per_day=a_only,independent_ref_effect=ref_effect,
        early_pair_count=len(hist.time),later_days=len(app.time),dry_short_only=True,
        no_observed_values_modified=True,readback=True,no_validation_fitting=True)))


@pytest.mark.parametrize("bad,reason",[
    ("wet","create or bridge wet clusters"),("measured_missing","Independent gauge observations must be complete"),
    ("leading","short interior"),("two_days","short interior"),("holdout","exclusively split=train"),
    ("multiplicative","only for additive quantile adjustment"),
])
def test_outages_can_never_hide_wet_cluster_or_gauge_truth(bad,reason):
    c,app,hist,obs=extreme_inputs(0)
    if bad=="wet":hist[V].values[H_HOLES[0]-1]=4.1
    if bad=="measured_missing":obs[V].values[H_HOLES[0]]=np.nan
    if bad=="leading":hist[V].values[0]=np.nan
    if bad=="two_days":hist[V].values[H_HOLES[0]+1]=np.nan
    if bad=="holdout":obs.attrs["split"]="holdout"
    flow=eg()
    if bad=="multiplicative":flow["nodes"][-1]["parameters"]["adjustment_kind"]="*"
    with pytest.raises(ValueError,match=reason):
        run(ectx(c,app,hist,obs),flow)


def test_completed_or_serialized_early_linear_rainfill_cannot_substitute_real_replay_on_actual_b():
    c,app,hist,obs=extreme_inputs(0)
    a=run(ectx(c,app,hist,obs),eg(only=True)).data.dataset
    fake=hist.copy(deep=True);fake[V].values[list(H_HOLES)]=1.0
    nominal=bound(ectx(c,app,hist,obs),fake,obs)
    with pytest.raises(ValueError,match="actual same-prefix earlier replay"):
        run(nominal,eg(replay=False))
    contents=artifact(a,"only-actual-linear-rainfill.nc",V)[0][1]
    with xr.open_dataset(BytesIO(contents)) as d:past=d.load()
    with pytest.raises(ValueError,match="actual same-prefix earlier replay"):
        run(replace(nominal,sources=(EcoDataBundle(past),)),graph(("B",EXTREME,["source:0"],
                         dict(cluster_thresh="4 mm/day",q_thresh=.8,frac=.3,power=1,nquantiles=10))))


def test_desktop_dry_gap_extreme_scanner_earlier_roles_and_verified_locked_horizon(tmp_path):
    from test_batch025_extreme_preserve_roles_and_real_fallback import station
    from test_batch026_extreme_native_daily_history import rate,gaps

    c,_,hist,obs=extreme_inputs(0)
    rng=np.random.default_rng(217118)
    n=1095
    native=rng.gamma(2.8,1.08,n)+.16*np.cos(np.arange(n)*.2)
    for i in range(11,n-4,13):
        native[i:i+3]+=rng.weibull(1.52)*np.array([3.,10.,5.])
    labels=station(native,"2025-01-01",SID)
    app=gaps(rate(labels),(25,281,857))
    held=rate(station(.53+1.13*native+.21*np.sin(np.arange(n)*.31),"2025-01-01","independent-locked-held-rain",
                      role="independent_validation",split="holdout"))
    for obj,role in ((hist,"historical_simulation"),(obs,"training_reference")):
        obj.attrs.update(ecodata_resource_role=role,ecodata_resource_for=SID,ecodata_resource_variable=V)
    obs.attrs["ecodata_resource_provenance"]="measured"
    for name,d in dict(app=app,old=hist,gauge=obs,held=held).items():d.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path);ids={};checks={}
    for i,r in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==V)
        ids[r["name"]]=g=f"D{i}.F{j}";checks[g]=dict(variable_name=V,header=f.get("original_header",V))
    p=make_field_workflow_protocol(scan,{"fields":[ids[n] for n in ("app.nc","held.nc")]},{"target_unit":"mm/day"},checks)
    include_training_resources(scan,p,checks)
    flow=eg(replay=False);flow["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=flow),dict(id="cycle003-dry-rainfill-extreme",field_workflow_protocol=p))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["old.nc"],training_reference=ids["gauge.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],V)]
    assert len(lock.days)>=365 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    selected=field_workflows.selected_result(scan,row);report=selected["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["resources"]["prior_graph_replay"]["baseline_linear_extreme"]["independent_measurements_unmodified"]
    direct=run(ectx(c,app,hist,obs),eg()).data.dataset
    with xr.open_dataset(BytesIO(selected["files"][0][1])) as d:
        xr.testing.assert_allclose(d[V],direct[V],atol=1e-10)
        np.testing.assert_array_equal(d.time_bounds,app.time_bounds)
    print(json.dumps(dict(case="03-084",desktop_same_roles=True,locked_days=len(lock.days),
                          true_full_days=n,readback=True,held_data_used_for_fitting=False)))
