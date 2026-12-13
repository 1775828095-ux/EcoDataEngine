"""Actual inverse-variance native earlier replay with separate earlier gauge and no calibration reuse."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch025_extreme_preserve_roles_and_real_fallback import data as known_rain,station,V,node,execute,PIPE,arrays,verify_seal
from test_remediation003_train_temporal import shift_time

A="fusion.uncertainty_weighted"
B="bias.xsdba_extreme"
DQM="bias.xsdba_dqm"
FIRST="first-original-weighted-test-model"
SECOND="second-original-weighted-test-model"
REF="earlier-separated-weighted-test-gauge"


def weighted_data(case):
    def produce(seed,size,day,earlier):
        latent_rng=np.random.default_rng(seed)
        signal=latent_rng.gamma(2.9,.97,size)
        for i in range(10,size-4,9):
            signal[i:i+3]+=(2.+latent_rng.weibull(1.5)*3.)*np.array([1.,2.4,1.3])
        values=[]
        for j,id in enumerate((FIRST,SECOND,REF)):
            t=np.arange(size)
            rng=np.random.default_rng(seed+150+j)
            sigma=(.25+.08*np.cos(t*.11+j)**2 if j==0 else .42+.08*np.sin(t*.17+j)**2)
            z=np.maximum(.01,(.91+.17*j)*signal+.35*(j+1)+sigma*rng.normal(0,1,size))
            d=station(z,day,id,role="measured" if j==2 else "model_estimate",
                      split="train" if earlier else "application")
            if j!=2:
                d["uncertainty"]=("time",sigma,dict(uncertainty_for_variable=V,units="mm",
                    uncertainty_kind="standard_deviation",uncertainty_provenance="independently_validated_native_model_error",
                    uncertainty_error_group="controlled-distinct-original-errors-"+str(j)))
            if earlier:
                d.attrs.update(ecodata_resource_role="training_reference" if j==2 else "historical_simulation",
                     ecodata_resource_for=FIRST if j!=1 else SECOND,ecodata_resource_variable=V)
                if j==2:d.attrs["ecodata_resource_provenance"]="measured"
            values.append(d)
        return values
    now1,now2,held=produce(113219+case,390,"2025-01-01" if not case else "2026-02-17",False)
    old1,old2,gauge=produce(117287+case,1460,"2020-01-01" if not case else "2021-01-01",True)
    return now1,now2,old1,old2,gauge


def n(name,method,parents,**options):
    return name,method,parents,options

def edge(*,only=False,opt=True):
    a=n("A",A,["source:0","source:1"])
    b=n("B",B,["A"],cluster_thresh="4 mm",nquantiles=10,q_thresh=.8,frac=.3,power=1,replay_training_prefix=opt)
    return graph(a) if only else graph(a,b)

def prepare(now1,now2,old1,old2,obs,**extra):
    return AlgorithmContext((EcoDataBundle(now1),EcoDataBundle(now2)),V,"continuous",
        model_constraints=dict(nonnegative=True,unit="mm"),
        parameters=dict(prior_resources=dict(historical_simulation=old1,inverse_variance_second_history=old2,
                        training_reference=obs),**extra))

def change(d,v,offset,loc=slice(None)):
    m=d.copy(deep=True);m[v].values[loc]+=offset
    return m


@pytest.mark.parametrize("variant",[0,1])
def test_numerical_weighted_extreme_uses_both_actual_raw_histories_and_earlier_measured_station(variant):
    now1,now2,old1,old2,obs=weighted_data(variant)
    source=prepare(now1,now2,old1,old2,obs)
    upstream=run(source,edge(only=True)).data.dataset
    r=run(source,edge());out=r.data.dataset
    x=r.report["resource_preparation"]["verified_native_weighted_extreme"]
    assert x["source_ids"]==[FIRST,SECOND] and x["independent_measured_source_id"]==REF
    assert x["actual_earlier_inverse_variance_replayed"] and x["true_live_inverse_variance_product"]
    assert not x["uncertainty_propagated_through_extreme_fit"] and not x["used_application_values_for_fitting"]
    assert x["earlier_pairs"]==1460 and out.attrs["bias_adjustment_applied"]==B
    assert "uncertainty" in upstream and "uncertainty" not in out
    assert float(abs(out[V]-upstream[V]).max())>.3
    only_now=run(prepare(now1,change(now2,V,1.7,18),old1,old2,obs),edge()).data.dataset
    a_only=float(abs(only_now[V]-out[V]).max());assert a_only>.1
    only_old=run(prepare(now1,now2,old1,change(old2,V,.85),obs),edge()).data.dataset
    alt_fit=float(abs(only_old[V]-out[V]).max());assert alt_fit>.12
    def move_errors(o):
        d=o.copy(deep=True);d["uncertainty"].values[:]*=2
        return d
    only_sigma=run(prepare(now1,now2,old1,move_errors(old2),obs),edge()).data.dataset
    old_effect=float(abs(only_sigma[V]-out[V]).max());assert old_effect>.10
    only_gauge=run(prepare(now1,now2,old1,old2,change(obs,V,.68)),edge()).data.dataset
    gauge_effect=float(abs(only_gauge[V]-out[V]).max());assert gauge_effect>.2
    netcdf(out,V)
    print(json.dumps(dict(case="04-034",variant=variant,A_only_mm=a_only,earlier_second_model_only_mm=alt_fit,
         earlier_sigma_only_mm=old_effect,independent_prior_gauge_mm=gauge_effect,actual_prior_pairs=1460,app_days=390,
         uncertainty_not_propagated=True,readback=True,prior_only=True)))


@pytest.mark.parametrize("fault,reason",[
    ("missing","both original earlier modeled sources"),("missing_sigma","positive native one-sigma"),
    ("changing_identity","original application source_id"),("overlap","must end before|overlaps the original"),
    ("clock","actual same-phase rain/sigma daily bounds"),("same_error_group","independent original model error groups"),
    ("holdout","Protected acceptance|explicitly and exclusively split=train"),
    ("moved_site","support coordinates"),("never_use_saved","matched earlier replay"),("off","real earlier replay of both"),
])
def test_cannot_fake_fusion_prior_or_pull_from_held_days(fault,reason):
    now1,now2,old1,old2,obs=weighted_data(0); extra={}
    if fault=="missing":old2=None
    if fault=="missing_sigma":old2=old2.drop_vars("uncertainty")
    if fault=="changing_identity":old2.attrs["source_id"]="wrong-model"
    if fault=="overlap":old2=shift_time(old2,np.timedelta64(1800,"D"))
    if fault=="clock":old2=shift_time(old2,np.timedelta64(1,"D"))
    if fault=="same_error_group":
        for d in (now2,old2):d.uncertainty.attrs["uncertainty_error_group"]=now1.uncertainty.attrs["uncertainty_error_group"]
    if fault=="holdout":old2.attrs["split"]="holdout"
    if fault=="moved_site":old2=old2.assign_coords(lat=old2.lat+.013)
    if fault=="never_use_saved":extra["fitted_state"]=xr.Dataset()
    with pytest.raises(ValueError,match=reason):
        run(prepare(now1,now2,old1,old2,obs,**extra),edge(opt=fault!="off"))


def test_no_saved_weighted_product_can_bypass_native_pair_validation():
    now1,now2,old1,old2,obs=weighted_data(0)
    out=run(prepare(now1,now2,old1,old2,obs),edge(only=True)).data.dataset
    f,_=artifact(out,"observed-weighted-but-not-earlier-replay.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:detached=nc.load()
    with pytest.raises(ValueError,match="actual weighted source contributors"):
        execute([node("B",B,["source:0"],nquantiles=10)],(detached,),old1,obs,bound=False)


@pytest.mark.parametrize("variant",[0,1])
def test_stop_same_target_dqm_then_extreme_even_when_both_real_algorithms_pass(variant):
    app,hist,gauge,_=known_rain()
    if variant:
        hist,gauge=(shift_time(d,np.timedelta64(-365,"D")) for d in (hist,gauge))
        hist[V].values[:]+=.23;gauge[V].values[:]+=.32
        app[V].values[:]+=.14
    aa=node("A",DQM,["source:0"],nquantiles=10)
    bb=node("B",B,["source:0"],nquantiles=10)
    d,_=execute([aa],(app,),hist,gauge)
    e,_=execute([bb],(app,),hist,gauge)
    assert min(float(abs(d[V]-app[V]).max()),float(abs(e[V]-app[V]).max()))>.2
    verify_seal(d,app);verify_seal(e,app)
    with pytest.raises(ValueError,match="second bias correction"):
        execute([aa,dict(bb,parents=["A"])],(app,),hist,gauge)
    bridge=node("unit","units.harmonize",["A"],target_unit="cm")
    changed,_=execute([aa,bridge],(app,),hist,gauge)
    np.testing.assert_allclose(changed[V],.1*d[V],rtol=0,atol=1e-11)
    with pytest.raises(ValueError,match="second bias correction"):
        execute([aa,bridge,dict(bb,parents=["unit"])],(app,),hist,gauge)
    f,_=artifact(d,"no-repeat-correction-existing.nc",V)
    with xr.open_dataset(BytesIO(f[1])) as nc:already=nc.load()
    with pytest.raises(ValueError,match="second bias correction"):
        execute([bb],(already,),hist,gauge)
    print(json.dumps(dict(case="05-004",variant=variant,actual_prior_pairs=1460,app_days=390,
          A_alone_changes=float(abs(d[V]-app[V]).max()),B_alone_changes=float(abs(e[V]-app[V]).max()),
          both_serial_and_unit_bridge_refused=True,detached_refused=True,readback=True)))
