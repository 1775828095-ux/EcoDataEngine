"""Actual dual modeled earlier weights and independent gauge for mean scaling."""
import json
import numpy as np
import pytest
import xarray as xr

from test_batch021_history_output_directions import run,graph
from test_batch025_extreme_preserve_roles_and_real_fallback import V,verify_seal,execute,node
from test_remediation004_train_weighted_extreme import A,weighted_data,prepare,change,FIRST,SECOND,REF
from test_remediation003_train_temporal import shift_time
from ecodata.desktop.pair_processing import artifact
from io import BytesIO

B="bias.xsdba_scaling"

def route(*,one=False,replay=True):
    root=("A",A,["source:0","source:1"],{})
    return graph(root) if one else graph(root,("B",B,["A"],{"replay_training_prefix":replay,"adjustment_kind":"+"}))

def mix(d,e):
    w=d.uncertainty.values**-2
    z=e.uncertainty.values**-2
    return (w*d[V].values+z*e[V].values)/(w+z)

@pytest.mark.parametrize("k",[0,1])
def test_actual_independent_historical_blend_scaling_and_effects(k):
    a,b,h,j,r=weighted_data(k)
    c=prepare(a,b,h,j,r)
    ante=run(c,route(one=True)).data.dataset
    out=run(c,route());d=out.data.dataset
    ev=out.report["resource_preparation"]["verified_native_weighted_scaling"]
    assert ev["actual_earlier_inverse_variance_replayed"] and ev["true_live_inverse_variance_product"]
    assert not ev["uses_unlabeled_application_distribution_for_adjustment"] and not ev["used_acceptance_labels_for_fitting"]
    assert ev["source_ids"]==[FIRST,SECOND] and ev["independent_measured_source_id"]==REF
    assert ev["earlier_pairs"]==1460 and not ev["output_uncertainty_preserved"]
    assert "uncertainty" not in d and "uncertainty_covariance_assumption" not in d.attrs
    np.testing.assert_allclose(ante[V],mix(a,b),rtol=0,atol=1e-11)
    np.testing.assert_allclose(d[V],mix(a,b)+(r[V].values-mix(h,j)).mean(),rtol=0,atol=1e-10)
    xa=run(prepare(a,change(b,V,1.83,18),h,j,r),route()).data.dataset
    xr_=run(prepare(a,b,h,j,change(r,V,.44)),route()).data.dataset
    sig=j.copy(deep=True);sig.uncertainty.values[:]*=1.57
    xs=run(prepare(a,b,h,sig,r),route()).data.dataset
    da=float(abs(d[V]-xa[V]).max()); br=float(abs(d[V]-xr_[V]).max()); sr=float(abs(d[V]-xs[V]).max())
    assert da>.20 and br==pytest.approx(.44,abs=1e-9) and sr>.03
    verify_seal(d,ante)
    print(json.dumps(dict(case="08-074",variant=k,A_only_mm=da,older_measured_mm=br,prior_second_error_mm=sr,
        earlier_pairs=len(h.time),application_days=len(a.time),readback=True)))

@pytest.mark.parametrize("fault,reason",[
    ("held","Protected acceptance|exclusively split=train"),("missing","both original earlier modeled sources"),
    ("swapped_model","original application source_id"),("inconsistent_error","independent original model error groups"),
    ("different_units","positive native one-sigma"),("different_days","same-phase rain/sigma"),
    ("detached","actual weighted source contributors"),("disabled","earlier replay of both")])
def test_unsupported_consumer_cannot_take_unverified_sources(fault,reason):
    a,b,h,j,m=weighted_data(0)
    if fault=="held":m.attrs["split"]="holdout"
    if fault=="missing":j=None
    if fault=="swapped_model":j.attrs["source_id"]="unmatched earlier model"
    if fault=="inconsistent_error":j.uncertainty.attrs["uncertainty_error_group"]=h.uncertainty.attrs["uncertainty_error_group"]
    if fault=="different_units":j.uncertainty.attrs["units"]="Pa"
    if fault=="different_days":j=shift_time(j,np.timedelta64(-1,"D"))
    c=prepare(a,b,h,j,m)
    if fault=="detached":
        x=run(c,route(one=True)).data.dataset
        file,_=artifact(x,"detached-unsupported-weighted.nc",V)
        with xr.open_dataset(BytesIO(file[1])) as src:d=src.load()
        with pytest.raises(ValueError,match=reason):execute([node("B",B,["source:0"])],(d,),h,m,bound=False)
    else:
        with pytest.raises(ValueError,match=reason):run(c,route(replay=fault!="disabled"))
