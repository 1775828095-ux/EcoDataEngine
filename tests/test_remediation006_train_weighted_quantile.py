"""Actual independent earlier two-model inverse-variance reconstructions before quantiles."""
import json
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch025_extreme_preserve_roles_and_real_fallback import V,execute,node,verify_seal
from test_remediation003_train_temporal import shift_time
from test_remediation004_train_weighted_extreme import A,weighted_data,prepare,change,FIRST,SECOND,REF

CASES=[("06-019","bias.xsdba_eqm"),("06-039","bias.xsdba_qdm"),("06-099","bias.xsdba_dqm")]


def edge(b,*,single=False,replay=True):
    a=("A",A,["source:0","source:1"],{})
    options=dict(adjustment_kind="+",nquantiles=10,replay_training_prefix=replay)
    return graph(a) if single else graph(a,("B",b,["A"],options))


@pytest.mark.parametrize("ident,b",CASES)
@pytest.mark.parametrize("variant",[0,1])
def test_confirmed_actual_weighting_and_early_models_each_have_numeric_roles(ident,b,variant):
    a,z,u,v,m=weighted_data(variant)
    c=prepare(a,z,u,v,m)
    blend=run(c,edge(b,single=True)).data.dataset
    got=run(c,edge(b));out=got.data.dataset
    proof=got.report["resource_preparation"]["verified_native_weighted_quantile"]
    assert proof["source_ids"]==[FIRST,SECOND] and proof["independent_measured_source_id"]==REF
    assert proof["actual_earlier_inverse_variance_replayed"] and proof["true_live_inverse_variance_product"]
    assert not proof["used_application_values_for_historical_model_gauge_fit"]
    assert proof["uses_unlabeled_application_distribution_for_adjustment"]==(b!="bias.xsdba_eqm")
    assert not proof["used_acceptance_labels_for_fitting"] and not proof["output_uncertainty_preserved"]
    assert out.attrs["bias_adjustment_applied"]==b and "uncertainty" not in out and "uncertainty" in blend
    assert "uncertainty_covariance_assumption" not in out.attrs and out.attrs["uncertainty_estimated"]==0
    operator=float(abs(out[V]-blend[V]).max());assert operator>.1
    k=18
    plus=run(prepare(a,change(z,V,1.7,k),u,v,m),edge(b)).data.dataset
    earlier=run(prepare(a,z,u,change(v,V,.80),m),edge(b)).data.dataset
    obs=run(prepare(a,z,u,v,change(m,V,.60)),edge(b)).data.dataset
    sigma=v.copy(deep=True);sigma.uncertainty.values[:]*=1.8
    err=run(prepare(a,z,u,sigma,m),edge(b)).data.dataset
    a_fx=float(abs((out[V]-plus[V]).isel(time=k)))
    v_fx=float(abs(out[V]-earlier[V]).max()); m_fx=float(abs(out[V]-obs[V]).max())
    s_fx=float(abs(out[V]-err[V]).max())
    assert min(a_fx,v_fx,m_fx,s_fx)>.055
    assert (out[V]>=0).all();verify_seal(out,blend)
    print(json.dumps(dict(case=ident,variant=variant,A_localized_mm=a_fx,
             earlier_second_model_mm=v_fx,earlier_independent_gauge_mm=m_fx,earlier_same_source_error_mm=s_fx,
             upstream_vs_B_mm=operator,prior_pairs=len(m.time),application_days=len(a.time),readback=True,
             unlabeled_application_scope=proof["uses_unlabeled_application_distribution_for_adjustment"])))


@pytest.mark.parametrize("ident,b",CASES)
@pytest.mark.parametrize("fault,reason",[
    ("missed","both original earlier modeled sources"),("sigma","positive native one-sigma"),
    ("held","Protected acceptance|exclusively split=train"),
    ("role","independent measured"),("calendar","actual same-phase rain/sigma daily bounds"),
    ("shared","independent original model error groups"),
    ("loaded","actual weighted source contributors"),("overlap","must end before"),
    ("identity","original application source_id"),("stale","matched earlier replay"),
    ("disabled","real earlier replay of both"),
])
def test_quantile_never_assumes_single_history_or_detached_blend_is_eligible(ident,b,fault,reason):
    a,z,u,v,m=weighted_data(0)
    if fault=="missed":v=None
    if fault=="sigma":v=v.drop_vars("uncertainty")
    if fault=="held":m.attrs["split"]="holdout"
    if fault=="role":m.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    if fault=="calendar":v=shift_time(v,np.timedelta64(-1,"D"))
    if fault=="overlap":m=shift_time(m,a.time.values[0]-m.time.values[0])
    if fault=="identity":v.attrs["source_id"]="third-unrelated-earlier-forecast"
    if fault=="shared":
        for d in (z,v):d.uncertainty.attrs["uncertainty_error_group"]=a.uncertainty.attrs["uncertainty_error_group"]
    c=prepare(a,z,u,v,m,**({"fitted_state":xr.Dataset()} if fault=="stale" else {}))
    if fault=="loaded":
        mix=run(c,edge(b,single=True)).data.dataset
        f,_=artifact(mix,"untested-static-inverse-variance.nc",V)
        with xr.open_dataset(BytesIO(f[1])) as nc:precomputed=nc.load()
        with pytest.raises(ValueError,match=reason):
            execute([node("B",b,["source:0"],nquantiles=10)],(precomputed,),u,m,bound=False)
    else:
        with pytest.raises(ValueError,match=reason):
            run(c,edge(b,replay=fault!="disabled"))
