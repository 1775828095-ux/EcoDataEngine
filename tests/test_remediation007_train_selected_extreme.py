"""A selects time without changing values; test selection's actual adaptive B effect."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch025_extreme_preserve_roles_and_real_fallback import V,SID,GAUGE,station,verify_seal
from test_remediation003_train_temporal import shift_time

A="bridge.select_time"
B="bias.xsdba_extreme"


def qualified(variant):
    rng=np.random.default_rng(904501+variant)
    def rain(n):
        x=rng.gamma(3.1,.91,n)
        for t in range(6,n-3,8):
            x[t:t+3]+=np.array([.43,1.1,.38])*rng.weibull(1.7)*11.
        return x
    h=rain(1460)
    app=rain(542)
    # Different local real-valued tails in the two ends of a contiguous
    # modeled application archive; preserve each shared-date input exactly.
    for k,offset in [(11,26),(59,12),(102,19),(445,30),(490,46),(523,16)]:
        app[k]+=offset+variant*.3
    start_prior="2018-01-01" if variant else "2019-01-01"
    start_app="2026-07-01" if variant else "2025-01-01"
    a=station(.3+.92*app,start_app,SID)
    h1=station(.3+.92*h,start_prior,SID,split="train")
    m=station(.53+1.12*h+rng.uniform(-.19,.24,len(h)),start_prior,GAUGE,role="measured",split="train")
    return a,h1,m


def path(a,t,*,one=False):
    sel=("A",A,["source:0"],{"timestamps":[str(x) for x in a.time.values[t]]})
    b=("B",B,["A"],dict(nquantiles=10,cluster_thresh="4 mm",q_thresh=.8,frac=.3,power=1))
    return graph(sel) if one else graph(sel,b)


def context(a,h,m,*,legacy_arrays=False):
    p=dict(prior_resources=dict(historical_simulation=h,training_reference=m))
    if legacy_arrays:
        for name,d in (("historical_simulation",h),("training_reference",m)):
            p[name]=d[V].assign_attrs({**d[V].attrs,**d.attrs})
        p["calibration_source_id"]=SID
    return AlgorithmContext((EcoDataBundle(a),),V,"continuous",model_constraints=dict(unit="mm",nonnegative=True),parameters=p)


@pytest.mark.parametrize("variant",[0,1])
def test_exact_selection_only_has_real_numeric_effect_via_scoped_adaptive_application(variant):
    a,h,m=qualified(variant)
    l=np.arange(390);r=np.arange(len(a.time)-390,len(a.time))
    current=context(a,h,m)
    old_first=run(current,path(a,l,one=True)).data.dataset
    np.testing.assert_array_equal(old_first[V],a[V].isel(time=l))
    out=run(current,path(a,l));product=out.data.dataset
    alt=run(current,path(a,r)).data.dataset
    common=np.intersect1d(product.time.values,alt.time.values)
    assert len(common)==238
    np.testing.assert_array_equal(old_first[V].sel(time=common),a[V].sel(time=common))
    window_effect=float(abs(product[V].sel(time=common)-alt[V].sel(time=common)).max())
    assert window_effect>.05
    # No value-transform count: direct B fed the identical raw subset and
    # the same legitimate earlier pair must reproduce the product exactly.
    controls=path(a,l)["nodes"][-1]["parameters"]
    bypass=graph(("B",B,["source:0"],controls))
    for dates,with_a in ((l,product),(r,alt)):
        no_a=run(context(a.isel(time=dates),h,m,legacy_arrays=True),bypass).data.dataset
        np.testing.assert_array_equal(no_a[V],with_a[V])
        np.testing.assert_array_equal(no_a.time_bounds,with_a.time_bounds)
    # One perturbation outside A's selected dates must not propagate, but a
    # change to a retained day can change B plus the window's modeled tail.
    late=a.copy(deep=True);late[V].values[-3]+=12.
    no_effect=run(context(late,h,m),path(late,l)).data.dataset
    np.testing.assert_array_equal(no_effect[V],product[V])
    plus=a.copy(deep=True);plus[V].values[11]+=1.31
    moved=run(context(plus,h,m),path(plus,l)).data.dataset
    vfx=float(abs((moved[V]-product[V]).isel(time=11)));assert vfx>.15
    obs=m.copy(deep=True);obs[V].values[:]+=.62
    ref_change=run(context(a,h,obs),path(a,l)).data.dataset
    ofx=float(abs(ref_change[V]-product[V]).max());assert ofx>.15
    proof=out.report["resource_preparation"]["verified_selected_native_extreme"]
    assert proof["selected_rows_value_preserving"] and proof["whole_original_cutoff_checked"]
    assert proof["earlier_paired_model_gauge_days"]==1460 and proof["only_unlabeled_selected_models_for_application_tail"]
    assert not proof["used_acceptance_labels_for_fitting"] and proof["selected_utc_days"]==390
    verify_seal(product,old_first);verify_seal(alt,a.isel(time=r))
    print(json.dumps(dict(case="07-088",variant=variant,fixed_raw_values_same_timestamps=True,
        common_days=len(common),A_only_switch_window_changes_shared_values_mm=window_effect,
        A_retained_value_effect_mm=vfx,independent_measured_effect_mm=ofx,outside_selection_invariant=True,
        exact_raw_same_dates_bypass_identical=True,A_is_time_only=True,
        earlier_days=len(h.time),selected_days=len(l),readback=True)))


@pytest.mark.parametrize("fault,reason",[
    ("holdout","exclusively split=train|Protected acceptance"),
    ("not_gauge","independent measured"),("moved","support coordinates"),
    ("too_short","at least 365"),("hole","contiguous UTC"),
    ("later_than_raw","must end before the original application"),("missing","separate earlier original"),
    ("changed","another interval|daily rain|midnight-to-midnight"),
    ("clock","unambiguous UTC"),("stale","not a fitted state"),
])
def test_selected_native_extreme_scope_does_not_rewrite_or_train_on_wrong_dates(fault,reason):
    a,h,m=qualified(0);i=np.arange(390)
    more={}
    if fault=="holdout":m.attrs["split"]="holdout"
    if fault=="not_gauge":m.attrs["source_role"]="model_estimate"
    if fault=="moved":m=m.assign_coords(lat=m.lat+.02)
    if fault=="too_short":i=np.arange(364)
    if fault=="hole":i=np.delete(i,[30,31])
    if fault=="later_than_raw":
        # New data end between whole original application start and a
        # later selected window. It is not earlier than the original.
        i=np.arange(len(a.time)-390,len(a.time))
        s=a.time.values[81]-h.time.values[-1]
        h,m=[shift_time(d,s) for d in (h,m)]
    if fault=="missing":h=None
    if fault=="changed":m.time_bounds.values[:,1]-=np.timedelta64(1,"h")
    if fault=="clock":m.time.attrs["timezone"]="America/New_York"
    if fault=="stale":more["fitted_state"]=xr.Dataset()
    c=context(a,h,m)
    c=replace(c,parameters={**c.parameters,**more})
    with pytest.raises(ValueError,match=reason):
        run(c,path(a,i))
