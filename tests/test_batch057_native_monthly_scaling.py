"""The paired earlier month-reconstruction operator really replayed before Scaling."""
from dataclasses import replace
import json
import numpy as np
import pytest
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch026_extreme_native_daily_history import closure
from test_batch056_actual_monthly_dqm_replay import fixture, add_file, A

B=("B","bias.xsdba_scaling",["A"],{"adjustment_kind":"+"})


def test_002_same_native_monthly_before_actual_independent_scaling():
    c,app,j,h=fixture();v=c.variable;res=c.parameters["prior_resources"]
    q=run(c,graph(A,B));out=q.data.dataset
    receipt=q.report["resource_preparation"]["native_monthly_scaling"]
    assert receipt["training_records"]==1460 and not receipt["used_application_values_for_fitting"]
    assert receipt["separate_earliest_measured_climate"]
    assert backend_report(q,B[1])["verified_monthly_daily_prior_and_application"]
    assert int(out[v+"__recovered"].sum())==1 and int(np.flatnonzero(out[v+"__recovered"])[0])==j
    ref=res["monthly_climate_reference"].copy(deep=True);ref[v].values[ref.time.dt.month==2]+=.55
    assert np.all(res["historical_simulation"].time.dt.month[h]==6)
    changed=run(add_file(c,"monthly_climate_reference",ref),graph(A,B)).data.dataset
    a=float(abs(changed[v]-out[v]).values[j])
    bobs=res["training_reference"].copy(deep=True);bobs[v].values[:]+=.31
    shifted=run(add_file(c,"training_reference",bobs),graph(A,B)).data.dataset
    b=float(abs(shifted[v]-out[v]).values[j])
    assert a==pytest.approx(.55,abs=1.e-10) and b==pytest.approx(.31,abs=1.e-10)
    # A's February changer is absent from the historical June mask. Confirm the
    # resulting February-only difference does not change any retained day.
    original=np.flatnonzero(np.isfinite(app[v].values))
    np.testing.assert_allclose(changed[v].values[original],out[v].values[original],atol=1.e-10,rtol=0.)
    assert len(app.time)==390 and out.attrs["bias_adjustment_applied"]==B[1]
    print("B57_HISTORY "+json.dumps(dict(case=2,verdict="N",A_only_new_B_mm_day=a,B_older_distinct_only_mm_day=b,
      native_application_days=len(app.time),actual_earlier_same_recipe=1460,independent_earliest_climate_days=365,
      NC_value_sha=closure(out,app),original_recovered_day=str(app.time.values[j]))))


@pytest.mark.parametrize("bad,why",[("held","Protected"),("missing","separate earliest"),("future","must end before")])
def test_002_locked_or_detached_archive_can_never_fit_scaling(bad,why):
    c,_,_,_=fixture();f=dict(c.parameters["prior_resources"])
    if bad=="held":f["training_reference"]=f["training_reference"].assign_attrs(partition="holdout")
    if bad=="missing":f.pop("monthly_climate_reference")
    if bad=="future":
        q=f["training_reference"];shift=np.timedelta64(4000,"D")
        z=q.assign_coords(time=q.time+shift);z.time.attrs.update(q.time.attrs)
        z["time_bounds"]=(q.time_bounds.dims,q.time_bounds.values+shift)
        f["training_reference"]=z
    with pytest.raises(ValueError,match=why):
        run(replace(c,parameters=dict(c.parameters,prior_resources=f)),graph(A,B))
