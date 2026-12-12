"""Actual short UTC daily recovery, replay the two true older station years, then QDM."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from test_batch009_station_affine_history import REG, VAR
from test_batch010_station_ratio_and_daily_scaling import configure_desktop, daily_scaling_context
from test_batch011_unit_affine_daily_dqm import fit_graph, repaired
from test_batch018_station_nearest_and_monthly_xclim import DAILY_NEAREST, LINEAR, nearest_oracle, two_days_fixture

QDM = "bias.xsdba_qdm"
OPTIONS = dict(adjustment_kind="+", nquantiles=10)
CASES = [
    (7, DAILY_NEAREST, nearest_oracle, "daily_nearest_qdm", "nearest_original_model_day_verified"),
    (31, LINEAR, repaired, "daily_linear_qdm", "linear_original_bracketing_days_verified"),
]


def declare(a, replay=True, **options):
    return fit_graph(a, QDM, replay=replay, b_options={**OPTIONS, **options})


def apply(app, hist, gauge, a, **options):
    return UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app, hist, gauge),
        declare(a, **options), auto_bridge=False, allow_method_replanning=False)


def independent(app, hist, gauge, repair):
    # Check the actual QDM result with the same official backend but manually
    # computed donor values, not a second run of the tested replay machinery.
    ctx = replace(daily_scaling_context(app, hist, gauge),
                  sources=(EcoDataBundle(app.assign({VAR:repair(app)})),),
                  parameters=dict(historical_simulation=repair(hist).assign_attrs(split="train"),
                                  training_reference=gauge[VAR].assign_attrs(split="train")))
    g = dict(nodes=[dict(id="quantile", algorithm=QDM, parents=["source:0"], parameters=OPTIONS)], output="quantile")
    return UnifiedAlgorithmPipeline(REG).run_graph(ctx, g, auto_bridge=False).data.dataset


@pytest.mark.parametrize("i,a,repair,key,verified", CASES)
def test_qdm_real_early_and_late_donors_through_registered_and_auto_scanner(i,a,repair,key,verified,tmp_path):
    app,hist,gauge,held=two_days_fixture()
    result=apply(app,hist,gauge,a)
    output=result.data.dataset
    assert [step["algorithm"] for step in result.report["graph"]["nodes"]] == [a,QDM]
    assert output.attrs["bias_adjustment_applied"] == QDM
    assert output[VAR].min() > 0 and np.isfinite(output[VAR]).all()
    expected=independent(app,hist,gauge,repair)
    np.testing.assert_allclose(output[VAR],expected[VAR],rtol=0,atol=1e-10)
    assert float(abs(output[VAR]-repair(app)).max()) > .2
    assert output[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist() == [3,8,9,35]
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"] == [a] and proof["training_records"] == 730
    assert proof[key][verified] and not proof["used_application_values_for_fitting"]
    assert proof[key]["independent_measurements_unmodified"]
    assert proof[key]["historical_recovered_count"] == 5 and proof[key]["application_recovered_count"] == 4
    assert proof["historical_source_id"] != proof["observed_source_id"]
    donor=app.copy(deep=True);donor[VAR].values[10,0,0] += .95
    moved=apply(donor,hist,gauge,a).data.dataset
    np.testing.assert_allclose(moved[VAR],independent(donor,hist,gauge,repair)[VAR],rtol=0,atol=1e-10)
    assert float((moved[VAR]-output[VAR]).values[9,0,0]) > .45
    exact=repair(app).values[:,0,0]
    line=repaired(app).values[:,0,0]
    near=nearest_oracle(app).values[:,0,0]
    assert np.allclose(exact[[8,9]],(near if a==DAILY_NEAREST else line)[[8,9]])
    assert not np.allclose(near[[8,9]],line[[8,9]])
    shifted_gauge=gauge.copy(deep=True);shifted_gauge[VAR].values += .4
    shifted=apply(app,hist,shifted_gauge,a).data.dataset
    np.testing.assert_allclose((shifted[VAR]-output[VAR]).values,.4,rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),
                               declare(a,replay=False),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days) == 9 and all(set(lock.days).isdisjoint(d) for d in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"] == 9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[VAR],output[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)


@pytest.mark.parametrize("a",[DAILY_NEAREST,LINEAR])
@pytest.mark.parametrize("problem,reason",[
    ("long","short interior"),("unproven","same-prefix"),("held","before the original"),
    ("wrong_site","support coordinates"),("multiplicative","additive quantile"),("bad_output","nonnegative precipitation output"),
])
def test_qdm_refuses_unsuitable_evidence_and_never_clips_negative_output(a,problem,reason):
    app,hist,gauge,_=two_days_fixture()
    if problem=="long":hist[VAR].values[8:11,0,0]=np.nan
    if problem=="held":
        gauge=gauge.assign_coords(time=app.time.values[0]+np.arange(len(gauge.time))*np.timedelta64(1,"D"))
    if problem=="wrong_site":gauge=gauge.assign_coords(lon=gauge.lon+.025)
    if problem=="bad_output":
        app[VAR].values[:]*=.055;gauge[VAR].values[:]*=.2
    ctx=daily_scaling_context(app,hist,gauge)
    graph=declare(a,adjustment_kind="*" if problem=="multiplicative" else "+")
    if problem=="unproven":
        graph=declare(a,replay=False)
        ctx=replace(ctx,parameters=dict(historical_simulation=repaired(hist).assign_attrs(split="train"),
                     training_reference=gauge[VAR].assign_attrs(split="train")))
    with pytest.raises(ValueError,match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(ctx,graph,auto_bridge=False,allow_method_replanning=False)


def test_031_actual_netcdf_float32_donor_rounding_remains_exact_to_forecast_precision():
    app,hist,gauge,_=two_days_fixture()
    def lower(dataset):
        return dataset.assign({VAR:dataset[VAR].astype("float32")})
    app,hist,gauge=map(lower,(app,hist,gauge))
    result=apply(app,hist,gauge,LINEAR)
    expected=independent(app,hist,gauge,repaired)
    np.testing.assert_allclose(result.data.dataset[VAR],expected[VAR],rtol=1e-6,atol=0)
    assert result.report["resource_preparation"]["prior_graph_replay"]["daily_linear_qdm"][
        "linear_original_bracketing_days_verified"]
