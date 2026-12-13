"""Batch 7 #97/#39 real same-mesh history and strict double-correction checks."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from test_batch006_bilinear_quantile_replay import (
    REG, VAR, SIM, TARGET_LAT, TARGET_LON, fixture, geometry, ctx, checked, run,
)

B="bias.xsdba_scaling"
P=[(97,"spatial.regrid.bilinear"),(39,"spatial.xarray_cubic")]

def graph(a,replay=False):
    return dict(nodes=[dict(id="upstream",algorithm=a,parents=["source:0"],parameters={}),
                       dict(id="adjust",algorithm=B,parents=["upstream"],
                            parameters=dict(adjustment_kind="+",**({"replay_training_prefix":True} if replay else {})))],
                output="adjust")

def leg(a):
    return dict(nodes=[dict(id="upstream",algorithm=a,parents=["source:0"],parameters={})],output="upstream")

def calibrated_expected(a,app,hist,ref):
    app_product=run(app,leg(a)).data.dataset
    earlier_product=run(hist,leg(a)).data.dataset
    np.testing.assert_array_equal(earlier_product.lat.values,ref.lat.values)
    np.testing.assert_array_equal(earlier_product.lon.values,ref.lon.values)
    np.testing.assert_array_equal(earlier_product.time_bounds.values,ref.time_bounds.values)
    predicted=app_product[VAR]+(ref[VAR]-earlier_product[VAR]).mean("time")
    params=dict(historical_simulation=earlier_product[VAR].assign_attrs(split="train"),
                training_reference=ref[VAR].assign_attrs(split="train"),calibration_source_id=SIM)
    return predicted, params, app_product

@pytest.mark.parametrize("ordinal,a",P)
def test_stable_complete_manual_pipeline_real_numerical_causality_readback(ordinal,a):
    app,hist,ref,_=fixture()
    expected,params,up=calibrated_expected(a,app,hist,ref)
    output=run(app,graph(a),**params)
    out=output.data.dataset
    assert output.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert [x["algorithm"] for x in output.report["graph"]["nodes"]]==[a,B]
    assert out[VAR].shape==(42,3,3) and np.isfinite(out[VAR]).all()
    np.testing.assert_allclose(out[VAR].values,expected.values,rtol=0,atol=1e-9)
    raw=app.copy(deep=True)
    raw[VAR].values[7,2,2]+=2.5
    altered_a=run(raw,leg(a)).data.dataset
    altered=run(raw,graph(a),**params).data.dataset
    expected_delta=(altered_a[VAR]-up[VAR]).values
    np.testing.assert_allclose((altered[VAR]-out[VAR]).values,expected_delta,rtol=0,atol=1e-9)
    assert float(np.max(np.abs(expected_delta)))>.25
    netcdf,_=artifact(out,"scaling-confirmed.nc",VAR)
    with xr.open_dataset(BytesIO(netcdf[1])) as check:
        xr.testing.assert_allclose(check[VAR],out[VAR])
        np.testing.assert_array_equal(check.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("ordinal,a",P)
def test_desktop_scanner_autobinds_matched_kept_history_and_runs_frozen_acceptance(tmp_path,ordinal,a):
    app,hist,ref,held=fixture()
    scan,row=checked(tmp_path,dict(app=app,hist=hist,**{"earlier-measured":ref},holdout=held),graph(a))
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    evidence=report["resources"]["prior_graph_replay"]
    assert evidence["operations"]==[a] and evidence["training_records"]==70
    assert not evidence["used_application_values_for_fitting"]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==9*len(lock.days)
    expected,_,_=calibrated_expected(a,app,hist,ref)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR].values,expected.values,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

def test_cubic_history_replay_keeps_its_scoped_target_instead_of_stale_global_axes():
    app,hist,ref,_=fixture()
    wanted=geometry()
    wrong_global=geometry(lat=(30.24,30.48,30.80))
    actual=run(app,graph(P[1][1],True),geo=wrong_global,priors=(hist,ref),cubic_target_grid=wanted)
    result=actual.data.dataset
    expected,_,_=calibrated_expected(P[1][1],app,hist,ref)
    np.testing.assert_array_equal(result.lat.values,TARGET_LAT)
    np.testing.assert_array_equal(result.lon.values,TARGET_LON)
    np.testing.assert_allclose(result[VAR].values,expected.values,rtol=0,atol=1e-9)
    assert actual.report["resource_preparation"]["prior_graph_replay"]["cubic_geometry"]["no_extrapolation"]

@pytest.mark.parametrize("problem,reason",[
    ("wrong_target","support coordinates differ"),
    ("wrong_crs","CRS differs|same declared geographic CRS"),
    ("point","spatial_semantics"),
    ("nan_history","complete finite"),
    ("outside","outside original coordinate centers|finite"),
])
def test_cubic_cannot_run_doubtful_prior_support(problem,reason):
    app,hist,ref,_=fixture()
    target=geometry()
    if problem=="wrong_target":ref=ref.assign_coords(lon=ref.lon+.015)
    if problem=="wrong_crs":target=geometry(crs="EPSG:3857")
    if problem=="point":ref[VAR].attrs["spatial_semantics"]="point"
    if problem=="nan_history":hist[VAR].values[8,2,2]=np.nan
    if problem=="outside":target=geometry(lat=(30.05,30.48,30.82))
    with pytest.raises(Exception,match=reason):
        run(app,graph(P[1][1],True),geo=target,priors=(hist,ref))

@pytest.mark.parametrize("sink,extra",[("bias.xsdba_dqm",False),(B,True),("bias.xsdba_qdm",True)])
def test_cubic_replay_does_not_generalize_to_intermediate_or_other_bias_method(sink,extra):
    from ecodata.algorithms.prior_graph_replay import compile_prefix
    records=dict(source=dict(operation="source",parents=[],parameters={"source":"source0"}),
                 cubic=dict(operation="spatial.xarray_cubic",parents=["source"],parameters={}),
                 correction=dict(operation=sink,parents=["cubic"],parameters={"replay_training_prefix":True}))
    if extra:
        records["units"]=dict(operation="units.harmonize",parents=["source"],parameters={"target_unit":"K"})
        records["cubic"]["parents"]=["units"]
    # The new exact QDM direct route still does not permit intermediates
    # or extend the direct cubic stage to DQM.
    with pytest.raises(ValueError,match=(
        r"Cubic historical replay is verified only for one ordinary finite xarray cubic stage "
        r"before Scaling or QDM, or one cubic then the verified daily station affine bridge"
    )):
        compile_prefix(records,"correction")

@pytest.mark.parametrize("ordinal,producer",[(43,"bias.xsdba_eqm"),(67,"bias.xsdba_scaling")])
def test_stable_double_thermal_adjustment_is_rejected_after_genuine_first_kernel(ordinal,producer):
    app,hist,meas,_=fixture()
    a=P[0][1]
    prepared=[run(x,leg(a)).data.dataset for x in (app,hist)]
    params=dict(historical_simulation=prepared[1][VAR].assign_attrs(split="train"),
                training_reference=meas[VAR].assign_attrs(split="train"),calibration_source_id=SIM)
    normalized=dict(id="first",algorithm=producer,parents=["source:0"],parameters=dict(adjustment_kind="+"))
    g=dict(nodes=[normalized],output="first")
    first=run(prepared[0],g,**params).data.dataset
    assert first.attrs["bias_adjustment_applied"]==producer and np.isfinite(first[VAR]).all()
    check=REG.get("bias.xsdba_qdm").compatibility(ctx(first,**params))
    assert not check.eligible and any("second bias correction" in x for x in check.reasons)
    g["nodes"].append(dict(id="second",algorithm="bias.xsdba_qdm",parents=["first"],parameters={}))
    g["output"]="second"
    with pytest.raises(Exception,match="second bias correction"):
        run(prepared[0],g,**params)
