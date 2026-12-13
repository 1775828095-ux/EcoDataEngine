"""Actual monthly × monthly succeeds; daily samples cannot impersonate full months."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

VAR="temperature"
STATS="temporal.xclim_statistics"
SCALING="bias.xsdba_scaling"
P=dict(temporal_semantics="interval_mean",statistic="mean",target_frequency="MS",ape_complete_periods=True)

def day(year,role):
    dates=pd.date_range(f"{year}-01-01",f"{year}-04-30")
    hours=np.arange(len(dates))
    values=282.+(hours*.03+np.sin(hours*.5))[:,None,None]+np.arange(4).reshape(1,2,2)*.3
    if role=="reference":
        values=values+1.7+(dates.month==2)[:,None,None]*3.
    if role=="application":
        values=values+1.
    attrs=dict(units="K",physical_variable="air_temperature",temporal_semantics="interval_mean",
               spatial_semantics="cell_mean",data_kind="continuous",time_basis="UTC")
    out=xr.Dataset({VAR:(("time","lat","lon"),values,attrs),
           "time_bounds":(("time","bnds"),np.column_stack([dates.values,(dates+pd.Timedelta(days=1)).values]))},
           coords=dict(time=dates,lat=[42.5,42.6],lon=[118.,118.1]),attrs=dict(crs="EPSG:4326",
           source_id="separate-independent-reference" if role=="reference" else "actual-historical-and-application-model",time_basis="UTC"))
    if role != "application":
        out.attrs.update(ecodata_resource_role="training_reference" if role=="reference" else "historical_simulation",
                         ecodata_resource_for="actual-historical-and-application-model", split="train")
    if role=="reference":
        out.attrs["ecodata_resource_provenance"]="measured"
    out.time.attrs["bounds"]="time_bounds"
    out.time.encoding["units"]=out.time_bounds.encoding["units"]="days since 2000-01-01"
    return out

def context(data,**params):
    return AlgorithmContext((EcoDataBundle(data),),VAR,"continuous",parameters=params,
                            model_constraints={"unit":"K"})

def graph(with_scaling=False):
    a=dict(id="a",algorithm=STATS,parents=["source:0"],parameters=dict(P))
    b=dict(id="b",algorithm=SCALING,parents=["a"],parameters={"adjustment_kind":"+"})
    return dict(nodes=[a,b] if with_scaling else [a],output="b" if with_scaling else "a")

@pytest.fixture(scope="module")
def ready():
    reg=platform_registry()
    if any(reg.get(name).spec.status!="available" for name in (STATS,SCALING)):
        pytest.skip("The installed xclim and xsdba runtimes are required")
    actual,prior,reference=day(2023,"application"),day(2021,"historical"),day(2021,"reference")
    runner=UnifiedAlgorithmPipeline(reg)
    m=[runner.run_graph(context(ds),graph(),auto_bridge=False).data.dataset for ds in (actual,prior,reference)]
    h,r=(ds[VAR].assign_attrs(split="train") for ds in m[1:])
    return reg,runner,(actual,prior,reference),m,h,r

def test_complete_independent_xclim_months_run_real_scaling_and_match_analytic_values(ready,tmp_path):
    reg,runner,raw,m,h,r=ready
    original,_,_=raw
    value=runner.run_graph(context(original,historical_simulation=h,training_reference=r,
        calibration_source_id=original.attrs["source_id"]),graph(True),auto_bridge=False)
    out=value.data.dataset
    expected=original[VAR].resample(time="MS").mean()+(r-h).mean("time")
    assert value.report["connection"]["status"]=="QUALITY_ACCEPTED"
    np.testing.assert_allclose(out[VAR].values,expected.values,atol=1e-9)
    out.to_netcdf(tmp_path/"monthly-corrected.nc")
    with xr.open_dataset(tmp_path/"monthly-corrected.nc") as readback:
        np.testing.assert_array_equal(readback.time_bounds,out.time_bounds)
        xr.testing.assert_allclose(readback[VAR],out[VAR])

def test_direct_registered_xclim_monthly_no_longer_trains_on_raw_daily_pair(ready):
    reg,runner,raw,m,_,_=ready
    original,prior,reference=raw
    with pytest.raises(Exception,match="same checked calendar aggregation.*not native daily values"):
        runner.run_graph(context(original,historical_simulation=prior[VAR].assign_attrs(split="train"),
            training_reference=reference[VAR].assign_attrs(split="train"),calibration_source_id=original.attrs["source_id"]),
            graph(True),auto_bridge=False)

@pytest.mark.parametrize("problem,needle",[
    ("wrong_boundary","actual complete calendar-month intervals"),
    ("wrong_count","actual complete calendar-month intervals"),
    ("missing_boundary","verified start, end"),
    ("wrong_reducer","same reducer"),
    ("not_independent","distinct independent reference"),
    ("no_measurement_provenance","declared simulation and independent measured reference roles"),
])
def test_check_actual_cadence_reducer_bounds_and_source_identity(ready,problem,needle):
    reg,_,raw,m,h,r=ready
    a,b=h.copy(deep=True),r.copy(deep=True)
    if problem=="wrong_boundary": b=b.assign_coords(xclim_support_end=b.xclim_support_end-np.timedelta64(1,"D"))
    if problem=="wrong_count": b=b.assign_coords(xclim_daily_count=b.xclim_daily_count-1)
    if problem=="missing_boundary": b=b.drop_vars("xclim_support_end")
    if problem=="wrong_reducer": b=b.assign_attrs(statistic="sum",temporal_semantics="interval_total")
    if problem=="not_independent": b=b.assign_attrs(xclim_aggregate_source_id=a.attrs["xclim_aggregate_source_id"])
    if problem=="no_measurement_provenance": b=b.assign_attrs(xclim_aggregate_resource_provenance="")
    gate=reg.get(SCALING).compatibility(context(m[0],historical_simulation=a,training_reference=b,
                                               calibration_source_id=raw[0].attrs["source_id"]))
    assert not gate.eligible and any(needle in q for q in gate.reasons),gate.reasons

def test_existing_irregular_non_xclim_scaling_is_outside_the_monthly_guard(ready):
    reg,_,raw,_,_,_=ready
    idx=[0,1,4,8,13,23,53]
    app,prior,ref=(d.isel(time=idx) for d in raw)
    assert reg.get(SCALING).compatibility(context(app,
        historical_simulation=prior[VAR].assign_attrs(split="train"),training_reference=ref[VAR].assign_attrs(split="train"),
        calibration_source_id=app.attrs["source_id"])).eligible


def test_explicit_parameter_must_not_issue_proof_for_undeclared_daily_means(ready):
    _,runner,raw,_,_,_=ready
    wrong=raw[0].copy(deep=True)
    wrong[VAR].attrs["temporal_semantics"]="state"
    result=runner.run_graph(context(wrong),graph(),auto_bridge=False).data.dataset
    assert "xclim_monthly_support" not in result[VAR].attrs
    assert "xclim_support_end" not in result[VAR].coords
