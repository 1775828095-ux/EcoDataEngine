from dataclasses import replace
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch049_measured_calendar_month_recovery import inputs, V

A="reconstruction.daily_nearest"
B="reconstruction.daily_month_mean"
a=("A",A,["source:0"],{})
b=("B",B,["A"],{})


def fixture():
    app,ref,c=inputs(0.)
    app=app.copy(deep=True)
    app[V].values[16:18,0,0]=np.nan
    return replace(c,sources=(EcoDataBundle(app),),model_constraints={"unit":"mm/day"}),app


def test_real_nearest_missing_days_are_already_complete_for_monthly_and_keep_support():
    c,app=fixture()
    first=run(c,graph(a)).data.dataset
    assert first[V+"__recovered"].sum().item()==3
    with pytest.raises(ValueError) as err:
        run(c,graph(a,b))
    r=err.value.details["no_operation"]
    assert r["reason_code"]=="VERIFIED_DAILY_NEAREST_ALREADY_COMPLETE_FOR_CALENDAR"
    assert r["executed"] is False and r["retained_estimated_days"]==3
    np.testing.assert_array_equal(first.time_bounds,app.time_bounds)
    netcdf(first,V)
    # Neither a stale archived complete source nor a new requested clock
    # can take the live verified nearest skip.
    raw=replace(c,sources=(EcoDataBundle(first),))
    detached=run(raw,graph((b[0],B,["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(detached[V],first[V])
    shifted=replace(c,parameters={**c.parameters,"target_time_frequency":"1h"})
    direct=run(shifted,graph(a,b)).data.dataset
    np.testing.assert_array_equal(direct.time_bounds,first.time_bounds)


def test_nearest_max_gap_can_leave_new_days_for_actual_independent_monthly_fit():
    c,app=fixture()
    near=(a[0],A,a[2],{"max_gap_days":1})
    before=run(c,graph(near)).data.dataset
    assert before[V].isel(time=slice(16,18)).isnull().all()
    out=run(c,graph(near,b)).data.dataset
    assert out[V+"__recovered"].sum().item()==3
    assert np.isfinite(out[V]).all()
    baseline=run(c,graph((b[0],B,["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(out[V].isel(time=slice(16,18)),baseline[V].isel(time=slice(16,18)))
    netcdf(out,V)
