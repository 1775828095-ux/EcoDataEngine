"""Already complete verified modeled days are not relabeled or silently scored."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run, netcdf
from test_batch049_measured_calendar_month_recovery import inputs, V

A="baseline.temporal_ffill"
B="reconstruction.daily_month_mean"
a=("a",A,["source:0"],{})
b=("b",B,["a"],{})


def fixture(leading=False):
    d,r,c=inputs(0.)
    d=d.isel(lat=0,lon=0,drop=False).copy(deep=True)
    r=r.isel(lat=0,lon=0,drop=False)
    d[V].values[14:16]=np.nan
    if leading:d[V].values[0]=np.nan
    p={**c.parameters,"prior_resources":{"training_reference":r}}
    return replace(c,sources=(EcoDataBundle(d),),model_constraints={"unit":"mm/day"},parameters=p),d


def test_actual_complete_interior_daily_baseline_explicitly_skips_repeat_climatology():
    c,d=fixture()
    ar=run(c,graph(a)).data.dataset
    assert ar[V+"__recovered"].sum().item()==3
    with pytest.raises(ValueError) as e:run(c,graph(a,b))
    got=e.value.details["no_operation"]
    assert got["reason_code"]=="VERIFIED_DAILY_FORWARD_FILL_ALREADY_COMPLETE_FOR_MONTHLY"
    assert got["executed"] is False
    np.testing.assert_array_equal(ar.time_bounds,d.time_bounds)
    netcdf(ar,V)

def test_actual_opening_gap_keeps_prior_model_calendar_needed_and_no_stale_skip():
    c,d=fixture(leading=True)
    ar=run(c,graph(a)).data.dataset;assert np.isnan(ar[V].isel(time=0).item())
    br=run(c,graph(a,b)).data.dataset
    assert np.isfinite(br[V].isel(time=0).item()) and br[V+"__recovered"].sum().item()==4
    control=run(c,graph((b[0],B,["source:0"],{}))).data.dataset
    assert control[V].isel(time=0).item()==br[V].isel(time=0).item()
    np.testing.assert_array_equal(br.time_bounds,d.time_bounds)
