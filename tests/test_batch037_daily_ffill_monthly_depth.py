"""Live UTC daily forward-fill estimates are counted, not recast as measured or split days."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import model, node, run, V, FF


def test_actual_daily_forward_fill_contributes_correct_calendar_depth_and_provenance():
    d,c=model()
    a=node("a",FF,"source:0")
    b=node("b","temporal.semantic","a",target_time_frequency="MS")
    args=replace(c,model_constraints={"output_unit":"mm"})
    q=run(args,a,b)
    true_A=run(c,a)
    assert q[V].attrs["units"]=="mm" and q[V].attrs["source_role"]=="model_estimate"
    assert q[V].attrs["monthly_estimated_day_count"]=="daily_ffill_estimated_day_count"
    assert q.daily_ffill_estimated_day_count.item()==1 and q.daily_ffill_retained_day_count.item()==28
    assert "recovery_mask" not in q[V].attrs and q[V].item()==pytest.approx(true_A[V].sum().item())
    d2=d.copy(deep=True);d2[V].values[6]+=.42
    alt=run(replace(args,sources=(EcoDataBundle(d2),)),a,b)
    assert alt[V].item()-q[V].item()==pytest.approx(.84)
    np.testing.assert_array_equal(q.time_bounds.values,np.array([["2024-02-01","2024-03-01"]],dtype="datetime64[ns]"))
    with xr.open_dataset(BytesIO(q.to_netcdf())) as r:
        assert r.daily_ffill_estimated_day_count.item()==1
        np.testing.assert_array_equal(r.daily_ffill_filled_utc_day,q.daily_ffill_filled_utc_day)
    wrong=replace(args,model_constraints={"output_unit":"mm/day"})
    with pytest.raises(DAGError,match="calendar-month depth in mm"):
        run(wrong,a,b)
    with pytest.raises(DAGError,match="complete original bounded UTC calendar months"):
        run(replace(args,sources=(EcoDataBundle(d.isel(time=slice(1,None))),)),a,b)
