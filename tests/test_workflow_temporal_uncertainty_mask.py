"""Temporal baseline leaves unestimated uncertainty unknown only at newly recovered rows."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle


@pytest.mark.parametrize("method", ["nearest","ffill"])
@pytest.mark.parametrize("field", ["uncertainty","assessed_sigma"])
def test_registered_baseline_never_inherits_instrument_sigma_at_recovered_values(method, field):
    time=pd.date_range("2025-02-03",periods=6,freq="h")
    sigma=np.array([.7,.9,.8,1.,.73,.85])
    raw=xr.Dataset({"value":("time",[4.,5.,np.nan,np.nan,8.,9.]),
                   field:("time",sigma), "value__recovered":("time",np.array([0,1,0,0,0,0],dtype=np.uint8)),
                   "other_observed_sigma":("time",sigma+.4)}, coords={"time":time})
    raw.value.attrs.update(units="1", recovery_mask="value__recovered")
    raw[field].attrs.update(units="1",uncertainty_kind="standard_deviation")
    raw.other_observed_sigma.attrs.update(units="1",uncertainty_kind="standard_deviation",
                                          uncertainty_for_variable="other_measurement")
    node=dict(id="gap",algorithm=f"baseline.temporal_{method}",parents=["source:0"],parameters={})
    ctx=AlgorithmContext((EcoDataBundle(raw),),"value","continuous",parameters={"uncertainty_variable":field})
    out,trace=execute_field_graph(dict(nodes=[node],output="gap"),platform_registry(),ctx)
    detail=trace[-1]["outputs"]["field"]["metadata"]["report"]
    assert detail["filled"]==2 and detail["stale_sigma_cleared"]==2
    assert detail["estimated_recovery_uncertainty"] is False
    assert np.isnan(out[field].values[2:4]).all()
    np.testing.assert_array_equal(out[field].values[[0,1,4,5]],sigma[[0,1,4,5]])
    np.testing.assert_array_equal(raw[field].values,sigma)
    np.testing.assert_array_equal(out.other_observed_sigma,raw.other_observed_sigma)
    np.testing.assert_array_equal(out.value__recovered,[0,1,1,1,0,0])
    assert out[field].attrs==raw[field].attrs
    # Prior recovered values that already had genuine uncertainty aren't
    # altered; the mask union itself never erases that older evidence.
    assert out[field].values[1] == .9
