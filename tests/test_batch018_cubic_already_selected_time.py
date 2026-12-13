from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import ctx, hour, pipe, VAR


def test_exact_scalar_cubic_selection_skips_b_but_keeps_existing_numeric_product():
    raw = hour().isel(time=2)
    stamp = raw.time.values
    c = ctx(raw)
    pipeline = pipe()
    a = dict(id="a", algorithm="raster_task.spatial.xarray_cubic", parents=["source:0"], parameters={})
    b = dict(id="b", algorithm="bridge.select_time", parents=["a"], parameters={"timestamps": [str(stamp)]})
    a_graph = dict(nodes=[a], output="a")
    g = dict(nodes=[a, b], output="b")
    actual = pipeline.run_graph(c, a_graph, auto_bridge=False).data.dataset
    assert np.isfinite(actual[VAR]).all() and actual.time.dims == () and actual.time.values == stamp
    np.testing.assert_array_equal(actual.time_bounds, raw.time_bounds)
    with xr.open_dataset(BytesIO(actual.to_netcdf())) as reopened:
        xr.testing.assert_allclose(reopened[VAR], actual[VAR])
        xr.testing.assert_equal(reopened.time_bounds, actual.time_bounds)
    with pytest.raises(DAGError) as no_op:
        pipeline.run_graph(c, g, auto_bridge=False, allow_method_replanning=False)
    assert no_op.value.details["kind"] == "no_new_information"
    proof = no_op.value.details["no_operation"]
    assert proof["reason_code"] == "EXACT_SINGLE_UTC_CUBIC_SNAPSHOT"
    assert proof["preserved_time_bounds"] is True and proof["executed"] is False
    assert no_op.value.trace[-1]["status"] == "SKIPPED_NO_NEW_INFORMATION"
    assert no_op.value.trace[-1]["operation"] == b["algorithm"]
    changed = raw.copy(deep=True)
    changed[VAR].values[:] += 1.15
    moved = pipeline.run_graph(replace(c, sources=(EcoDataBundle(changed),)), a_graph, auto_bridge=False).data.dataset
    np.testing.assert_allclose(moved[VAR]-actual[VAR], 1.15, rtol=0, atol=1e-8)
    for labels in ([str(stamp + np.timedelta64(1,"h"))], [str(stamp),str(stamp + np.timedelta64(1,"h"))], [str(stamp)+"Z"]):
        wrong = dict(nodes=[a, dict(b,parameters=dict(timestamps=labels))], output="b")
        with pytest.raises(DAGError,match="labelled time") as error:
            pipeline.run_graph(c, wrong, auto_bridge=False, allow_method_replanning=False)
        assert error.value.details["kind"]=="input_contract"
    # A scalar field with neither provenance nor an executable upstream record is not converted to a time series.
    raw_graph = dict(nodes=[dict(b,parents=["source:0"])], output="b")
    with pytest.raises(DAGError,match="labelled time"):
        pipeline.run_graph(c, raw_graph, auto_bridge=False)
    # The ordinary multi-label selector must still select an actual subset.
    axis=hour()
    result=pipeline.run_graph(ctx(axis),raw_graph,auto_bridge=False).data.dataset
    assert result.sizes["time"]==1 and result.time.values[0]==stamp
