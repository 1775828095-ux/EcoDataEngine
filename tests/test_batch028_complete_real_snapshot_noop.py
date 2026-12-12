"""Do not refit or rerun spatial filling on a verified already-complete result."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.format_export import export_dataset_as
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


@pytest.mark.parametrize("a_method,b_method", [
    ("raster_task.station.pykrige_ordinary", "reconstruction.grid_gap_cubic"),
    ("raster_task.station.pykrige_ordinary", "reconstruction.prior_grid_forest"),
    ("raster_task.station.metpy_linear", "reconstruction.prior_grid_forest"),
])
def test_complete_real_utc_raster_is_typed_skip_but_spoof_or_bad_interval_is_not(a_method,b_method):
    raw=hour(1)
    c=replace(ctx(raw),parameters={"grid_gap_recovery":True})
    a=dict(id="A",algorithm=a_method,parents=["source:0"],parameters={})
    args={} if "forest" in b_method else {"grid_gap_recovery":True}
    b=dict(id="B",algorithm=b_method,parents=["A"],parameters=args)
    p=pipe()
    def run(context, *g):
        return p.run_graph(context,dict(nodes=list(g),output=g[-1]["id"]),auto_bridge=False,allow_method_replanning=False)
    upstream=run(c,a).data.dataset
    assert np.isfinite(upstream[VAR]).all() and upstream.time.dims==()
    data,_,_=export_dataset_as(upstream,"complete-verified","NetCDF",VAR)
    with xr.open_dataset(BytesIO(data)) as q:
        xr.testing.assert_equal(q[VAR],upstream[VAR])
        xr.testing.assert_equal(q.time_bounds,upstream.time_bounds)
        disk=q.load()
    with pytest.raises(DAGError) as event:
        run(c,a,b)
    assert event.value.details["kind"]=="no_new_information"
    receipt=event.value.details["no_operation"]
    assert receipt["executed"] is False and receipt["reason_code"]=="FINITE_EXECUTED_SINGLE_RASTER_WITH_NO_GAP"
    assert receipt["kept_values"]==upstream[VAR].size and receipt["actual_bounds_preserved"]
    assert receipt["parent_operation"]==a_method and receipt["verified_epoch"]==str(raw.time.values[0])
    assert event.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    # Reimported result cannot assert the proven original graph execution.
    with pytest.raises(DAGError) as unknown:
        run(replace(c,sources=(EcoDataBundle(disk),)),dict(b,parents=["source:0"]))
    assert unknown.value.details["kind"]=="input_contract"
    no=raw.drop_vars("time_bounds");no.time.attrs.pop("bounds",None)
    with pytest.raises(DAGError) as missing:
        run(replace(c,sources=(EcoDataBundle(no),)),a,b)
    assert missing.value.details["kind"]=="input_contract"
