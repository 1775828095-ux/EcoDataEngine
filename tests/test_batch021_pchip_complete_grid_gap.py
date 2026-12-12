from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour,ctx,pipe,VAR


@pytest.mark.parametrize("method",["nearest","linear"])
def test_actual_complete_pchip_verified_interval_needs_no_grid_repair(method):
    raw=hour().isel(time=2)
    c=ctx(raw)
    engine=pipe()
    a=dict(id="a",algorithm="raster_task.pchip",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm=f"reconstruction.grid_gap_{method}",parents=["a"],
           parameters=dict(grid_gap_recovery=True))
    whole=dict(nodes=[a,b],output="b")
    x=engine.run_graph(c,dict(nodes=[a],output="a"),auto_bridge=False).data.dataset
    assert x[VAR].dims==("lat","lon") and np.isfinite(x[VAR]).all()
    xr.testing.assert_equal(raw.time_bounds,x.time_bounds)
    with xr.open_dataset(BytesIO(x.to_netcdf())) as y:
        xr.testing.assert_allclose(x[VAR],y[VAR])
        xr.testing.assert_equal(x.time_bounds,y.time_bounds)
    with pytest.raises(DAGError) as event:
        engine.run_graph(c,whole,auto_bridge=False,allow_method_replanning=False)
    assert event.value.details["kind"]=="no_new_information"
    assert event.value.details["no_operation"]["reason_code"]=="FINITE_PCHIP_RASTER_ON_VERIFIED_INTERVAL"
    assert event.value.details["no_operation"]["executed"] is False
    assert event.value.trace[-1]["status"]=="SKIPPED_NO_NEW_INFORMATION"
    raw_without_bounds=raw.drop_vars("time_bounds")
    raw_without_bounds.time.attrs.pop("bounds")
    with pytest.raises(DAGError,match="PCHIP interval raster requires actual ordered UTC bounds") as no_bounds:
        engine.run_graph(replace(c,sources=(EcoDataBundle(raw_without_bounds),)),whole,auto_bridge=False)
    assert no_bounds.value.details["kind"]=="input_contract"
    with pytest.raises(DAGError,match="Timed two-dimensional"):
        engine.run_graph(c,dict(nodes=[dict(b,parents=["source:0"])],output="b"),auto_bridge=False)
    with pytest.raises(DAGError,match="Explicit grid-gap task required"):
        engine.run_graph(c,dict(nodes=[a,dict(b,parameters={})],output="b"),auto_bridge=False)
    # The same downstream still executes and fills on a genuinely timed 2D field.
    timed=hour()
    timed[VAR].values[1,2,2]=np.nan
    out=engine.run_graph(ctx(timed),dict(nodes=[dict(b,parents=["source:0"])],output="b"),auto_bridge=False)
    assert np.isfinite(out.data.dataset[VAR]).all()
    assert out.report["trace"][-1]["status"]=="PASS"
