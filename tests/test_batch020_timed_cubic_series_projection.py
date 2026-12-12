from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour,ctx,pipe,VAR


def test_verified_cubic_interval_can_be_projected_without_inventing_other_hours():
    q=hour().isel(time=2)
    q[VAR].values[:]=.43*(q[VAR].values-280.3)
    q[VAR].attrs.update(units="ug/m^3",physical_variable="pm2.5_mass_concentration")
    c=replace(ctx(q),model_constraints={"unit":"ug/m^3","nonnegative":True})
    a=dict(id="a",algorithm="raster_task.spatial.xarray_cubic",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="constraint.series_nonnegative",parents=["a"],parameters={})
    g=dict(nodes=[a,b],output="b")
    engine=pipe()
    a_only=dict(nodes=[a],output="a")
    unconstrained=replace(c,model_constraints={"unit":"ug/m^3"})
    parent=engine.run_graph(unconstrained,a_only,auto_bridge=False,allow_method_replanning=False).data.dataset
    assert parent.time.dims==() and np.count_nonzero(parent[VAR].values<0)>0
    r=engine.run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
    out=r.data.dataset
    assert [x["operation"] for x in r.report["trace"]][-2:]==[a["algorithm"],b["algorithm"]]
    assert out[VAR].dims==("time","lat","lon") and out.time.size==1
    assert out.time.values[0]==q.time.values
    np.testing.assert_allclose(out[VAR].isel(time=0),np.maximum(parent[VAR],0),rtol=0,atol=1e-9)
    np.testing.assert_array_equal(out.time_bounds.isel(time=0),q.time_bounds)
    with xr.open_dataset(BytesIO(out.to_netcdf())) as reread:
        xr.testing.assert_allclose(out[VAR],reread[VAR]);xr.testing.assert_equal(out.time_bounds,reread.time_bounds)
    z=q.copy(deep=True)
    z[VAR].values[1:3,1:3]+=.42
    u=engine.run_graph(replace(c,sources=(EcoDataBundle(z),)),g,auto_bridge=False).data.dataset
    assert np.max(abs(u[VAR]-out[VAR])).item()>.1
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        engine.run_graph(unconstrained,g,auto_bridge=False)
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        engine.run_graph(c,dict(nodes=[dict(b,parents=["source:0"])],output="b"),auto_bridge=False)
    absent=q.drop_vars("time_bounds");absent.time.attrs.pop("bounds")
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        engine.run_graph(replace(c,sources=(EcoDataBundle(absent),)),g,auto_bridge=False)
    no_clock=q.copy(deep=True);no_clock.attrs.pop("time_basis");no_clock.time.attrs.pop("timezone")
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        engine.run_graph(replace(c,sources=(EcoDataBundle(no_clock),)),g,auto_bridge=False)
