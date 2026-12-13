"""Stage-17 focused tests promoted into isolated source only after the deck is frozen."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour, ctx, pipe, VAR, L, X, Y, C


@pytest.mark.parametrize(("upstream","downstream","aggregation","interpolation"),[
    ("bridge.select_time","raster_task.spatial.xarray_cubic",False,"cubic"),
    ("bridge.select_time","raster_task.spatial.nearest",False,"nearest"),
    ("temporal.semantic_resample","raster_task.spatial.xarray_cubic",True,"cubic"),
])
def test_selected_utc_plane_reaches_actual_raster_geometry(upstream,downstream,aggregation,interpolation):
    app=hour(); p=pipe(); c=ctx(app)
    stamp=app.time.values[0 if aggregation else 2]
    a=dict(id="a",algorithm=upstream,parents=["source:0"],
           parameters={"target_time_frequency":"6h"} if aggregation else {"timestamps":[str(stamp)]})
    b=dict(id="b",algorithm=downstream,parents=["a"],parameters={})
    graph=dict(nodes=[a,b],output="b")
    o=p.run_graph(c,graph,auto_bridge=False,allow_method_replanning=False).data.dataset
    field=app[VAR].values.mean(axis=0) if aggregation else app[VAR].values[2]
    coords=np.stack(np.meshgrid(Y,C,indexing="ij"),axis=-1)
    ref=RegularGridInterpolator((L,X),field,method=interpolation)(coords)
    np.testing.assert_allclose(o[VAR],ref,rtol=0,atol=.01 if interpolation=='cubic' else 1e-9)
    assert o.time.dims==() and o.time.values==stamp and o.time.attrs.get("timezone")=="UTC"
    expect=np.asarray([app.time_bounds.values[0,0],app.time_bounds.values[-1,1]]) if aggregation else app.time_bounds.values[2]
    np.testing.assert_array_equal(o.time_bounds.values,expect)
    pert=app.copy(deep=True)
    if aggregation:
        pert[VAR].values[4]+=1.8;step=.3
    else:
        pert[VAR].values[2]+=1.03;pert[VAR].values[5]+=9;step=1.03
    d=p.run_graph(replace(c,sources=(EcoDataBundle(pert),)),graph,auto_bridge=False).data.dataset
    np.testing.assert_allclose(d[VAR]-o[VAR],step,rtol=0,atol=.005 if interpolation=='cubic' else 1e-9)
    with xr.open_dataset(BytesIO(o.to_netcdf())) as output:
        xr.testing.assert_allclose(output[VAR],o[VAR])
        xr.testing.assert_equal(output.time_bounds,o.time_bounds)
    if aggregation:
        too_long=hour(12);multiple=graph
    else:
        too_long=app
        multiple=dict(nodes=[dict(a,parameters={"timestamps":[str(stamp),str(app.time.values[5])]}),b],output="b")
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        p.run_graph(replace(c,sources=(EcoDataBundle(too_long),)),multiple,auto_bridge=False)
    no_utc=app.copy(deep=True);no_utc.attrs.pop("time_basis");no_utc.time.attrs.pop("timezone")
    with pytest.raises(DAGError,match="verified UTC instant"):
        p.run_graph(replace(c,sources=(EcoDataBundle(no_utc),)),graph,auto_bridge=False)
