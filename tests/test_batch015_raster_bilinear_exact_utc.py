from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR, hour, L, X, Y, C, ctx, pipe


def test_bilinear_wrapper_uses_actual_selected_interval_data_and_CF_clock():
    d=hour()
    a=dict(id="a",algorithm="bridge.select_time",parents=["source:0"],parameters={"timestamps":[str(d.time.values[2])]})
    b=dict(id="b",algorithm="raster_task.spatial.bilinear",parents=["a"],parameters={})
    g=dict(nodes=[a,b],output="b")
    p=pipe()
    local=ctx(d)
    r=p.run_graph(local,g,auto_bridge=False,allow_method_replanning=False)
    assert r.report["connection"]["status"]=="QUALITY_ACCEPTED"
    o=r.data.dataset
    coords=np.stack(np.meshgrid(Y,C,indexing="ij"),axis=-1)
    expected=RegularGridInterpolator((L,X),d[VAR].values[2])(coords)
    np.testing.assert_allclose(o[VAR],expected,rtol=0,atol=1e-9)
    assert o.time.dims==() and o.time.values==d.time.values[2]
    np.testing.assert_array_equal(o.time_bounds,d.time_bounds.values[2,:])
    alt=d.copy(deep=True); alt[VAR].values[2]+=1.17;alt[VAR].values[5]+=12.
    next_result=p.run_graph(replace(local,sources=(EcoDataBundle(alt),)),g,auto_bridge=False,allow_method_replanning=False)
    np.testing.assert_allclose(next_result.data.dataset[VAR]-o[VAR],1.17,rtol=0,atol=1e-9)
    with xr.open_dataset(BytesIO(o.to_netcdf())) as got:
        xr.testing.assert_allclose(got[VAR],o[VAR])
        xr.testing.assert_equal(got.time_bounds,o.time_bounds)
    multi=dict(nodes=[dict(a,parameters={"timestamps":[str(d.time.values[2]),str(d.time.values[4])]}),b],output="b")
    with pytest.raises(DAGError,match="Explicit single labelled raster time"):
        p.run_graph(local,multi,auto_bridge=False,allow_method_replanning=False)
    bad=d.copy(deep=True)
    bad.attrs.pop("time_basis")
    bad.time.attrs.pop("timezone")
    with pytest.raises(DAGError,match="verified UTC instant"):
        p.run_graph(replace(local,sources=(EcoDataBundle(bad),)),g,auto_bridge=False,allow_method_replanning=False)
