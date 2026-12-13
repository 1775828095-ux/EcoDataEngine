from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import hour,ctx,pipe,VAR


def test_pchip_physical_projection_retains_one_real_hour_not_fake_series():
    raw=hour().isel(time=2)
    raw[VAR].values[:]=.42*(raw[VAR].values-280.5)
    raw[VAR].attrs.update(units="ug/m^3",physical_variable="pm2.5_mass_concentration")
    c=replace(ctx(raw),model_constraints={"unit":"ug/m^3","nonnegative":True})
    p=pipe()
    a=dict(id="a",algorithm="raster_task.pchip",parents=["source:0"],parameters={})
    b=dict(id="b",algorithm="constraint.series_nonnegative",parents=["a"],parameters={})
    g=dict(nodes=[a,b],output="b")
    par=p.run_graph(replace(c,model_constraints={"unit":"ug/m^3"}),dict(nodes=[a],output="a"),
                    auto_bridge=False,allow_method_replanning=False).data.dataset
    assert par[VAR].dims==("lat","lon") and np.count_nonzero(par[VAR].values<0)>0
    whole=p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
    o=whole.data.dataset
    assert [x["operation"] for x in whole.report["trace"]][-2:]==["raster_task.pchip","constraint.series_nonnegative"]
    assert o[VAR].dims==("time","lat","lon") and o.time.size==1 and o.time.values[0]==raw.time.values
    np.testing.assert_array_equal(o.time_bounds.isel(time=0),raw.time_bounds)
    np.testing.assert_allclose(o[VAR].isel(time=0),np.maximum(par[VAR],0),atol=1e-9,rtol=0)
    ch=raw.copy(deep=True);ch[VAR].values[1:4,1:4]+=.45
    m=p.run_graph(replace(c,sources=(EcoDataBundle(ch),)),g,auto_bridge=False,allow_method_replanning=False).data.dataset
    assert .2<np.max(abs(m[VAR]-o[VAR])).item()<.7
    with xr.open_dataset(BytesIO(o.to_netcdf())) as f:
        xr.testing.assert_allclose(f[VAR],o[VAR]);xr.testing.assert_equal(f.time_bounds,o.time_bounds)
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        p.run_graph(replace(c,model_constraints={"unit":"ug/m^3"}),g,auto_bridge=False)
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        p.run_graph(c,dict(nodes=[dict(b,parents=["source:0"])],output="b"),auto_bridge=False)
    instantaneous=raw.drop_vars("time_bounds")
    instantaneous.time.attrs.pop("bounds")
    instantaneous[VAR].attrs["temporal_semantics"]="instantaneous"
    with pytest.raises(DAGError,match="explicitly nonnegative timed"):
        p.run_graph(replace(c,sources=(EcoDataBundle(instantaneous),)),g,auto_bridge=False)
