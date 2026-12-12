"""Exact selector B cannot legitimize a fabricated endpoint from raster-linear A."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR,ctx,hour,pipe


def test_strict_actual_interior_time_selection_follows_numeric_donor_and_refuses_outside():
    d=hour(7).isel(time=[0,2,4,6]).drop_vars("time_bounds")
    d.time.attrs.pop("bounds",None)
    d[VAR].attrs["temporal_semantics"]="instantaneous"
    t=d.time.values[0]+np.arange(7)*np.timedelta64(1,"h")
    a=dict(id="A",algorithm="temporal.raster_linear",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="bridge.select_time",parents=["A"],parameters={"timestamps":list(map(str,t[[1,5]]))})
    c=replace(ctx(d),parameters={"raster_target_times":list(map(str,t))})
    p=pipe()
    def run(c,b):
        return p.run_graph(c,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset
    actual=run(c,b)
    np.testing.assert_array_equal(actual.time,t[[1,5]])
    assert actual.time.attrs["timezone"]=="UTC"
    good=d.copy(deep=True)
    good[VAR].values[1,3,3]+=3.2
    output_delta=run(replace(c,sources=(EcoDataBundle(good),)),b)[VAR]-actual[VAR]
    assert output_delta.values[0,3,3]==pytest.approx(1.6)
    assert np.count_nonzero(np.abs(output_delta.values)>1.e-10)==1
    early=t[0]-np.timedelta64(20,"m")
    outside=replace(c,parameters={"raster_target_times":list(map(str,np.r_[early,t]))})
    with pytest.raises(DAGError,match="bracketing"):
        run(outside,dict(b,parameters={"timestamps":[str(early)]}))
    with pytest.raises(DAGError,match="cannot fill missing target"):
        run(c,dict(b,parameters={"timestamps":[str(t[2]+np.timedelta64(15,"m"))]}))
