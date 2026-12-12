"""Keep the true UTC instant and the separate monthly-support evidence distinct."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_batch015_coarse_consistency_exact_interval import fixture,V


@pytest.mark.parametrize("operator",["raster_task.coarse_consistency","raster_task.fusion.idw"])
def test_actual_xclim_february_retains_bounds_and_honest_target_spatial_role(operator):
    app,ref,c,_=fixture()
    starts=pd.date_range("2024-02-01","2024-03-01",freq="D",inclusive="left").to_numpy()
    end=starts[-1]+np.timedelta64(1,"D")
    hourly=app.isel(time=0,drop=True).drop_vars("time_bounds").expand_dims(time=starts).copy(deep=True)
    hourly[V].values[:]+=.002*np.arange(29)[:,None,None]
    hourly["time_bounds"]=(("time","bnds"),np.column_stack([starts,starts+np.timedelta64(1,"D")]))
    hourly.time.attrs.update(timezone="UTC",time_basis="UTC",bounds="time_bounds")
    ref=ref.assign_coords(time=starts[0])
    ref["time_bounds"]=("bnds",[starts[0],end])
    ref.time.attrs.update(timezone="UTC",time_basis="UTC",bounds="time_bounds")
    k=replace(c,sources=(EcoDataBundle(hourly),),parameters={"coarse_reference":ref} if operator.endswith("coarse_consistency") else {})
    if operator.endswith("idw"):
        k=replace(k,target_lat=(31.5,31.76,32.1,32.5),target_lon=(110.5,110.76,111.1,111.5))
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    a=dict(id="a",algorithm="temporal.xclim_statistics",parents=["source:0"],
           parameters=dict(target_frequency="MS",statistic="mean",ape_complete_periods=True))
    b=dict(id="b",algorithm=operator,parents=["a"],parameters={})
    graph=dict(nodes=[a,b],output="b")
    result=pipe.run_graph(k,graph,auto_bridge=False,allow_method_replanning=False)
    out=result.data.dataset
    assert out.time.values==starts[0] and out.time.attrs.get("bounds")=="time_bounds"
    np.testing.assert_array_equal(out.time_bounds.values,[starts[0],end])
    assert np.isfinite(out[V]).all()
    if operator.endswith("idw"):
        assert out[V].attrs["spatial_semantics"]=="grid_estimate"
        assert out[V].attrs["source_spatial_semantics"]=="cell_mean"
    else:
        assert out[V].attrs["spatial_semantics"]=="cell_mean"
