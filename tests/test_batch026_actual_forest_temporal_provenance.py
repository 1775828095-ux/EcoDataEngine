"""Time interpolation must carry sensitivity to actual earlier-only grid fills, not a stale mask."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch003_forest_skip import scientific_case, B, V


@pytest.mark.parametrize("kernel", ["linear", "nearest"])
def test_native_forest_then_time_retains_original_mask_and_actual_target_contribution(kernel):
    ctx,_=scientific_case()
    scan=ctx.sources[0].dataset.copy(deep=True)
    scan["uncertainty"]=xr.full_like(scan[V],.1)
    scan.uncertainty.attrs=dict(units="1",uncertainty_for_variable=V,uncertainty_kind="standard_deviation")
    ctx=replace(ctx,sources=(EcoDataBundle(scan),))
    pipe=UnifiedAlgorithmPipeline(platform_registry())
    a=dict(id="A",algorithm=B,parents=["source:0"],parameters={"grid_predictor_features":["lai","rain"]})
    b=dict(id="B",algorithm="temporal.semantic",parents=["A"],
           parameters={"target_time_frequency":"12h","temporal_interpolation":kernel})
    r=pipe.run_graph(ctx,dict(nodes=[a],output="A"),auto_bridge=False,allow_method_replanning=False).data.dataset
    o=pipe.run_graph(ctx,dict(nodes=[a,b],output="B"),auto_bridge=False,allow_method_replanning=False).data.dataset
    native=~np.isfinite(scan[V].values)
    np.testing.assert_array_equal(r.prior_grid_forest_recovered,native)
    np.testing.assert_array_equal(np.isnan(r.uncertainty),native)
    np.testing.assert_array_equal(o.prior_grid_forest_recovered,native)
    assert o.prior_grid_forest_recovered.dims==("forest_input_time","lat","lon")
    assert o.sizes["forest_input_time"]==14 and o.sizes["time"]==27
    np.testing.assert_array_equal(o.forest_input_time,scan.time)
    mark=o.temporal_uses_prior_grid_forest_estimate.values
    at=[[2,4,4],[3,4,4],[6,0,0],[7,0,0]]
    if kernel=="linear":at += [[1,4,4],[5,0,0]]
    assert sorted(np.argwhere(mark).tolist())==sorted(at)
    np.testing.assert_allclose(o[V],r[V].interp(time=o.time.values,method=kernel),atol=1e-10)
    assert "prior_grid_forest_recovery_mask" not in o[V].attrs
    native_file,_=artifact(o,"truthful-forest-time.nc",V)
    with xr.open_dataset(BytesIO(native_file[1])) as reopen:
        xr.testing.assert_equal(reopen.temporal_uses_prior_grid_forest_estimate,o.temporal_uses_prior_grid_forest_estimate)
        xr.testing.assert_allclose(reopen[V],o[V])
