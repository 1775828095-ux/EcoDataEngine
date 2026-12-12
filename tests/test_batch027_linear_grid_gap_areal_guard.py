"""A centre interpolation cannot become an exact missing coarse-area statistic."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT


@pytest.mark.parametrize("interior_only", [True, False])
def test_actual_repair_estimate_does_not_enter_coarse_constraints(interior_only):
    axes = tuple(30.2 + np.arange(5) * .2), tuple(110.2 + np.arange(5) * .2)
    fine = tuple(30.15 + np.arange(10) * .1), tuple(110.15 + np.arange(10) * .1)
    t = np.datetime64("2025-09-15T01:00:00", "ns")
    next_t = t + np.timedelta64(1, "h")
    y, x = np.indices((5, 5))
    field = (8. + .37 * y + .49 * x + .08 * x * y)[None]
    raw = xr.Dataset({
        "pm25": (("time", "lat", "lon"), field, dict(units="ug m-3", data_kind="continuous",
            spatial_semantics="cell_mean", physical_variable="pm25", temporal_semantics="mean")),
        "time_bounds": (("time", "edge"), [[t, next_t]]),
    }, coords=dict(lat=list(axes[0]), lon=list(axes[1]), time=[t]),
       attrs=dict(crs="EPSG:4326", source_id="actual-native-area", time_basis="UTC"))
    raw.time.attrs.update(time_basis="UTC", bounds="time_bounds")
    for axis in ("lat", "lon"):
        edges = raw[axis].values + np.array([[-.1], [.1]])
        raw[axis+"_bounds"] = ((axis, "edge"), edges.T)
        raw[axis].attrs["bounds"] = axis+"_bounds"
    obs = pd.DataFrame(dict(station_id=["a", "b", "c", "d"],
        time=[str(t)+"Z"]*4, interval_start=[str(t)+"Z"]*4, interval_end=[str(next_t)+"Z"]*4,
        latitude=np.asarray(fine[0])[[1, 3, 6, 8]],longitude=np.asarray(fine[1])[[3, 7, 4, 2]],
        variable=["pm25"]*4, unit=["ug m-3"]*4, value=[8.65, 9.2, 10.1, 11.], split=["train"]*4,
        source_role=["measured"]*4))
    obs.attrs.update(time_basis="UTC", source_id="independent-station-cohort", source_role="measured")
    missing = raw.copy(deep=True)
    missing.pm25.values[0, 2, 2] = np.nan
    context = AlgorithmContext((EcoDataBundle(missing),), "pm25", "continuous",
        *fine, observations=obs, parameters={"adaptive":False}, model_constraints={"unit":"ug m-3"})
    a = dict(id="A", algorithm="reconstruction.grid_gap_linear", parents=["source:0"],
        parameters={"grid_gap_recovery":True, **({"grid_gap_interior_only":True} if interior_only else {})})
    b = dict(id="B", algorithm="downscale.qp", parents=["A"], parameters={})
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    def run(c,*nodes):
        return pipeline.run_graph(c, dict(nodes=list(nodes),output=nodes[-1]["id"]),
            auto_bridge=False,allow_method_replanning=False)
    repair=run(context,a).data.dataset
    assert repair.pm25.attrs["spatial_semantics"]=="cell_mean"
    assert repair.pm25.attrs["areal_support_status"]==UNVERIFIED_CENTRE_SUPPORT
    assert repair.grid_gap_recovered.sum().item() == 1 and repair.grid_gap_recovered[0,2,2].item()
    np.testing.assert_array_equal(repair.pm25.values[np.isfinite(missing.pm25)],missing.pm25.values[np.isfinite(missing.pm25)])
    assert np.isfinite(repair.pm25).all()
    np.testing.assert_array_equal(repair.time_bounds, raw.time_bounds)
    with pytest.raises(DAGError,match="actual areal coarse values"):
        run(context,a,b)
    exact = run(replace(context,sources=(EcoDataBundle(raw),)),dict(b,parents=["source:0"])).data.dataset
    np.testing.assert_allclose(exact.pm25.values.reshape(1,5,2,5,2).mean(axis=(2,4)),raw.pm25,atol=5e-6)
