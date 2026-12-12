
"""A verified complete snapshot does not justify a second gap reconstruction."""
from dataclasses import replace
import numpy as np
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_gp_residual import case
from test_raster_pchip_scoped_interval import ctx, hour, VAR

LINEAR="reconstruction.grid_gap_linear"

@pytest.mark.parametrize("source", ["raster_task.fusion.idw", "fusion.idw",
                                   "raster_task.station.metpy_linear", "raster_task.spatial.xarray_cubic"])
def test_037_047_062_072_verified_no_new_snapshot(source):
    c=ctx(hour(1))
    if source=="fusion.idw":
        c=case()
        raw=c.sources[0].dataset.assign_attrs(source_id="native-grid-geometry", time_basis="UTC")
        raw.time.attrs["timezone"]="UTC"
        concentration=raw[c.variable]
        concentration.attrs.update(temporal_semantics="instantaneous", spatial_semantics="grid_estimate")
        measured=c.observations.copy(deep=True)
        measured.attrs.update(source_id="independent-native-ground-sites",source_role="measured",
                              crs="EPSG:4326",time_basis="UTC",temporal_semantics="instantaneous")
        c=replace(c,sources=(EcoDataBundle(raw),),observations=measured)
    a=dict(id="a",algorithm=source,parents=["source:0"],parameters={})
    b=dict(id="b",algorithm=LINEAR,parents=["a"],parameters={"grid_gap_recovery":True})
    p=UnifiedAlgorithmPipeline(platform_registry())
    def run(c,*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),
                           auto_bridge=False,allow_method_replanning=False).data.dataset
    live=run(c,a)
    assert live.time.ndim==0 and np.isfinite(live[c.variable]).all()
    with pytest.raises(DAGError,match="no remaining cells") as event:
        run(c,a,b)
    assert event.value.details["kind"]=="no_new_information"
    assert event.value.details["no_operation"]["reason_code"]=="FINITE_EXECUTED_SINGLE_RASTER_WITH_NO_GAP"
    assert event.value.trace[-1]["executed"] is False
    detached=replace(c,sources=(EcoDataBundle(live),))
    with pytest.raises(DAGError,match="Timed two-dimensional rectilinear") as denied:
        run(detached,dict(b,parents=["source:0"]))
    assert denied.value.details["kind"]!="no_new_information"
    raw=hour(3)
    raw[VAR].values[1,2,2]=np.nan
    repaired=run(ctx(raw),dict(b,parents=["source:0"]))
    assert np.isfinite(repaired[VAR]).all()
    np.testing.assert_array_equal(repaired.time_bounds,raw.time_bounds)
