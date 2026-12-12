"""Prove unchanged support from live producer; input files cannot assert this status."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_raster_pchip_scoped_interval import VAR, ctx, hour, pipe


@pytest.mark.parametrize("producer,method,bounded", [
    ("station.metpy_natural_neighbor","nearest",False),
    ("station.pykrige_ordinary","linear",False),
    ("raster_task.fusion.idw","linear",True),
])
def test_exact_original_scalar_is_not_another_calculation(producer, method, bounded):
    native=hour(1)
    clock=native.time.values[0]
    obs=None
    if not bounded:
        native=native.drop_vars("time_bounds")
        native.time.attrs.pop("bounds")
        native[VAR].attrs.update(temporal_semantics="instantaneous")
        points=[(30.06,110.06),(30.06,111.94),(31.94,110.06),(31.94,111.94),(30.35,110.86),(31.58,111.25)]
        obs=pd.DataFrame(dict(station_id=[f"measured-independent-{i}" for i in range(len(points))],
             latitude=[z[0] for z in points],longitude=[z[1] for z in points],
             time=pd.Timestamp(clock),unit="K",variable="air_temperature",split="train",qc_flag="VALID",
             value=[281.2, 282.3, 284.4, 286.7, 282.7,284.3]))
        obs.attrs.update(source_id="true-independent-epoch-stations",source_role="measured",
                         temporal_semantics="instantaneous",time_basis="UTC",crs="EPSG:4326")
    opts=dict(raster_target_times=[str(clock)],observation_crs="EPSG:4326",
              observation_time_basis="UTC",variogram_model="linear")
    c=replace(ctx(native),observations=obs,parameters=opts)
    a=dict(id="A",algorithm=producer,parents=["source:0"],parameters={})
    b=dict(id="B",algorithm=f"temporal.raster_{method}",parents=["A"],parameters={})
    pipeline=pipe()
    def run(c,*nodes):
        return pipeline.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                                  allow_method_replanning=False).data.dataset
    true=run(c,a)
    assert np.isfinite(true[VAR]).all()
    if bounded:
        np.testing.assert_array_equal(true.time_bounds,native.time_bounds.values[0])
    else:
        moved=run(replace(c,observations=obs.assign(value=obs.value+1.12)),a)
        np.testing.assert_allclose(moved[VAR]-true[VAR],1.12,atol=1e-9)
    with pytest.raises(DAGError,match="only explicitly requested") as event:
        run(c,a,b)
    assert event.value.details["no_operation"]["preserved_original_interval"] is bounded
    assert event.value.trace[-1]["executed"] is False
    for values in ([str(clock+np.timedelta64(1,"h"))],[str(clock),str(clock)],[str(clock)+"+02:00"]):
        with pytest.raises(DAGError,match="Timed rectilinear raster") as wrong:
            run(replace(c,parameters=dict(opts,raster_target_times=values)),a,b)
        assert wrong.value.details["kind"]!="no_new_information"
    with pytest.raises(DAGError,match="Timed rectilinear raster"):
        run(replace(c,sources=(EcoDataBundle(true),)),dict(b,parents=["source:0"]))


def test_true_covered_nearest_bounded_hour_is_already_finite_before_forest():
    d=hour(1)
    opts=dict(grid_gap_recovery=True,grid_predictor_features=["declared"])
    c=replace(ctx(d),parameters=opts)
    a=dict(id="A",algorithm="raster_task.spatial.nearest",parents=["source:0"],parameters={})
    b=dict(id="B",algorithm="reconstruction.prior_grid_forest",parents=["A"],parameters={})
    p=pipe()
    def compute(c,*nodes):
        return p.run_graph(c,dict(nodes=list(nodes),output=nodes[-1]["id"]),auto_bridge=False,
                           allow_method_replanning=False).data.dataset
    bounded=compute(c,a)
    assert np.isfinite(bounded[VAR]).all()
    np.testing.assert_array_equal(bounded.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError,match="no remaining cells") as skip:
        compute(c,a,b)
    assert skip.value.details["no_operation"]["actual_bounds_preserved"] is True
    assert skip.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed two-dimensional rectilinear") as unverified:
        compute(replace(c,sources=(EcoDataBundle(bounded),)),dict(b,parents=["source:0"]))
    assert unverified.value.details["kind"]!="no_new_information"
