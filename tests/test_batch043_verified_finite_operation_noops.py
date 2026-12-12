"""Complete verified active raster inputs never trigger made-up repeated recovery."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch041_verified_raster_utc_noops import execute,node
from test_gp_residual import case as gp_case
from test_raster_pchip_scoped_interval import ctx,hour,VAR,pipe
from test_coarse_exact_scalar_utc_noop import recipe


@pytest.mark.parametrize("A,B,skip_clock",[
    ("station.pykrige_ordinary","reconstruction.grid_gap_nearest",False),
    ("station.metpy_linear","reconstruction.grid_gap_linear",False),
    ("station.metpy_barnes","temporal.raster_nearest",True),
])
def test_true_station_cohort_completed_grid_has_no_second_result(A,B,skip_clock):
    d=hour(1).drop_vars("time_bounds")
    d.time.attrs.pop("bounds")
    d[VAR].attrs.update(temporal_semantics="instantaneous")
    t=d.time.values[0]
    points=[(30.06,110.07),(30.08,111.93),(31.96,110.08),(31.95,111.94),(30.37,110.85),(31.58,111.24)]
    q=pd.DataFrame(dict(latitude=[p[0] for p in points],longitude=[p[1] for p in points], time=pd.Timestamp(t),
        station_id=[f"separate-sensor-{i}" for i in range(len(points))],
        value=[280.3,283.2,283.7,285.4,282.4,284.2], unit="K",variable="air_temperature",qc_flag="VALID",split="train"))
    q.attrs.update(source_id="independent-station-campaign",source_role="measured",time_basis="UTC",
                   temporal_semantics="instantaneous",crs="EPSG:4326")
    parameters=dict(observation_crs="EPSG:4326",observation_time_basis="UTC",grid_gap_recovery=True,
                    search_radius=315000.,minimum_neighbors=3,raster_target_times=[str(t)])
    c=replace(ctx(d),observations=q,parameters=parameters)
    a=node("A",A,"source:0")
    b=node("B",B,"A")
    actual=execute(c,a).data.dataset
    assert np.isfinite(actual[VAR]).all()
    moved=execute(replace(c,observations=q.assign(value=q.value+1.48)),a).data.dataset
    np.testing.assert_allclose(moved[VAR]-actual[VAR],1.48,atol=1.e-8)
    with pytest.raises(DAGError) as no:
        execute(c,a,b)
    assert no.value.details["kind"]=="no_new_information"
    assert no.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed") as raw:
        execute(replace(c,sources=(EcoDataBundle(actual),)),dict(b,parents=["source:0"]))
    assert raw.value.details["kind"]!="no_new_information"
    if skip_clock:
        for times in ([str(t+np.timedelta64(1,"h"))],[str(t),str(t)],[str(t)+"Z"]):
            with pytest.raises(DAGError,match="Timed"):
                execute(replace(c,parameters=dict(parameters,raster_target_times=times)),a,b)


def test_gp_noop_is_bounded_to_genuine_observation_instant_after_A_runs():
    c=gp_case()
    t=np.datetime64("2020-01-01T12:36")
    d=c.sources[0].dataset.copy(deep=True).assign_coords(time=t)
    d.attrs.update(source_role="model_estimate",source_id="actual-modeled-background",time_basis="UTC")
    d.v.attrs.update(temporal_semantics="instantaneous",source_role="model_estimate")
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    obs=c.observations.assign(time=pd.Timestamp(t));obs.attrs.update(source_role="measured",source_id="independent-sensor-grid",
                       time_basis="UTC",temporal_semantics="instantaneous")
    c=replace(c,sources=(EcoDataBundle(d),),observations=obs,parameters=dict(c.parameters,grid_gap_recovery=True))
    a=node("A","fusion.gp_residual","source:0")
    b=node("B","reconstruction.grid_gap_cubic","A")
    actual=execute(c,a).data.dataset
    with pytest.raises(DAGError,match="no remaining cells") as no:
        execute(c,a,b)
    assert no.value.details["no_operation"]["verified_epoch"]==str(actual.time.values)
    assert no.value.trace[-1]["executed"] is False
    with pytest.raises(DAGError,match="Timed two-dimensional"):
        execute(replace(c,sources=(EcoDataBundle(actual),)),dict(b,parents=["source:0"]))


def test_complete_real_coarse_projection_does_not_train_a_forest():
    _,ref,c,g,_=recipe()
    b=node("forest","reconstruction.prior_grid_forest",g["output"],grid_predictor_features=["retained"])
    c=replace(c,parameters=dict(c.parameters,grid_gap_recovery=True))
    p=pipe()
    y=p.run_graph(c,g,auto_bridge=False,allow_method_replanning=False).data.dataset
    np.testing.assert_array_equal(y.time_bounds,ref.time_bounds)
    with pytest.raises(DAGError,match="no remaining cells") as proof:
        p.run_graph(c,dict(nodes=g["nodes"]+[b],output="forest"),auto_bridge=False,allow_method_replanning=False)
    assert proof.value.details["no_operation"]["actual_bounds_preserved"] is True
    assert proof.value.trace[-1]["executed"] is False
