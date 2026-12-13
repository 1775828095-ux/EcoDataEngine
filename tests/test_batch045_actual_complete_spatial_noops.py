"""Finite verified single raster output already has no cells to reconstruct."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch041_verified_raster_utc_noops import execute,node
from test_pykrige_auxiliary_reporting import _fixture
from test_raster_pchip_scoped_interval import ctx,hour,VAR


@pytest.mark.parametrize("producer",["station.metpy_barnes","station.pykrige_regression"])
def test_actual_single_station_model_with_verified_UTC_does_not_train_forest(producer):
    c,_=_fixture("regression")
    z=c.sources[0].dataset.assign_coords(time=np.datetime64("2025-08-01T14:37:00"))
    t=z.time.values
    z.attrs.update(time_basis="UTC",source_role="model_estimate")
    z.time.attrs.update(timezone="UTC")
    q=c.observations.assign(time=pd.Timestamp(t),variable="air_temperature",qc_flag="VALID")
    q.attrs.update(source_id="disjoint-scoped-real-station-fit",source_role="measured",time_basis="UTC",
                   temporal_semantics="instantaneous",crs="EPSG:4326")
    a=node("A",producer,"source:0")
    b=node("B","reconstruction.prior_grid_forest","A",grid_predictor_features=["independent"])
    c=replace(c,sources=(EcoDataBundle(z),),observations=q,
              auxiliaries=c.auxiliaries if producer.endswith("regression") else (),
              parameters=dict(c.parameters,grid_gap_recovery=True,observation_time_basis="UTC",search_radius=310000.,
                              minimum_neighbors=3))
    y=execute(c,a).data.dataset
    assert np.isfinite(y[c.variable]).all()
    with pytest.raises(DAGError,match="no remaining cells") as e:
        execute(c,a,b)
    assert e.value.details["no_operation"]["executed"] is False
    with pytest.raises(DAGError,match="Timed two-dimensional"):
        execute(replace(c,sources=(EcoDataBundle(y),)),dict(b,parents=["source:0"]))


def test_complete_bilinear_real_interval_skips_repeat_linear_spatial_gap():
    d=hour(1)
    c=replace(ctx(d),parameters={"grid_gap_recovery":True})
    a=node("A","raster_task.spatial.bilinear","source:0")
    b=node("B","reconstruction.grid_gap_linear","A")
    y=execute(c,a).data.dataset
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds.values[0])
    with pytest.raises(DAGError,match="no remaining cells") as e:
        execute(c,a,b)
    assert e.value.details["no_operation"]["actual_bounds_preserved"] is True
    assert e.value.trace[-1]["executed"] is False
