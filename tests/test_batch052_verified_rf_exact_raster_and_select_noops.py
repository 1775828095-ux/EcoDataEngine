"""Exact live RF requests may retain, never invent, one verified UTC product."""
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch051_actual_calendar_and_rf_noops import weather_or_joint
from test_batch048_exact_background_rf_edk import VAR,UNIT


def test_live_weather_forest_exact_utc_selection_and_wrong_or_detached_controls():
    ctx,d,table,a=weather_or_joint()
    A=run(ctx,graph(a)).data.dataset
    t=d.time.values
    b=lambda q,parents=["A"]: ("B","bridge.select_time",parents,{"timestamps":q})
    with pytest.raises(ValueError) as skip:run(ctx,graph(a,b([str(t)])))
    no=failure_feedback(skip.value)["no_operation"]
    assert no["executed"] is False and no["reason_code"]=="EXACT_SINGLE_UTC_WEATHER_STATION_RF_SNAPSHOT"
    assert no["retained_values"]==A[VAR].size
    wrong=xr.Dataset(coords={"lat":A.lat.values+.011,"lon":A.lon.values},attrs={"crs":"EPSG:4326"})
    for c,g in ((ctx,graph(a,b([str(t),str(t)]))),
                (ctx,graph(a,b([str(t+np.timedelta64(1,"h"))]))),
                (ctx,graph(a,b([str(t)+"+00:00"]))),
                (replace(ctx,parameters={**ctx.parameters,"target_grid":wrong}),graph(a,b([str(t)]))),
                (replace(ctx,sources=(EcoDataBundle(A),)),graph(b([str(t)],["source:0"])))):
        with pytest.raises(ValueError) as refused:run(c,g)
        assert failure_feedback(refused.value)["category"]!="no_new_information"


def test_joint_model_nonnegative_must_be_exact_and_actual_negative_still_projects():
    c,d,table,a=weather_or_joint(joint=True)
    b=("B","raster_task.nonnegative",["A"],{})
    with pytest.raises(ValueError) as skip:run(c,graph(a,b))
    no=failure_feedback(skip.value)["no_operation"]
    assert no["executed"] is False and no["reason_code"]=="FINITE_VERIFIED_JOINT_STATION_RF_ALREADY_NONNEGATIVE"
    assert no["retained_values"]==d[VAR].size
    no_proof=replace(c,model_constraints={"unit":"mg m-3","nonnegative":True})
    with pytest.raises((ValueError,ValidationError)) as refused:run(no_proof,graph(a,b))
    assert failure_feedback(refused.value)["category"]!="no_new_information"
    # Signed model artifact, not a deliberately negative raw observation.
    negative=d.copy(deep=True)
    negative[VAR].values[2,2]=-.83
    c_neg=replace(c,sources=(EcoDataBundle(negative),),observations=None)
    result=run(c_neg,graph(("B","raster_task.nonnegative",["source:0"],{}))).data.dataset
    np.testing.assert_array_equal(result[VAR],np.maximum(negative[VAR].values,0.))
    assert result.time.values==d.time.values
