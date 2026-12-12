"""Skips do not execute or create a result when the already proven field suffices."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run
from test_batch048_exact_background_rf_edk import inputs as rf, VAR,UNIT
from test_batch049_measured_calendar_month_recovery import A as CAL,V as RAIN,inputs as rain
from test_batch035_native_daily_station_successors import node,run as calendar_run


def test_live_earlier_measured_calendar_ffill_skip_keeps_already_filled_actual_bounds():
    raw, ref, ctx=rain()
    ctx=replace(ctx,model_constraints={"output_unit":"mm/day"})
    a=node("A",CAL,"source:0")
    b=node("B","baseline.temporal_ffill","A")
    p=calendar_run(ctx,a)
    np.testing.assert_array_equal(p.time_bounds,raw.time_bounds)
    assert int(p[RAIN+"__recovered"].sum())==1
    with pytest.raises(ValueError) as receipt: calendar_run(ctx,a,b)
    got=failure_feedback(receipt.value)["no_operation"]
    assert got["executed"] is False and got["retained_estimated_days"]==1 and got["preserved_original_intervals"]
    cases=[(replace(ctx,parameters={**ctx.parameters,"raster_target_times":[str(raw.time.values[0])]}),(a,b)),
           (replace(ctx,parameters={**ctx.parameters,"prior_resources":{"training_reference":ref.assign_attrs(split="acceptance")}}),(a,b)),
           (replace(ctx,sources=(EcoDataBundle(p),)),(node("B","baseline.temporal_ffill","source:0"),))]
    for c,steps in cases:
        with pytest.raises((ValueError,ValidationError)) as refused: calendar_run(c,*steps)
        assert failure_feedback(refused.value)["category"]!="no_new_information"


def weather_or_joint(joint=False):
    c,d,obs,_=rf()
    # Separate actual same-clock weather source, not the RF model/geometric receiver.
    y,x=np.indices(d[VAR].shape)
    met=c.auxiliaries[0].copy(deep=True).assign_attrs(source_id="separately identified model and weather covariate file")
    met["humidity"]=(("lat","lon"),42.+1.127*y+.39*x+.08*x*y,
                      dict(units="%",temporal_semantics="instantaneous",physical_variable="relative_humidity"))
    groups=dict(background=["background_pm"],weather=["humidity"],joint=["background_pm","humidity"])
    c=replace(c,parameters={**c.parameters,"feature_groups":groups},auxiliaries=(met,),
              model_constraints={"unit":UNIT,"nonnegative":True})
    return c,d,obs,("A","fusion.station_rf_joint" if joint else "fusion.station_rf_weather",["source:0"],{})


@pytest.mark.parametrize("method",["linear","nearest"])
def test_actual_independent_weather_snapshot_only_same_original_utc_and_footprint_is_redundant(method):
    ctx,d,table,a=weather_or_joint()
    b=("B","temporal.raster_"+method,["A"],{})
    t=d.time.values
    p=run(ctx,graph(a)).data.dataset
    expect=lambda q:replace(ctx,parameters={**ctx.parameters,"raster_target_times":q})
    c=expect([str(t)])
    with pytest.raises(ValueError) as exc:run(c,graph(a,b))
    no=failure_feedback(exc.value)["no_operation"]
    assert no["executed"] is False and no["retained_values"]==p[VAR].size
    wrong=xr.Dataset(coords={"lat":p.lat.values+.017,"lon":p.lon.values},attrs={"crs":"EPSG:4326"})
    cases=[(expect([str(t+np.timedelta64(1,"h"))]),graph(a,b)),
           (expect([str(t),str(t)]),graph(a,b)),
           (expect([str(t)+"+00:00"]),graph(a,b)),
           (replace(c,observations=table.assign(time=table.time+pd.Timedelta(hours=1))),graph(a,b)),
           (replace(c,parameters={**c.parameters,"target_grid":wrong}),graph(a,b)),
           (replace(c,sources=(EcoDataBundle(p),)),graph((b[0],b[1],["source:0"],{})))]
    for case,dg in cases:
        with pytest.raises((ValueError,ValidationError)) as exc:run(case,dg)
        assert failure_feedback(exc.value)["category"]!="no_new_information"


def test_actual_joint_RF_already_nonnegative_but_independent_signed_model_runs_projection():
    c,d,obs,a=weather_or_joint(joint=True)
    b=("B","constraint.series_nonnegative",["A"],{})
    p=run(c,graph(a)).data.dataset
    with pytest.raises(ValueError) as skip:run(c,graph(a,b))
    no=failure_feedback(skip.value)["no_operation"]
    assert no["executed"] is False and no["retained_values"]==p[VAR].size
    for cv in (replace(c,model_constraints={"unit":UNIT}),replace(c,model_constraints={"unit":"K","nonnegative":True})):
        with pytest.raises((ValueError,ValidationError)) as refused:run(cv,graph(a,b))
        assert failure_feedback(refused.value)["category"]!="no_new_information"
    raw=d.expand_dims("time").copy(deep=True);raw[VAR].values[0,2,2]=-.79
    z=run(replace(c,sources=(EcoDataBundle(raw),)),graph((b[0],b[1],["source:0"],{}))).data.dataset
    assert z[VAR].values[0,2,2]==0.
