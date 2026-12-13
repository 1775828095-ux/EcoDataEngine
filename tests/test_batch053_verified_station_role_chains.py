"""Measured sources stay separate from actual RF model branches and honest clocks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch048_actual_station_rf_and_gap_roles import rf
from test_batch048_followup_multiepoch_joint_rf_visible import scene, V
from test_batch050_native_station_rf_roles import (
    test_native_live_forest_is_resampled_to_other_actual_centres as exact_centres,
)
from test_batch051_metpy_model_predictor import setup, V as PM
from test_batch024_prior_exact_spatial import backend_report

BACKGROUND="fusion.station_rf_background"
JOINT="fusion.station_rf_joint"
WEATHER="fusion.station_rf_weather"

@pytest.mark.parametrize("consumer",["reconstruction.grid_gap_nearest","reconstruction.grid_gap_cubic"])
def test_complete_live_background_skips_only_on_same_exact_UTC_and_grid(consumer):
    c,_,_,cov,_=rf();c=replace(c,parameters={**c.parameters,"feature_groups":{"background":list(cov.data_vars)}})
    # Existing raw fixture includes a distinct target; a gap skip must keep the native grid.
    p={k:v for k,v in c.parameters.items() if k!="target_grid"}
    c=replace(c,parameters=p)
    a=("A",BACKGROUND,["source:0"],{})
    x=run(c,graph(a)).data.dataset
    b=("B",consumer,["A"],{"grid_gap_recovery":True})
    with pytest.raises(ValueError) as err:
        run(c,graph(a,b))
    assert err.value.details["no_operation"]["executed"] is False
    assert err.value.details["no_operation"]["kept_values"]==x[c.variable].size
    matched=replace(c,parameters={**p,"raster_target_times":[str(x.time.values)]})
    with pytest.raises(ValueError) as same:
        run(matched,graph(a,b))
    assert same.value.details["kind"]=="no_new_information"
    wrong=replace(c,parameters={**p,"raster_target_times":[str(x.time.values-np.timedelta64(1,"h"))]})
    with pytest.raises(ValueError) as failure:
        run(wrong,graph(a,b))
    assert failure.value.details["kind"]=="input_contract"
    assert "snapshot UTC" in str(failure.value)
    other_grid=x.coords.to_dataset().drop_vars("time").assign_coords(lon=x.lon+0.01).assign_attrs(crs=x.attrs["crs"])
    with pytest.raises(ValueError) as mismatched:
        run(replace(c,parameters={**p,"target_grid":other_grid}),graph(a,b))
    assert mismatched.value.details["kind"]=="input_contract"
    netcdf(x,c.variable)


@pytest.mark.parametrize("group,consumer",[("background","raster_task.spatial.nearest"),
                                           ("joint","raster_task.pchip")])
def test_distinct_rf_native_centre_methods_against_real_kernel(group,consumer):
    exact_centres(group,consumer)


@pytest.mark.parametrize("consumer",["temporal.semantic","baseline.temporal_linear","fusion.visible_anchor_residual"])
def test_actual_multi_epoch_rf_not_replicated_or_held(consumer):
    c,_,actual,queries=scene()
    a=("A",WEATHER if consumer=="fusion.visible_anchor_residual" else JOINT,["source:0"],{})
    if consumer=="fusion.visible_anchor_residual":
        c=replace(c,parameters={**c.parameters,"feature_groups":{"weather":["relative_humidity","wind_speed"]}})
        b=("B",consumer,["A","source:1"],dict(fine_index=0,residual_strength=.73))
    else:
        c=replace(c,sources=(c.sources[0],),parameters={**c.parameters,"raster_target_times":[str(t) for t in actual.values]})
        b=("B",consumer,["A"],{"target_time_frequency":"30min"} if consumer=="temporal.semantic" else {})
    if consumer=="baseline.temporal_linear":
        with pytest.raises(ValueError) as err:
            run(c,graph(a,b))
        assert err.value.details["no_operation"]["retained_values"]==108
        assert err.value.details["no_operation"]["executed"] is False
        return
    y=run(c,graph(a,b)).data.dataset
    more=c.observations.copy(deep=True)
    more.loc[(more.time==actual[1])&(more.latitude>30.25),"value"]+=1.13
    z=run(replace(c,observations=more),graph(a,b)).data.dataset
    assert float(abs(z[V]-y[V]).max())>.5
    assert np.isfinite(y[V]).all()
    if consumer=="fusion.visible_anchor_residual":
        np.testing.assert_array_equal(y.time,queries)
        np.testing.assert_array_equal(y.weather_rf_original_utc,actual)
        assert "visible_joint_rf_native_anchor_cells" not in y
        nc="visible_weather_rf_contributing_anchor_cells"
        assert y[nc].sum().item()==180
        coarse=c.sources[1].dataset.copy(deep=True)
        coarse[V].values[2,1:3,1:3]+=.69
        independent=run(replace(c,sources=(c.sources[0],EcoDataBundle(coarse))),graph(a,b)).data.dataset
        assert float(abs(independent[V]-y[V]).max())>.5
    else:
        assert len(y.time)>len(actual) and np.all(np.diff(y.time.values)==np.timedelta64(30,"m"))
        assert y.time.values[0]>=actual.values[0] and y.time.values[-1]<=actual.values[-1]
        assert np.isin(y.joint_rf_semantic_left_original_utc,actual).all()
        assert np.isin(y.joint_rf_semantic_right_original_utc,actual).all()
        with pytest.raises(ValueError,match="5 minute"):
            run(c,graph(a,(b[0],b[1],b[2],dict(target_time_frequency="1ns"))))
    netcdf(y,V)
    wrong=more.assign(time=more.time+pd.Timedelta(minutes=19))
    with pytest.raises(ValueError,match="original measured UTC"):
        run(replace(c,observations=wrong),graph(a,b))
    more.loc[0,"split"]="holdout"
    with pytest.raises(ValueError,match="train-only"):
        run(replace(c,observations=more),graph(a,b))


def test_legacy_nearest_model_is_predicter_not_raw_station():
    c,d,o,g=setup()
    a=("A","spatial.nearest",["source:0"],{})
    b=("B",BACKGROUND,["A"],{})
    first=run(c,graph(a,b))
    report=backend_report(first,BACKGROUND)
    assert report["actual_upstream_background_model"]=="spatial.nearest"
    hi=d.copy(deep=True);hi[PM].values[1:4,2:5]+=4.35
    only_a=run(replace(c,sources=(EcoDataBundle(hi),)),graph(a,b)).data.dataset
    mo=o.copy(deep=True);mo.loc[6:11,"value"]+=.73
    only_b=run(replace(c,observations=mo),graph(a,b)).data.dataset
    d0=first.data.dataset
    assert min(float(abs(only_a[PM]-d0[PM]).max()),float(abs(only_b[PM]-d0[PM]).max()))>.25
    with pytest.raises(ValueError,match="original train stations"):
        run(replace(c,observations=o.assign(split="holdout")),graph(a,b))
    netcdf(d0,PM)
