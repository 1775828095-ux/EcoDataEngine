from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.registered_graph import failure_feedback
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch024_prior_exact_spatial import backend_report
from test_batch048_actual_station_rf_and_gap_roles import rf,V
from test_batch049_live_station_forest_numeric_roles import measured


@pytest.mark.parametrize("method",["fusion.station_rf_background","fusion.station_rf_joint"])
def test_gp_actual_numeric_and_new_independent_same_utc_observations(method):
    c,raw,o,weather,_=rf()
    weather["wind"].attrs["physical_variable"]="wind_speed"
    weather["temperature"].attrs["physical_variable"]="air_temperature"
    c=replace(c,auxiliaries=(),parameters={"observation_crs":"EPSG:4326"})
    a=("A","fusion.gp_residual",["source:0"],dict(gp_length_scale_m=16000.,gp_signal_std=.8,gp_noise_std=.16))
    b=("B",method,["A"],{})
    s=measured(raw)
    joint=method.endswith("joint")
    p={"feature_groups":{"weather":list(weather.data_vars)},"rf_joint_independent_weather":weather} if joint else {}
    name="rf_joint_independent_station_observations" if joint else "rf_background_independent_station_observations"
    def route(prior,local):
        return replace(c,observations=prior,parameters={**c.parameters,**p,name:local})
    verified=run(route(o,s),graph(a,b));z=verified.data.dataset
    actual=backend_report(verified,method)
    assert (actual.get("model_feature_parent") or actual.get("actual_upstream_background_model"))==a[1]
    m=o.copy(deep=True);m.loc[10:16,"value"]+=.89
    b_only=s.copy(deep=True);b_only.loc[5:9,"value"]+=.83
    assert float(abs(z[V]-run(route(m,s),graph(a,b)).data.dataset[V]).max())>.025
    assert float(abs(z[V]-run(route(o,b_only),graph(a,b)).data.dataset[V]).max())>.025
    with pytest.raises(ValueError):
        run(route(o,b_only.assign(time=b_only.time+pd.Timedelta(minutes=18))),graph(a,b))
    b_only.loc[0,"station_id"]=o.station_id.iloc[0]
    with pytest.raises(ValueError,match="disjoint"):
        run(route(o,b_only),graph(a,b))
    bad=o.copy(deep=True);bad["partition"]="train";bad.loc[3,"partition"]="acceptance"
    with pytest.raises(ValueError,match="locked scoring"):
        run(route(bad,s),graph(a,b))
    netcdf(z,V)


def test_joint_rf_uses_full_existing_output_when_prior_forest_has_no_work():
    c,_,_,weather,_=rf()
    c=replace(c,parameters={**c.parameters,"feature_groups":{"joint":list(weather.data_vars)}})
    a=("A","fusion.station_rf_joint",["source:0"],{})
    b=("B","reconstruction.prior_grid_forest",["A"],dict(grid_predictor_features=["wind"]))
    with pytest.raises(ValueError) as e:
        run(c,graph(a,b))
    assert failure_feedback(e.value)["no_operation"]["executed"] is False
    assert failure_feedback(e.value)["no_operation"]["kept_values"]==36


def test_station_affine_never_fits_hidden_held_rows_for_verified_forest_route(monkeypatch):
    from ecodata.algorithms import station_calibration as implementation

    def never(*args,**kwargs):
        raise AssertionError("Protected A station-affine rows entered fitting")
    monkeypatch.setattr(implementation,"fit_affine_source",never)
    c,raw,o,_,_=rf()
    src=o.copy(deep=True);src["partition"]="train";src.loc[3,"partition"]="holdout"
    local=replace(c,auxiliaries=(),parameters=dict(observation_crs="EPSG:4326",
                  calibration_observations=src,rf_background_independent_station_observations=measured(raw)))
    a=("A","bias.station_affine",["source:0"],{})
    b=("B","fusion.station_rf_background",["A"],{})
    with pytest.raises(ValueError,match="never protected"):
        run(local,graph(a,b))
