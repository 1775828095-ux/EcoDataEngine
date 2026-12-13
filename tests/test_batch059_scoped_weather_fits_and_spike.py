"""No physical reinterpretation or reused measurements for actual thermal predictors."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_rf_scoped_weather_upstream import (
    DYNAMIC,QP,SPIKE,SPIKE_ORIGINALS,compiled,prepare_fitter,finish_fitter,bind_fitted_weather,check_spike)
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from test_batch058_native_weather_and_fvc_predictors import thermal,VAR

W="fusion.station_rf_weather"


def test_compiler_targets_only_a_live_raw_thermal_fit_followed_by_actual_weather():
    def record(op,parents):return dict(operation=op,parents=parents)
    for method in (QP,DYNAMIC):
        d={"source:0":record("source",[]),"fitter":record(method,["source:0"]),"weather":record(W,["fitter"])}
        assert compiled(d)=={"fitter"}
        assert compiled({**d,"link":record("bridge.select_time",["fitter"]),"weather":record(W,["link"])})==set()
        assert compiled({**d,"other":record("bridge.select_time",["source:0"]),"fitter":record(method,["other"])})==set()


def test_explicit_thermal_spike_rule_does_not_treat_a_plausible_extreme_or_nan_as_measured_background():
    c,raw,_=thermal()
    p=platform_registry().get(SPIKE)
    def prepare(bad,method):
        d=raw.copy(deep=True);d[VAR].values[2,2]=bad
        q=replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,"clip_mode":method,"k_sigma":6.})
        r=p.run(q)
        return replace(q,sources=(r.data,),parameters={**q.parameters,SPIKE_ORIGINALS:q.sources}),r.data.dataset
    good,restored=prepare(720.,"median")
    check_spike(good)
    assert restored[VAR].values[2,2]<360.
    for wrong in [prepare(311.,"median")[0],prepare(720.,"nan")[0],replace(good,parameters={})]:
        with pytest.raises(SchemaError,match="Kelvin telemetry"):
            check_spike(wrong)


def test_before_weather_dynamic_clock_checks_precede_training_and_keep_original_roles_disjoint():
    c,p,_=thermal()
    c=replace(c,auxiliaries=())
    c0,p0,_=thermal()
    weather=c0.auxiliaries[0]
    first,proof=prepare_fitter(c,DYNAMIC)
    result=platform_registry().get(DYNAMIC).run(first)
    finish_fitter(result,DYNAMIC,proof)
    original=c.observations
    candidate=original.copy(deep=True)
    candidate["station_id"]=[f"disjoint exact weather station {k}" for k in range(len(candidate))]
    candidate["latitude"]+=.0008
    candidate["longitude"]+=.0012
    candidate.attrs["source_id"]="actual different weather station origin"
    bound=bind_fitted_weather(replace(c,sources=(result.data,)),DYNAMIC,result.report,candidate,weather)
    assert bound.observations is candidate and bound.auxiliaries==(weather,)
    candidate.loc[0,"station_id"]=original.station_id.iloc[0]
    with pytest.raises(SchemaError,match="disjoint"):
        bind_fitted_weather(replace(c,sources=(result.data,)),DYNAMIC,result.report,candidate,weather)
    with pytest.raises(SchemaError,match="same-hour"):
        prepare_fitter(replace(c,observations=original.assign(time=original.time+pd.Timedelta(minutes=14))),DYNAMIC)
    with pytest.raises(SchemaError,match="same-hour"):
        prepare_fitter(replace(c,observations=original.assign(partition="holdout")),DYNAMIC)
