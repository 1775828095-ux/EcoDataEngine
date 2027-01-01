"""Pointwise PM2.5 inference and discovery-only partition checks."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as local


def test_temporal_scale_and_legacy_rule():
    x = np.full(80, 10.)
    y = x + np.repeat([.2, .5, 5., -5.], 20)
    days = np.arange(80)
    model = local.fit(x,y,days)
    assert model["typical"] < .5 and model["drift"] == 1
    assert model == local.fit(x[::-1], y[::-1], days[::-1])
    old = {k:model[k] for k in ("method","scale","upper")}
    assert abs(local.apply(model, x, x-1)-x).max() < .075
    assert abs(local.apply(old,x,x-1)-x).max() > .3
    with pytest.raises(ValueError, match="typical"):
        local.apply(dict(model,typical=np.inf),x,x-1)


def test_unstable_ratio_needs_support_and_signed_feature_replays():
    x = np.full(60, 10.)
    y = x+np.repeat([-1., .5, -1., 2.],15)
    state = local.fit(x,y,np.arange(len(x)))
    ratio = "bias.prior_series_ratio"
    state.update(live="idw",parents=[ratio,"idw"])
    assert state["drift"] == 0
    def run(selection):
        pred = {local.BASE:x[selection], ratio:(x+2)[selection],
                "idw":(x+np.tile([-1.,1.,0.],20))[selection]}
        features = pd.DataFrame({"background":pred[local.BASE]})
        local.extend(state,pred)
        local.add_features(state,features,pred)
        return pred[local.PREFIX+ratio], features.pm25_source_delta.to_numpy()
    output,delta = run(slice(None))
    np.testing.assert_array_equal(delta,np.tile([-1.,1.,0.],20))
    np.testing.assert_array_equal(output[delta<=0],x[delta<=0])
    assert np.all(output[delta>0]>10.)
    a,b = run(slice(0,23)),run(slice(23,None))
    np.testing.assert_array_equal(np.r_[a[0],b[0]],output)
    np.testing.assert_array_equal(np.r_[a[1],b[1]],delta)
    state["typical"]=0.
    np.testing.assert_array_equal(run(slice(None))[0],x)


def test_repeatable_split_requires_distinct_time_support():
    signal = np.tile([-1.,1.],40)
    pred = {local.BASE:np.zeros(80), "up":np.ones(80)}
    config = SimpleNamespace(min_leaf_samples=6, min_independent_units=2,max_depth=2)
    panel = pd.DataFrame({"month":1+np.arange(80)//10,"pm25_source_delta":signal})
    y = (signal>0).astype(float)
    args = (np.arange(80),config)
    split = local.propose_split(panel,pred,y,*args)
    assert split["condition"]["feature"]=="pm25_source_delta"
    assert split["left"]["candidate_id"]==local.BASE
    assert split["right"]["candidate_id"]=="up"
    y[40:] = 1-y[40:]
    assert local.propose_split(panel,pred,y,*args) is None
    assert local.propose_split(panel,pred,y,np.zeros(80),config) is None


def test_old_rules_do_not_add_live_features():
    features = pd.DataFrame({"background":[1.,2.]})
    local.add_features({"method":local.METHOD},features,{})
    assert list(features.columns)==["background"]


def test_registered_station_candidate_exposes_contrast_without_fabricating_idw():
    # Search returns an opaque graph key, even when the prediction is valid.
    state={"contrast_source":"graph.ce21", "parents":["graph.ce21"]}
    pred={local.BASE:np.array([2.,2.,4.]), "graph.ce21":np.array([5.,2.,3.])}
    x=pd.DataFrame({"background":pred[local.BASE]})
    local.add_features(state,x,pred)
    np.testing.assert_array_equal(x.pm25_source_delta,[3.,0.,-1.])
    assert "live" not in state
    with pytest.raises(ValueError,match="Misaligned"):
        local.add_features(state,x,{**pred, "graph.ce21":np.array([3.])})
