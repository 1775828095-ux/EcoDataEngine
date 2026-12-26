"""Frozen PM2.5 candidate identities and station graph retries."""
import json

import numpy as np
import pandas as pd

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.autonomous_decision import canonical
from ecodata.algorithms.registered_graph import graph_signature
from ecodata.desktop.group_graph_trials import unary
from ecodata.desktop.paired_regimes import _frozen_pm_role, _paired_idw_support


def test_mutation_uses_frozen_graph_even_if_another_was_delivered(tmp_path):
    root = {"operation":"source", "parents":[], "parameters":{"source":"source0"}}
    node = {"operation":pm.RATIO, "parents":["s0"], "parameters":{}}
    key = "m" + canonical(node)
    freeze = dict(key=key, confirmation_read=False, graph={"s0":root, key:node})
    folder = tmp_path / "search"
    folder.mkdir()
    path = folder / "selection_freeze.json"
    path.write_text(json.dumps(freeze))
    assert _frozen_pm_role(tmp_path, folder/"product.nc", key, {}) == pm.RATIO
    assert _frozen_pm_role(tmp_path, folder/"baseline_product.nc", key, {}) is None
    node["operation"] = "fusion.idw"
    path.write_text(json.dumps(freeze))
    assert _frozen_pm_role(tmp_path, folder/"product.nc", key, {}) is None


def test_two_donor_contrast_independent_of_labels():
    clock = pd.date_range("2020-01-01", periods=2)
    x = np.array([10., 10.])
    y = np.array([9., 11.])
    rows = pd.DataFrame(dict(grid_time=clock, background=x, idw=y, disagreement=[5.,5.]))
    assert not _paired_idw_support(rows, clock, x, y)
    rows.attrs["sites"] = [(1,(0.,0.)), (2,(0.,.1)), (3,(0.,.2))]
    assert _paired_idw_support(rows, clock, x, y)
    assert not _paired_idw_support(rows, clock, x, y[::-1])
    rows.attrs["sites"][-1] = (1,(0.,.2))
    assert not _paired_idw_support(rows, clock, x, y)


def test_resolved_ratio_retry_and_replay_match_legacy_idw():
    graph = unary(pm.RATIO)
    graph["nodes"].append(dict(id="limit", algorithm="constraint.series_nonnegative",
                               parents=["op"], parameters={}))
    graph["output"] = "limit"
    key = graph_signature(graph)
    routes = [dict(station_count=1, graph=graph)]
    assert pm.registered_role(key,graph,routes) == pm.RATIO
    assert pm.registered_role(key,graph,[]) is None
    assert pm.registered_role(key,graph,[dict(station_count=1,graph=unary("fusion.idw"))]) is None
    assert pm.registered_role("unrelated",graph,routes) is None
    state = dict(method=pm.METHOD, scale=1., typical=1., upper=15., drift=0, live="idw",
                 historical_ratios=[key], parents=[key,"idw"])
    x = np.array([10.,10.])
    pred = {pm.BASE:x, key:x+2, "idw":np.array([9.,11.])}
    retry = pm.guarded(state,key,pred)
    assert retry[0] == 10. and retry[1] > 10.
    pm.extend(json.loads(json.dumps(state)),pred)
    np.testing.assert_array_equal(pred[pm.PREFIX+key],retry)
    old = dict(method=pm.METHOD, scale=1., upper=15., drift=0, live="idw")
    np.testing.assert_array_equal(pm.guarded(old,pm.RATIO,{**pred,pm.RATIO:x+2}),retry)
    del state["live"]
    np.testing.assert_array_equal(pm.guarded(state,key,pred),x)
    np.testing.assert_array_equal(pm.guarded(old,key,pred),pm.apply(old,x,x+2))
