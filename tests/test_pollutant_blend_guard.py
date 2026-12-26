"""A high-gain pollutant mixture can violate the peak guard at its OLS optimum."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms import group_optimization as go


def example(*, change_sealed=False, bad_validation=False, feature="pollutant_level", experimental=True):
    # The first group is already accurate. One spike per 12 independent
    # observations in the second group makes the raw and OLS corrections unsafe.
    n = 24
    high = np.tile(np.arange(n) >= n//2, 3)
    x = pd.DataFrame({feature: high.astype(float)})
    bg = np.full(3*n, 10.)
    alt = np.full(3*n, 8.)
    y = np.where(high, 8., 10.)
    y[n-1::n] = 10.
    if change_sealed:
        y[2*n:] = -300.
    if bad_validation:
        y[n:2*n] = bg[n:2*n]
    tree = dr.RegimeNode(node_id="r", candidate_id="base",
        condition=dr.RegimeCondition(feature=feature, op="<", threshold=.5),
        left=dr.RegimeNode(node_id="low", candidate_id="base"),
        right=dr.RegimeNode(node_id="high", candidate_id="idw"))
    blocks = np.arange(3*n)
    pred = {"base": bg, "idw": alt}
    def run(*args, **kw):
        if not experimental:
            return go.optimize(*args, **kw)
        return go._optimize(*args, **kw, substitute=True, allow_rollback=True, bounded_pollutant=True)
    fitted, audit = run(tree, x, pred, y, blocks, blocks < n,
        (blocks >= n) & (blocks < 2*n), "base",
        SimpleNamespace(min_leaf_samples=6, min_independent_units=6),
        .01, .5, peak_limit=.2)
    return fitted, audit, x, pred, y, blocks


def test_risky_pollutant_optimum_has_a_safe_interior_solution():
    tree, audit, x, p, y, blocks = example()
    assert tree.left.candidate_id == "base"
    key = tree.right.candidate_id
    assert key in audit["recipes"]
    spec = audit["recipes"][key]
    assert spec["parents"] == ["base", "idw"] and 0 < spec["weight"] < 1
    assert audit["local_repair"]
    assert len(audit["groups"][1]["rounds"]) <= go.MAX_ROUNDS
    fresh = {k: p[k] for k in ("base", "idw")}
    go.materialize(fresh, audit["recipes"], [key])
    np.testing.assert_array_equal(fresh[key], p[key][:])
    for start in (12, 36):
        idx = slice(start, start+12)
        risk = go._local_risk(fresh[key][idx], p["base"][idx], y[idx], blocks[idx], .2)
        assert risk["safe"] and risk["rmse"] < risk["baseline_rmse"] * .99
    assert example(change_sealed=True)[1] == audit


def test_failed_validation_and_other_variables_do_not_enable_a_repair():
    for args in ({"experimental": False}, {"bad_validation": True}, {"feature": "background"}):
        assert not example(**args)[1]["recipes"]
