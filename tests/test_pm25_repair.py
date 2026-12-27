import numpy as np
import pandas as pd

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode, RegimeCondition, resolve_scale_budget
from ecodata.algorithms.group_optimization import materialize


def exercise(*, alternative=11., veto=False, sparse=False, unseen=500., audit_limit=None):
    days = np.arange(80)
    left = days % 2 == 0
    x = pd.DataFrame({"pollutant_level": np.where(left, 1., 2.)})
    original, second = pm.PREFIX + "a", pm.PREFIX + "b"
    tree = RegimeNode(node_id="root",
                      condition=RegimeCondition(feature="pollutant_level", op="<", threshold=1.5),
                      left=RegimeNode(node_id="same", candidate_id=original),
                      right=RegimeNode(node_id="same", candidate_id=original))
    truth = np.where(days < 60, 11., unseen)
    fit, valid = days < 20, (days >= 20) & (days < 40)
    diagnostic = (days >= 40) & (days < (44 if sparse else 60))
    values = {pm.BASE: np.full(80, 10.), original: np.where(left, 9., 11.),
              second: np.where(valid & veto, 8., alternative), "raw": truth}
    recipes = {}

    def audit(prediction, scope):
        assert not (scope & ~diagnostic).any()
        if audit_limit is not None and np.any(np.abs(prediction[scope & left]-10.) > audit_limit):
            return {"status": "failed"}
        return {"status": "checked"}

    result, log = pm.repair_groups(
        tree, x, values, recipes, truth, days, fit, days < 0, valid, diagnostic,
        list(values), resolve_scale_budget(80, days), .01, .5, .2, audit)
    assert result.right == tree.right
    assert tree.left.candidate_id == original
    assert len(log) == 1 and log[0]["leaf"] == 0
    assert result.left.candidate_id != "raw"
    return result.left.candidate_id, log, recipes, values


def test_replacement_is_local_even_with_duplicate_node_names():
    assert exercise()[0] == pm.PREFIX + "b"


def test_failed_validation_or_insufficient_group_only_rolls_back_that_group():
    assert exercise(veto=True)[0] == pm.BASE
    assert exercise(sparse=True)[0] == pm.BASE
    assert exercise(alternative=9.)[0] == pm.BASE


def test_sealed_labels_do_not_change_recipe_and_deployed_blend_replays():
    key, log, recipes, values = exercise(alternative=12.)
    assert (key, log, recipes) == exercise(alternative=12., unseen=-400.)[:3]
    before = values.pop(key)[np.arange(80)]
    materialize(values, recipes, recipes)
    np.testing.assert_allclose(values[key], before)
    np.testing.assert_allclose(values[key], 11.)

def test_lower_weight_must_pass_the_same_audit():
    key, log, recipes, values = exercise(audit_limit=.6)
    assert recipes[key]["parents"] == [pm.BASE, pm.PREFIX + "b"]
    assert recipes[key]["weight"] == .5
    assert any(t.get("audit") == "failed" for t in log[0]["trials"])
    assert exercise(audit_limit=0.)[0] == pm.BASE


def test_agreement_replays_both_directions_and_skips_conflict():
    values = {pm.BASE: np.full(5, 10.), "a": np.array([8., 11., 13., 7., 10.]),
              "b": np.array([9., 12., 8., 11., 14.])}
    recipes = {"mix": dict(operation="pm25.agreement", parents=[pm.BASE, "a", "b"])}
    materialize(values, recipes, recipes)
    np.testing.assert_array_equal(values["mix"], [9., 11., 10., 10., 10.])
