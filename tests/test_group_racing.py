import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_racing import MAX_LOOKS, WindowPrediction, sample_group


def sample(predictions, blocks, initial, pool):
    return sample_group(predictions, np.zeros(len(blocks)), blocks, pool, initial,
                        dr.resolve_scale_budget(len(blocks), blocks), 11, .01)


def test_stable_and_tied_errors_stop_without_returning_decisions():
    b = np.arange(100)
    a = np.ones(len(b))
    for factor in (2., 1. + 1e-8):
        ix, report = sample(dict(a=a, b=a*factor), b, b < 6, b < 90)
        np.testing.assert_array_equal(ix, np.arange(6))
        assert report["added"] == 0
        assert not {"winner", "stable", "verdict", "eliminated"}.intersection(report)


def test_all_candidates_see_identical_new_blocks_until_budget_exhaustion():
    b = np.repeat(np.arange(48), 2)
    initial, pool = (b < 6) & (np.arange(len(b))%2==0), b < 35
    calls = {name:[] for name in ["a", "b", "c"]}
    def candidate(name, value):
        def run(i):
            assert i < 35
            calls[name].append(i)
            return np.full(2, value)
        return WindowPrediction(b, run)
    p = {k:candidate(k, v) for k,v in zip(calls,[1.,1.005,4.])}
    ix, log = sample(p,b,initial,pool)
    assert len(log["rounds"]) == MAX_LOOKS
    assert [r["rows"] for r in log["rounds"]] == [6,12,24,48]
    assert log["reason"] == "budget_exhausted"
    assert calls["a"] == calls["b"] == calls["c"]
    assert len(set(calls["a"])) == len(calls["a"]) == 35
    assert len(np.unique(ix)) == 48 and pool[ix].all()
    assert p["a"][0] == p["a"][1] == 1.
    assert len(calls["a"]) == 35


def test_pool_exhaustion_and_missing_predictions():
    blocks = np.zeros(24,dtype=int)
    initial = np.arange(24)<6
    pool = blocks==0
    ix, log = sample(dict(a=blocks,b=blocks+1),blocks,initial,pool)
    assert len(ix) == 24 and log["reason"] == "pool_exhausted"
    bad = WindowPrediction(blocks,lambda i: np.full(len(blocks),np.nan))
    with pytest.raises(ValueError):
        sample(dict(a=blocks,b=bad),blocks,initial,pool)
    with pytest.raises(ValueError):
        sample(dict(a=blocks,b=blocks+1),blocks,initial,~initial)


def test_stopping_changes_only_row_count_in_a_fixed_queue():
    b = np.repeat(np.arange(12), 3)
    pool = (b<10) & (np.arange(len(b))%3==1)
    first = pool & (b<2)
    early, _ = sample(dict(a=np.ones(len(b)),b=np.where(pool,2.,np.nan)), b, first, pool)
    late, _ = sample(dict(a=np.ones(len(b)),b=np.where(pool,1.005,np.nan)), b, first, pool)
    assert len(early) == 6 and len(late) == 10
    np.testing.assert_array_equal(early,late[:len(early)])


@pytest.mark.parametrize("stop", ["budget_exhausted", "pool_exhausted", "insensitive_to_one_block"])
def test_sampling_stop_cannot_veto_or_approve_a_split(monkeypatch, stop):
    b = np.repeat(np.arange(60), 10)
    x = np.tile(np.arange(10), 60)
    y = (x >= 5).astype(float)
    f = pd.DataFrame({"signal":x})
    p = dict(a=np.zeros(len(y)), b=np.ones(len(y)))
    seal = b>=45
    split = dr.split_honest_blocks(b,seed=11,confirmation_mask=seal)
    initial = split["discovery"] & (b < np.unique(b[split["discovery"]])[6])
    tree = dr.RegimeNode(node_id="r", candidate_id="a",
        condition=dr.RegimeCondition(feature="signal",op="<",threshold=5),
        left=dr.RegimeNode(node_id="l",candidate_id="a"),
        right=dr.RegimeNode(node_id="h",candidate_id="b"))
    def run(truth):
        return dr.run_dynamic_regime_workflow(f,p,truth,b,seed=11,confirmation_mask=seal,
            discovery_sample=initial,adaptive_sampling=True,proposed_tree=tree,
            fixed_strata=np.zeros(len(y)))
    def choose(pred, truth, blocks, pool, mask, *args):
        assert not (pool & ~split["discovery"]).any()
        return np.flatnonzero(pool), dict(reason=stop)
    monkeypatch.setattr(dr, "sample_group", choose)
    a=run(y)
    z=y.copy()
    z[seal]=1-z[seal]
    c=run(z)
    assert a["verdict"]=="DYNAMIC_VALIDATED" and c["verdict"]!="DYNAMIC_VALIDATED"
    assert a["discovery_fit_rows"] == split["discovery"].sum()
    assert len(a["sampling_rounds"])==2
    assert a["sampling_rounds"]==c["sampling_rounds"] and a["frozen_tree"]==c["frozen_tree"]
    assert a["confirmation_fingerprint"]==c["confirmation_fingerprint"]
