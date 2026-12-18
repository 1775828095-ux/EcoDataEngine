import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr


@pytest.mark.parametrize("n,minimum,blocks", [(499,6,2),(500,24,3),(49999,24,3),(50000,96,4)])
def test_scale_defaults(n, minimum, blocks):
    budget = dr.resolve_scale_budget(n, np.arange(n))
    assert (budget.min_leaf_samples, budget.min_independent_units) == (minimum,blocks)


def example():
    blocks = np.repeat(np.arange(24), 12)
    x = np.tile(np.arange(12), 24)
    frame = pd.DataFrame({"magnitude": x})
    truth = (x >= 6).astype(float)
    pred = {"a": np.zeros(len(x)), "b": np.ones(len(x))}
    return frame, pred, truth, blocks


def test_expansion_is_disjoint_bounded_and_suppressed_when_unnecessary():
    x,p,y,b = example()
    budget = dr.resolve_scale_budget(len(b), b)
    mask = (b < 4) & x.magnitude.isin([0,11]).to_numpy()
    pool = b < 12
    root = dr.RegimeNode(node_id="r",candidate_id="a")
    got = dr._expand_discovery(root,x,mask,pool,p,y,b,budget,11)
    assert got.sum() == 2*mask.sum() and got[mask].all() and not got[~pool].any()
    changed = y.copy()
    changed[~pool] = -200
    np.testing.assert_array_equal(got,dr._expand_discovery(root,x,mask,pool,p,changed,b,budget,11))
    assert dr._expand_discovery(root,x,mask,pool,p,np.zeros_like(y),b,budget,11).sum()==mask.sum()
    assert dr._expand_discovery(root,x,got,pool,p,y,b,budget,11).sum()==got.sum()


def test_disagreeing_added_panel_cannot_authorize_a_split():
    x,p,y,b = example()
    split = dr.split_honest_blocks(b,seed=11)
    sample = split["discovery"] & (x.magnitude.to_numpy()!=11)
    sample[np.flatnonzero(split["discovery"] & (x.magnitude.to_numpy()==11))[:2]]=True
    tree = dr.RegimeNode(node_id="r",candidate_id="a",
        condition=dr.RegimeCondition(feature="magnitude",op="<",threshold=11),
        left=dr.RegimeNode(node_id="l",candidate_id="a"),
        right=dr.RegimeNode(node_id="h",candidate_id="b"))
    y = (x.magnitude.to_numpy()==11).astype(float)
    y[sample]=0
    result = dr.run_dynamic_regime_workflow(x,p,y,b,seed=11,proposed_tree=tree,
        discovery_sample=sample,adaptive_sampling=True,max_boundary_jump_ratio=1e7)
    assert result["discovery_added_rows"]>0
    assert result["verdict"]=="PRUNED_TO_GLOBAL"
    assert any(not q["stable"] for q in result["discovery_stability"])
    assert result["confirmation_fingerprint"]==split["confirmation_fingerprint"]


@pytest.mark.parametrize("on_request,expected", [(None, []), (lambda draft: None, [1])])
def test_desktop_expands_local_fit_without_additional_network_requests(monkeypatch, on_request, expected):
    from ecodata.desktop import recommendations, service
    x,p,y,b = example()
    b = np.repeat(np.arange(8),36)
    requests = []
    def reject_network(*args, **kwargs):
        requests.append(1)
        raise OSError("offline test")
    monkeypatch.setattr(service, "preview", reject_network)
    report = recommendations.recommend_regime_plan(x,p,y,b,refine_groups=True,seed=11,on_request=on_request)
    assert requests == expected
    assert report["discovery_added_rows"]>0
    assert report["discovery_fit_rows"]==report["discovery_profile_rows"]+report["discovery_added_rows"]

def test_empty_proposed_leaf_is_not_ignored():
    x,p,y,b = example()
    tree = dr.RegimeNode(node_id="r",candidate_id="a",
        condition=dr.RegimeCondition(feature="magnitude",op="<",threshold=9),
        left=dr.RegimeNode(node_id="l",candidate_id="a"),
        right=dr.RegimeNode(node_id="h",candidate_id="b"))
    sample=(b<4)&(x.magnitude.to_numpy()<9)
    budget=dr.resolve_scale_budget(len(b),b)
    got=dr._expand_discovery(tree,x,sample,b<12,p,y,b,budget,11)
    assert got.sum()>sample.sum() and (got & (x.magnitude.to_numpy()>=9)).any()
