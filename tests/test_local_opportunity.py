"""Discovery must not miss a supported specialist when the source wins overall."""
import numpy as np
import pandas as pd

from ecodata.desktop.paired_risk import propose


def opportunity(*, isolated=False, thin=False):
    blocks = np.repeat(np.arange(12), 12)
    zone = np.tile(np.arange(12) >= 8, 12)
    if thin:
        zone = blocks < 4
    target = np.ones(len(blocks))
    background = np.zeros_like(target)
    benefit = zone & (blocks < 6) if isolated else zone
    local = np.where(benefit, 1., 3.)
    return propose(pd.DataFrame({"zone": zone.astype(int)}),
                   {"source": background, "local": local}, target, blocks, "source", 10, 6)


def test_repeated_local_opportunity_survives_global_baseline_win():
    split = opportunity()
    assert split["condition"]["feature"] == "zone"
    assert split["left"]["candidate_id"] == "source"
    assert split["right"]["candidate_id"] == "local"


def test_no_one_off_or_unsupported_opportunity():
    assert opportunity(isolated=True) is None
    assert opportunity(thin=True) is None

def test_shared_nonrain_substitute_is_checked_instead_of_reviving_parent():
    from ecodata.algorithms import dynamic_regime_selection as dr

    days = np.arange(40)
    x = pd.DataFrame({"level": days})
    p = {"source": np.ones(40), "uniform": np.full(40, .8), "verified": np.full(40, .4)}
    root = dr.RegimeNode(node_id="collapsed", candidate_id="verified", reason="verified_safe_substitute")

    def freeze():
        return dr._guard_frozen_groups(root, x, p, np.zeros(40), days, days < 20, days >= 20,
            np.zeros(40, bool), "source", "uniform", .2, dr.resolve_scale_budget(40, days), {})

    assert freeze()[0].candidate_id == "verified"
    p["verified"][20] = 2.
    node, audit = freeze()
    assert node.candidate_id == "source"
    assert audit["substitute_review"]["validation"]["severe_blocks"] == 1


def test_supplement_and_duplicate_label_do_not_reject_the_stable_sibling(monkeypatch):
    from ecodata.algorithms import dynamic_regime_selection as dr

    blocks = np.repeat(np.arange(40), 10)
    high = np.tile(np.arange(10) >= 5, 40)
    x = pd.DataFrame({"level": high.astype(float)})
    discovery = dr.split_honest_blocks(blocks, seed=11)["discovery"]
    pilot = discovery & (~high | (np.arange(len(blocks)) % 10 == 5))
    y = high.astype(float)
    y[pilot & high] = 0.
    predictions = {"source": np.zeros(len(y)), "specialist": np.ones(len(y))}
    root = dr.RegimeNode(node_id="root", candidate_id="source",
        condition=dict(feature="level", op="<", threshold=.5),
        left=dict(node_id="same", candidate_id="source"),
        right=dict(node_id="same", candidate_id="specialist"))
    monkeypatch.setattr(dr, "_expand_discovery", lambda *args: discovery.copy())
    result = dr.run_dynamic_regime_workflow(
        x, predictions, y, blocks, proposed_tree=root, seed=11, discovery_sample=pilot,
        baseline_id="source", adaptive_sampling=True, max_boundary_jump_ratio=1e7)
    assert [r["stable"] for r in result["discovery_stability"]] == [True, False]
    assert sum(r["reason"] == "insufficient_or_unstable_discovery"
               for r in result["pruned_log"]) == 1
