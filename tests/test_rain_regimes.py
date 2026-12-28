"""Training-only rain candidates and deployment-equivalent grouping."""
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import rain_regimes as rain
from ecodata.algorithms.dynamic_regime_selection import (
    apply_frozen_policy, assign_tree_candidates, run_dynamic_regime_workflow,
)


def sample():
    a = np.tile([0., 0., 0., 0., 2., 3., 5., 7., 10., 18.], 12)
    b = np.tile([0., 0., .05, .15, 1., 4., 6., 8., 12., 16.], 12)
    y = np.where(a > 0, .4*a + .6*b, 0.)
    return a, b, y


def make_state():
    return rain.fit(*sample(), source_id="idw")


def test_rain_occurrence_is_learned_and_both_sources_contribute():
    a, b, observed = sample()
    state = make_state()
    assert state["source_id"] == "idw" and state["training_count"] == 120
    assert state["wet_count"] == 72 and 0.5 < state["auxiliary_share"] < .6
    x, preds = rain.apply(state, a, b)
    assert (x["rain_probability"][observed == 0] < .5).all()
    assert (x["rain_probability"][observed > 0] > .5).all()
    # IDW drizzle is suppressed on this learned dry regime.
    assert not preds[rain.GATED][(a == 0) & (b > 0)].any()
    valid = (a > 0) & (a != b)
    for candidate in preds.values():
        assert np.all(candidate[valid] > np.minimum(a, b)[valid])
        assert np.all(candidate[valid] < np.maximum(a, b)[valid])
    assert (np.abs(preds[rain.SHRUNK][valid] - a[valid]) <
            np.abs(preds[rain.GATED][valid] - a[valid])).all()
    # Identical incoming amounts but reversed historic labels change probabilities.
    reverse = rain.fit(a, b, (observed == 0).astype(float), source_id="idw")
    x2, _ = rain.apply(reverse, a, b)
    np.testing.assert_allclose(x["rain_probability"] + x2["rain_probability"], 1., atol=1e-6)


def test_frozen_json_and_tiny_chunks_match_full_application():
    a, b, _ = sample()
    state = json.loads(json.dumps(make_state(), allow_nan=False))
    saved = json.dumps(state, sort_keys=True)
    features, preds = rain.apply(state, a, b)
    tree = rain.propose(state, pd.DataFrame(features), np.ones(len(a), bool))
    assert tree.condition.feature == "rain_probability"
    assert tree.right.condition.feature == "rain_intensity"
    frozen = json.loads(tree.model_dump_json())
    expected, assignments = apply_frozen_policy(frozen, pd.DataFrame(features), preds)
    assert set(assignments) == {rain.GATED, rain.SHRUNK}
    outputs = []
    for i in range(0, len(a), 7):
        x, y = rain.apply(state, a[i:i+7], b[i:i+7])
        values, _ = apply_frozen_policy(frozen, pd.DataFrame(x), y)
        outputs.extend(values)
    np.testing.assert_array_equal(outputs, expected)
    assert json.dumps(state, sort_keys=True) == saved


def test_discovery_only_support_and_untouched_future():
    a, b, _ = sample()
    state = make_state()
    x, _ = rain.apply(state, a, b)
    frame = pd.DataFrame(x)
    discovery = np.arange(len(a)) < 90
    tree = rain.propose(state, frame, discovery, min_leaf_samples=15)
    _, labels = assign_tree_candidates(tree, frame, mask=discovery)
    counts = pd.Series(labels[discovery]).value_counts()
    assert len(counts) == 3 and counts.min() >= 15
    frame.loc[~discovery, :] = np.nan
    assert tree == rain.propose(state, frame, discovery, min_leaf_samples=15)
    assert rain.propose(state, frame, discovery, min_leaf_samples=46) is None
    frame.loc[discovery, "rain_intensity"] = 3.
    frame.loc[discovery, "rain_probability"] = .9
    frame.loc[discovery, "rain_disagreement"] = np.arange(90) % 2 * 3.
    assert rain.propose(state, frame, discovery).condition.feature == "rain_disagreement"


def test_frozen_selection_excludes_confirmation_outcomes():
    state = make_state()
    a, b, y = sample()
    columns, candidates = rain.apply(state, a, b)
    x = pd.DataFrame(columns)
    days = np.arange(len(a))
    sealed = days >= 90
    from ecodata.algorithms.dynamic_regime_selection import split_honest_blocks
    split = split_honest_blocks(days, confirmation_mask=sealed)
    tree = rain.propose(state, x, split["discovery"])
    assert tree is not None

    def run():
        return run_dynamic_regime_workflow(
            x, dict(original_background=a, idw=b, **candidates), y, days,
            proposed_tree=tree, confirmation_mask=sealed, baseline_id="original_background")
    before = run()
    y[sealed] = 60.
    assert before["frozen_tree"] == run()["frozen_tree"]


def test_low_support_and_missing_input_are_not_artificial_rain():
    a, b, y = sample()
    assert rain.fit(a[:10], b[:10], y[:10], source_id="idw") is None
    assert rain.fit(a, a + 1e-10, y, source_id="idw") is None
    assert rain.fit(a, b, np.zeros_like(y), source_id="idw") is None
    assert rain.fit(a, b, np.ones_like(y), source_id="idw") is None
    state = make_state()
    x, preds = rain.apply(state, np.zeros(12), np.zeros(12))
    assert all(not v.any() for v in preds.values())
    assert rain.propose(state, pd.DataFrame(x), np.ones(12, bool)) is None
    y[0] = np.nan
    assert rain.fit(a, b, y, source_id="idw")["training_count"] == len(a)-1
    with pytest.raises(ValueError, match="aligned"):
        rain.fit(a, b[:-1], y, source_id="idw")
    with pytest.raises(ValueError, match="complete"):
        rain.apply(state, a, y)
    with pytest.raises(ValueError, match="model"):
        rain.apply(dict(state, unit="mm/h"), a, b)
    with pytest.raises(ValueError, match="distinct"):
        rain.fit(a, b, y, source_id="original_background")


def test_primary_history_only_has_no_learned_auxiliary_weight_or_occurrence_effect():
    a, b, y = sample()
    state = json.loads(json.dumps(rain.fit_primary(a, y, source_id="idw"), allow_nan=False))
    assert state["fit_basis"] == "primary_observations_only"
    assert state["training_count"] == 120 and state["auxiliary_training_count"] == 0
    assert state["source_id"] == "idw" and state["auxiliary_share"] == .5
    assert state["disagreement_scale"] == pytest.approx(np.median(np.abs(a-y)[a != y]))
    assert state["strong_cut"] == np.quantile(a[a > 0], .75)
    first, preds = rain.apply(state, a, b)
    second, changed = rain.apply(state, a, b+1.)
    np.testing.assert_array_equal(first["rain_probability"], second["rain_probability"])
    wet = first["rain_probability"] >= .5
    assert wet.any() and not wet.all()
    assert "switches" not in state and all(p["share"] == .5 for p in state["amount_profile"])
    # Keep the symmetric prior but contract it according to the primary residuals.
    weights = (preds[rain.GATED][wet]-a[wet]) / (b[wet]-a[wet])
    assert np.all((weights > 0) & (weights < .5))
    assert (preds[rain.GATED][~wet] == 0).all()
    for key in (rain.GATED, rain.SHRUNK):
        assert (preds[key] != changed[key]).any()
    assert rain.propose(state, pd.DataFrame(first), np.ones(len(a), bool)) is not None
    with pytest.raises(ValueError, match="primary-only"):
        rain.apply(dict(state, auxiliary_share=.7), a, b)


def test_primary_history_requires_support():
    a, b, y = sample()
    for x, z in (([], []), (a[:11], y[:11]), (a, a), (a, y*0.), (a*0., y)):
        assert rain.fit_primary(x, z, source_id="idw") is None
    missing = y.copy()
    missing[:114] = np.nan
    assert rain.fit_primary(a, missing, source_id="idw") is None


@pytest.mark.parametrize("paired", [True, False])
def test_v1_replays_exact_amounts_and_frozen_auxiliary_influence(paired):
    a, b, y = sample()
    old = make_state() if paired else rain.fit_primary(a, y, source_id="idw")
    old["version"] = "rain_pair_mm_v1"
    old.pop("amount_profile")
    if paired:
        for field in ("switches", "fit_basis", "auxiliary_training_count"):
            old.pop(field)
    features, pred = rain.apply(old, a, b)
    share, scale = old["auxiliary_share"], old["disagreement_scale"]
    wet = features["rain_probability"] >= .5
    amount = (1.-share)*a + share*b
    weight = share * (scale / (scale + np.abs(b-a)))
    robust = (1.-weight)*a + weight*b
    np.testing.assert_array_equal(features["rain_intensity"], amount)
    np.testing.assert_array_equal(pred[rain.GATED], np.where(wet, amount, 0.))
    np.testing.assert_array_equal(pred[rain.SHRUNK], robust)
    np.testing.assert_array_equal(pred[rain.WET_ONLY], np.where((a > 0) & (b > 0), robust, a))
    delta = rain.auxiliary_deltas(old, a, b)
    np.testing.assert_array_equal(delta[rain.GATED], np.where(wet, share*(b-a), 0.))
    np.testing.assert_array_equal(delta[rain.SHRUNK], weight*(b-a))
    np.testing.assert_array_equal(delta[rain.WET_ONLY], pred[rain.WET_ONLY]-a)


def test_conditional_errors_and_support_control_the_share():
    a = np.tile([0., 0., 1., 2., 3., 4., 5., 18.], 12)
    b = np.where(a == 0., 0., a+1.)
    y = np.where(a > 10., a, b)
    state = rain.fit(a, b, y, source_id="idw")
    assert state["version"] == "rain_pair_mm_v2"
    assert state["amount_profile"][2]["share"] == 0.
    sparse = rain.fit(a[:16], b[:16], y[:16], source_id="idw")
    # Same discrepancy. The stronger primary was exact, and sparse training
    # cannot justify the same influence as many supported pairs.
    for key, delta in rain.auxiliary_deltas(state, [3., 18.], [4., 19.]).items():
        assert delta[0] > rain.auxiliary_deltas(sparse, [3.], [4.])[key][0] > 0.
        assert delta[1] == 0.


def test_one_primary_error_cannot_relax_an_otherwise_exact_band():
    a, b, _ = sample()
    y = a.copy()
    y[4] += 10.
    state = rain.fit_primary(a, y, source_id="idw")
    assert state["amount_profile"][1]["scale_mm"] == 0.
    for output in rain.apply(state, a, b)[1].values():
        np.testing.assert_array_equal(output, a)


@pytest.mark.parametrize("paired", [True, False])
def test_v2_chunked_deltas_and_large_disagreement(paired):
    a, b, y = sample()
    state = make_state() if paired else rain.fit_primary(a, y, source_id="idw")
    state = json.loads(json.dumps(state, allow_nan=False))
    before = json.dumps(state, sort_keys=True)
    delta = rain.auxiliary_deltas(state, a, b)
    assert set(delta) == {rain.GATED, rain.SHRUNK, rain.WET_ONLY}
    pred = rain.apply(state, a, b)[1]
    for key, values in delta.items():
        np.testing.assert_allclose(pred[key]-a, values)
        chunks = [rain.auxiliary_deltas(state, a[i:i+11], b[i:i+11])[key]
                  for i in range(0, len(a), 11)]
        np.testing.assert_array_equal(np.concatenate(chunks), values)
    for change in rain.auxiliary_deltas(state, [3., 3., 3.], [4., 50., 1.e6]).values():
        assert change[0] > change[1] > change[2] >= 0.
    assert json.dumps(state, sort_keys=True) == before
    assert all(len(d) == 0 for d in rain.auxiliary_deltas(state, [], []).values())


def test_occurrence_requires_corroboration_and_never_credits_clearing_as_blending():
    a = np.repeat([0., 0., .8, .1, 8.], 32)
    b = np.repeat([0., 4., 0., .1, 8.], 32)
    state = rain.fit(a, b, b, source_id="idw")
    a0, b0 = np.array([0., 0., .8, 9.]), np.array([4., .001, 0., 0.])
    pred = rain.apply(state, a0, b0)[1]
    delta = rain.auxiliary_deltas(state, a0, b0)
    assert pred[rain.GATED][0] > 0. and pred[rain.GATED][1] == 0.
    assert pred[rain.GATED][2] == delta[rain.GATED][2] == 0.
    assert pred[rain.GATED][3] > 0.
    for key in (rain.SHRUNK, rain.WET_ONLY):
        np.testing.assert_array_equal(pred[key] > 0., a0 > 0.)
    primary = rain.fit_primary(a, b, source_id="idw")
    for values in rain.apply(primary, a0, b0)[1].values():
        np.testing.assert_array_equal(values > 0., a0 > 0.)


@pytest.mark.parametrize("paired", [True, False])
def test_common_wet_preserves_original_occurrence_and_uses_both_sources(paired):
    train, _, observed = sample()
    state = make_state() if paired else rain.fit_primary(train, observed, source_id="idw")
    a = np.array([0., 0., 3., 3., 7.])
    b = np.array([0., 4., 0., 7., 3.])
    _, preds = rain.apply(state, a, b)
    common = (a > 0) & (b > 0)
    out = preds[rain.WET_ONLY]
    np.testing.assert_array_equal(out > 0, a > 0)
    np.testing.assert_array_equal(out[~common], a[~common])
    np.testing.assert_array_equal(out[common], preds[rain.SHRUNK][common])
    assert np.all(out[common] != a[common])
