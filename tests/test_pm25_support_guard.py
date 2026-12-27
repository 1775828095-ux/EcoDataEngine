"""Reliable spatial estimates must not be displaced by untested PM2.5 adjustments."""

import json

import numpy as np
import pytest

from ecodata.algorithms import pm25_local as pm


def _state(base, observed, days):
    return dict(pm.training_guard(base, observed, days, .2),
                verified_idw_source="idw", use_live_ratio=True, reliable_training_idw=True)


@pytest.mark.parametrize("prefer_ratio", [True, False])
def test_supported_adjustments_are_screened_and_replayed_independently(prefer_ratio):
    days = np.arange(28)
    x = np.full(28, 10.) if prefer_ratio else np.where(days % 2, 3., 20.)
    y = x + 2.
    donor = x + (1.5 if prefer_ratio else 2.25)
    assert pm.spatial_evidence(x, donor, y, days, .2)
    state = _state(x, y, days)
    state["support_vs_idw"] = pm.challenge_supported(state, x, donor, y, days, .2)
    expected = pm.SUPPORTED_RATIO if prefer_ratio else pm.SUPPORTED_IDW
    assert pm.supported_sources(state) == [expected]

    # Unlabelled deployment slices use the same eligibility, even after a JSON round trip.
    frozen = json.loads(json.dumps(state))
    for s in (slice(0, 9), slice(9, None)):
        values = {pm.BASE: x[s], "idw": donor[s], pm.RATIO: x[s] * (y.sum() / x.sum())}
        pm.extend_supported(frozen, values)
        assert set(values) == {pm.BASE, "idw", pm.RATIO, expected}
        np.testing.assert_allclose(values[expected], y[s])


def test_supported_challenge_keeps_whole_dates_out_of_their_own_fit(monkeypatch):
    days = np.tile(np.arange(24), 2)
    x = np.full(days.size, 10.)
    y = x + np.where(days < 12, 1., 3.)
    donor = x + 2.
    state = _state(x, y, days)
    outputs = []

    def record(baseline, candidate, observed, blocks, peak_limit):
        np.testing.assert_array_equal(baseline, donor)
        np.testing.assert_array_equal(blocks, days)
        outputs.append(candidate)
        return False

    monkeypatch.setattr(pm, "spatial_evidence", record)
    state["support_vs_idw"] = pm.challenge_supported(state, x, donor, y, days, .2)
    np.testing.assert_allclose(outputs[0], x + np.where(days < 12, 2., 1.))
    np.testing.assert_allclose(outputs[1], x + np.where(days < 12, 3., 1.))
    assert pm.supported_sources(state) == []
    values = {pm.BASE: x, "idw": donor, pm.RATIO: x * 1.2}
    pm.extend_supported(state, values)
    assert set(values) == {pm.BASE, "idw", pm.RATIO}


def test_short_or_undefined_training_cannot_establish_extra_support():
    days = np.arange(24)
    x = np.zeros(24)
    y = x + 2.
    donor = x + 1.
    state = _state(x, y, days)
    assert not pm.challenge_supported(state, x, donor, y, days, .2)[pm.SUPPORTED_RATIO]
    assert not any(pm.challenge_supported(state, x, donor, y, days // 2, .2).values())
    with pytest.raises(ValueError, match="Unaligned"):
        pm.challenge_supported(state, x, donor, y, days[:-1], .2)
    # Legacy snapshots predate the challenge and retain their old input set.
    assert pm.supported_sources(state) == [pm.SUPPORTED_IDW, pm.SUPPORTED_RATIO]
