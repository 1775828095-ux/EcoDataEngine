"""Historical PM2.5 support must be reproducible without future labels."""

import json

import numpy as np
import pytest

from ecodata.algorithms import pm25_direction as direction


def test_donor_veto_needs_both_upper_bands_and_the_conflicting_direction():
    bg = np.array([9., 8., 10., 11., 9.])
    donor = np.array([11., 12., 10.5, 10., 11.])
    model = dict(center=[0., 0.], span=[1., 1.], beta=[-1., 0., 0.],
                 error=[0., 0.], budget="quiet_history")
    legacy = direction.apply(model, bg, bg - .4, donor, .1, .15)
    np.testing.assert_allclose(legacy, bg - [.1, .1, .1, .15, .1])
    guarded = dict(model, upper_inputs=[9., 11.], upper_veto=[-1, 1])
    actual = direction.apply(guarded, bg, bg - .4, donor, .1, .15)
    np.testing.assert_allclose(actual, bg - [0., .1, .1, .15, 0.])
    upward = direction.apply(dict(guarded, beta=[1., 0., 0.]), bg, bg + .4, donor, .1, .15)
    assert upward[0] > bg[0]
    both = direction.apply(dict(guarded, beta=[1., 0., 0.]), np.array([14.]),
                           np.array([15.]), np.array([12.]), .1, .15)
    assert both[0] == 14.


def test_quiet_move_needs_two_periods_and_live_support():
    x = np.tile([1., 9.], 12)
    days = np.arange(len(x))
    fit = (x, x + .01, x + 1.5, days)
    rule = direction.historical_support(fit, x, x + .01, x + 1., days + 24, 6)
    assert rule == dict(upper_inputs=[9., 9.01], upper_veto=[-1], low_level=5., low_offset=1.)
    model = dict(rule, budget="quiet_history", typical_level=10., center=[0., 0.],
                 span=[1., 1.], beta=[2., 0., 0.], error=[0., 0.])
    low = np.ones(5)
    donor = low + [.01, -.01, .01, .01, 0.]
    moves = low + [.5, .5, .04, -.4, .5]
    out = direction.apply(json.loads(json.dumps(model)), low, moves, donor, .2, .15)
    np.testing.assert_allclose(out - low, [np.sqrt(.02 * .15), .02, .04, 0., .02])
    limited = direction.apply(model, low, moves, donor, .05, .15)
    assert limited[0] == pytest.approx(1. + np.sqrt(.005 * .05))
    for target, dates in ((x - 1., days + 24), (x + 3., days * 0 + 24)):
        other = direction.historical_support(fit, x, x + .01, target, dates, 6)
        assert other == {"upper_inputs": rule["upper_inputs"],
                         "upper_veto": [-1] if np.unique(dates).size > 1 else []}


@pytest.mark.parametrize("bad", [dict(upper_inputs=[1.]), dict(upper_inputs=[1., np.nan]),
                                  dict(low_level=5.), dict(low_level=5., low_offset=-1.)])
def test_invalid_frozen_bands_fail_closed(bad):
    x = np.ones(4)
    model = dict(bad, budget="quiet_history", typical_level=10., center=[0., 0.],
                 span=[1., 1.], beta=[2., 0., 0.], error=[0., 0.])
    with pytest.raises(ValueError, match="band"):
        direction.apply(model, x, x + .1, x + .1, .1, .15)

def test_biased_input_bands_use_only_earlier_station_high():
    days = np.arange(40)
    x = 12. + days % 2
    early = (x, x + .5, x - 3., days)
    for labels in (x, x * 5):
        bands = direction.historical_support(early, x, x - 1., labels, days + 40, 6)
        assert bands["upper_inputs"] == [10., 10.]


def test_upper_veto_requires_repeated_adverse_evidence_for_this_direction():
    days = np.arange(32)
    bg = np.full(32, 10.)
    fit = bg, bg + 1., bg - 2., days
    def fit_with(donor, target):
        return direction.historical_support(fit, bg, donor, target, days + 32, 6)
    assert fit_with(bg + .5, bg - .1)["upper_veto"] == []
    assert fit_with(bg + 1., bg + 1.)["upper_veto"] == [-1]
    assert fit_with(bg + np.where(days == 0, 1., 0.), bg + 1.)["upper_veto"] == []
    assert fit_with(bg + 1., bg + np.where(days < 2, 1., -1.))["upper_veto"] == []
    rare = direction.historical_support(tuple(a[:2] for a in fit), bg[:2], bg[:2] + 1.,
                                        bg[:2] + 1., days[:2] + 32, 6)
    assert rare["upper_veto"] == []
