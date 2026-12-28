"""Deployment must reflect actual regional choices, not graph identifiers."""
import numpy as np

from ecodata.algorithms.pm25_fallback import _period_balance, _regional_pairs
from ecodata.algorithms.pm25_local import BASE


def test_repeated_harm_is_not_paid_for_by_one_pollution_episode():
    days = np.arange(10)
    truth = np.zeros(10)
    source = np.r_[10., np.ones(9)]
    spiky = np.r_[0., np.full(9, 1.1)]
    stable = source - .05
    assert np.mean(spiky**2) < np.mean(stable**2)
    assert _period_balance(spiky, source, truth, days) < 0
    assert _period_balance(stable, source, truth, days) > 0
    repeat = np.r_[np.arange(10), np.zeros(30, int)]
    assert _period_balance(spiky[repeat], source[repeat], truth[repeat], days[repeat]) < 0


def test_shared_top_id_does_not_mask_a_complementary_alternative():
    days = np.arange(60)
    train, left = days < 40, days % 2 == 0
    truth = np.where(train, 0., np.nan)
    def item(key, a, b):
        return (1., key, np.where(left, a, b), None, 0.)
    top = item("ratio", .1, .3)
    duplicate = item("relabelled", .1, .3)
    dominated = item("redundant", .4, .5)
    other = item("idw", .6, .2)
    def pairs(right):
        return [(a[1], b[1], retry) for a, b, retry in
                _regional_pairs([[top], right], (left, ~left), train, truth)]
    assert pairs([top, duplicate, dominated]) == []
    assert pairs([top, duplicate, dominated, other]) == [("ratio", "idw", True)]
    assert pairs([item(BASE, .7, .7)]) == [("ratio", BASE, False)]
    other[2][~train] = 1e6
    truth[~train] = -100.
    assert pairs([top, other]) == [("ratio", "idw", True)]
