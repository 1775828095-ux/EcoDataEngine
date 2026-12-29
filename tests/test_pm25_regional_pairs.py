"""Deployment must reflect actual regional choices, not graph identifiers."""
import numpy as np

from ecodata.algorithms.pm25_fallback import _period_balance, _regional_pairs
from ecodata.algorithms.pm25_local import BASE, limit_shift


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


def test_initial_pair_needs_an_advantage_on_each_side_too():
    t = np.arange(44)
    fit, left = t < 40, t % 2 == 0
    truth = np.where(fit, 0., np.nan)
    def row(name, lo, hi):
        return (1., name, np.where(left, lo, hi), None, 0.)
    a = row("spatial", .1, .2)
    b = row("offset", .3, .4)
    c = row("historical", .5, .1)
    assert not list(_regional_pairs([[a], [b]], (left, ~left), fit, truth))
    accepted = list(_regional_pairs([[a], [b, c]], (left, ~left), fit, truth))
    assert [(x[1], y[1], alt) for x, y, alt in accepted] == [("spatial", "historical", True)]
    # An intentional fallback does not have to beat a risky correction.
    assert len(list(_regional_pairs([[a], [row(BASE, 4., 3.)]], (left, ~left), fit, truth))) == 1


def test_one_source_can_have_distinct_policies_only_with_real_complementarity():
    t = np.arange(50)
    train, left = t < 40, t % 2 == 0
    y = np.where(train, 0., np.nan)
    direct = (1., "source", np.where(left, .1, .6), {"limit": .5}, 0.)
    checked = (1., "source", np.where(left, .3, .1), {"limit": .5, "direction": {}}, 0.)
    def eligible(other):
        return bool(list(_regional_pairs([[direct], [other]], (left, ~left), train, y)))
    assert eligible(checked)
    assert not eligible((*checked[:3], {"limit": .1}, 0.))
    assert not eligible((*checked[:2], direct[2], *checked[3:]))
    assert not eligible((*checked[:2], np.zeros_like(y), *checked[3:]))


def test_guard_that_only_changes_the_other_region_is_just_a_different_cap():
    days = np.arange(52)
    left, train = days % 2 == 0, days < 40
    bg = np.where(left, 10., 20.)
    live = bg + .5
    truth = bg + np.where(left, .3, .1)
    plain = dict(limit=.3, parents=[BASE, "source"])
    guarded = dict(limit=.1, share=0., parents=[BASE, "source", "idw"],
                   direction=dict(center=[15., 0.], span=[5., 1.], beta=[0., 1., 0.], error=[-.1, .1]))
    first = (1., "source", limit_shift(bg, live, plain), plain, 0.)
    second = (1., "source", limit_shift(bg, live, guarded, live), guarded, 0.)
    # Both sides win under different caps, but the right-side guard does
    # exactly what the unguarded estimator does under the same cap.
    np.testing.assert_array_equal(second[2][~left], limit_shift(bg, live, {"limit": .1})[~left])
    for a, b, side in ((first, second, left), (second, first, ~left)):
        assert np.all(abs(a[2][side] - truth[side]) < abs(b[2][side] - truth[side]))
        assert not list(_regional_pairs([[a], [b]], (side, ~side), train, truth,
                                        predictions={BASE: bg, "source": live}, live=live))


def test_matching_caps_preserves_real_directional_skill_and_ignores_held_rows():
    days = np.arange(52)
    left, train = days % 4 < 2, days < 40
    bg = np.where(left, 10., 20.)
    sign = np.where(days % 2, -1., 1.)
    live = bg + .5 * sign
    truth = bg + np.where(left, .4 * sign, .4)
    plain = dict(limit=.3, parents=[BASE, "source"])
    guarded = dict(limit=.1, share=0., parents=[BASE, "source", "idw"],
                   direction=dict(center=[15., 0.], span=[5., 1.], beta=[1., 0., 0.], error=[-.1, .1]))
    first = (1., "source", limit_shift(bg, live, plain), plain, 0.)
    second = (1., "source", limit_shift(bg, live, guarded, live), guarded, 0.)
    bg[~train] = live[~train] = truth[~train] = np.nan
    for a, b, side in ((first, second, left), (second, first, ~left)):
        pairs = list(_regional_pairs([[a], [b]], (side, ~side), train, truth,
                                     predictions={BASE: bg, "source": live}, live=live))
        assert len(pairs) == 1
        assert pairs[0][0] is a and pairs[0][1] is b
        # With no inputs for a matched comparison, default to no claim.
        assert not list(_regional_pairs([[a], [b]], (side, ~side), train, truth))
