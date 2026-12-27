"""Extra PM2.5 station checks only veto, never change the fitted values."""
import numpy as np
import pytest

from ecodata.algorithms.pm25_local import correction_guard


def test_small_correction_and_zero_error():
    assert correction_guard([2., 2.], [2.1, 1.9], [1., 3.], .2)["passed"]
    assert not correction_guard([2.], [2.01], [2.], .2)["passed"]


def test_single_excessive_correction_vetoes_without_clipping():
    pred = np.array([1., 1., 1., 1.3])
    check = correction_guard(np.ones(4), pred, [1., 1., 1., 5.], .2)
    assert not check["passed"]
    assert check["limit"] == pytest.approx(.2)
    np.testing.assert_array_equal(pred, [1., 1., 1., 1.3])


@pytest.mark.parametrize("candidate", [[], [1., 2.], [np.nan]])
def test_missing_or_misaligned_confirmation_is_invalid(candidate):
    with pytest.raises(ValueError):
        correction_guard([1.], candidate, [2.], .2)
