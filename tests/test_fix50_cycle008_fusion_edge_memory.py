"""Coinciding cell edges without quadratic broadcasting or a tolerance change."""
import numpy as np
import pytest

from ecodata.algorithms.live_raster_measured_coarse import _all_edges_match


@pytest.mark.parametrize(
    ("available", "required"),
    [
        ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]),
        ([-1.0, 0.0, 1.0], [-1.0 - 0.5e-9, -0.8e-9, 0.6e-9, 1.0 + 0.5e-9]),
        ([-1.0, 0.0, 1.0], [-1.0 - 1.5e-9, 0.0, 1.0]),
        ([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0 + 1.5e-9]),
        ([-1.0, 0.0, 1.0], [-1.0, 0.2, 1.0]),
        ([-1.0, 0.0, 1.0], [-1.0, 1e-9, 1.0]),
        ([-1.0, 0.0, 1.0], [-1.0, np.nextafter(1e-9, np.inf), 1.0]),
        ([-90.0, 0.0, 90.0], [-90.0 + 0.8e-9, 0.0, 90.0 + 1.2e-9]),
        ([0.0, 0.8e-9, 1.2e-9, 2e-9], [-0.5e-9, 0.4e-9, 1.0e-9, 2.2e-9]),
    ],
)
def test_sorted_one_dimensional_matches_agree_with_modest_dense_oracle(available, required):
    available, required = np.array(available), np.array(required)
    want = np.isclose(required[:, None], available[None, :], atol=1e-9, rtol=0).any(axis=1).all()
    assert _all_edges_match(available, required) == want


def test_sorted_one_dimensional_matches_agree_with_reproducible_random_oracle():
    rng = np.random.default_rng(36578)
    for _ in range(35):
        edges = np.r_[-90., np.sort(rng.uniform(-87., 87., 75)), 90.]
        actual = edges[::2] + rng.uniform(-1.e-9, 1.e-9, len(edges[::2]))
        bad = actual.copy()
        bad[len(actual)//3] += 8.e-9
        for required in (actual, bad, np.arange(-80., 81., 5.)):
            want = np.isclose(required[:, None], edges[None, :], atol=1e-9, rtol=0).any(axis=1).all()
            assert _all_edges_match(edges, required) == want


def test_long_edges_use_only_one_dimensional_comparisons(monkeypatch):
    real_isclose = np.isclose
    call_sizes = []

    def forbid_broadcast(left, right, *args, **kwargs):
        assert left.ndim == right.ndim == 1
        assert left.shape == right.shape
        call_sizes.append(left.size)
        return real_isclose(left, right, *args, **kwargs)

    monkeypatch.setattr(np, "isclose", forbid_broadcast)
    existing = np.linspace(-80., 80., 131_073)
    required = existing[::2].copy()
    required[::13] += 0.2e-9
    required[0] -= 0.6e-9
    assert _all_edges_match(existing, required)
    broken = required.copy()
    broken[len(required)//2] += (existing[1] - existing[0]) * 0.25
    assert not _all_edges_match(existing, broken)
    assert call_sizes == [len(required)] * 4
