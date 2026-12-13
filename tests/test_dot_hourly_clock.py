"""Hourly backup retains the original station clock contract alongside the new half-hour route."""
import numpy as np
import pytest

from ecodata.algorithms.hourly_disjoint_backup import _checked_clock
from ecodata.core.exceptions import SchemaError
from test_remediation50_cycle007_series import T, graph, hourfixture, run


@pytest.mark.parametrize("declaration", ["field_mean", "dataset_interval_mean"])
def test_original_hourly_archive_aliases_reach_real_backup(declaration):
    context, _, history, a, b = hourfixture("07-085", False)
    expected = run(context, graph(a, b)).data.dataset
    if declaration == "field_mean":
        history[T].attrs["temporal_semantics"] = "mean"
    else:
        history.attrs["temporal_semantics"] = history[T].attrs.pop("temporal_semantics")
    acquired = run(context, graph(a, b)).data.dataset
    assert int(acquired.prior_hour_backup_mask.sum()) > 0
    np.testing.assert_array_equal(acquired[T], expected[T])
    np.testing.assert_array_equal(acquired.time_bounds, expected.time_bounds)


@pytest.mark.parametrize("issue", ["protected", "held_row", "not_mean", "missing", "duration", "end_label"])
def test_hourly_archive_cannot_bypass_role_or_interval_requirements(issue):
    _, _, history, _, _ = hourfixture("07-085", False)
    history.attrs["temporal_semantics"] = history[T].attrs.pop("temporal_semantics")
    if issue == "protected":
        history[T].attrs["protected"] = True
    elif issue == "held_row":
        history["split"] = ("time", np.where(np.arange(history.sizes["time"]) == 2, "holdout", "train"))
    elif issue == "not_mean":
        history[T].attrs["temporal_semantics"] = "instantaneous"
    elif issue == "missing":
        del history.attrs["temporal_semantics"]
    elif issue == "duration":
        history.time_bounds.values[3, 1] += np.timedelta64(1, "m")
    else:
        history.time_bounds.values[:] -= np.timedelta64(1, "h")
    with pytest.raises((ValueError, SchemaError), match="held data|mean intervals|Hourly data|Time bounds"):
        _checked_clock(history, T, measured=True)
