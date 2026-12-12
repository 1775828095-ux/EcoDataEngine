"""A real native whole unknown day is not spatially interpolable."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch042_bounded_spatial_cubic_real_days import grid as controlled_daily_grid
from test_batch032_raster_nearest_daily_station import V, TAKE, node, run

A = "raster_task.spatial.bilinear"
B = "reconstruction.daily_linear"


def grid():
    raw, context = controlled_daily_grid()
    raw[V].attrs["data_kind"] = "continuous"
    return raw, context


def steps():
    return node("a", A, "source:0"), node("site", TAKE, "a", series_kind="daily_precipitation"), node("b", B, "site")


def test_bilinear_only_uses_complete_native_planes_to_feed_new_point_fill():
    raw, context = grid()
    a, site, b = steps()
    before = run(context, a)
    assert before[V].isel(time=2).isnull().all().item()
    np.testing.assert_array_equal(before.time_bounds, raw.time_bounds)
    assert before[V].attrs["source_role"] == "model_estimate"
    assert "bilinear" in before[V].attrs["spatial_support_basis"]
    actual = run(context, a, site, b)
    assert (actual[V+"__recovered"].values.ravel() == [0, 0, 1, 0, 0]).all()
    updated = raw.copy(deep=True)
    original_nearest = int(np.argmin(abs(raw.lat.values-34.41))), int(np.argmin(abs(raw.lon.values+119.88)))
    updated[V].values[1] += .8
    updated[V].values[1, *original_nearest] -= .8
    change = replace(context, sources=(EcoDataBundle(updated),))
    new = run(change, a, site, b)
    assert abs((new[V]-actual[V]).isel(time=2).item()) > .04
    raw_site = dict(site, parents=["source:0"])
    assert np.isclose(run(context, raw_site, b)[V].isel(time=2).item(),
                      run(change, raw_site, b)[V].isel(time=2).item())
    with xr.open_dataset(BytesIO(actual.to_netcdf())) as back:
        np.testing.assert_array_equal(back[V], actual[V])
        np.testing.assert_array_equal(back.time_bounds, raw.time_bounds)


@pytest.mark.parametrize("fault,error", [
    ("partial", "not partially"), ("two-days", "one actual bounded interior date"),
    ("clock", "Time bounds"), ("measured", "independent station geometry"),
    ("outside", "actual in-domain"), ("same", "same raster geometry"),
    ("no-survey", "single labelled raster time"), ("estimated", "original WGS84 model rainfall"),
    ("kind", "continuous spatial center estimates"),
])
def test_bilinear_refuses_any_scope_other_than_identified_original_rain(fault, error):
    raw, context = grid()
    a, site, b = steps()
    if fault == "partial":
        raw[V].values[1, 1, 1] = np.nan
    elif fault == "two-days":
        raw[V].values[3] = np.nan
    elif fault == "clock":
        raw.time_bounds.values[2, 1] -= np.timedelta64(1,"h")
    elif fault == "measured":
        raw.attrs["source_role"] = "measured"
    elif fault == "outside":
        context = replace(context, target_lat=(33., *context.target_lat))
    elif fault == "same":
        context = replace(context, target_lat=tuple(raw.lat.values), target_lon=tuple(raw.lon.values))
    elif fault == "no-survey":
        context = replace(context, parameters={})
    elif fault == "kind":
        raw[V].attrs["data_kind"] = "categorical"
    else:
        raw.attrs["bias_adjustment_applied"] = True
    with pytest.raises(DAGError, match=error):
        run(replace(context, sources=(EcoDataBundle(raw),)), a, site, b)
