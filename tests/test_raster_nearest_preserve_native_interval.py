"""Nearest raster time matching does not translate a native interval in time."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from ecodata.algorithms.dag import DAGError
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import VAR, ctx, hour, pipe

NEAREST = "temporal.raster_nearest"
PCHIP = "raster_task.pchip"


def go(d, *dates, prefix=False):
    context = replace(ctx(d), parameters={"raster_target_times":[str(date) for date in dates]})
    a = dict(id="a",algorithm=NEAREST,parents=["source:0"],parameters={})
    b = dict(id="b",algorithm=PCHIP,parents=["a"],parameters={})
    graph = dict(nodes=[a] if prefix else [a,b], output="a" if prefix else "b")
    result = pipe().run_graph(context,graph,auto_bridge=False,allow_method_replanning=False)
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
    return result


def expected(d, idx):
    c = ctx(d)
    src = d[VAR].values[idx]
    return PchipInterpolator(d.lon,PchipInterpolator(d.lat,src,axis=0)(c.target_lat),axis=1)(c.target_lon)


def test_actual_existing_verified_interval_values_and_bounds_make_pchip():
    d = hour()
    exact = d.time.values[2]
    prefix = go(d,exact,prefix=True)
    raw = prefix.data.dataset
    np.testing.assert_array_equal(raw[VAR],d[VAR].values[2:3])
    np.testing.assert_array_equal(raw.time_bounds,d.time_bounds.values[2:3])
    a = prefix.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]
    assert a["preserved_original_intervals"] and not a["temporal_interpolation_executed"]
    p = go(d,exact).data.dataset
    np.testing.assert_allclose(p[VAR],expected(d,2),rtol=0,atol=1e-10)
    assert p.time.values == exact and p.time.attrs["bounds"] == "time_bounds"
    np.testing.assert_array_equal(p.time_bounds,d.time_bounds.values[2])
    (_,blob),_ = artifact(p,"native-interval-and-different-spatial-target.nc",VAR)
    with xr.open_dataset(BytesIO(blob)) as ds:
        np.testing.assert_array_equal(ds.time_bounds,p.time_bounds)
        np.testing.assert_array_equal(ds[VAR],p[VAR])
        assert ds.time.attrs["bounds"] == "time_bounds"


def test_true_interior_instant_keeps_verified_clock_without_interval_invention():
    d = hour().drop_vars("time_bounds")
    d.attrs.pop("time_basis")
    d.time.attrs.pop("bounds")
    d[VAR].attrs["temporal_semantics"] = "instantaneous"
    # UTC is verified only in the original time coordinate, not the dataset.
    when = d.time.values[2] - np.timedelta64(11,"m")
    p = go(d,when).data.dataset
    np.testing.assert_allclose(p[VAR],expected(d,2),rtol=0,atol=1e-10)
    assert p.time.values == when and p.time.attrs["timezone"] == "UTC"
    assert "time_bounds" not in p and "bounds" not in p.time.attrs
    alt = d.copy(deep=True); alt[VAR].values[2] +=1.17; alt[VAR].values[1] +=6.
    changed = go(alt,when).data.dataset
    np.testing.assert_allclose(changed[VAR]-p[VAR],1.17,rtol=0,atol=1e-10)


@pytest.mark.parametrize("case,pattern",[
    ("shifted_label","cannot move an interval"),("missing_cell","cannot replace missing cells"),
    ("absent_bounds","actual declared UTC bounds"),("wrong_bounds","bounds must enclose"),
])
def test_actual_interval_can_never_be_replaced_by_another_time(case, pattern):
    d = hour()
    label=d.time.values[2]
    if case == "shifted_label":
        label += np.timedelta64(11,"m")
    elif case == "missing_cell":
        d[VAR].values[2,2,2] = np.nan
    elif case == "absent_bounds":
        d=d.drop_vars("time_bounds")
    elif case == "wrong_bounds":
        d["time_bounds"] = d.time_bounds+np.timedelta64(1,"h")
    with pytest.raises(DAGError,match=pattern):
        go(d,label)
