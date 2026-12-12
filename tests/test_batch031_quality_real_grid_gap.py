"""Physical one-epoch linear/cubic recovery and separate QA development measurements."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch029_qa_native_nearest_snapshot import fixture, missing, run, A, B, EPOCH


def setup(method):
    c = fixture()
    raw = missing(c)
    raw.attrs["source_role"] = "model_estimate"
    clock = EPOCH.tz_localize(None).to_datetime64()
    a = dict(A, algorithm=f"reconstruction.grid_gap_{method}")
    return c,raw,clock,a


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_verified_real_instant_interpolation_affects_actual_qa(method):
    c,raw,t,a = setup(method)
    base = replace(c, sources=(EcoDataBundle(raw),c.sources[1]))
    fixed = run(base,a)
    original = raw.pm25.values
    visible = np.isfinite(original)
    np.testing.assert_array_equal(fixed.pm25.values[visible], original[visible])
    assert np.isfinite(fixed.pm25).all()
    out = run(base,a,B)
    changed = raw.copy(deep=True)
    changed.pm25.values[0,[4,5,5,6],[5,4,6,5]] += .76
    moved_a = run(replace(base,sources=(EcoDataBundle(changed),base.sources[1])),a,B)
    assert abs(run(replace(base,sources=(EcoDataBundle(changed),base.sources[1])),a).pm25.values[0,5,5]
               - fixed.pm25.values[0,5,5]) > .1
    changed_measured = c.observations.copy(deep=True)
    changed_measured.loc[changed_measured.split.eq("train").idxmax(),"value"] += .74
    moved_b = run(replace(base,observations=changed_measured),a,B)
    assert float(abs(out.pm25-moved_a.pm25).max()) > .1
    assert float(abs(out.pm25-moved_b.pm25).max()) > .07
    assert out.time.ndim == 0 and out.time.values == t
    file,_ = artifact(out,f"qa-{method}-actual-utc.nc","pm25")
    with xr.open_dataset(BytesIO(file[1])) as product:
        np.testing.assert_array_equal(product.pm25,out.pm25)
        assert product.time.values == t


@pytest.mark.parametrize("method", ["linear", "cubic"])
@pytest.mark.parametrize("bad, reason", [
    ("edge", "actual interior repaired instantaneous UTC"),
    ("complete", "actual interior repaired instantaneous UTC"),
    ("interval", "actual interior repaired instantaneous UTC"),
    ("areal", "actual interior repaired instantaneous UTC"),
    ("clock", "actual interior repaired instantaneous UTC"),
    ("observation", "timestamp"),
    ("same-measured-id", "distinct model IDs"),
    ("not-modeled", "actual interior repaired instantaneous UTC"),
])
def test_actual_qa_recovery_does_not_invent_time_scope_or_lineage(method,bad,reason):
    c,raw,t,a = setup(method)
    if bad == "edge":
        raw.pm25.values[0,0,0] = np.nan
    elif bad == "complete":
        raw.pm25.values[0,5,5] = 14.
    elif bad == "interval":
        raw["time_bnds"] = (("time","bnds"),[[t,t + np.timedelta64(1,"h")]])
        raw.time.attrs["bounds"] = "time_bnds"
        raw.pm25.attrs["temporal_semantics"] = "interval_mean"
    elif bad == "areal":
        raw.pm25.attrs["spatial_semantics"] = "cell_mean"
    elif bad == "clock":
        raw.time.attrs["timezone"] = "unverified local"
    elif bad == "observation":
        moved = c.observations.assign(time=c.observations.time + pd.Timedelta(minutes=19))
        c = replace(c,observations=moved)
    elif bad == "same-measured-id":
        raw.attrs["source_id"] = c.observations.attrs["source_id"]
    elif bad == "not-modeled":
        raw.attrs["source_role"] = "measured"
    with pytest.raises(ValueError,match=reason):
        run(replace(c,sources=(EcoDataBundle(raw),c.sources[1])),a,B)
