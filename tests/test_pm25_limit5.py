import numpy as np
import pandas as pd
import pytest

from tools.downstream import pm25_limit5 as audit


def test_bound_does_not_use_confirmation_or_future():
    data = pd.DataFrame(dict(grid_time=pd.date_range("2020-01-01",periods=250),
                             background=4., observed=2., idw=np.tile([1., 5.],125)))
    data.attrs["pollutant"] = "PM25"
    out, limit = audit.cap(data)
    assert limit == pytest.approx(.4)
    np.testing.assert_allclose(out.idw, np.tile([3.6,4.4],125))
    data.loc[60:,"observed"] = np.nan
    again, limit2 = audit.cap(data)
    assert limit2 == limit
    np.testing.assert_array_equal(out.idw, again.idw)
    data.loc[:59,"observed"] = 4.
    np.testing.assert_array_equal(audit.cap(data)[0].idw, data.background)
    with pytest.raises(ValueError, match="ordering"):
        audit.cap(data.iloc[::-1])


def test_frozen_release_and_recomputed_statistics():
    sites = pd.read_csv(audit.OUT/"sites.csv")
    summary = audit.summary(sites)
    archived = pd.read_csv(audit.OUT/"summary.csv",keep_default_na=False,dtype={"delivered":str})
    pd.testing.assert_frame_equal(summary, archived, check_dtype=False)
    assert summary.query("method == 'single'").days.sum() == 5700
    with pytest.raises(ValueError, match="Mismatched"):
        audit.summary(sites.iloc[:-1])
    sites.loc[0, "default_rule_rmse"] += 1
    with pytest.raises(ValueError, match="Delivery inconsistency"):
        audit.summary(sites)
