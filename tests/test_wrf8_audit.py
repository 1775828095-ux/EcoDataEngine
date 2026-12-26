"""Validate the WRF evidence without downloading weather or native archives."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from tools.downstream import wrf8_audit as w


def read(name):
    return pd.read_csv(w.DOC / f"{name}.csv", dtype={"cycle": str})


def test_wrf8_provenance_and_actual_response():
    checks = read("verified")
    assert checks.groupby("cycle").arm.nunique().eq(4).all()
    dates = sorted(checks.cycle.unique())
    assert dates == list(w.roster()) and len(checks) == 120
    assert min(np.diff([datetime.strptime(day, "%Y%m%d").toordinal() for day in dates])) == 7
    assert not checks.raw_sst.any()
    assert checks.lag_days.eq(16).all()
    assert checks.transfer_max_K.eq(0).all()
    cols = [f"{k}_{h}h" for k in ("SST", "T2", "U10", "V10") for h in (0, 3)]
    assert checks[checks.arm.isin(["single", "platform"])][cols].eq(0).all().all()
    changed = checks[checks.arm.isin(["trial", "fixed"])]
    assert changed[["SST_0h", "SST_3h", "T2_3h", "U10_3h", "V10_3h"]].gt(0).all().all()
    assert (changed.SST_0h <= changed.support).all()
    assert changed.SST_0h.equals(changed.SST_3h)


def test_wrf8_same_site_qc_and_lead():
    cycles = read("cycles")
    assert len(cycles) == 840
    station, buoys = w.historic_pairs()
    station["panel"] = station.station.map({s: p for p, group in w.PANELS.items() for s in group})
    assert station.panel.notna().all()
    for lead, data in ((0, read("initial")), (3, station)):
        ref = cycles[(cycles.lead == lead) & (cycles.panel != "buoy")]
        ref = ref.set_index(["cycle", "panel", "arm"]).sort_index()
        assert data.distance_km.max() <= 24
        assert data.offset_minutes.abs().max() <= 10
        stamp = pd.to_datetime(data.cycle, format="%Y%m%d") + pd.Timedelta(hours=lead)
        assert pd.to_datetime(data.wrf_utc).equals(stamp)
        assert not data.duplicated(["station", "arm", "cycle"]).any()
        paired = data.groupby(["cycle", "station"])
        assert paired.arm.nunique().eq(4).all()
        for key in ("obs_utc", "obs_C", "obs_m_s", "row", "col"):
            assert paired[key].nunique().eq(1).all()
        keys = [data.cycle, data.panel, data.arm]
        for unit in ("C", "m_s"):
            err = (data["wrf_" + unit] - data["obs_" + unit]) ** 2
            assert err.groupby(keys).size().equals(ref.paired)
            assert np.sqrt(err.groupby(keys).mean()).round(5).equals(ref["rmse_" + unit])
    for arm in w.ARMS:
        values = cycles[(cycles.arm == arm) & (cycles.panel == "buoy")].set_index("cycle").sort_index()
        err = (buoys[arm + "_K"] - buoys.observed_K) ** 2
        assert np.sqrt(err.groupby(buoys.cycle).mean()).round(5).equals(values.rmse_K)


def test_wrf8_predeclared_legs_and_fail_closed():
    m = read("cycles")
    pd.testing.assert_frame_equal(w.compare(m), read("comparisons"), atol=5.1e-8, rtol=0)
    with pytest.raises(ValueError, match="Incomplete weather cohort"):
        w.compare(m.iloc[1:])
    history = pd.read_csv(w.FOLLOW / "wrf3/changes.csv", dtype={"cycle": str})
    history = history[history.role == "new_weather_process"]
    for panel, prefix in (("primary", "primary"), ("transfer", "extra"), ("buoy", "sst")):
        data = m[(m.panel == panel) & (m.lead == (0 if panel == "buoy" else 3))]
        for unit in (("K",) if panel == "buoy" else ("C", "m_s")):
            scores = data.pivot(index="cycle", columns="arm", values="rmse_" + unit)
            for row in history.itertuples():
                assert round(scores.loc[row.cycle, row.arm] - scores.loc[row.cycle, row.reference], 5) == getattr(
                    row, prefix + "_" + unit
                )
