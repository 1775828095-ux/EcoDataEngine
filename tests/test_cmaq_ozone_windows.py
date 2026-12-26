"""Verify roles, hourly boundaries and recovery of real 2018 AQS availability."""
import json

import pandas as pd
import pytest

from tools.downstream import cmaq_ozone_windows as cw


def test_held_hours_and_cross_model_site_isolation():
    observed = pd.read_csv(cw.HERE / "aqs_hours.csv")
    receipt = json.loads((cw.HERE / "aqs.json").read_bytes())
    assert cw.summarize(observed) == receipt["coverage"]
    assert receipt["coverage"]["holdout_hours"] == 798
    assert receipt["coverage"]["complete_station_days"] == 17
    assert receipt["coverage"]["all_four_complete"] == 0
    tx19 = pd.read_csv(cw.HERE.parent / "tx19/coverage.csv")
    assert set(tx19.site) == set(observed[observed.role == "holdout"].site)
    assert not observed.loc[observed.role != "development", "initial_available"].any()


def test_utc_start_half_open_and_no_holdout_initialization():
    rows = []
    for site, role in (("ref", "holdout"), ("first", "development")):
        for h in (-1, 0, 23, 24):
            ts = cw.WINDOWS[0]+pd.Timedelta(hours=h)
            rows.append([site, role, 30., -98., "NAD83", ts, ts + pd.Timedelta(hours=1)])
    data = pd.DataFrame(rows, columns=["site", "role", "latitude", "longitude", "datum", "start_utc", "end_utc"])
    actual = cw.coverage(data)
    assert actual.hours.sum() == 4
    assert actual.loc[actual.initial_available, "site"].tolist() == ["first"]
    with pytest.raises(ValueError):
        cw.coverage(pd.concat([data, data.iloc[:1]]))
    actual.loc[actual.role == "holdout", "initial_available"] = True
    with pytest.raises(ValueError):
        cw.summarize(actual)


def test_shared_reader_keeps_original_camx_year_and_qc():
    row = dict(zip(cw.aqs.COLUMNS, ["48", "001", "0001", "44201", "1", "30", "-98", "NAD83",
                                    "2018-04-15", "04:00", "0.040", "Parts per million", "", "FEM"], strict=True))
    raw = pd.DataFrame([row, {**row, "Date GMT": "2019-07-15"},
                        {**row, "Time GMT": "05:00", "Qualifier": "Q"}])
    assert cw.aqs.clean(raw).start_utc.dt.year.tolist() == [2019]
    assert cw.aqs.clean(raw, year=2018).o3_ppb.tolist() == [40.]
