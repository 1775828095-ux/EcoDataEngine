"""Protocol checks only. Fixtures do not count as native runs or Texas observations."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def load_ozone():
    path = Path(__file__).resolve().parents[1] / "tools/downstream/camx_ozone.py"
    spec = importlib.util.spec_from_file_location("camx_ozone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oz = load_ozone()


def aqs(**changes):
    return {"State Code": "48", "County Code": "001", "Site Num": "0001",
            "Parameter Code": "44201", "POC": "1", "Latitude": "30",
            "Longitude": "-95", "Datum": "NAD83", "Date GMT": "2019-05-04", "Time GMT": "05:00",
            "Sample Measurement": "0.055", "Units of Measure": "Parts per million",
            "Qualifier": "", "Method Type": "FEM", **changes}


def test_camx_hour_is_not_instantaneous_and_duplicate_poc_is_not_counted():
    out = oz.clean(pd.DataFrame([aqs(), aqs(POC="2"), aqs(Qualifier="X"),
                                 aqs(**{"Time GMT": "06:00"}), aqs(**{"Time GMT": "06:00"}),
                                 aqs(**{"Site Num": "0002", "Longitude": "-95.00"}),
                                 aqs(**{"Time GMT": "07:00", "Units of Measure": "ppb"})]))
    assert len(out) == 2
    assert out.role.nunique() == 1
    assert out.o3_ppb.tolist() == [55, 55]
    assert out.start_utc.eq(pd.Timestamp("2019-05-04T05:00Z")).all()
    assert out.end_utc.eq(pd.Timestamp("2019-05-04T06:00Z")).all()


def test_camx_windows_use_only_prior_complete_development_days():
    development = pd.DataFrame(
        [(site, t + pd.Timedelta(hours=h), 75, "development")
         for site in range(8) for h in range(24)
         for t in [pd.Timestamp(f"2019-{month:02}-03T06:00Z") for month in oz.MONTHS]],
        columns=["site", "start_utc", "o3_ppb", "role"])
    assert [t.day for t in oz.windows(development)] == [4, 4, 4]
    with pytest.raises(ValueError, match="development sites only"):
        oz.windows(development.assign(role="holdout"))
    with pytest.raises(ValueError, match="No supported"):
        oz.windows(development.iloc[1:])


def test_camx_unmatched_hours_or_spatial_shifts_block_comparison():
    hours = pd.date_range("2019-05-04T06:00Z", periods=24, freq="h")
    obs = pd.DataFrame({"site": "TX-001-0001", "latitude": 30., "longitude": -95.,
                        "datum": "NAD83", "role": "holdout", "start_utc": hours,
                        "end_utc": hours + pd.Timedelta(hours=1), "o3_ppb": range(24)})
    sim = pd.concat([obs.drop(columns="role").assign(method=m, o3_ppb=obs.o3_ppb + i)
                     for i, m in enumerate(["original", "fixed", "approved", "all_corrected"])],
                    ignore_index=True)
    joined, metrics = oz.pairs(obs, sim)
    assert len(joined) == 24
    row = metrics.set_index("method").loc["approved"]
    assert row.rmse_ppb == row.peak_mae_ppb == 2
    with pytest.raises(ValueError, match="missing"):
        oz.pairs(obs, sim.iloc[1:])
    with pytest.raises(ValueError, match="missing"):
        oz.pairs(obs, sim.assign(latitude=29.))
    with pytest.raises(ValueError, match="Ambiguous"):
        oz.pairs(obs, pd.concat([sim, sim.iloc[:1]]))
    with pytest.raises(ValueError, match="hourly means"):
        oz.pairs(obs, sim.assign(end_utc=sim.start_utc))
    with pytest.raises(ValueError, match="explicit time zones"):
        oz.pairs(obs, sim.assign(start_utc=sim.start_utc.dt.tz_localize(None)))
    with pytest.raises(ValueError, match="held-out"):
        oz.pairs(obs.assign(role="development"), sim)
