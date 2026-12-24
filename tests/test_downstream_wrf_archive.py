"""Guard WRF archive diagnostics without requiring downloaded weather data."""
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("netCDF4")

from tools.downstream import wrf_archive as wrf


def test_fixed_probe_only_updates_joint_valid_ice_free_water():
    frame = dict(SST=np.array([288., 288., 288., 288., np.nan, 288.]),
                 LANDMASK=np.array([0, 1, 0, 0, 0, 0]), SEAICE=np.array([0, 0, 1, 0, 0, 0]))
    fixed, support = wrf.fixed_probe(frame, np.array([290., 300., 291., np.nan, 289., 289.]),
                                     np.array([np.nan, 0, 0, 0, 0, .2]))
    np.testing.assert_equal(support, [True, False, False, False, False, False])
    np.testing.assert_equal(fixed, [289., 288., 288., 288., np.nan, 288.])
    assert frame["SST"][0] == 288.


def test_collocation_does_not_use_ocean_grid_or_far_station():
    obs = (datetime(2023, 3, 31, 3), 20, 4, 35, -80)
    field = dict(XLAT=np.array([[35, 35]]), XLONG=np.array([[-80, -79.95]]),
                 LANDMASK=np.array([[0, 1]]), dx=30000., T2=np.array([[300., 292.15]]),
                 U10=np.array([[0, 3]]), V10=np.array([[0, -4]]))
    found = wrf.pair(field, obs[0], obs)
    assert found["col"] == 1 and found["wrf_C"] == 19 and found["wrf_m_s"] == 5
    assert wrf.pair(field, obs[0], (*obs[:-1], -90)) is None
    with pytest.raises(ValueError, match="grid mismatch"):
        wrf.check_grid(field, {**field, "XLAT": field["XLAT"] + 1})


def test_matching_is_bounded_and_deterministic():
    stamp = datetime(2023, 3, 31, 3)
    earlier = (stamp - timedelta(minutes=10), 0)
    later = (stamp + timedelta(minutes=10), 1)
    assert wrf.nearest_observation([later, earlier], stamp) == earlier
    assert wrf.nearest_observation([(stamp - timedelta(minutes=11), 1)], stamp) is None


def test_station_qc_is_per_variable_and_source(tmp_path):
    path = tmp_path/"hourly.psv"
    start = datetime(2000, 1, 24, 12)
    path.write_text(
        "STATION|DATE|LATITUDE|LONGITUDE|temperature|wind_speed|temperature_Quality_Code|"
        "temperature_Source_Code|wind_speed_Quality_Code|wind_speed_Source_Code\n"
        "A|2000-01-24T12:00:00|30|-80|20|4|1|335|1|335\n"
        "A|2000-01-24T12:57:00|30|-80|20|5|1|335|5|335\n"
        "A|2000-01-24T13:57:00|30|-80|20|4|1|335|5|OTHER\n"
        "A|2000-01-24T14:57:00|30|-80|20|4|s|335|1|335\n"
        "A|2000-01-24T14:58:00|30|-80|20|4|1|223|1|223\n"
        "A|2000-01-24T14:59:00|30|-80|20|4|5|223|5|223\n"
        "A|2000-01-24T15:57:00|30|-80|20|4||335||335\n", encoding="utf8")
    data = wrf.observations(path, "A", start, start + timedelta(hours=6))
    assert len(data["passed"]) == 1 and data["passed"][0][2] == 5
    assert len(data["blank"]) == 1
    assert len(data["additional_good"]) == 1
    with pytest.raises(ValueError, match="station/file mismatch"):
        wrf.observations(path, "B", start, start + timedelta(hours=6))


def test_missing_pairs_are_not_zero_error():
    row = wrf.summarize("W", "blank", [], 48)
    assert row["rmse_C"] is None and row["rmse_m_s"] is None and row["unpaired"] == 48
