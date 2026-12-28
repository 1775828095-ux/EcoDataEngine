"""USGS observations are never paired to a reach by minimizing forecast error."""
from datetime import date
from io import BytesIO
from zipfile import ZipFile

import pytest

from tools.downstream.usgs_discharge import daily_url, normalize
from tools.downstream.usgs_reach import match_channel

START, END = date(2019, 1, 1), date(2019, 1, 6)
SITE = "05502300"
XY = [-92.2, 39.8]


def synthetic():
    location = {
        "id": "USGS-" + SITE, "geometry": {"coordinates": XY},
        "properties": dict(agency_code="USGS", monitoring_location_number=SITE,
                           monitoring_location_name="Test gauge", site_type_code="ST",
                           hydrologic_unit_code="071100050302", drainage_area=365,
                           time_zone_abbreviation="CST"),
    }
    data = dict(links=[dict(rel="self", href=daily_url(SITE, START, END))],
                features=[], numberReturned=5)
    for day, value, flag, status in [(1, "1", None, "Approved"), (2, "2", ["ESTIMATED"], "Approved"),
                                     (3, None, None, "Approved"), (4, "3", None, "Provisional"),
                                     (5, "0", None, "Approved")]:
        entry = dict(monitoring_location_id="USGS-" + SITE, parameter_code="00060",
                     statistic_id="00003", unit_of_measure="ft^3/s", time=f"2019-01-0{day}",
                     time_series_id="flow", approval_status=status, qualifier=flag, value=value)
        data["features"].append(dict(properties=entry, geometry=location["geometry"]))
    return data, location


def test_usgs_holds_out_local_days_no_gap_filling():
    rows, result = normalize(*synthetic(), SITE, START, END)
    assert [r["eligible"] for r in rows] == [1, 0, 0, 0, 1]
    assert rows[0]["flow_m3s"] == pytest.approx(0.028316846592)
    assert rows[1]["qualifier"] == "ESTIMATED"
    assert rows[2]["flow_m3s"] == ""
    assert result["eligible_days"] == 2 and result["absent_days"] == 1
    assert rows[-1]["date"] == "2019-01-05" and rows[-1]["flow_m3s"] == 0


@pytest.mark.parametrize("key,value", [
    ("monitoring_location_id", "USGS-05502301"), ("time", "2019-01-02"),
    ("unit_of_measure", "m3/s"), ("parameter_code", "00065"),
    ("statistic_id", "00001"), ("time_series_id", "other"),
])
def test_usgs_rejects_changed_contract_and_duplicate_local_day(key, value):
    data, location = synthetic()
    data["features"][0]["properties"][key] = value
    with pytest.raises(ValueError):
        normalize(data, location, SITE, START, END)


def test_usgs_refuses_partial_pages_or_changed_window():
    data, location = synthetic()
    with pytest.raises(ValueError, match="window"):
        normalize(data, location, SITE, START, date(2020, 1, 1))
    data["links"].append(dict(rel="next", href="another page"))
    with pytest.raises(ValueError, match="Incomplete"):
        normalize(data, location, SITE, START, END)


def project(duplicate=False, external=False):
    archive = ZipFile(BytesIO(), "w")
    key = "433 m_5_433 5640944 lcha 071100050111 5 m 170 93746 93746 out\n"
    prefix = "in" if external else "ps"
    source = prefix + "_071100050111"
    archive.writestr("cha.key", "meta\ncolumns\n" + key * (2 if duplicate else 1))
    archive.writestr("chandeg.con", "meta\ncolumns\n433 m_5_433 1 93746 0 0 0 433 071100050111")
    archive.writestr("recall.con", f"meta\ncolumns\n1 {source} 1 0 0 0 0 1")
    archive.writestr("recall.rec", f"meta\ncolumns\n1 {source} 3 071100050111_ps.dat")
    return archive


def test_reach_binding_preserves_spatial_uncertainty_and_rejects_ambiguity():
    _, meta = normalize(*synthetic(), SITE, START, END)
    point = dict(properties=dict(source="nwissite", identifier="USGS-" + SITE,
                                 comid=5640944, reachcode="07110005000091"),
                 geometry=dict(coordinates=XY))
    line = dict(properties=dict(source="comid", comid=5640944),
                geometry=dict(type="LineString", coordinates=[[-92.3, 39.8], [-92.1, 39.8]]))
    with project() as archive:
        out = match_channel(archive, meta, point, line)
        assert out["channel"] == 433 and out["huc12_differs"]
        assert out["gauge_to_flowline_m"] == pytest.approx(0, abs=1e-6)
    with project(duplicate=True) as archive, pytest.raises(ValueError, match="uniquely"):
        match_channel(archive, meta, point, line)
    with project(external=True) as archive, pytest.raises(ValueError, match="upstream"):
        match_channel(archive, meta, point, line)
