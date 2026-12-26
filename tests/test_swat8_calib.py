"""No network or local native archives needed to verify exported audit constraints."""
from pathlib import Path
import json

import pytest
from tools.downstream import swat8_calib as audit


def test_archived_overlap_status():
    folder = audit.ROOT / "followup/swat8calib"
    inventory = audit.table(folder/"projects.csv","huc")
    stations = audit.table(folder/"stations.csv","huc")
    replay = audit.table(audit.ROOT/"followup/swat8review/inputs.csv","huc")
    assert len(inventory)==132 and set(stations)==set(replay)
    assert all((s["start"],s["end"])==("2000","2018") for s in inventory.values())
    assert {h for h,r in inventory.items() if r["combo"]=="False"} == {"10300200"}
    assert len(stations)==30 and sum(not s["archived"] for s in stations.values())==5
    assert sum(s["archived"].startswith("fish_") for s in stations.values())==2
    for h,r in stations.items():
        for field in ("site","channel","comid","calibration_sha256"):
            assert r[field]==replay[h][field]
        assert r["calibration_sha256"]==inventory[h]["calibration_sha256"]
        assert r["station_used_for_calibration"]=="unknown"
        assert r["finite_days"]==r["approved"]=="7"
        assert int(r["approved_without_qualifier"])>0


def test_station_number_with_leading_zero_and_missing_probe(tmp_path):
    common = dict(monitoring_location_id="USGS-053813595",parameter_code="00060",statistic_id="00003")
    metadata = dict(id="X",properties=dict(**common,computation_period_identifier="Daily",
                                            begin="2001-01-01",end="2020-12-31"))
    (tmp_path/"metadata.json").write_text(json.dumps(dict(features=[metadata])))
    values = [dict(properties=dict(**common,time=d,time_series_id="X",value="1.0",
                                   approval_status="Approved",qualifier=[],unit_of_measure="ft^3/s"))
              for d in audit.DAYS]
    target=tmp_path/"daily2018.json"
    target.write_text(json.dumps(dict(features=values)))
    assert len(audit.observations(tmp_path,["053813595"])["053813595"])==7
    target.write_text(json.dumps(dict(features=values[1:])))
    with pytest.raises(ValueError,match="Incomplete"):
        audit.observations(tmp_path,["053813595"])
