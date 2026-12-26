"""NOAA receiver windows and ARL range-read regression checks."""
import csv
from datetime import datetime, timedelta
import os
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import captex_inputs as inputs, captex_surface as surface

FOLDER = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
HEAD = b"DATEM\nyear mn dy shr dur lat lon pmch stn\n"
ROW = b"1983 10 29 0600 0600 40.78 -74.67 0.0 703\n"


def test_receiver_zeros_are_data_and_duplicates_not_independent():
    records, duplicates = inputs.receivers(HEAD+ROW+ROW+ROW.replace(b"0600 0600", b"1200 0300"))
    assert list(records.values()) == [0., 0.] and duplicates == 1
    assert ("703", datetime(1983,10,29,6), 6) in records
    with pytest.raises(ValueError, match="Conflicting"):
        inputs.receivers(HEAD+ROW+ROW.replace(b"0.0 ", b"6.0 "))
    with pytest.raises(ValueError, match="Moved"):
        inputs.receivers(HEAD+ROW+ROW.replace(b"40.78", b"40.88"))


@pytest.mark.parametrize("bad", [b"", HEAD, HEAD+ROW.replace(b"0600 0600", b"0600 0500"),
                                 HEAD+ROW.replace(b"0.0 ", b"nan "), HEAD+ROW.replace(b"0.0 ", b"-1 ")])
def test_receiver_invalid_window_or_concentration(bad):
    with pytest.raises(ValueError):
        inputs.receivers(bad)


def test_surface_differential_decoding_and_corruptions():
    label = b"83 91817 0 099PRSS"
    header = label + b"   7 0.2519685E+00 0.1000000E+04"
    raw = bytearray([127])*(surface.NX*surface.NY)
    raw[1:3] = bytes([130,126])
    raw[surface.NX] = 129
    raw[2*surface.NX] = 126
    expected = 1 + (sum(raw)-1)%255
    result = surface.decode(header+raw, label, expected)
    np.testing.assert_array_equal(result[:3,:3], [[1000,1003,1002],[1002]*3,[1001]*3])
    with pytest.raises(ValueError, match="checksum"):
        surface.decode(header+raw, label, expected + 1)
    with pytest.raises(ValueError, match="Wrong ARL"):
        surface.decode(header+raw, label[:-4]+b"U10M", expected)
    with pytest.raises(ValueError, match="Wrong ARL"):
        surface.decode(header+raw[:-1], label, expected)
    with pytest.raises(ValueError, match="Incomplete"):
        surface.unpack(header+raw, b"")


def test_receiver_inventory():
    with (FOLDER / "captex.csv").open(encoding="utf8") as f:
        ledger = list(csv.DictReader(f))
    assert [int(r["release"]) for r in ledger] == list(inputs.RELEASES)
    assert sum(int(r["duplicates"]) for r in ledger) == 21
    assert sum(int(r["observations"]) for r in ledger) == 2133
    assert sum(int(r["met_hours"]) for r in ledger) == 493
    for row in ledger:
        assert int(row["bracketed"]) == int(row["windows_3h"]) + int(row["windows_6h"])
        assert row["unbracketed"] == "0" and row["status"] == "INDEX_ONLY"
        assert int(row["met_bytes"]) == int(row["met_hours"])*625*surface.RECORD
        start = datetime.fromisoformat(row["met_first_utc"])
        last = datetime.fromisoformat(row["met_last_utc"])
        assert last-start == timedelta(hours=int(row["met_hours"])-1)
        if "CAPTEX_LOCAL" in os.environ:
            from unittest.mock import Mock
            client = Mock()
            client.get.side_effect = AssertionError("Expected complete local snapshot")
            regenerated = inputs.obtain(Path(os.environ["CAPTEX_LOCAL"]), int(row["release"]), client)
            assert row == {k: str(v) for k,v in regenerated.items()}

def test_surface_hourly_evidence(monkeypatch):
    import requests

    def offline(*args, **kwargs):
        raise AssertionError("Local replay must not fetch a missing hour")

    monkeypatch.setattr(requests.Session,"get",offline)
    with (FOLDER/"captex.csv").open(encoding="utf8") as stream:
        inventory = list(csv.DictReader(stream))
    with (FOLDER/"captex_surface.csv").open(encoding="utf8") as stream:
        hourly = list(csv.DictReader(stream))
    assert len(hourly)==493
    assert len({(row["release"],row["time_utc"]) for row in hourly})==493
    for source in inventory:
        rows = [r for r in hourly if r["release"]==source["release"]]
        start = datetime.fromisoformat(source["met_first_utc"])
        assert len(rows)==int(source["met_hours"])
        for i, row in enumerate(rows):
            assert datetime.fromisoformat(row["time_utc"])==start+timedelta(hours=i)
            assert len(bytes.fromhex(row["sha256"]))==32
            for key in surface.KEYS:
                low,high=float(row[key+"_min"]),float(row[key+"_max"])
                assert np.isfinite([low,high]).all() and low<high
        if "CAPTEX_LOCAL" in os.environ:
            repeated=surface.audit(Path(os.environ["CAPTEX_LOCAL"]), int(source["release"]))
            assert rows==[{k:str(v) for k,v in r.items()} for r in repeated]


def test_upper_sample_cannot_be_claimed_as_calmet():
    from tools.downstream import captex_sample
    from unittest.mock import Mock
    with (FOLDER/"captex_sample.csv").open(encoding="utf8") as stream:
        sample=list(csv.DictReader(stream))
    assert [int(r["release"]) for r in sample]==list(inputs.RELEASES)
    for row in sample:
        n=int(row["release"])
        assert row["status"]=="BLOCKED_UNVERIFIED_UPPER_WIND_CONVERSION"
        assert row["fields"]=="36"
        assert float(row["UWND_max"])>1000 and float(row["VWND_max"])>1000
        first=datetime.strptime("1983"+inputs.RELEASES[n][0],"%Y%m%d%H%M")
        assert row["hour_utc"]==first.replace(minute=0).isoformat()+"Z"
        if "CAPTEX_LOCAL" in os.environ:
            folder=Path(os.environ["CAPTEX_LOCAL"])
            client=Mock()
            client.get.side_effect=AssertionError("Missing local sample")
            repeated=captex_sample.audit(folder,n,client)
            assert row=={k:str(v) for k,v in repeated.items()}
            blob=(folder/f"sample{n}.dat").read_bytes()
            with pytest.raises(ValueError,match="surface cross-check"):
                captex_sample.sample(blob,blob[:inputs.INDEX],b"")
            damaged=bytearray(blob)
            damaged[23*surface.RECORD+11]=ord("2")
            with pytest.raises(ValueError,match="Wrong ARL"):
                captex_sample.sample(damaged,blob[:inputs.INDEX],blob[10*surface.RECORD:14*surface.RECORD])

def test_awrf_spatial_coverage_and_staggered_map_factors():
    from tools.downstream import captex_geometry as geo

    assert geo.cell_margin(43.5, -77.58) == pytest.approx(107.5)
    assert geo.cell_margin(25.0, -77.58) < 0
    with pytest.raises(ValueError, match="coordinate"):
        geo.cell_margin(float("nan"), 0)
    with (FOLDER / "captex_geometry.csv").open(encoding="utf8") as stream:
        results = list(csv.DictReader(stream))
    assert [int(r["release"]) for r in results] == list(inputs.RELEASES)
    assert sum(int(r["inside_windows"]) for r in results) == 2133
    for r in results:
        assert r["inside_sites"] == r["receivers"]
        assert min(float(r[k]) for k in ("source_margin_cells", "min_receiver_margin_cells")) > 50
        for key in ("MSFT", "MSFU", "MSFV"):
            assert 0 <= float(r[key + "_max_abs"]) <= 1e-5
    if "CAPTEX_LOCAL" in os.environ:
        folder = Path(os.environ["CAPTEX_LOCAL"])
        repeated = geo.audit(folder, FOLDER)
        for reference, actual in zip(results, repeated, strict=True):
            for key, value in actual.items():
                assert float(reference[key]) == pytest.approx(float(value), abs=1e-9)
        damaged = bytearray((folder / "sample1.dat").read_bytes())
        damaged[87:94] = b"12.0000"
        with pytest.raises(ValueError, match="projection"):
            geo.check_maps(damaged)
        damaged = bytearray((folder / "sample1.dat").read_bytes())
        damaged[3*surface.RECORD + 36:3*surface.RECORD + 50] = b" 0.2000000E+01"
        with pytest.raises(ValueError, match="map factors"):
            geo.check_maps(damaged)
