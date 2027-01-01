"""Exercise the actual archive contracts without requiring network access."""
import csv
import json

import numpy as np
import pytest

from tools.downstream import cmaq8_boundary as b, cmaq8_inventory as inv


def test_ozone_all_clocks_and_units():
    binary = bytearray(b.COUNT)
    flags = np.frombuffer(binary, ">i4", 2*b.SPECIES).reshape(-1, 2)
    flags[:, 0] = 2018002
    np.frombuffer(binary, ">f4", 35*b.PERIM, offset=b.OZONE-b.FLAGS)[:] = .04
    record = b.decode(binary, "01", 24)
    assert record["surface_mean_ppbv"] == pytest.approx(40)
    assert record["time_utc"] == "2018-01-02T00:00:00Z"
    with pytest.raises(ValueError, match="Truncated"):
        b.decode(binary[:-1], "01", 24)
    flags[-1, 1] = 10000
    with pytest.raises(ValueError, match="times"):
        b.decode(binary, "01", 24)


def test_real_audit_covers_windows():
    data = json.loads((inv.ROOT/"boundary.json").read_bytes())
    assert not data["complete"]
    assert set(data["records"]) == set(b.BFILES)
    with (inv.ROOT/"coverage.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["date"] for r in rows] == [
        f"2018{mo}{day:02d}" for mo in sorted(b.BFILES) for day in range(2, 16)]
    assert all(r["met_count"]=="9" for r in rows)
    assert sum(r["met_evidence"]=="tar_headers" for r in rows) == 1
    for mo, info in data["records"].items():
        assert [r["time_utc"] for r in info["samples"]] == [
            f"2018-{mo}-{day:02d}T00:00:00Z" for day in (2, 15, 16)]
        assert all(r["cells"]==53200 and 0 < r["surface_mean_ppbv"] < 200
                   for r in info["samples"])


def test_content_change_and_missing_field_are_not_silently_accepted(tmp_path):
    with (inv.ROOT/"manifest.csv").open(encoding="utf8") as stream:
        obj = next(csv.DictReader(stream))
    (tmp_path/obj["name"]).write_bytes(b"not the listed archive")
    with pytest.raises(ValueError, match="Changed inventory"):
        inv.listing(tmp_path, obj, False)
    with pytest.raises(KeyError, match="GRIDBDY2D"):
        list(inv.coverage({}))

def test_gaps_and_misaligned_species_fail():
    from tools.downstream.cmaq8_clocks import clocks, Prefix
    flags = np.zeros((25,15,2),dtype="i4")
    flags[:24,:,0] = 2018002
    flags[:24,:,1] = np.arange(24)[:,None]*10000
    flags[24,:,0] = 2018003
    clocks(flags,"20180102",15)
    flags[14,2] = flags[13,2]
    with pytest.raises(ValueError,match="timestamps"):
        clocks(flags,"20180102",15)
    handle=Prefix(b"abc",9)
    handle.extra[6]=b"xyz"
    buf=bytearray(2)
    handle.seek(-2,2)
    assert handle.readinto(buf)==2 and buf==b"yz"
    handle.seek(4)
    with pytest.raises(OSError):
        handle.readinto(buf)


def test_daily_data_from_raw_ranges():
    with (inv.ROOT/"clocks.csv").open(encoding="utf8") as stream:
        data=list(csv.DictReader(stream))
    assert len(data)==112 and len({r["source"] for r in data})==112
    assert sum(int(r["times"])*int(r["variables"]) for r in data)==109200
    with (inv.ROOT/"coverage.csv").open(encoding="utf8") as stream:
        for day in csv.DictReader(stream):
            rows=[r for r in data if r["date"]==day["date"]]
            assert sorted(int(r["variables"]) for r in rows)==[15,63]
            assert all(r["times"]=="25" and int(r["tflag_length"])>0 for r in rows)
    cross=json.loads((inv.ROOT/"vertical.json").read_bytes())
    assert not cross["native_input_ready"]
    assert all(m["identical_interfaces_and_top"] and not m["vertical_type_resolved"]
               for m in cross["months"].values())
