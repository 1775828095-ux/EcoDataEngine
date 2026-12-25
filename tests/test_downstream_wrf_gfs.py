"""Offline checks for W23 GFS byte selections and GRIB2 envelope validation."""
import pytest

pytest.importorskip("requests")
from tools.downstream import wrf_gfs as gfs


def index(lead=0):
    rows = []
    label = "anl" if lead == 0 else f"{lead} hour fcst"
    for level, variables in gfs.FIELDS.items():
        for variable in variables:
            n = len(rows)
            rows.append(f"{n+1}:{n*1000}:d=2023033100:{variable}:{level}:{label}:")
    rows.append(f"999:{len(rows)*1000}:d=2023033100:ICETMP:surface:{label}:")
    return "\n".join(rows)


def test_select_exact_fields_and_time():
    selected = gfs.select(index(), 0)
    assert len(selected) == 171
    assert selected[0]["begin"] == 0 and selected[0]["end"] == 999
    assert any(row["field"] == "TMP" and row["level"] == "surface" for row in selected)
    assert all(row["field"] != "ICETMP" for row in selected)
    with pytest.raises(ValueError, match="duplicate"):
        gfs.select(index(), 3)
    with pytest.raises(ValueError, match="missing"):
        gfs.select(index().replace(":ICEC:", ":ICETMP:"), 0)
    with pytest.raises(ValueError, match="byte range"):
        gfs.select(index().replace("2:1000:", "2:0:"), 0)


def envelope():
    parts = []
    for number in (1, 3, 4, 5, 6, 7):
        data = bytearray(44)
        data[:4] = len(data).to_bytes(4, "big")
        data[4] = number
        if number == 1:
            data[12:19] = bytes([7, 231, 3, 31, 0, 0, 0])
        if number == 3:
            data[30:38] = bytes.fromhex("000005a0000002d1")
        if number == 4:
            data[17:22] = bytes([1, 0, 0, 0, 3])
        parts.append(data)
    sections = b"".join(parts)
    return b"GRIB\0\0\0\x02" + (len(sections) + 20).to_bytes(8, "big") + sections + b"7777"


def test_reject_other_cycle_grid_or_broken_record():
    raw = envelope()
    gfs.check_message(raw, 3)
    with pytest.raises(ValueError, match="lead"):
        gfs.check_message(raw, 0)
    with pytest.raises(ValueError, match="run time"):
        gfs.check_message(raw.replace(b"\x07\xe7", b"\x07\xe8"), 3)
    with pytest.raises(ValueError, match="grid"):
        gfs.check_message(raw.replace(b"\x05\xa0", b"\x05\xa1"), 3)
    with pytest.raises(ValueError, match="signature"):
        gfs.check_message(raw[:-1], 3)
    with pytest.raises(ValueError, match="section"):
        gfs.check_message(raw[:16] + bytes(4) + raw[20:], 3)


def test_baseline_reads_underscore_outputs_and_rejects_incomplete_runs(tmp_path):
    pytest.importorskip("netCDF4")
    from tools.downstream import wrf_baseline as baseline

    (tmp_path/baseline.MET[1].replace(":", "_")).write_bytes(b"met")
    (tmp_path/baseline.HISTORY.replace(":", "_")).write_bytes(b"history")
    (tmp_path/"exits.txt").write_bytes(b"geogrid.exe 0\nungrib.exe 0\n")
    data = baseline.files(tmp_path)
    assert data[baseline.MET[1]] == b"met"
    assert data[baseline.HISTORY] == b"history"
    with pytest.raises(ValueError, match="unsuccessful"):
        baseline.read_run(data)
    data["exits.txt"] = "".join(f"{name}.exe 0\n" for name in baseline.STAGES).encode()
    with pytest.raises(ValueError, match="completion marker"):
        baseline.read_run(data)
