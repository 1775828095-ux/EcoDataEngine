"""Regressions for the actual 1983 coupled CALMET/CALPUFF run."""
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import captex6_native as native

ROOT = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
PROOF = ROOT / "captex6"


def digest(path):
    padded = path.read_text().replace("\nNONE\n", "\nNONE    \n")
    return hashlib.sha256(padded.replace("\n", "\r\n").encode("ascii")).hexdigest()


def test_met_hour_alignment_and_frozen_forcing():
    assert native.HOURS[0] == datetime(1983, 9, 18, 5)
    assert native.HOURS[13] == native.cap.START + timedelta(hours=1)
    baseline = (PROOF / "grid/SURF.txt").read_text().splitlines()
    for case in native.CASES:
        rows = (PROOF / case / "SURF.txt").read_text().splitlines()
        isc = (ROOT / "captex5" / case / "ISCMET.txt").read_text().splitlines()[1:]
        assert rows[:88] == baseline[:88]
        assert len(rows) == 10 + 26 * 6
        for i, end in enumerate(native.HOURS):
            k = 10 + 6*i
            assert rows[k] == end.strftime("%Y %j %H")
            assert rows[k+2:k+6] == baseline[k+2:k+6]
            if i >= 13:
                line = isc[i-13]
                ws, wd, _, _, temp, *_ = map(float, rows[k+1].split())
                assert wd == pytest.approx((float(line[8:17])+180)%360)
                assert ws == pytest.approx(float(line[17:26]))
                assert temp == pytest.approx(float(line[26:32]))
                assert 255 < temp < 320


def test_threed_handoff_and_real_window_pairing():
    report = json.loads((PROOF / "receipt.json").read_text())
    assert report["met_hours"] == 26
    assert len(report["archive_sha256"]) == 10
    assert len(report["sounding_levels"]) == 12
    assert sum(report["sounding_levels"]) == 185
    cases = report["runs"]
    assert [r["case"] for r in cases] == list(native.CASES)
    for key in ("CMET.INP", "CPUF.INP", "GEO1KM.DAT"):
        assert len({r["sha256"][key] for r in cases}) == 1
    for key in ("cmet.dat", "CPUF.CON", "SURF.DAT"):
        assert len({r["sha256"][key] for r in cases}) == 3
    common = set()
    for run in cases:
        folder = PROOF / run["case"]
        assert digest(folder / "SURF.txt") == run["sha256"]["SURF.DAT"]
        for site in native.UPPER:
            assert digest(PROOF / f"U{site}.txt") == run["sha256"][f"U{site}.DAT"]
        with (folder / "paired.csv").open() as f:
            data = list(csv.DictReader(f))
        keys = {(r["station"], r["start_utc"], r["hours"], r["measured_pg_m3"]) for r in data}
        assert len(keys) == len(data) == run["windows"] == 110
        assert len({k[0] for k in keys}) == 62
        assert not common or keys == common
        common = keys
        e = np.array([float(r["model_pg_m3"]) - float(r["measured_pg_m3"]) for r in data])
        assert np.sqrt((e**2).mean()) == pytest.approx(run["rmse_pg_m3"])
        assert np.abs(e).mean() == pytest.approx(run["mae_pg_m3"])


def test_peak_scope_separates_edges():
    peaks = json.loads((PROOF / "peak_summary.json").read_text())
    assert peaks["coverage"] == {"short": 30, "constant_duration": 32}
    assert len(peaks["common_stations"]) == 5
    assert peaks["unrestricted_interior_stations"] == ["314", "316", "318"]
    assert set(peaks["mean_window_offset_h"].values()) == {1.8}
