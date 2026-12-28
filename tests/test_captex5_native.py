"""Regression checks for hourly CAPTEX-1 time conventions and the real run receipt."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import captex5_native as native, captex5_compare as fixed

PROOF = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/captex5"


def test_isc_conventions_and_projection():
    assert np.allclose(native.PROJ(-84.05, 39.8), (0, 0))
    t = datetime(1983, 9, 18, 23)
    line = native.isc_line(t, 7, 0, 302, 900, 0)
    assert len(line) == 48 and line[:8] == "83091824"
    assert float(line[8:17]) == 90  # air travelling east
    assert native.isc_line(t+timedelta(hours=1), -7, 0, 300, 875, 0)[:8] == "830919 1"


def test_no_extrapolation_to_other_meteorological_conditions():
    assert native.srdt(5.2, 700) == 3
    assert native.srdt(6.2, 700) == 4
    with pytest.raises(ValueError):
        native.srdt(1, 0)
    with pytest.raises(ValueError):
        native.isc_line(native.START, 5, 5, 298, -1, 0)


def test_parse_rejects_shifted_partial_or_wrong_unit_records():
    text = ""
    for n in range(native.HOURS):
        end = native.START + (n+1)*timedelta(hours=1)
        text += (f"DISCRETE RECEPTOR CONCENTRATIONS (ng/m**3) year: 1983 month: 9 day: {end.day}"
                 f" Julian day: {end:%j} hour(0-23): {end.hour}\nReceptor No. PMCH\n1 0.6\n")
    text += "End of run"
    np.testing.assert_array_equal(native.parse_output(text, 1), np.full((native.HOURS, 1), 600.0))
    for altered in (text.replace("ng/m", "ug/m"), text.replace("End of run", ""),
                    text.replace("hour(0-23): 18", "hour(0-23): 17"), text + "QA ALERT"):
        with pytest.raises(ValueError):
            native.parse_output(altered, 1)


@pytest.mark.parametrize("case", ["grid", "blend", "reviewed"])
def test_release_receipt_and_independent_arithmetic(case):
    root = PROOF / case
    receipt = json.loads((root/"run.json").read_text(encoding="utf8"))
    with (root/"paired.csv").open(encoding="utf8") as f:
        values = list(csv.DictReader(f))
    assert receipt["status"] == "SINGLE_COLUMN_DIAGNOSTIC_ONLY"
    assert receipt["receptor_count"] == len(set(r["station"] for r in values)) == 62
    assert receipt["windows"] == len(values) == 110
    assert receipt["release_mass_kg"] == 208
    assert receipt["emitted_puffs"] == [2]*3 + [0]*10
    assert receipt["sha256"]["calpuff.exe"] == native.ENGINE_HASH
    assert receipt["sha256"]["ISCMET.DAT"] == native.arl.sha(
        (root/"ISCMET.txt").read_text().replace("\n", "\r\n").encode("ascii"))
    errors = np.array([float(r["measured_pg_m3"])-float(r["model_pg_m3"]) for r in values])
    assert round(float(np.sqrt(np.mean(errors**2))), 4) == receipt["rmse_pg_m3"]
    assert round(float(np.mean(np.abs(errors))), 4) == receipt["mae_pg_m3"]


def test_near_surface_profiles_preserve_vertical_and_temporal_order():
    with (PROOF/"grid/profiles.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == (native.HOURS+1)*10
    for n in range(native.HOURS+1):
        column = rows[n*10:n*10+10]
        assert {r["utc"] for r in column} == {(native.START+n*timedelta(hours=1)).isoformat()+"Z"}
        assert np.all(np.diff([float(r["height_est_agl_m"]) for r in column]) > 0)
        assert np.all(np.diff([float(r["pressure_est_hpa"]) for r in column]) < 0)


def test_isd_calm_and_quality():
    record = "0081745700138401983091903004+39833-084050SAO  +0251FFO  V0209991C00001" + " "*17 + "+02391"
    assert fixed.decode_record(record) == pytest.approx((0, 0, 297.05))
    assert fixed.decode_record(record.replace("9991C0000", "2701N0100")) == pytest.approx((10, 0, 297.05))
    with pytest.raises(ValueError):
        fixed.decode_record(record.replace("9991C0000", "9991C0005"))
    with pytest.raises(ValueError):
        fixed.decode_record(record[:-1]+"3")


def test_platform_partial_delivery_matches_native_forcing():
    verdict = json.loads((PROOF/"review.json").read_text(encoding="utf8"))
    assert not verdict["wind_blend"] and verdict["temperature_blend"]
    assert not verdict["reused_solver"] and verdict["new_solver_runs"] == 1
    names = ("grid", "blend", verdict["delivered"])
    grid, blend, selected = [(PROOF/name/"ISCMET.txt").read_text().splitlines()[1:] for name in names]
    assert all(c == a[:26] + b[26:32] + a[32:] for a, b, c in zip(grid, blend, selected))
    runs = [json.loads((PROOF/name/"run.json").read_text()) for name in names]
    assert len({r["sha256"]["CPUF.INP"] for r in runs}) == 1
    assert len({r["sha256"]["ISCMET.DAT"] for r in runs}) == 3
    assert verdict["output_sha256"] == runs[-1]["sha256"]["CPUF.CON"]


def test_native_echo_for_all_hours():
    with (PROOF/"trace.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 39
    for r in rows:
        assert abs(float(r["input_temp_k"])-float(r["logged_temp_k"])) < 0.0001
    start = [r for r in rows if r["end_utc"] == "1983-09-19T04:00:00Z"]
    assert len(start) == 3
    grid, blend, reviewed = start
    assert grid["speed_ms"] == reviewed["speed_ms"]
    assert float(blend["speed_ms"]) == pytest.approx(float(grid["speed_ms"])*.5, abs=.0001)
    assert grid["bearing_to"] == blend["bearing_to"] == reviewed["bearing_to"]
    assert reviewed["logged_temp_k"] == blend["logged_temp_k"] != grid["logged_temp_k"]
