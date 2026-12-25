"""Guards for the one-hour CAMx diagnostic. No open solver run is required."""
from io import BytesIO
import struct

import numpy as np
import pandas as pd
import pytest

from tools.downstream.camx_restart_audit import GRID, STAMP, compare, read_instant, record


def packed(raw):
    marker = struct.pack(">I", len(raw))
    return marker + raw + marker


@pytest.mark.parametrize("payload", [b"", packed(b"ABC"), packed(b"AB")[:-1], b"\xff"*4])
def test_bad_record(payload):
    with pytest.raises(ValueError, match="record"):
        record(BytesIO(payload), 2)


def word(value):
    return b"".join(bytes((ch, 32, 32, 32)) for ch in value.ljust(10))


def prelude(name=b"INSTANT", stamp=STAMP):
    return (packed(word(name) + bytes(240) + struct.pack(">ii", 0, 116) + stamp)
            + packed(struct.pack(">ffiffffiiiiifff", *GRID)) + packed(struct.pack(">iiii", 1, 1, 158, 91)))


@pytest.mark.parametrize("header", [prelude(b"AVERAGE"), prelude(stamp=bytes(16))])
def test_wrong_instant(header):
    with pytest.raises(ValueError, match="01 UTC"):
        read_instant(BytesIO(header))


def test_missing_ozone():
    names = b"".join(word(str(i).encode()) for i in range(116))
    with pytest.raises(ValueError, match="species"):
        read_instant(BytesIO(prelude()+packed(names)+packed(STAMP)))


def test_instant_not_scored_against_hourly_station():
    pairs = pd.DataFrame(dict(row_0=[0], col_0=[0], model_layer=[1], observed_ppb=[40.], model_ppb=[43.]))
    hourly, instant = np.array([[43.]]), np.array([[40.]])
    result = compare(pairs, hourly, instant)
    assert result["hourly_baseline_vs_aqs"]["rmse_ppb"] == 3
    assert result["model_only_abs_endpoint_minus_hourly_ppb"]["mean"] == 3
    with pytest.raises(ValueError, match="hourly mean"):
        compare(pairs, instant, hourly)
    with pytest.raises(ValueError, match="cells"):
        compare(pairs.assign(row_0=[-1]), hourly, instant)


def test_2016_restart_matches_mass_and_held_hour():
    import os
    from pathlib import Path
    from tools.downstream.camx_restart_audit import audit

    if not os.environ.get("CAMX_PUBLIC_DATA"):
        pytest.skip("optional 7.40 master05 baseline")
    run = Path(os.environ["CAMX_PUBLIC_DATA"]) / "public740/runs/master05"
    if not (run / "predefined/scope.json").is_file() or not list((run / "outputs").glob("*.inst")):
        pytest.skip("optional 7.40 master05 AQS split and restart")
    result = audit(run)
    assert result["native_mol"] == "2.9720E+11"
    assert result["restart_mol"] == pytest.approx(297197694782., rel=1e-8)
    assert result["hourly_baseline_vs_aqs"]["sites"] == 237
    assert result["hourly_baseline_vs_aqs"]["rmse_ppb"] == pytest.approx(12.18506361)
    assert result["model_only_abs_endpoint_minus_hourly_ppb"]["mean"] == pytest.approx(2.46146136)
    assert not result["eligible_for_00_utc_initial_update"]
