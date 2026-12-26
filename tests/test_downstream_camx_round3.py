"""Rebuild the locked ozone contrasts, and check against native archives if present."""
import io
import json
import os
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx_round3 as r
from tools.downstream import camx_round3_preflight as prep


DOC = r.PLAN.parent


def test_repeat_peaks_and_sign():
    x = np.array([[8, 0, 0, 0, 2, 7, 8, 1, 7, 8, 8], [1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7]])
    peak, when, n = r.describe_peaks(x)
    assert peak.tolist() == [8, 7] and when.tolist() == [2, 12] and n.tolist() == [4, 1]
    assert r.outcome(np.array([-.01, -1e-11, 0, .01])).tolist() == ["improved", "tied", "tied", "worse"]


@pytest.mark.parametrize("fault", ["duplicate", "moved", "fallback", "conflict", "nan"])
def test_invalid_panel_fails(fault):
    p = pd.read_csv(r.WINDOW / "pairs.csv")
    if fault == "duplicate":
        p.loc[1] = p.loc[0]
    if fault == "moved":
        p.loc[0, "latitude"] += .01
    if fault == "fallback":
        p.loc[0, "default_ppb"] += .01
    if fault == "conflict":
        same = p.duplicated(["row_0", "col_0", "hour_utc"])
        p.loc[same.idxmax(), "trial_ppb"] += .01
    if fault == "nan":
        p.loc[0, "observed_ppb"] = np.nan
    with pytest.raises(ValueError):
        r.check_panel(p, pd.read_csv(r.WINDOW / "coverage.csv"))


def test_tables_match_full_window_and_site_contrasts():
    panel = r.load_panel()
    tables, evidence = r.analyze(panel.iloc[::-1])
    assert evidence == json.loads((DOC / "evidence.json").read_bytes())
    assert evidence["grid_cells"] == 127 and evidence["independent_episodes_added"] == 0
    for label, df in tables.items():
        pd.testing.assert_frame_equal(df, pd.read_csv(DOC / f"{label}.csv"),
                                      check_exact=False, atol=1e-10, rtol=0)
    scores = pd.read_csv(r.WINDOW / "metrics.csv").set_index("arm")
    for arm, rows in tables["bands"].groupby("arm"):
        assert rows.station_hours.tolist() == [648, 648, 486]
        pooled = np.sqrt(np.average(rows.rmse_ppb**2, weights=rows.station_hours))
        assert pooled == pytest.approx(scores.loc[arm, "rmse_ppb"], abs=1e-10)
    for rec in tables["peaks"].itertuples():
        assert rec.timing_improved + rec.timing_tied + rec.timing_worse == 162
        expected = scores.loc[rec.arm, "peak_time_mae_h"] - scores.loc[rec.reference, "peak_time_mae_h"]
        assert (rec.timing_cost_h - rec.timing_gain_h) / 162 == pytest.approx(expected, abs=1e-10)
    detail = tables["stations"]
    assert len(detail) == 162*7 and not detail.duplicated(["arm", "reference", "site"]).any()
    trial = detail[(detail.arm == "trial") & (detail.reference == "original")]
    assert trial.timing_change.value_counts().to_dict() == {"improved": 6, "tied": 152, "worse": 4}
    lost = trial[trial.timing_change == "worse"]
    assert lost.peak_time_abs_error_delta_h.sum() == 38
    assert lost.groupby(["row_0", "col_0"]).size().to_dict() == {(33, 97): 3, (41, 107): 1}
    assert lost.better_peak_worse_timing.sum() == 3


def test_wrong_hour_restart_and_missing_flag_fail():
    marker = struct.pack(">I", 304)
    header = b"I   N   S   T   A   N   T   " + b" "*252 + struct.pack(">ii", 0, 116) + prep.audit.STAMP
    with pytest.raises(ValueError, match="13 UTC"):
        prep.read_restart(io.BytesIO(marker + header + marker))

    class Source(dict):
        ITZON = 0

    ds = Source(TFLAG=np.array([[[2016163, 0]]]), ETFLAG=np.array([[[2016163, 60000]]]))
    with pytest.raises(ValueError, match="coverage"):
        prep.check_flags(ds, "Boundary_Conditions", 2016163)


def test_prior_mass_and_boundary_evidence():
    out = json.loads((DOC / "preflight.json").read_bytes())
    assert out["plan_sha256"] == r.PINS["plan.md"] and out["new_runs"] == 0
    assert len(out["drivers"]) == 15
    old = r.verify_files()
    assert set(out["restarts"]) == set(r.ARMS[:4])
    for arm, item in out["restarts"].items():
        assert item["restart_sha256"] == old["runs"][arm]["files"]["inst"]
        assert f"{item['o3_mol']:.4E}" == old["runs"][arm]["final_native_mol"]
    assert [len(out["overlap_differences"][k]) for k in prep.MET] == [5, 7, 0]
    if os.environ.get("CAMX_WINDOW_DATA") and os.environ.get("CAMX_PUBLIC_DATA"):
        assert prep.preflight(Path(os.environ["CAMX_PUBLIC_DATA"]), Path(os.environ["CAMX_WINDOW_DATA"])) == out
