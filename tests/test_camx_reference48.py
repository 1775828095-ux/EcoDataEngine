"""Checks of paired UTC days, point support and the existing restart restriction."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import camx_reference48 as ref


def site_data():
    frozen = pd.DataFrame(dict(site=["A", "B"], latitude=[30., 31.], longitude=[-90., -92.],
                               datum=["WGS84", "NAD83"]))
    data = frozen.merge(pd.DataFrame(dict(start_utc=ref.HOURS)), how="cross")
    return frozen, data.assign(observed_ppb=np.arange(len(data)))


def test_missing_hour_excludes_whole_station():
    frozen, observations = site_data()
    kept, stations, report = ref.cohort(observations.iloc[1:], frozen)
    assert len(kept) == 48 and stations.site.tolist() == ["B"]
    assert report["incomplete_unchanged"] == 1


def test_changed_station_is_never_scored():
    frozen, observations = site_data()
    observations.loc[0, "latitude"] += .01
    _, stations, report = ref.cohort(observations, frozen)
    assert report["changed"] == 1 and stations.site.tolist() == ["B"]


def test_duplicate_or_off_clock_is_rejected():
    frozen, observations = site_data()
    with pytest.raises(ValueError, match="Unexpected"):
        ref.cohort(pd.concat([observations, observations.iloc[:1]]), frozen)
    observations.loc[0, "start_utc"] -= pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="Unexpected"):
        ref.cohort(observations, frozen)


def test_first_peak_tie_and_no_midnight_wrap():
    _, data = site_data()
    day = data.iloc[:24].copy()
    day["day"] = "2016-06-10"
    day["model_ppb"] = 0.
    day.loc[[0, 5], "model_ppb"] = 20.
    row = ref.daily_peaks(day.iloc[::-1]).iloc[0]
    assert row.error_h == -23 and row.error_ppb == -3
    with pytest.raises(ValueError, match="complete"):
        ref.daily_peaks(day.iloc[:-1])


def test_risk_signs_and_empty_coverage():
    risk = ref.risk_summary(np.asarray([-1., -3., 0., 5.]))
    assert (risk["lower"], risk["equal"], risk["higher"]) == (2, 1, 1)
    assert risk["largest_gain"] == 3. and risk["largest_loss"] == 5.
    with pytest.raises(ValueError):
        ref.risk_summary([])


def test_held_site_model_rows_cannot_be_dropped():
    _, data = site_data()
    model = data[ref.KEYS].assign(model_ppb=20.)
    with pytest.raises(ValueError, match="coverage"):
        ref.match(data, model.iloc[1:])


def test_legacy_restart_gate_with_actual_control():
    if not os.environ.get("CAMX_RESTART_DATA"):
        pytest.skip("Requires archived restart controls")
    from ecodata.interface.camx_external_project import inspect
    folder = Path(os.environ["CAMX_RESTART_DATA"])
    control = folder / "original/20160610/CAMx.in"
    assert ref.aqs.digest(control) == "848d9a1e4bcdebf75e10165eecc436d4dc21bd3b37b99379a5977fe34521f1ee"
    assert "Restart          = .true." in control.read_text(encoding="ascii")
    with pytest.raises(ValueError, match="非重启"):
        inspect(control)


def test_real_archive_unchanged_master_and_blocked_nest():
    if not os.environ.get("CAMX_PUBLIC_DATA"):
        pytest.skip("Requires master05 and both published grid outputs")
    root = Path(os.environ["CAMX_PUBLIC_DATA"])
    if not (root / "public740/runs/master05/predefined/evaluation/pairs.csv").is_file():
        pytest.skip("No 2016 held station archive")
    frozen = ref.prior.held_metadata(root / "public740/runs/master05")
    tables, _, _, checks = ref.reference(root, frozen)
    assert set(tables) == {1} and len(tables[1]) == 48*237
    assert sorted(state["conflicts"] for state in checks.values()) == [0, 0, 14992, 14992]


def test_offline_copy_replay_matches_frozen_solver_inputs():
    if not all(os.environ.get(k) for k in ("CAMX_RESTART_DATA", "CAMX_FOLLOWUP_DATA")):
        pytest.skip("Optional local byte-for-byte replay")
    root = Path(os.environ["CAMX_RESTART_DATA"])
    reproduced = Path(os.environ["CAMX_FOLLOWUP_DATA"]) / "reproduction/review"
    lock = reproduced / "decision.json"
    assert ref.aqs.digest(lock) == ref.prior.native.DECISION_SHA
    decision = json.loads(lock.read_bytes())
    assert decision["default"] == "original"
    for key, entry in decision["arms"].items():
        native_input = root / entry["solve_as"] / "input.inst"
        assert ref.aqs.digest(reproduced / (key + ".inst")) == entry["sha256"] == ref.aqs.digest(native_input)
    assert decision["arms"]["default"]["cells_changed"] == 0
    assert decision["arms"]["trial"]["cells_changed"] == 4154
    risk = ref.risk_in_replay(root / "result/pairs.csv",
                              pd.read_csv(root / "result/pairs.csv", usecols=["site"])).set_index("arm")
    assert risk.loc["trial", "multi_site_cells"] == 46
    assert risk.loc["trial", "opposing_cells"] == 10
    assert risk.loc["trial", "extreme_gain_and_loss_in_same_cell"]
    assert risk.loc["default", "opposing_cells"] == 0
