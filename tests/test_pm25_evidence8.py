"""Regression checks on published measurements, matched controls and abstentions."""
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest


def test_round8_paired_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools/downstream"))
    check = importlib.import_module("pm25_verify8")
    table = check.summary()
    pd.testing.assert_frame_equal(table,pd.read_csv(check.OUT/"summary.csv"))
    rows = table.query("panel=='known' and role=='candidate' and band=='other'")
    assert list(rows.severe)==[48,24]
    result=json.loads((check.OUT/"case-new.json").read_text(encoding="utf8"))["2024"]
    assert result["review"]["decision"]=="TRIAL" and not result["approved"]
    assert not result["review"]["confirmation"]["uncertainty"]["gain_supported"]
    days = check.read(check.OUT/"known/after_daily.csv",check.DAY)
    sites = check.read(check.OUT/"known/after_sites.csv")
    days.loc[0,"allowance"] *= 2
    with pytest.raises(AssertionError):
        check.statistics(days,sites)

def test_paired_churn_and_forced_tree(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"tools/downstream"))
    r = importlib.import_module("pm25_report8")
    stats=r.check_arms(r.OUT/"ablation")
    pd.testing.assert_frame_equal(stats,pd.read_csv(r.OUT/"arms.csv"))
    assert stats.n.sum()==889
    events,changes=r.transitions()
    pd.testing.assert_frame_equal(changes,pd.read_csv(r.OUT/"movement.csv"))
    assert changes.query('band=="other"').added.tolist()==[46,16]
    assert not events.loc[events.pm8_severe,"pm8_product"].any()
