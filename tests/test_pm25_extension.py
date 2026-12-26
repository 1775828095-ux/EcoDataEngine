import json

import pandas as pd
import pytest

from tools.downstream import pm25_extension_report as rep


def test_two_versions_7_arms_95_stations():
    summary = rep.verify(rep.FOLDER)
    assert summary.groupby("version").stations.sum().tolist() == [665, 665]
    primary = summary[(summary["mode"] == "auto") & (summary.arm == "combined") & (summary.year < 2022)]
    assert primary.groupby("version").stations.sum().eq(31).all()
    assert primary.released.sum() == 0
    assert primary.loc[primary.version == "experiment", "selected"].sum() == 5
    assert primary.default_rule_severe.sum() == 0


@pytest.mark.parametrize("field", ["aqs", "first_evaluation", "role"])
def test_station_reuse_or_leakage_rejected(field):
    roster = pd.read_csv(rep.FOLDER / "roster.csv", dtype={"aqs": str})
    info = json.loads((rep.FOLDER / "sources.json").read_bytes())
    roster.loc[0, field] = roster.loc[1, field] if field != "first_evaluation" else roster.loc[0, "first_confirmation"]
    with pytest.raises(ValueError):
        rep.check_roster(roster, info["panel"])


def test_arm_not_dependent_on_replacement_is_identical():
    old, new = [rep.audit.load(rep.FOLDER / (key+".csv")) for key in ("reference", "experiment")]
    new.loc[(2021, "auto", "neither", 1), "candidate_rmse"] += 1
    with pytest.raises(AssertionError):
        rep.compare(old, new)
