"""Check the weather controls independently of the native runtime."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from tools.downstream import wrf8_audit as cohort
from tools.downstream import wrf_published_audit as published


@pytest.mark.parametrize("bad", ["created", "revision", "superseded", "start", "day", "url"])
def test_invalid_oisst_vintage_cannot_hide_behind_an_early_server_stamp(bad):
    """One field can be edited while retaining the server time and all forecast values."""
    day = "20230103"
    item = cohort.roster()[day]
    if bad == "created":
        item["dates"]["date_created"] = "2023-01-03T04:00:00+00:00"
    elif bad == "revision":
        item["dates"]["date_modified"] = "2023-01-02T17:00:00+00:00"
    elif bad == "superseded":
        item["origin"]["dates"]["date_modified"] = "2023-01-02T11:00:00+00:00"
    elif bad == "start":
        item["dates"]["time_coverage_start"] = "2022-12-18T01:00:00+00:00"
    elif bad == "day":
        item["origin"]["status"] = "FAILED_OISST_VINTAGE"
    else:
        item["origin"]["source"] = item["origin"]["source"].replace("20221218", "20221217")
    evidence = [[r for r in published.read(published.FOLDER, "expand", name) if r["cycle"] == day]
                for name in ("pairs", "sst_pairs", "metrics")]
    with pytest.raises(ValueError):
        published.validate_cycle(day, item, *evidence)


@pytest.mark.parametrize("bad", ["missing_panel", "different_count", "relabelled_cycle", "missing_lead"])
def test_audit_requires_all_declared_panels_dates_and_same_support(bad):
    cycles = pd.read_csv(cohort.DOC / "cycles.csv", dtype={"cycle": str})
    if bad == "missing_panel":
        cycles = cycles.loc[cycles.panel != "transfer"]
    elif bad == "different_count":
        cycles.loc[cycles.index[0], "paired"] -= 1
    elif bad == "relabelled_cycle":
        cycles.loc[cycles.cycle == "20230103", "cycle"] = "20230104"
    else:
        cycles = cycles.loc[cycles.lead != 3]
    with pytest.raises(ValueError, match="Incomplete weather cohort"):
        cohort.compare(cycles)
