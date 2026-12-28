"""Frozen CAMx station roles and preflight-only evidence."""
from pathlib import Path

import pandas as pd
import pytest

from tools.downstream.tx19_holdout import check, diagnosis

START = pd.Timestamp("2019-05-15 06:00:00", tz="UTC")


def example():
    return pd.DataFrame([dict(site="TX-085-0005", role="holdout", latitude=33.132423,
                              longitude=-96.786404, datum="WGS84", o3_ppb=37.0, start_utc=START,
                              end_utc=START+pd.Timedelta(hours=1))])


def test_holdout_cannot_overlap_or_change_coordinates():
    a = example()
    registry = {}
    check(a, "holdout", START, registry)
    with pytest.raises(ValueError, match="ozone"):
        check(a.assign(o3_ppb=float("nan")), "holdout", START, registry)
    with pytest.raises(ValueError, match="Moved"):
        check(a.assign(latitude=33.13), "holdout", START, registry)
    with pytest.raises(ValueError, match="Time"):
        check(a, "holdout", START+pd.Timedelta(hours=1), registry)
    with pytest.raises(ValueError, match="repeated"):
        check(pd.concat([a,a]), "holdout", START, registry)


def test_qualifier_is_not_an_absent_row():
    assert diagnosis(pd.DataFrame()) == "absent"
    table = pd.DataFrame([dict(POC="1", Qualifier="A")])
    assert diagnosis(table) == "flagged"
    assert diagnosis(table.assign(POC="2")) == "no_primary"
    assert diagnosis(table.assign(Qualifier="")) == "other_exclusions"


def test_frozen_station_counts():
    folder = Path(__file__).parents[1]/"docs/validation/downstream/followup/tx19"
    rows = pd.read_csv(folder/"coverage.csv")
    assert len(rows) == 27 and rows.site.nunique() == 9
    assert rows.usable_hours.sum() == 610
    assert (rows[["usable_hours","absent","flagged","no_primary","other"]].sum(axis=1)==24).all()
    assert rows.usable_hours.eq(24).groupby(rows.case).sum().tolist() == [6,8,1]
