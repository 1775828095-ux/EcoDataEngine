"""Regression checks for the original 30 catchments, with no model invocation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tools.downstream import swat8_review as review


ROOT = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/swat8review"


def read(key):
    return pd.read_csv(ROOT / (key + ".csv"), dtype={"huc": str, "zone": str, "site": str,
                       "station_huc12": str, "project_huc12": str})


def test_influence_is_one_paired_date_and_never_a_new_score():
    data = pd.DataFrame(dict(date=["a","b","c"], observed=[0,0,0],
                             single=[5,0,0], delivered=[0,2,2]))
    result = review.split_days(data,"single")
    assert result["reversals"] == 1 and result["omitted_dates"] == "a"
    assert result["hi_rmse"] == pytest.approx(2.)
    with pytest.raises(ValueError):
        review.split_days(pd.concat([data,data]),"single")


def test_shared_stations_are_unique_even_if_used_in_both_roles():
    sources = pd.DataFrame(dict(huc=["A","A","B","C"], reference=["x","y","x","q"],
                                donors=["a|b","x","a|y","z"]))
    row, = review.shared(sources).to_dict("records")
    assert row["common"] == 3 and row["different_role"] == 2
    assert row["both_reference"] == 1 and row["both_donor"] == 1


def test_joint_results_reproduce_both_unchanged_comparisons():
    daily, inputs, joint = read("daily"), read("inputs"), read("joint")
    assert len(inputs)==30 and inputs.huc.is_unique and inputs.site.is_unique
    assert inputs.station_huc12.str.len().eq(12).all() and inputs.project_huc12.str.len().eq(12).all()
    assert len(daily)==10950 and not daily.duplicated(["huc","date"]).any()
    assert daily.eligible.sum()==9211 and daily.observed.notna().equals(daily.eligible.eq(1))
    assert inputs.max_rain_error_mm.eq(0).all() and inputs.checked_rain_days.sum()==1161*365
    assert (inputs.upstream_changes>0).sum()==13
    assert len(read("shared")) == 28 and joint.peer_basins.gt(0).sum()==22
    winners = joint[joint.single_result.eq("better") & joint.fixed_result.eq("better")]
    assert len(winners)==5 and winners.single_reversals.gt(0).sum()==3
    assert winners.single_delta_abs_peak.gt(0).sum()==3
    for h, days in daily[daily.eligible.eq(1)].groupby("huc"):
        row = joint.set_index("huc").loc[h]
        for ref in ("single","fixed"):
            delta = np.sqrt(np.mean((days.delivered-days.observed)**2))
            delta -= np.sqrt(np.mean((days[ref]-days.observed)**2))
            assert delta == pytest.approx(row[ref+"_delta_rmse"],abs=1e-9)
            checked = review.split_days(days,ref)
            assert checked["reversals"] == row[ref+"_reversals"]
