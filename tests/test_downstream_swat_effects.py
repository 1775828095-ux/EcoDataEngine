"""Delivery diagnostics must retain both failures and the matched no-change basins."""
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools/downstream"))
try:
    import swat_effects as effects
    from swat_replay_flow import changed_zones
    from swat_native import digest
    from swat_results import YEAR_DAYS
finally:
    sys.path.pop(0)


@pytest.fixture
def data():
    base = ROOT/"docs/validation/downstream/swat/expanded"
    return [pd.read_csv(base/(n+".csv"),dtype={"huc":str,"site":str})
            for n in ("metrics","exposure","rain_vs_flow")]


def test_frozen_downstream_proxy_does_not_certify_flow(data):
    report = effects.joint_effects(*data)
    assert len(report)==30
    actual = report.loc[report.upstream.gt(0)]
    assert len(actual)==8 and actual.rain_class.eq("better").all()
    assert actual.flow_worse.sum()==2 and actual.peak_worse.sum()==7
    assert actual.loc[actual.joint_gain,"huc"].tolist()==["07110006"]
    assert not report.loc[report.upstream.eq(0),"joint_gain"].any()
    assert report.loc[report.class_candidate.eq("better"),"class_delivered"].value_counts().to_dict()=={
        "better":5, "tie":14, "worse":1}


@pytest.mark.parametrize("field,value",[("peak_error_m3s",0.),("peak_lag_days",10),
                                          ("observed_peak_day","2019-03-01"),("rmse",float("nan")),
                                          ("site","123")])
def test_mismatched_peak_or_observation_rejected(data,field,value):
    data[0].loc[0,field] = value
    with pytest.raises(ValueError):
        effects.joint_effects(*data)


def test_earlier_or_later_peak_uses_absolute_lag(data):
    scores, exposure, comparisons = data
    selected = (scores.arm=="delivered") & (scores.huc=="07110006")
    day = pd.to_datetime(scores.loc[selected,"observed_peak_day"])
    scores.loc[selected,"peak_day"] = (day-pd.Timedelta(days=5)).dt.strftime("%Y-%m-%d")
    scores.loc[selected,"peak_lag_days"] = -5
    control = (comparisons.control=="single") & (comparisons.huc=="07110006")
    ref = scores.loc[(scores.arm=="single") & (scores.huc=="07110006"),"peak_lag_days"].item()
    comparisons.loc[control,"delta_abs_lag"] = 5-abs(ref)
    row = effects.joint_effects(*data).set_index("huc").loc["07110006"]
    assert row.timing_worse and not row.joint_gain


def test_rerun_uses_locked_controls(tmp_path):
    import json
    dirs = [tmp_path/"old",tmp_path/"new"]
    zone = "071100060101"
    for idx,root in enumerate(dirs):
        folder = root/"swat"/zone[:8]/"policy"
        folder.mkdir(parents=True)
        path = folder/(zone+".csv")
        df = pd.DataFrame({"single":1.,"delivered":float(idx)}, index=YEAR_DAYS)
        df.to_csv(path,index_label="date")
        (folder/"decisions.json").write_text(json.dumps({zone:{"sha256":digest(path)}}))
    assert changed_zones(*dirs,zone[:8])=={zone}
    df["single"] += 1.
    df.to_csv(path,index_label="date")
    with pytest.raises(ValueError, match="changed"):
        changed_zones(*dirs,zone[:8])
    (folder/"decisions.json").write_text(json.dumps({zone:{"sha256":digest(path)}}))
    with pytest.raises(ValueError, match="Control"):
        changed_zones(*dirs,zone[:8])
