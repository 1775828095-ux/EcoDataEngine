import numpy as np
import pandas as pd
import pytest

from tools.downstream import pm25_risk as risk


def test_full_site_scale_is_retained():
    frame = pd.DataFrame(dict(background=np.ones(120), observed=np.zeros(120),
                              idw=np.ones(120), disagreement=np.zeros(120)))
    frame.loc[60,"background"] = 10
    frame.loc[61,"idw"] = 1.25
    frame.loc[61,"disagreement"] = 2
    high, other = risk.stratify(frame)
    assert high["days"]==1 and high["worsened"]==1 and high["severe"]==0
    assert high["cutoff"]==0 and other["days"]==59


def test_holdout_strata_and_site_audit():
    data = pd.read_csv(risk.HERE/"risk_sites.csv")
    source = pd.read_csv(risk.HERE/"post-root.csv")
    verified = risk.check(data,source)
    result = risk.summarize(data,verified)
    pd.testing.assert_frame_equal(result,pd.read_csv(risk.HERE/"risk.csv"),atol=1e-8)
    recent = result[result.year.isin([2022,2023])]
    assert recent.days.sum()==1920 and recent.severe.sum()==205
    assert recent[recent.band=="high"].better_with_severe_full_60.sum()==20
    for _, year in result.groupby("year"):
        assert year.iloc[0].min_excluding_one > year.iloc[1].max_excluding_one
    with pytest.raises(ValueError):
        risk.check(data.iloc[1:],source)
