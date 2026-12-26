import numpy as np
import pandas as pd
import pytest

from tools.downstream import captex8_timing as timing


def test_inventory_and_joint_detection():
    detail, summary, windows=timing.calculate()
    assert len(windows)==645 and len(detail)==232
    assert detail.eligible.sum()==81 and detail.common.sum()==32
    got=pd.read_csv(timing.ROOT/"captex8/events.csv")
    pd.testing.assert_frame_equal(summary,got)
    assert detail.loc[~detail.common,"reviewed_time_error"].isna().all()


def test_miss_and_tie():
    g=pd.DataFrame(dict(start_utc=pd.date_range("1983-09-18",periods=3,freq="3h",tz="UTC"),
                  hours=[3]*3, observed=[1.,3.,3.], grid=[1.,2.,3.], blend=[0.,0.,0.], reviewed=[1.,0.,0.]))
    row=timing.timing(g)
    assert row["eligible"] and not row["common"] and np.isnan(row["blend_time_error"])
    g.loc[2,"blend"]=5.
    row=timing.timing(g)
    assert row["common"] and row["observed_ties"]==2 and row["reviewed_time_error"]==3
    g.loc[1,"start_utc"]=g.loc[0,"start_utc"]
    with pytest.raises(ValueError,match="Incompatible"):
        timing.timing(g)


def test_all_releases_nested_inventories():
    detail,summary,windows=timing.calculate(all_releases=True)
    assert len(windows)==976 and set(windows.release)=={1,2,3,4,5,7}
    assert detail.eligible.sum()==114 and detail.common.sum()==43
    pd.testing.assert_frame_equal(summary,pd.read_csv(timing.ROOT/"captex8expand/six/events.csv"))
    wide=summary.pivot(index="release",columns="arm",values="rmse")
    assert (wide.reviewed<wide.grid).sum()==3
    assert (wide.reviewed<wide.blend).sum()==2
    assert detail.loc[~detail.common,"reviewed_time_error"].isna().all()
