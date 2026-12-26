"""Temporal transfer uses the same monitors, excludes gaps and preserves dates."""
from pathlib import Path
import numpy as np
import pandas as pd

from tools.downstream.pm25_midyear8 import match
from tools.downstream.pm25_midyear_audit8 import verify


def test_midyear_monitors():
    days = pd.date_range("2019-07-01", periods=366, freq="D")
    roster = pd.DataFrame(dict(aqs=[1,2,3],role=["target","first","second"],
                               latitude=40.,longitude=[-70.,-70.1,-70.2]))
    data = pd.concat([pd.DataFrame({"aqs":i,"POC":1,"Latitude":40.,"Longitude":x,
                                  "date":days,"Method Name":"M","Arithmetic Mean":float(i)})
                      for i,x in zip(roster.aqs,roster.longitude)])
    frame, _ = match(data,roster,2020,1)
    assert frame.grid_time.iloc[-1] == pd.Timestamp("2020-06-30")
    assert len(frame)==366 and np.allclose(frame.idw,2.2)
    missing, reason = match(data[~((data.aqs==3)&(data.date.dt.year==2019))],roster,2020,1)
    assert missing is None and reason=="second_coverage_or_method"
    data.loc[data.aqs==2,"Longitude"]=-70.3
    assert match(data,roster,2020,1)==(None,"first_position")


def test_same_midyear_scores():
    folder=Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/pm8/midyear"
    pd.testing.assert_frame_equal(verify(folder),pd.read_csv(folder/"comparison.csv"))


def test_frozen_live_veto_is_optional_and_pointwise():
    from ecodata.algorithms import pm25_local as local

    x=np.full(4, 12.)
    pred={local.BASE:x,local.RATIO:x-1,"idw":x+np.array([-1.,0.,2.,-.5])}
    model=dict(method=local.METHOD,scale=2.,upper=16.,typical=1.,drift=-1,live="idw",
               historical_ratios=[local.RATIO],parents=[local.RATIO,"idw"])
    base=local.guarded(model,local.RATIO,pred)
    assert (base<x).all()
    model["require_live_agreement"]=True
    checked=local.guarded(model,local.RATIO,pred)
    np.testing.assert_array_equal(checked, np.where(pred["idw"]<x,base,x))
    assert np.array_equal(local.guarded(model,"idw",pred),local.apply(model,x,pred["idw"]))
    del model["live"]
    np.testing.assert_array_equal(local.guarded(model,local.RATIO,pred),x)


def test_earlier_matched_delivery():
    from tools.downstream.pm25_agreement8 import compare
    folder=Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/pm8/earlier"
    tables=compare(folder)
    pd.testing.assert_frame_equal(tables,pd.read_csv(folder/"scores.csv"))
    dates=pd.read_csv(folder/"coverage.csv",dtype={"aqs":str})
    assert dates.aqs.nunique()==len(dates)==126
    assert (dates.original_year-dates.year).eq(2).all()
    used=dates[dates.included].set_index("aqs")
    assert len(used)==39
    for arm in ("prior","current","agreement"):
        daily=pd.read_csv(folder/arm/"daily.csv",dtype={"aqs":str})
        assert set(daily.aqs)==set(used.index)
        assert daily.groupby("aqs").day.max().sort_index().equals(used.test_end.sort_index())


def test_prior_policy_reconstructs_legacy_scale():
    from ecodata.algorithms import pm25_local as local
    x=np.full(80,12.)
    obs=x+np.repeat([.2,.5,4.,-4.],20)
    times=np.arange(80)
    active=local.fit(x,obs,times,policy="stable")
    assert set(active)=={"method","rows","days","scale","upper"}
    assert "require_live_agreement" not in local.fit(x,obs,times,policy="repeatable")
    assert local.fit(x,obs,times,policy="agreement")["require_live_agreement"]
    assert local.apply(active,x,x+1)[0] > local.apply(local.fit(x,obs,times),x,x+1)[0]


def test_midyear_sources_never_reuse_stations():
    folder=Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/pm8/fresh"
    for cohort in (folder,folder/"earlier"):
        support=pd.read_csv(cohort/"donor_support.csv")
        assert (support.no_donor+support.one_donor+support.two_or_more).equals(support.eligible_sites)
        assert support.two_or_more.sum()==0
        assert pd.read_csv(cohort/"roster.csv").empty
