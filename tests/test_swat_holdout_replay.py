"""A holdout year must never affect identities, graph selection, or training ratios."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "downstream"))
try:
    from swat_holdout_weather import hold_locations
    from swat_holdout_audit import frozen_arms, bind_transfer
    from swat_policy import local_inputs
finally:
    sys.path.pop(0)


def test_future_duplicates_and_moves_do_not_remove_development_sites():
    records = pd.DataFrame(dict(station_id=["g"]*5, latitude=[40.,40.,40.,40.,41.],
                                longitude=-87., time_utc=["2011","2012","2014","2014","2020"]))
    existing = records.iloc[:2]
    actual = hold_locations(records, existing)
    assert actual.time_utc.tolist() == ["2011","2012"]


@pytest.mark.parametrize("year",[2014, 2019])
def test_application_labels_are_ignored_and_changed_donors_cannot_be_substituted(tmp_path, year):
    dates = pd.date_range(f"{year-4}-01-01",f"{year}-12-31")
    src = tmp_path/"a.pcp"
    first_to_last = pd.date_range(dates[0], "2020-12-31")
    src.write_text("zone\nheader\n5 0 40 -90 100\n" + "".join(
        f"{d.year} {d.timetuple().tm_yday} 1.00\n" for d in first_to_last))
    loc = pd.DataFrame(dict(latitude=40., longitude=[-90.,-90.1,-90.2,-90.3]),index=list("abcd"))
    panel = pd.DataFrame(2.,index=dates,columns=loc.index)
    panel.loc[dates.year == year,"a"] = 995.
    frame, good, meta = local_inputs(src,panel,loc,dates=dates)
    assert frame.loc[dates.year == year,"observed"].isna().all()
    assert frame.grid_time.eq("2012-02-29" if year==2014 else "2016-02-29").sum()==1
    meta.update(accepted=True,proxy_train_days=365)
    report = dict(frozen_tree=dict(node_id="root",candidate_id="idw"),
                  global_best_candidate="idw",group_optimization=dict(recipes={}),
                  batch_review=dict(status="checked"),delivery_review=dict(recommended=True))
    first = frozen_arms(frame,good,report,meta,year)[0]
    assert (first.delivered==2.).all()
    next_year = str(year+1)
    new = pd.DataFrame({"other":11.,"a":999.,"b":5.},
                       index=pd.date_range(next_year+"-01-01",next_year+"-12-31"))
    kwargs = {} if year == 2019 else {"year":2015}
    extended, good = bind_transfer(frame,good,src,new,meta,**kwargs)
    frozen = frozen_arms(extended,good,report,meta,year)[0]
    assert len(frozen.loc[next_year]) == len(new)
    assert frozen.loc[next_year].eq(1.).all().all()
    pd.testing.assert_frame_equal(frozen.loc[dates],first)
    frame.loc[dates.year == year,"observed"]=77.
    with pytest.raises(ValueError,match="leaked"):
        frozen_arms(frame,np.ones(len(frame),bool),report,meta,year)
