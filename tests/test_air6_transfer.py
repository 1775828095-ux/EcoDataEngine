import numpy as np
import pandas as pd
import pytest

from tools.downstream import air6_replay as r


def panel():
    t = r.a.ref.STARTS["201801"]
    return pd.DataFrame(dict(site=list("ABC"),role="development",start_utc=t,
        end_utc=t+r.a.HOUR,longitude=[-97.,-97.1,-97.2],latitude=31.,
        observed=[10.,11.,12.],modeled=[8.,9.,10.])), t


def test_station_residual_requires_three_nearby_unseen_donors():
    dev,t = panel()
    delta,ids = r.correction(dev, "X", t, -96.9, 31.)
    assert delta == pytest.approx(2) and ids == "A|B|C"
    assert r.correction(dev.iloc[:2], "X", t, -96.9, 31.) == (0.,"")
    assert r.correction(dev,"X",t,-105.,31.) == (0.,"")
    with pytest.raises(ValueError):
        r.correction(dev, "B",t,-96.,31.)
    with pytest.raises(ValueError):
        r.correction(dev, "X",t+r.a.HOUR,-96.,31.)
    with pytest.raises(ValueError):
        r.correction(dev.assign(role="holdout"), "X",t,-96.,31.)


def test_no_target_label_used_or_first_hour_scored():
    dev,t = panel()
    dev = dev.assign(window="201801",model="example",status="paired")
    group = pd.DataFrame(dict(window="201801",model="example",site="X",
        utc=pd.date_range(t, periods=24, freq="h"),observed_ppb=np.arange(24),modeled_ppb=19.))
    coords = pd.DataFrame([dict(window="201801",site="X",longitude=-96.9,latitude=31.)]).set_index(["window","site"])
    rows = r.replay(dev,group,coords)
    assert len(rows)==23 and rows.utc.min()==t+r.a.HOUR
    changed = r.replay(dev,group.assign(observed_ppb=99.),coords)
    np.testing.assert_allclose(rows.estimate_ppb,21.)
    np.testing.assert_array_equal(rows.estimate_ppb,changed.estimate_ppb)
    with pytest.raises(ValueError):
        r.replay(dev,group.iloc[:-1],coords)



def test_archived_shifts_match_separate_raw_series():
    root = r.a.HERE.parent / "air6"
    def load(name, dates=None):
        return pd.read_csv(root / (name + ".csv"), dtype={"window":str, "year":str},
                           parse_dates=dates)
    dev = load("donors", ["start_utc","end_utc"])
    raw = load("../air5/paired", ["utc"])
    coords = load("targets").set_index(["window","site"])
    all_targets = set(coords.index.get_level_values("site"))
    assert coords.index.is_unique and len(all_targets) == 9
    assert set(dev.site).isdisjoint(all_targets)
    assert all_targets - set(raw.site) == {"TX-479-0016"}
    assert len(dev) == 333 and dev.status.eq("paired").sum() == 296
    assert raw.site.nunique() == 8
    rebuilt = r.replay(dev,raw,coords)
    assert len(rebuilt) == 41 * 23
    assert not rebuilt.duplicated(["model","site","utc"]).any()
    expected = load("evaluation", ["utc"]).fillna({"donors":""})
    pd.testing.assert_frame_equal(rebuilt,expected,rtol=1e-10,atol=1e-10)
    pd.testing.assert_frame_equal(r.metrics(rebuilt),load("summary"),rtol=1e-10,atol=1e-10)
