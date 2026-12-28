"""Offline re-score of the third WRF station panel from the four native arms."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/wrf4"


def test_wrf4_stations():
    a = pd.read_csv(OUT/"pairs.csv")
    ledger = pd.read_csv(OUT/"coverage.csv")
    assert len(json.loads((OUT/"weather.json").read_bytes())) == 12
    assert len(ledger) == 180 and not ledger.duplicated(["station", "cycle"]).any()
    assert len(a) == 4 * ledger.status.eq("paired").sum() == 688
    assert a.cycle.nunique() == 30 and a.station.nunique() == 6
    days = pd.read_csv(OUT.parent/"wrf3/changes.csv")
    assert set(a.cycle) == set(days.query("role == 'new_weather_process'").cycle)
    for p in ("expand_pairs", "extra_pairs"):
        old = pd.read_csv(OUT.parent/f"wrf3/{p}.csv")
        assert set(a.station).isdisjoint(old.station)
    assert not a.duplicated(["cycle", "station", "arm"]).any()
    assert a.distance_km.max() <= 24 and a.offset_minutes.abs().max() <= 10
    assert (pd.to_datetime(a.wrf_utc) == pd.to_datetime(a.cycle.astype(str), format="%Y%m%d") + pd.Timedelta(hours=3)).all()
    groups = a.groupby(["cycle", "station"])
    assert groups.arm.nunique().eq(4).all()
    for k in ("obs_C", "obs_m_s", "obs_utc", "row", "col"):
        assert groups[k].nunique().eq(1).all()


def test_wrf4_scores():
    a = pd.read_csv(OUT/"pairs.csv")
    scores = pd.read_csv(OUT/"scores.csv").rename(columns={"case": "cycle"}).set_index(["cycle", "arm"])
    assert scores.index.is_unique and len(scores) == 120
    for key in ("C", "m_s"):
        errors = (a["wrf_"+key] - a["obs_"+key])**2
        rmse = np.sqrt(errors.groupby([a.cycle, a.arm]).mean()).round(5)
        assert (scores["rmse_"+key].sort_index() == rmse).all()
        y = rmse.unstack()
        assert y.platform.equals(y.single)
        assert (y.platform < y.fixed).sum() == {"C": 20, "m_s": 14}[key]
        assert (y.trial < y.single).sum() == {"C": 11, "m_s": 15}[key]
        old = pd.read_csv(OUT.parent/"wrf3/changes.csv").query(
            "arm == 'trial' and reference == 'single' and role == 'new_weather_process'"
        ).set_index("cycle").sort_index()
        assert y.index.equals(old.index)
        better = (y.trial < y.single) & (old.sst_K < 0)
        assert better.sum() == {"C": 5, "m_s": 8}[key]
        consistent = better & (old["primary_"+key] < 0) & (old["extra_"+key] < 0)
        assert list(y.index[consistent]) == {
            "C": [20230207, 20230908, 20230915], "m_s": [20230103, 20231107]
        }[key]
