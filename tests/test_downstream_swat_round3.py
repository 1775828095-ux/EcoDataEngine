"""Regression checks for the reopened SWAT+ roster and matched-day event evidence."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools/downstream"))
try:
    from swat_round3 import OLD, PRIMARY, check_primary, rows
    from swat_round3_events import FOLDER, FLUX, flux_windows
finally:
    sys.path.pop(0)


def test_roster_never_replaces_a_pending_or_old_case():
    queue = [dict(huc=h,external_recalls=0) for h in PRIMARY]
    selected = [dict(huc=h,site=str(i)) for i,h in enumerate(PRIMARY)]
    assert check_primary(queue,selected[::-1],[]) == selected
    with pytest.raises(ValueError):
        check_primary(queue,selected,[dict(station_id="1")])
    with pytest.raises(ValueError):
        check_primary(queue,selected[:-1],[])
    with pytest.raises(ValueError):
        check_primary(queue,selected+selected[:1],[])
    with pytest.raises(ValueError):
        check_primary(queue[::-1],selected,[])
    queue[1]["external_recalls"] = 1
    with pytest.raises(ValueError):
        check_primary(queue,selected,[])


def flux_file(path, mode=None):
    lines = ["test","jday mon day yr unit gis_id name "+" ".join(FLUX),"mm "*6]
    for d in range(1,10):
        for zone,value in [("a",1),("b",3),("outside",200)]:
            if mode=="gap" and zone=="a" and d==4:
                continue
            row = f"{d} 1 {d} 2019 1 0 sub_{zone} "+(f"{value} "*6)
            if d==4 and zone=="a":
                if mode=="duplicate":
                    lines.append(row)
                if mode=="calendar":
                    row=row.replace("4 1 4","4 1 3")
                if mode=="nan":
                    row=row.replace("sub_a 1","sub_a nan")
            lines.append(row)
    path.write_text("\n".join(lines),encoding="ascii")
    return path


def test_overlapping_windows_share_days_and_exclude_outside_units(tmp_path):
    anchors = dict(observed=pd.Timestamp("2019-01-07"),simulated=pd.Timestamp("2019-01-09"))
    result=flux_windows(flux_file(tmp_path/"lsu"),{"a","b"},anchors)
    for name in anchors:
        np.testing.assert_array_equal(result[name],np.full(len(FLUX),14.))


@pytest.mark.parametrize("mode",["gap","calendar","duplicate","nan"])
def test_bad_peak_window_is_never_imputed(tmp_path,mode):
    with pytest.raises(ValueError):
        flux_windows(flux_file(tmp_path/"lsu",mode),{"a","b"},dict(peak=pd.Timestamp("2019-01-07")))


def test_published_roster_keeps_the_reserve_outside_the_solved_sample():
    output = FOLDER/"swat3"
    eligible = rows(output/"eligible.csv")
    queue = rows(output/"screening.csv")
    previous = rows(OLD/"cases.csv")
    assert len(queue) == len({r["huc"] for r in queue}) == 53
    assert {r["huc8"] for r in previous}.isdisjoint(r["huc"] for r in queue)
    assert {r["huc"] for r in eligible} == {r["huc"] for r in queue if r["outcome"]=="selected"}
    for r in queue:
        r["external_recalls"] = int(r["external_recalls"])
    primary = check_primary(queue,eligible,previous)
    assert [r["huc"] for r in primary] == [r["huc"] for r in queue if r["allotted"]=="1"]
    scores = pd.read_csv(output/"scores.csv",dtype={"huc":str,"site":str})
    receipts = pd.read_csv(output/"receipts.csv",dtype={"huc":str,"site":str})
    assert set(scores.huc) == set(PRIMARY)
    assert len(scores)==len(receipts)==len(PRIMARY)*5
    assert not scores.duplicated(["huc","arm"]).any()
    assert scores[["huc","site","arm","run"]].equals(receipts[["huc","site","arm","run"]])
    assert receipts.exit.eq(0).all() and scores.max_rain_error_mm.le(.00051).all()
    for r in primary:
        subset=scores.loc[scores.huc.eq(r["huc"])]
        assert subset.site.eq(r["site"]).all() and subset.n.eq(int(r["eligible_days"])).all()
        for duplicate in subset.loc[subset.arm.ne(subset.run)].itertuples():
            assert duplicate.rmse == subset.set_index("arm").loc[duplicate.run,"rmse"]


def test_archived_event_comparisons_use_the_same_dates_and_flags():
    data = pd.read_csv(FOLDER/"swat3/peak_fluxes.csv",dtype={"huc":str})
    previous = pd.read_csv(FOLDER/"swat_summary.csv",dtype={"huc":str})
    assert len(data) == len(previous)*2
    for anchor, target in [("observed","observed_peak_date"),("simulated","single_peak_date")]:
        subset = data.loc[data.anchor.eq(anchor)].reset_index(drop=True)
        assert subset.date.equals(previous[target])
        assert subset.huc.equals(previous.huc) and subset.year.equals(previous.year)
        np.testing.assert_allclose(subset.delta_abs_maxima,previous.delta_abs_peak,rtol=1e-7)
        if anchor=="simulated":
            for arm in ("single","delivered"):
                excluded = subset[arm+"_all_days_eligible"].eq(0)
                assert excluded.equals(subset[arm+"_all_days_peak"].ne(subset.date))
                assert subset.loc[excluded,arm+"_all_days_flag"].notna().all()
        else:
            np.testing.assert_allclose(subset.delta_abs_day_error,
                                       previous.delta_abs_observed_day_error_m3s,rtol=1e-7)
