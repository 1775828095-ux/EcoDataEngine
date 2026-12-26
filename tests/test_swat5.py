"""No TDep diagnostic may promote a substituted or extrapolated NAM year."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools/downstream"))
try:
    from swat5_forcing import LAYERS, YEARS, ROOT, chronology, fields, grid_catalog, rows
    from swat5_scenario import SCENARIO, constant
    try:
        import swat5_boundaries
    except ImportError:
        swat5_boundaries = None
    from swat5_replay import CALENDAR, CASES, NEXT, same_station_review
finally:
    sys.path.pop(0)


def test_history_separates_repeated_regions_and_real_changes():
    history=np.ones((2,60))
    history[0,40:56:2]=0.8
    history[0,41:56:2]=1.2
    history[1,59]=0.9
    assert chronology(history)==dict(series=2,early_constant=2,late_equal_early=1,
        varying_in_2000_2015=1,max_mean_gap=0,within_rounding=2)


@pytest.mark.parametrize("sample",[np.zeros((2,61)),np.full((1,60),-1.),np.full((2,60),np.nan)])
def test_invalid_history_stops(sample):
    with pytest.raises(ValueError):
        chronology(sample)


def test_e00_packed_numbers_and_signs():
    assert fields(b"~!/I")==[b"1440"]
    assert fields(b'~^%.LW!!!!I ~^%.LW!!!!I')==[b"0.41343540000000E+04"]*2
    assert fields(b"-~1$I=8H~-~1$I=8H")==[b"-0.3402823E+39"]*2


def test_reject_unpinned_grid(tmp_path):
    (tmp_path/rows(ROOT/"sources.csv")[0]["file"]).write_bytes(b"substitute")
    with pytest.raises(ValueError):
        grid_catalog(tmp_path)


def test_full_deposition_audit_counts():
    counts=rows(ROOT/"chronology.csv")
    assert len(counts)==len({r["huc"] for r in counts})==132
    for key in ("early_constant","late_equal_early","within_rounding","varying_in_2000_2015","series"):
        assert sum(int(r[key]) for r in counts)==23116
    annual=rows(ROOT/"annual.csv")
    assert len(annual)==60
    assert [int(r["year"]) for r in annual if int(r["unequal_to_1960"])]==list(range(2000,2016))
    published=rows(ROOT/"sources.csv")
    assert len(published)==len({r["sha256"] for r in published})==len(YEARS)*len(LAYERS)
    checks=rows(ROOT/"crosscheck.csv")
    assert len(checks)==6*len(YEARS)
    assert all(int(r["matches_at_three_decimals"])<int(r["n"])==5779 for r in checks)


def test_roster_uses_only_exposed_sites_and_excludes_previous_batch():
    exposed={r["huc"]:r["site"] for r in rows(CALENDAR/"2014/rain_vs_flow.csv")
             if int(r["upstream_changes"])>0}
    earlier={r["huc"] for r in rows(CALENDAR/"2015/cases.csv")}
    assert set(CASES)==earlier
    entries=rows(ROOT/"register.csv")
    assert tuple(r["huc"] for r in entries)==NEXT
    assert not set(NEXT).intersection(earlier)
    assert all(exposed[r["huc"]]==r["site"] for r in entries)

def test_constant_input_distinguishes_unobserved_scenarios():
    pinned = rows(ROOT/"scenario_2020.csv")
    assert len(pinned)==len({(r["zone"],r["field"]) for r in pinned})==1161*4
    assert len({r["huc"] for r in pinned})==30
    assert all(r["scenario"]==SCENARIO and r["observed_2020"]=="False" and
               float(r["nam_2019"])==float(r["constant_2020"]) and
               float(r["constant_minus_epa"])==pytest.approx(
                   float(r["constant_2020"])-float(r["epa_tdep_2020"])) for r in pinned)
    assert all(int(r["observed_count"])==0 for r in rows(ROOT/"scenario_summary.csv"))


def test_constant_rejects_undocumented_changes():
    history=np.ones(60)
    history[55]=2
    assert constant(history)==1
    history[56]=2
    with pytest.raises(ValueError):
        constant(history)


def test_no_2020_replacement_in_authorized_cohort():
    assert not list(ROOT.rglob("atmo.cli"))
    assert not list(ROOT.rglob("*.zip"))


def test_coverage_weights_and_centers_do_not_include_holes():
    pytest.importorskip("shapely")
    cells=swat5_boundaries.cells
    x,y,s=-2950369.148,115686.836,4134.354
    def ring(left,right):
        a,b,c,d=x+s*left,x+s*right,y+s*left,y+s*right
        return [(a,c),(b,c),(b,d),(a,d),(a,c)]
    pieces=cells([ring(0,3),ring(1,2)])
    assert sum(r[2] for r in pieces)==pytest.approx(8*s*s)
    assert sum(r[3] for r in pieces)==8


def test_wbd_spatial_crosscheck():
    detail=rows(ROOT/"spatial.csv")
    assert len({r["zone"] for r in detail})==114
    assert {r["huc"] for r in detail}==set(NEXT)
    assert len(detail)==len({(r["zone"],r["year"],r["nam_field"]) for r in detail})==114*4*2
    assert all(bool(r["mass_div_100_diagnostic"])==r["nam_field"].endswith("_wet") for r in detail)
    for group in rows(ROOT/"spatial_summary.csv"):
        pairs=[r for r in detail if r["epa_field"]==group["epa_field"] and r["year"]==group["year"]
               and r[group["method"]]]
        assert len(pairs)==int(group["n"])
        matches=sum(np.round(float(r[group["method"]]),3)==float(r["nam"]) for r in pairs)
        assert matches==int(group["matches_at_three_decimals"])


def test_2015_historical_bindings_and_contrasts():
    import json
    import pandas as pd
    summary=json.loads((ROOT/"frozen.json").read_bytes())
    assert summary["year"]==2015 and summary["source_year"]==2014
    assert summary["historical_diagnostic"] and not summary["refitted"]
    new=ROOT/"2015"
    scores=rows(new/"scores.csv")
    receipts=rows(new/"receipts.csv")
    assert len(receipts)==len(scores)==15
    assert sum(int(r["n"]) for r in scores if r["arm"]=="delivered")==944
    for h in NEXT:
        runs=[r for r in receipts if r["huc"]==h]
        assert all(r["exit"]=="0" and r["policy_sha256"]==summary["policy_sha256"][h]
                   and r["previous_verified_control"]=="False" for r in runs)
        assert len({r["run"] for r in runs})==5
    combined=same_station_review(new)
    stored=pd.read_csv(new/"nine_sites.csv",dtype={"huc":str,"site":str})
    pd.testing.assert_frame_equal(stored,combined)
    assert combined.loc[combined.control=="single","paired_days"].sum()==2787
