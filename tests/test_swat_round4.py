"""Independent checks for the original and substitute forcing arms."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools/downstream"))
try:
    from swat_tdep_pilot import annual_values, append_year, PILOT, SPECIES, parse_annual
    from swat_round4_report import ARMS, roster, NEW, HERE, rows, ENGINE
finally:
    sys.path.pop(0)

OUT = HERE.parent / "swat4"


def test_wet_mass_conversion_and_dry_flux():
    assert annual_values((2, 5, 3, 7, 100)) == pytest.approx((0.2, 0.5, 3, 7))


@pytest.mark.parametrize("bad", [0., -1., float("inf"), float("nan")])
def test_invalid_annual_precipitation_rejected(bad):
    with pytest.raises(ValueError):
        annual_values((2, 5, 3, 7, bad))


def test_annual_replaces_only_trailing_undeclared_field():
    old = ("history\nNUM_STA TIMESTEP MO_INIT YR_INIT NUM_AA\n1 yr 0 1960 60\nstation\n"+
           "".join("1 "*61 + k + "\n" for k in SPECIES)).encode()
    data = (2., 3., 4., 5.)
    a, b, catalog, extras = parse_annual(append_year(old, {"station":data}))
    assert (a,b,extras)==(1960,2020,[])
    for key, val in zip(SPECIES, data, strict=True):
        assert catalog["station"][key]==(1.,)*60+(val,)
    for bad in [{"wrong":data},{"station":(1.,)*4},{"station":(0.,-1.,3.,4.)}]:
        with pytest.raises(ValueError):
            append_year(old,bad)


def test_original_archive_coverage_and_cohort():
    assert tuple(r["huc"] for r in roster()) == NEW
    coverage = rows(OUT/"coverage.csv")
    assert len(coverage) == len({r["huc"] for r in coverage}) == 30
    assert sum(int(r["stations"]) for r in coverage)==1161
    assert all(4*int(r["stations"])==int(r["tdep_2020_values"]) for r in coverage)
    assert {r["huc"] for r in coverage if r["enrolled"]=="1"}==set(PILOT)
    assert len({r["sha256"] for r in rows(OUT/"sources.csv")})==10


@pytest.mark.parametrize("year,sites,days,runs", [("2019",NEW,584,9), ("2020",PILOT,1190,15)])
def test_matched_sites_and_frozen_inputs(year,sites,days,runs):
    scores = rows(OUT/year/"scores.csv")
    receipts = rows(OUT/year/"receipts.csv")
    originals = {r["huc"]:r for r in rows(OUT/"coverage.csv")}
    assert {r["huc"] for r in scores} == set(sites)
    assert sum(int(r["n"]) for r in scores if r["arm"]=="single")==days
    assert len({(r["huc"],r["run"]) for r in receipts})==runs
    assert all(int(r["exit"])==0 and r["engine_sha256"]==ENGINE for r in receipts)
    for h in sites:
        comp=[r for r in scores if r["huc"]==h]
        logs=[r for r in receipts if r["huc"]==h]
        assert [r["arm"] for r in comp] == [r["arm"] for r in logs] == list(ARMS)
        assert len({r["n"] for r in comp})==1
        for key in ("observations_sha256","project_sha256","atmo_sha256","policy_sha256"):
            assert len({r[key] for r in logs})==1
        if year=="2020":
            assert all(r["atmo_sha256"]==originals[h]["derived_atmo"] and
                       r["original_zip_sha256"]==originals[h]["input_zip"]!=r["project_sha256"]
                       for r in logs)
            assert all(r["site"]==originals[h]["site"] for r in comp)
