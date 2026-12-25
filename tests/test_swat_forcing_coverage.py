"""Regression checks for atmospheric time axes and historical transfer controls."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "downstream"))
try:
    from swat_forcing_coverage import SPECIES, full_weather, parse_annual, point_coverage, verify_extension
    from swat_historical_transfer import CALENDAR, CASES, edit_coverage, freeze
finally:
    sys.path.pop(0)


def annual(years, values, station="A"):
    rows = ["source","NUM_STA TIMESTEP MO_INIT YR_INIT NUM_AA", f"1 yr 0 2018 {years}",station]
    rows.extend(f"{values} {key}" for key in SPECIES)
    return ("\n".join(rows)+"\n").encode()


def test_extra_field_is_not_a_year_and_header_changes_do_not_certify_it():
    source = annual(2,"1 2 2")
    first, last, data, extras = parse_annual(source, archival=True)
    assert (first,last) == (2018,2019)
    assert data["A"]["nh4_wet"] == (1.,2.)
    assert extras == [True]*4
    with pytest.raises(ValueError):
        parse_annual(source)
    altered = annual(3,"1 2 2")
    with pytest.raises(ValueError,match="repeat"):
        verify_extension(source,altered,sha256(altered).hexdigest())


def test_authorized_extension_needs_intact_history_and_verified_keys():
    old = annual(2,"1 2")
    new = annual(3,"1 2 3")
    assert verify_extension(old,new,sha256(new).hexdigest()) == 2020
    with pytest.raises(ValueError,match="digest"):
        verify_extension(old,new,"0"*64)
    for bad in [old,annual(3,"2 2 3"),annual(3,"1 2 3","B"),annual(3,"1 2 nan"),
                annual(3,"1 2 -1"),annual(3,"1 2"),new.replace(b"nh4_wet",b"no3_wet")]:
        with pytest.raises(ValueError):
            verify_extension(old,bad,sha256(bad).hexdigest())


@pytest.mark.parametrize("suffix,values",[("pcp","1"),("tmp","8 -2")])
def test_weather_is_a_complete_leap_year_with_no_duplicates(suffix,values):
    body = ("meta\nheader\nstation\n"+"".join(f"2020 {d} {values}\n" for d in range(1,367))).encode()
    assert full_weather(body,suffix,2020,2020)
    assert not full_weather(body.replace(b"2020 60 ",b"2020 59 "),suffix,2020,2020)
    assert not full_weather(body.split(b"2020 366 ")[0],suffix,2020,2020)
    assert not full_weather(body.replace(f"2020 60 {values}".encode(),b"2020 60 -99" if suffix=="pcp"
                                         else b"2020 60 -99 -99"),suffix,2020,2020)


def test_annual_point_sources_use_declared_years_and_finite_data():
    complete = ("title\n4\nJDAY MO DAY YRC OBJ NAME Q\n"
                +"".join(f"1 1 1 {y} ptsrc name 0.5\n" for y in range(2017,2021))).encode()
    assert point_coverage(complete)
    assert not point_coverage(complete.replace(b"2020",b"2019"))
    assert not point_coverage(complete.replace(b"0.5",b"nan"))
    assert not point_coverage(complete.replace(b"\n4\n",b"\n3\n"))


def test_policy_can_be_reproduced_but_not_overwritten(tmp_path):
    path = tmp_path/"decision.json"
    freeze(path,b"locked")
    freeze(path,b"locked")
    with pytest.raises(ValueError):
        freeze(path,b"changed")
    assert path.read_bytes() == b"locked"


def test_reference_on_unchanged_dates_does_not_certify_edits():
    dates = pd.date_range("2015-01-01", periods=3)
    held = pd.DataFrame(dict(single=[1.,2.,5.],delivered=[1.,3.,7.]),index=dates)
    missing = edit_coverage(held,pd.Series([1.],index=dates[:1]))
    assert missing["scored_changes"] == 0
    assert pd.isna(missing["edit_rmse_delivered"])
    partial = edit_coverage(held,pd.Series([1.,4.],index=dates[:2]))
    assert partial == {"scored_changes":1,"edit_rmse_single":2.,"edit_rmse_delivered":1.}


def test_archived_coverage_separates_declaration_and_physical_columns():
    table = pd.read_csv(CALENDAR/"2020/forcing_coverage.csv",dtype={"huc":str})
    assert len(table) == table.huc.nunique() == 132
    assert table.first_year.eq(1960).all() and table.last_year.eq(2019).all()
    assert table.trailing_fields.eq(table.stations*4).all()
    assert table.equal_to_last_declared.eq(table.trailing_fields).all()
    assert not table.covers_2017_2020.any()
    selected = table.loc[table.enrolled.eq(1)]
    assert len(selected) == 30 and selected.stations.sum() == 1161
    for column in ("pcp_complete","tmp_complete","point_sources_complete"):
        assert selected[column].eq(selected.stations).all()
        assert table.loc[table.enrolled.eq(0),column].isna().all()


def test_history_preserves_all_arms_and_excludes_unsupported_edits():
    folder = CALENDAR/"2015"
    def read(name):
        return pd.read_csv(folder/(name+".csv"),dtype={"huc":str,"zone":str,"site":str})
    review = json.loads((folder/"flow_review.json").read_bytes())
    lock = json.loads((folder/"summary.json").read_bytes())
    assert lock["historical_diagnostic"] and not lock["refitted"] and lock["source_year"] == 2014
    assert review["enrolled"] == review["verified"] == len(CASES)
    assert review["native_rechecked_arms"] == len(CASES)*5
    cases, scores = read("cases"), read("scores")
    assert set(cases.huc) == set(CASES) and cases.status.eq("verified").all()
    assert review["paired_days"] == cases.paired_days.sum()
    assert not scores.duplicated(["huc","arm"]).any()
    rmse = scores.pivot(index="huc",columns="arm",values="rmse")
    checks = read("comparisons").set_index(["huc","control"])
    for control in ("single","uniform","candidate","fixed"):
        expected = rmse.delivered-rmse[control]
        delta = checks.xs(control,level="control").delta_rmse.reindex(expected.index)
        assert (delta-expected).abs().lt(1e-9).all()
    zones = read("zone_audit").query("connected == 1")
    assert zones.scored_changes.le(zones.changed_days).all()
    assert zones.scored_changes.le(zones.proxy_n).all()
    assert zones.scored_changes.eq(0).equals(zones.edit_rmse_delivered.isna())
    assert zones.scored_changes.sum() == lock["upstream_scored_changes"]
    assert zones.changed_days.sum() == lock["upstream_changes"]
    linked = read("rain_vs_flow")
    missing = linked.upstream_changed_zones.eq(linked.upstream_changed_zones_missing_proxy)
    assert linked.loc[missing,"delta_upstream_proxy_rmse_mm"].isna().all()
