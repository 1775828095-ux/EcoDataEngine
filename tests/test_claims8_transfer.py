import numpy as np
import pandas as pd
import pytest

from tools.downstream import claims8_transfer as c


def trial():
    return pd.DataFrame(dict(year=2020, site=1, aqs="000000001", day=np.arange(60),
                             observed=2., background=1., idw=3., high=False, allowance=.2,
                             route="background", candidate=1., delivered=1., severe=False, product=False))


def test_candidate_changes_are_not_automatically_delivered():
    ref, arm = trial(), trial()
    arm.loc[1, ["candidate","severe","route"]] = [4., True, "second"]
    arm.loc[5, "route"] = "other"
    audit = c.compare_days(ref, arm, "random").iloc[0]
    assert audit.route == 2 and audit["values"] == 1
    assert audit.delivered_values == 0 and audit.introduced == 1
    assert audit.removed == 0


@pytest.mark.parametrize("fault", ["source", "duplicate", "short", "default"])
def test_different_days_inputs_and_outputs_cannot_enter_comparison(fault):
    ref, arm = trial(), trial()
    if fault == "source":
        arm.loc[0,"idw"] += .1
    if fault == "duplicate":
        arm.loc[0,"day"] = 1
    if fault == "short":
        arm = arm.iloc[:-1]
    if fault == "default":
        arm.loc[0,"delivered"] = 99.
    with pytest.raises((ValueError, AssertionError)):
        c.compare_days(ref, arm, "balanced")


def test_nonlocal_rule_needs_row_of_context():
    a = np.array([[1.1, np.nan], [1.1, 3.], [7.1, 3.], [7.1, 3.]],dtype="f4")
    expected, flags = c.oracle(a,np.rint(a))
    assert flags[:,0].tolist() == [False, True, True, False]
    assert np.isnan(expected[0,1]) and not flags[:,1].any()
    without_edge,_ = c.oracle(a[:2], np.rint(a[:2]))
    assert without_edge[-1,0] != expected[1,0]
    with_edge,_ = c.oracle(a[:3], np.rint(a[:3]))
    np.testing.assert_array_equal(with_edge[:2],expected[:2])


def test_large_grid_matches_source_and_computation():
    import json
    report = json.loads((c.HERE/"claims8/grid.json").read_bytes())
    data = json.loads((c.HERE/"mf68/verification.json").read_bytes())
    field, = [r for r in data["maps"] if r["sha256"] == report["sha256"]]
    source = field["grid"]
    assert report["count"] == source["rows"]*source["cols"]
    assert report["bytes"] == report["count"]*4
    assert 0 < report["changed"] <= report["blend"] <= report["valid"] == source["valid"]
    assert report["mask_mismatch"] == report["beyond_2ulp"] == 0
    seams = json.loads((c.HERE/"claims8/seams.json").read_bytes())
    assert seams["edges"] == (source["rows"]-1)//report["production_rows"]
    assert 0 < seams["value_changes"] <= seams["route_changes"] <= seams["eligible"]
