"""Check that baseline well evidence cannot silently turn into a fusion win."""
import json
from pathlib import Path

import pytest

from tools.downstream import mf6_independent_well as check

POINT = {"type": "Point", "coordinates": [-82.6283333333333, 35.3027777777778]}
DATUM = "North American Vertical Datum of 1988"


def station(**changes):
    p = dict(id=check.SITE, site_type_code="GW", aquifer_type_code="U", aquifer_code="100RGLT",
             vertical_datum="NAVD88", vertical_datum_name=DATUM, well_constructed_depth=58,
             hole_constructed_depth=70, altitude=2147.5, altitude_accuracy=0.09)
    return {"id": check.SITE, "properties": dict(p, **changes)}


def test_interval_is_not_hole_depth_or_model_top():
    site = check.check_well(station(), DATUM, 636, 651)
    assert site["screen_bottom_m"] == pytest.approx((2147.5-58)*.3048)
    assert site["screen_top_m"] == pytest.approx((2147.5-15)*.3048)
    with pytest.raises(ValueError):
        check.check_well(station(), DATUM, 637, 651)
    with pytest.raises(ValueError):
        check.check_well(station(), DATUM, 636, 649)


@pytest.mark.parametrize("bad", [{"vertical_datum": "NGVD29"}, {"aquifer_code": "367KNOX"},
                                 {"aquifer_type_code": "C"}, {"well_constructed_depth": 70}])
def test_datum_or_lithology_mismatch(bad):
    with pytest.raises(ValueError):
        check.check_well(station(**bad), DATUM, 630, 651)


def record(day, **changes):
    p = dict(monitoring_location_id=check.SITE, parameter_code="72019", statistic_id="00003",
             unit_of_measure="ft", approval_status="Approved", qualifier=None, time=day, value="20")
    return {"geometry": POINT, "properties": dict(p, **changes)}


def daily(rows):
    return check.daily({"numberReturned": len(rows), "features": rows, "links": []}, POINT)


def test_missing_estimated_and_extreme_statistics_cannot_fill_a_month():
    rows = [record(f"{year}-{month:02d}-01") for year in range(1985, 2016) for month in range(1, 13)]
    rows.extend([record("1995-01-02", qualifier=["ESTIMATED"], value="25"),
                 record("2007-03-01", statistic_id="00001", value="100")])
    aggregate = daily(rows)
    assert aggregate["accepted"] == 372
    assert aggregate["mean_depth_m"] == pytest.approx(20*.3048)
    with pytest.raises(ValueError, match="calendar month"):
        daily(rows[1:])
    with pytest.raises(ValueError, match="Repeated"):
        daily(rows + [rows[0]])


def test_heldout_evidence():
    folder = Path(__file__).parents[1]/"docs/validation/downstream/followup/mf64"
    a = json.loads((folder/"baseline.json").read_bytes())
    v = json.loads((folder/"verification.json").read_bytes())
    assert a["normal"] and not a["fusion"] and a["exit"] == 0
    assert a["head_sha256"] == v["released_baseline_sha256"]
    assert v["independent_wells"] == v["steady_state_cases"] == 1
    assert v["fusion_comparisons"] == 0
    assert not v["glhymps"]["hydraulic_match_verified"]
    assert v["daily"]["accepted"] == 11218
    assert v["observed_head_m"] == pytest.approx(v["well"]["land_m"]-v["daily"]["mean_depth_m"])
    assert v["bias_m"] == pytest.approx(v["simulated_head_m"]-v["observed_head_m"])
    assert v["rmse_m"] == abs(v["bias_m"])
    assert v["calibration"]["files_checked"] == {"opt.pst": 75, "opt_res.csv": 75, "wl.csv": 75}
