import json
from pathlib import Path

import numpy as np
import pytest

from ecodata.mf67_conductivity import screen_k, ncat_height

HERE = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/mf67"


def record(name="W"):
    return dict(well=name, longitude=0., latitude=0., screen_bottom_m=3., screen_top_m=7.,
                aquifer="A", material="sand", vertical_datum="NAVD88", uncertainty_m=.1,
                position_uncertainty_m=1., source="well report", unit="ft/d", k=3.,
                effective_horizontal_k_evidence=dict(
                    well=name, reviewed=True, source="test upscaling record", axis="horizontal",
                    row0=0, col0=0, dx_m=250, dy_m=250, aquifer="A", material="sand",
                    k_m_day=3*.3048))


def screen(records, reserved=()):
    return screen_k(records, crs="EPSG:3857", west=-125, north=125, dx=250, dy=250,
                    active=np.ones((1,1)), top=np.array([[10.]]), bottom=np.zeros((1,1)),
                    primary=np.ones((1,1)), aquifer="A", material="sand",
                    vertical_datum="NAVD88", reserved=reserved)


def test_qualified_pair_does_not_trigger_delivery():
    result = screen([record()])
    assert result["status"] == "ready_for_review"
    assert result["accepted"][0]["k_m_day"] == pytest.approx(.9144)
    assert result["accepted"][0]["model_k_m_day"] == 1


@pytest.mark.parametrize("changes,reason", [
    (dict(material="transition"), "wrong_or_unknown_aquifer"),
    (dict(aquifer="B"), "wrong_or_unknown_aquifer"),
    (dict(vertical_datum="NGVD29"), "vertical_datum"),
    (dict(screen_bottom_m=.08), "screen_not_contained"),
    (dict(screen_top_m=None), "screen_not_contained"),
    (dict(k=-9999), "invalid_k_or_units"),
    (dict(unit="m2/day"), "invalid_k_or_units"),
    (dict(k=np.nan), "invalid_k_or_units"),
    (dict(longitude=.02), "outside_active_grid"),
    (dict(position_uncertainty_m=125), "ambiguous_cell"),
    (dict(effective_horizontal_k_evidence=None), "point_scale_only"),
    (dict(effective_horizontal_k_evidence={"reviewed":True}), "unverified_effective_k"),
    (dict(k=2), "unverified_effective_k"),
])
def test_rejects_mismatched_measurements(changes,reason):
    result = screen([dict(record(), **changes)])
    assert not result["accepted"]
    assert reason in result["records"][0]["reasons"]


def test_overlap_and_reserved_sites_are_not_averaged():
    assert not screen([record()],reserved=["W"])["accepted"]
    assert not screen([record(),record("V")])["accepted"]
    with pytest.raises(ValueError):
        screen([record(),record()])


def test_ncat_requires_matching_height_location_and_units():
    receipt = dict(srcVertDatum="NGVD29", destVertDatum="NAVD88", srcDatum="NAD83(2011)",
                   destDatum="NAD83(2011)", heightUnits="m", srcLat=35., srcLon=-82.,
                   srcOrthoht=501., destOrthoht=500.98, sigOrthoht=0.03)
    assert ncat_height(receipt,35.,-82.,501.) == (500.98,.03)
    for k, value in (("srcLat",34), ("srcOrthoht",502), ("heightUnits","ft"), ("sigOrthoht",-1)):
        with pytest.raises(ValueError):
            ncat_height(dict(receipt, **{k:value}),35.,-82.,501.)


def test_real_trials_have_no_cell_scale_evidence():
    report=json.loads((HERE/"verification.json").read_bytes())
    checked=report["checks"]
    assert len(checked["records"]) == len(report["inputs"]) == 10
    assert report["point_matches"] == 2 and not checked["accepted"]
    assert all("point_scale_only" in row["reasons"] for row in checked["records"])
    assert "ambiguous_cell" in checked["records"][0]["reasons"]
    assert "screen_not_contained" in checked["records"][2]["reasons"]
    base=json.loads((HERE/"baseline.json").read_bytes())
    old=json.loads((HERE.parent/"mf66/baseline.json").read_bytes())
    assert base["normal"] and base["exit"] == 0
    for key in ("head_sha256","budget_sha256","inputs"):
        assert base[key] == old[key]
    assert report["rmse_m"] == pytest.approx(.8982434351786424)
