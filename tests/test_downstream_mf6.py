"""Separate published-run reproducibility from the unverified groundwater experiment."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.downstream import mf6_usgs_baseline as base, mf6_glhymps as gl, mf6_well_inventory as wells

ROOT = Path(__file__).resolve().parents[1]/"docs/validation/downstream/followup/groundwater"


def test_head_grid_respects_inactive_mask():
    a = np.array([[1e30, 4., 1.]])
    b = np.array([[1e30, 1., 5.]])
    domain = np.array([[0, 1, 1]])
    result = base.compare(a, b, domain)
    assert result["active"]==2 and result["bias_m"]==0.5
    assert result["rmse_m"]==pytest.approx(np.sqrt(12.5))
    with pytest.raises(ValueError):
        base.compare(a, b.T, domain)
    for bad in (np.nan, 1e30, -1e30):
        b[0,1] = bad
        with pytest.raises(ValueError):
            base.compare(a, b, domain)


def test_field_scale_and_units():
    assert gl.conductivity(-13., gl.FIELD)==pytest.approx(0.08466945984)
    assert gl.conductivity(-1180,"logK_Ice_x100_INT")==pytest.approx(gl.conductivity(-11.8, gl.FIELD))
    for bad in (-1180, -9999, 0., np.nan):
        with pytest.raises(ValueError):
            gl.conductivity(bad, gl.FIELD)
    with pytest.raises(ValueError):
        gl.conductivity(-10, "unknown")


def test_ambiguous_or_invalid_polygon_not_used():
    gp = pytest.importorskip("geopandas")
    transform = pytest.importorskip("rasterio.transform")
    from shapely.geometry import box, Polygon
    crossing = Polygon([(2,0),(3,1),(3,0),(2,1),(2,0)])
    frame = gp.GeoDataFrame({gl.FIELD:[-13., -11.8, -16.5]},
                            geometry=[box(0,0,3,1), box(1,0,2,1), crossing])
    hits, suspect, values = gl.raster(frame,(1,4),transform.from_origin(0,1,1,1))
    assert hits.tolist()==[[1,2,1,0]]
    assert suspect.tolist()==[[False,False,True,False]]
    assert np.isfinite(values).tolist()==[[True,False,False,False]]


def test_measurement_screen():
    feature = {"geometry":{"type":"Point","coordinates":[0., 0.]},
               "properties":{"monitoring_location_id":"USGS-123", "parameter_code":"72019",
                             "unit_of_measure":"ft","approval_status":"Approved",
                             "reading_type":"ReferencePrimary","qualifier":["Static"],
                             "time":"1999-05-01T00:00:00Z","day":1,"value":"10.0"}}
    def check(blocked=(), x=644955):
        return wells.candidate(feature, lambda *_:(x,1672785), np.ones((1,1)),blocked)
    assert check()[1]==("USGS-123",1999,0,0,"Unknown")
    assert check({"123"})[0]=="supplied_station"
    assert check(x=644954.99)[0]=="outside_active_domain"
    assert check(x=645205)[0]=="outside_active_domain"
    feature["properties"]["qualifier"]=["Pumping"]
    assert check()[0]=="quality_or_time"


def test_huc06_evidence():
    def report(name):
        return json.loads((ROOT/name).read_bytes())
    b, screen, grid = (report(n+".json") for n in ("audit","wells","glhymps"))
    assert b["normal"] and b["exit"]==0 and not b["observed_accuracy_assessed"]
    assert not b["fusion"] and not grid["model_overwritten"] and not grid["aquifer_match_confirmed"]
    assert b["against_published_simulation"]["active"] == grid["active"] == 1695168
    assert sum(grid[k] for k in ("unique","multiple_elsewhere","uncovered_elsewhere","suspect_envelope"))==grid["active"]
    assert screen["records"]==sum(screen["counts"].values())==50726
    assert screen["used_in_scoring"]==screen["verified_independent_head_count"]==0
    assert sum(screen["aquifer_types"].values())==screen["metadata_sites"]==44
    assert len(screen["unconfined_inventory"])==screen["aquifer_types"]["U"]==7
    for row in screen["unconfined_inventory"]:
        assert row["dates"]>=row["years"] and not row["same_as_supplied_cell"]
    if "MF6_LOCAL" in os.environ:
        p = Path(os.environ["MF6_LOCAL"])
        case = p/"baseline1"/"case"
        assert base.wells(p)==b["wells"]
        assert all(base.sha(case/k)==v for k,v in b["inputs"].items())
        assert base.sha(case/(base.MODEL+".hds"))==b["head_sha256"]
        domain = np.loadtxt(case/(base.MODEL+".idomain"), dtype=np.int32)
        diff = base.compare(base.read_head(case.parent/"usgs.hds"),
                            base.read_head(case/(base.MODEL+".hds")), domain)
        assert diff == pytest.approx(b["against_published_simulation"])
        with np.load(p/"gl_screen.npz") as saved:
            assert saved["common"].sum()==grid["unique"]
