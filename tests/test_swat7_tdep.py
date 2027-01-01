"""TDep 2020 may create a separate scenario but may not extend the original record."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ecodata.models import swat7_tdep as dep


ROOT = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
ZONE = "071401030101"


def project(tmp_path, *, extra="1", zone=ZONE, pcp=ZONE):
    path = tmp_path / "07140103.zip"
    rows = ["NAM fixture", dep.HEADER, "1 yr 0 1960 60", ZONE]
    rows.extend("1 " * 60 + extra + " " + key for key in dep.SPECIES)
    with ZipFile(path, "x") as z:
        z.writestr("atmo.cli", "\r\n".join(rows))
        z.writestr("file.cio", "CLIMATE weather-sta.cli wgn dir pcp.cli tmp slr hmd wnd atmo.cli")
        z.writestr("weather-sta.cli", "Test\nNAME WGN PCP TMP SLR HMD WND WND_DIR ATMO_DEP\n"
                   f"{ZONE} wgn {ZONE}.pcp tmp sim sim sim sim {zone}")
        z.writestr("pcp.cli", f"Test\nPCP_FILE\n{pcp}.pcp")
        z.writestr(ZONE + ".pcp", f"{ZONE}.pcp\nNBYR TSTEP LAT LONG ELEV\n41 0 38.2 -91.72 312")
    return path


def test_only_new_directory_and_year(tmp_path, monkeypatch):
    source = project(tmp_path)
    original = source.read_bytes()
    path = tmp_path / "scenario"

    def sample(folder, points):
        assert points == {ZONE: (-91.72, 38.2)}
        return {ZONE: dep.annual_values(4., 6., .11, .35, 100.)}

    monkeypatch.setattr(dep, "sample", sample)
    dep.export_scenario(source, tmp_path, path)
    body = (path / "atmo.cli").read_bytes()
    fields = body.decode("ascii").splitlines()
    assert fields[2] == "1 yr 0 1960 61"
    for row, key, value in zip(fields[4:], dep.SPECIES, [.4, .6, .11, .35], strict=True):
        assert row.split() == ["1.0"]*60 + [f"{value:.9f}", key]
    note = json.loads((path / "forcing.json").read_bytes())
    assert note["same_source"] is False and note["mode"] == "sensitivity_hindcast_only"
    assert note["output_sha256"] == sha256(body).hexdigest()
    with pytest.raises(FileExistsError):
        dep.export_scenario(source, tmp_path, path)
    assert source.read_bytes() == original


@pytest.mark.parametrize("kwargs", [
    {"extra": "2"}, {"extra": "nan"}, {"extra": "1 1"},
    {"zone": "071401030102"}, {"pcp": "071401030102"},
])
def test_ambiguous_input_stops_before_publication(tmp_path, kwargs):
    path = tmp_path / "scenario"
    with pytest.raises(ValueError):
        dep.export_scenario(project(tmp_path, **kwargs), tmp_path, path)
    assert not path.exists()


def test_rejects_false_2020_and_wrong_fluxes(tmp_path):
    history = dep.read_project(project(tmp_path, extra=""))[0]
    with pytest.raises(ValueError, match="independent"):
        dep.render(history, {ZONE: (1., 1., 1., 1.)})
    with pytest.raises(ValueError, match="Different"):
        dep.render(history, {})
    for invalid in [0, float("inf"), float("nan"), -1]:
        with pytest.raises(ValueError):
            dep.annual_values(.1, .2, .3, .4, invalid)


def records(relative):
    with (ROOT / relative).open(encoding="utf8") as handle:
        return {row["huc"]: row for row in csv.DictReader(handle)
                if row.get("arm", "single") == "single"}


def test_all_deposition_tables_and_five_layers_checked():
    with (ROOT / "swat4/sources.csv").open(encoding="utf8") as stream:
        assert {row["file"][:-9]: row["sha256"] for row in csv.DictReader(stream)
                if row["file"].endswith("-2020.zip")} == dep.LAYERS
    current = records("swat7/coverage.csv")
    old = records("swat4/coverage.csv")
    catalog = records("swat6/manifest_check.csv")
    assert set(current) == set(catalog) and len(current) == 132
    assert sum(int(r["zones"]) for r in current.values()) == 5779
    assert {k for k, r in current.items() if r["previous_pilot"] == "1"} == set(old)
    for huc, row in current.items():
        assert row["same_source"] == "False" and row["original"] == catalog[huc]["nam_sha256"]
        assert row["zones"] == catalog[huc]["zones"] and int(row["inputs"]) == 4*int(row["zones"])
        if huc in old:
            assert row["derived"] == old[huc]["derived_atmo"]


def test_native_runs_checked_by_individual_digests():
    current = records("swat7/native.csv")
    old = records("swat4/2020/receipts.csv")
    assert set(current) == set(old) and len(current) == 4
    for huc, row in current.items():
        for key in ("site", "engine_sha256", "original_zip_sha256", "atmo_sha256", "flow_sha256", "LSU_sha256"):
            assert row[key] == old[huc][key]
        assert row["exit"] == "0" and row["same_source"] == "False" and row["success"] == "True"


def test_modified_grid_not_used(tmp_path):
    pytest.importorskip("rasterio")
    (tmp_path / "nh4_ww-2020.zip").write_bytes(b"not the EPA product")
    folder = tmp_path / "scenario"
    with pytest.raises(ValueError, match="Unexpected TDep"):
        dep.export_scenario(project(tmp_path), tmp_path, folder)
    assert not folder.exists()
