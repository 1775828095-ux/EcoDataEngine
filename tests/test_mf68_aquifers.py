import io
import json
import struct
from zipfile import ZipFile

import pytest

from tools.downstream import mf68_aquifers as m, mf68_glhymps2 as g


def test_offline_manifest_and_source_fail_closed(tmp_path):
    path = tmp_path / "readme"
    with pytest.raises(FileNotFoundError):
        list(m.audit_maps(tmp_path, fetch=False))
    path.write_text("parameter definition changed", encoding="utf8")
    with pytest.raises(ValueError, match="Invalid cache"):
        list(m.audit_maps(tmp_path, fetch=False))


def test_sidecar_requires_review(tmp_path):
    pytest.importorskip("rasterio")
    path = tmp_path / "grid.map.zip"
    with ZipFile(path, "w") as data:
        data.writestr("grid.map", b"")
        data.writestr("grid.prj", b"changed projection")
    with pytest.raises(ValueError, match="sidecar"):
        m.inspect_archive(path, 250)


def test_entire_release_accounted_for():
    audit = json.loads((m.HERE/"mf68/verification.json").read_bytes())
    assert audit["readme_sha256"] == m.README_SHA
    expected = {m.ROOT+name+".map.zip": digest for name, (_, _, digest) in m.FILES.items()}
    assert {field["url"]: field["sha256"] for field in audit["maps"]} == expected
    assert len(audit["maps"]) == 6
    for field in audit["maps"]:
        grid = field["grid"]
        assert 0 < grid["positive"] <= grid["valid"] <= grid["rows"] * grid["cols"]
        assert grid["crs"] is None and "crs_not_embedded" in field["exclusions"]
        if grid["spacing_m"] == 250:
            assert field["quantity"] == "thickness"
            assert "thickness_is_not_conductivity" in field["exclusions"]
        if field["quantity"] == "transmissivity":
            assert field["readme_units"] == "m/d"
            assert {"transmissivity_is_not_conductivity", "readme_unit_conflict",
                    "coarser_than_target", "total_aquifer"} <= set(field["exclusions"])
    assert audit["verified_auxiliary_fields"] == audit["fusion_comparisons"] == 0


def test_baseline_and_observed_head_are_distinct_comparisons():
    native = json.loads((m.HERE/"mf68/baseline.json").read_bytes())
    prior = json.loads((m.HERE/"mf67/baseline.json").read_bytes())
    site = json.loads((m.HERE/"mf68/verification.json").read_bytes())["target"]
    reference = json.loads((m.HERE/"mf64/verification.json").read_bytes())
    assert native["normal"] and native["exit"] == 0 and not native["fusion"]
    for key in ("head_sha256", "budget_sha256", "solver_sha256", "inputs"):
        assert native[key] == prior[key]
    assert native["head_sha256"] == reference["released_baseline_sha256"]
    assert site["observed_head_m"] == reference["observed_head_m"]
    assert site["rmse_m"] == abs(site["simulated_head_m"] - site["observed_head_m"])
    assert site["rmse_m"] != native["against_published_simulation"]["rmse_m"]


def test_attribute_source_cannot_read_unavailable_geometry():
    archive = g.SplitArchive(io.BytesIO(b"DBF"), io.BytesIO(b"ZIP"))
    assert archive.read(3) == b"DBF"
    archive.seek(-65536, 2)
    assert archive.read(3) == b"ZIP"
    archive.seek(120000000)
    with pytest.raises(ValueError, match="unavailable"):
        archive.read(4)


def test_dbf_requires_whole_original_id_and_active_row():
    header = bytearray(769)
    struct.pack_into("<IHH", header, 4, 3, 769, 1738)
    header[-1] = 13
    columns = ["ID", "IDENTITY_", "OBJECTID_1", "GUM_K", "logK_Ferr_", "K_stdev_x1", "MEAN", "DD"]
    sizes = [10, 20] + [80]*20 + [107]
    for i, width in enumerate(sizes):
        start = 32*(i+1)
        if i < len(columns):
            name = columns[i].encode()
            header[start:start+len(name)] = name
        header[start+16] = width
    rows = [b" "*11 + name.ljust(20) + b" "*1707 for name in (b"USA_NC770", b"USA_NC7700", b"USA_NC770")]
    rows[0] = b"*" + rows[0][1:]
    count, found = g.selected_rows(io.BytesIO(header + b"".join(rows)), "USA_NC770")
    assert count == 3 and [row["index0"] for row in found] == [2]
    with pytest.raises(ValueError, match="Short DBF"):
        g.selected_rows(io.BytesIO(header + rows[1]), "USA_NC770")


def test_glhymps2_same_source_not_independent_measurement():
    evidence = json.loads((m.HERE/"mf68/glhymps2.json").read_bytes())
    assert evidence["records"] == 1803242
    assert not evidence["geometry_checked"]
    assert len(evidence["matches"]) == 1
    row = evidence["matches"][0]
    assert row["IDENTITY_"] == "USA_NC770"
    assert row["inherited"] and row["matches_old_log_after_rounding"]
