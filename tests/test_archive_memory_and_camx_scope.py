"""Safety limits on the eager fallback and the scope of template bindings."""
import zipfile
from types import SimpleNamespace

import psutil
import pytest

from ecodata.interface.engineering_upload import LocalUpload, scan_model_uploads
from ecodata.models.project_inventory import inspect_projects


def test_expanded_zip_is_budgeted_before_read_including_retained_bytes(tmp_path, monkeypatch):
    package = tmp_path / "pack.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data.csv", b"x" * 1000)
    source = SimpleNamespace(name="first.csv", getvalue=lambda: b"y" * 200)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=3100))
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda *_: pytest.fail("read before budget check"))
    with pytest.raises(ValueError, match="未匹配可用的流式工程适配器"):
        scan_model_uploads([source, LocalUpload(package.name, package)], include_all=True)


@pytest.mark.parametrize("closed", [True, False])
def test_only_literal_references_from_a_complete_heredoc_are_bound(tmp_path, closed):
    package = tmp_path / "job.zip"
    script = ("Chemistry_Parameters='outside.dat'\n"
              "cat << END > CAMx.in\n"
              " &CAMx_Control\n"
              " Chemistry_Parameters='chem.dat',\n"
              " Met2D_Grid(1)='$MET/day',\n"
              " /\n")
    if closed:
        script += "END\nOzone_Column='outside.dat'\n"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("run.job", script)
        archive.writestr("chem.dat", b"chem")
        archive.writestr("outside.dat", b"outside")
    project = inspect_projects([LocalUpload(package.name, package)], "camx")["projects"][0]
    assert not project["native_control_generated"] and not project["commands_executed"]
    if not closed:
        assert not project["bindings"] and project["unknown"]
    else:
        assert [(b["line"], b["status"]) for b in project["bindings"]] == [(4, "BOUND"), (5, "UNKNOWN")]
        assert all(b["activation"] == "UNKNOWN" for b in project["bindings"])
