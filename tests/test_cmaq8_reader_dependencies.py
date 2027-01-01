from pathlib import Path
import subprocess
import tomllib

import pytest

from ecodata.core.exceptions import SchemaError
from ecodata.models.adapters.ioapi_reader import CmaqIOAPIReader


def test_desktop_and_compatible_readers_agree():
    root = Path(__file__).resolve().parents[1]
    optional = tomllib.loads((root/"pyproject.toml").read_text(encoding="utf8"))["project"]["optional-dependencies"]
    reader, = optional["pnc"]
    assert reader in optional["verification"]
    for name in ("requirements-capability-v6.txt", "requirements-handoff-constraints.txt",
                 "requirements-verification.txt"):
        assert [v for v in (root/name).read_text(encoding="utf8").splitlines()
                if v.lower().startswith("pseudonetcdf==")] == [reader]
    assert ",pnc]" in (root/"Start_PySide.bat").read_text(encoding="utf8")


def test_legacy_reader_reports_runtime(monkeypatch, tmp_path):
    def fail(*args,**kwargs):
        return subprocess.CompletedProcess([],1,stderr=b"AttributeError: module 'unittest' has no attribute 'makeSuite'")
    import sys
    monkeypatch.setattr(subprocess,"run",fail)
    with pytest.raises(SchemaError, match="PseudoNetCDF==3.5.0"):
        CmaqIOAPIReader(sys.executable).inspect(tmp_path/"field.nc")
