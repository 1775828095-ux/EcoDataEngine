from ecodata.algorithms import expansion_v5


def test_liif_catalogue_separates_missing_worker_source_and_checkpoint(tmp_path, monkeypatch):
    runtime = tmp_path / ".venv-capability-v5/Scripts/python.exe"
    monkeypatch.setattr(expansion_v5, "RUNTIME", runtime)
    monkeypatch.setattr(expansion_v5, "OUT", tmp_path / "artifacts")
    monkeypatch.setattr(expansion_v5, "ROOT", tmp_path)
    spec = expansion_v5.V5Plugin("liif").spec
    assert spec.status == "dependency_missing"
    assert "V5 Python runtime missing" in spec.notes and "liif_era5_local.pt" in spec.notes
    runtime.parent.mkdir(parents=True)
    runtime.touch()
    monkeypatch.setattr(expansion_v5, "_liif_imports", lambda *_: ("torch",))
    spec = expansion_v5.V5Plugin("liif").spec
    assert spec.status == "weights_missing"
    assert all(name in spec.notes for name in ("liif_era5_local.pt", "liif_training.json", "source_evidence.json", "torch"))
