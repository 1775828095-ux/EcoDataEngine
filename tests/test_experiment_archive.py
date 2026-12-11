import json
from ecodata.desktop import experiment_archive as archive


def configured(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"repository": "account/EcoDataEngine", "branch": "main"}))
    return archive.RunArchive(tmp_path)


def test_offline_run_survives_restart_and_sends_only_the_summary(tmp_path, monkeypatch):
    sender = configured(tmp_path)
    assert sender.enqueue(dict(mode="selected_operations", failed_tasks=[{"reason":"SECRET /private/input.csv"}],
        files=[("raw_data.csv", b"private source")], api_key="DO-NOT-UPLOAD"), "camx")
    name, = list((tmp_path / "pending").glob("*.md"))
    content = name.read_text(encoding="utf8")
    assert "camx" in content and "PARTIAL" in content
    assert not any(item in content for item in ("SECRET", "input.csv", "raw_data.csv", "DO-NOT-UPLOAD"))
    notices = []
    monkeypatch.setattr(archive, "credential", lambda _: None)
    sender.flush(notices.append)
    assert name.exists() and "待上传" in notices[-1]
    monkeypatch.setattr(archive, "credential", lambda _: "test-only")
    def fail(*args):
        raise OSError("No internet")
    monkeypatch.setattr(archive.RunArchive, "publish", staticmethod(fail))
    sender.flush(notices.append)
    assert name.exists()
    posted = []
    def receive(repo, branch, filename, content, token):
        posted.append((repo, branch, filename))
        return True
    monkeypatch.setattr(archive.RunArchive, "publish", staticmethod(receive))
    restarted = archive.RunArchive(tmp_path)
    restarted.flush(notices.append)
    restarted.flush(notices.append)
    assert posted == [("account/EcoDataEngine", "main", name.name)]
    assert not name.exists() and (tmp_path / "uploaded" / name.name).exists()


def test_execution_exception_is_recorded_without_its_message(tmp_path):
    sender = configured(tmp_path)
    sender.enqueue({}, "wrf", error=ValueError("Private detail"))
    path, = list((tmp_path / "pending").glob("*.md"))
    content = path.read_text(encoding="utf8")
    assert "FAILED" in content and "Private detail" not in content
