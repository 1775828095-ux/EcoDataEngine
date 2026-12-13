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


def test_identification_truncation_queues_only_the_failed_stage(tmp_path):
    sender = configured(tmp_path)
    result = dict(mode="file_identification", stage="decision",
                  local={"artifacts": ["private.csv"]}, continuation={"status": "PASS"},
                  original_report=[{"report": [{"station_score_coverage": {"scored": 100}}]}])
    error = ValueError("DeepSeek 回复达到输出长度上限，未按完整判断处理 private.csv SECRET")
    assert sender.enqueue(result, "camx", error=error)
    path, = (tmp_path / "pending").glob("*.md")
    text = path.read_text(encoding="utf8")
    assert "运行入口：file_identification" in text and "处理状态：FAILED" in text
    assert "识别阶段：decision（资料判断）" in text and "失败原因：DeepSeek 回复达到输出长度上限" in text
    assert "失败任务数：1" in text and "交付产物数：0" in text
    assert not any(key in text for key in ("private.csv", "SECRET", "站点评分覆盖", "PASS"))


def test_identification_unknown_fields_are_private_and_archive_remains_opt_in(tmp_path):
    result = dict(mode="file_identification", stage="private/input.csv")
    assert not archive.RunArchive(tmp_path).enqueue(result, "secret", error="sensitive")
    assert not (tmp_path / "pending").exists()
    _, text = archive.summary(result, "secret", error="sensitive")
    assert "识别阶段：线上识别" in text and "详见本地检查记录" in text
    assert not any(value in text for value in ("input.csv", "secret", "sensitive"))


def test_identification_error_distinguishes_input_capacity_and_output_limit():
    result = dict(mode="file_identification", stage="file_classification")
    _, text = archive.summary(result, "cmaq", error="DeepSeek 拒绝了请求体大小（HTTP 413）")
    assert "文件分类" in text and "请求超出容量" in text and "输出长度" not in text
    _, text = archive.summary(dict(result, stage="file_tools"), "cmaq", error="工具调用回复不完整")
    assert "按需检查文件" in text and "回复达到输出长度上限" in text
