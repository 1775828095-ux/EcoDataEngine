"""Language changes must not change the workspace's decisions or payloads."""
import re

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QInputDialog, QLabel

from ecodata.desktop import discovery, result_summary
from ecodata.desktop.__main__ import Window
from ecodata.desktop.i18n import english


@pytest.fixture
def window(tmp_path, monkeypatch):
    from ecodata.core import credentials
    monkeypatch.setattr(credentials, "load", lambda: "")
    monkeypatch.setattr(Window, "retry_experiment_archive", lambda self: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "language.ini"), QSettings.Format.IniFormat)
    view = Window(settings=settings)
    view.show()
    app.processEvents()
    yield view
    view.batch_timer.stop()
    view.thread = None
    view.close()
    app.processEvents()


def test_persists_language_without_storing_inputs(window):
    w = window
    assert w.language_button.text() == "English"
    w.path.setText("输入/气温.csv")
    w.api_key.setText("sample-not-a-key")
    w.language_button.click()
    assert w.language_button.text() == "中文"
    assert w.start_button.text() == "Start automatic processing"
    assert w.ui.settings.allKeys() == ["ui/language"]
    other = Window(settings=w.ui.settings)
    try:
        assert other.tabs.tabText(2) == "3  Results and downloads"
        assert other.language_button.text() == "中文"
    finally:
        other.close()
    assert w.api_key.text() == "sample-not-a-key"
    assert w.path.text() == "输入/气温.csv"


@pytest.mark.parametrize("model", list(discovery.MODELS))
def test_round_trip_does_not_reset_a_job(window, model):
    w = window
    w.set_decision_model(model)
    w.target_grid_input.setText("0.1,0.1")
    w.target_time_input.setCurrentText("3h")
    w.target_fmt_input.setCurrentIndex(3)
    w.dynamic_regime_check.setChecked(False)
    request = '{"source": "观测数据.csv", "value": "融合"}'
    w.decision_json.setPlainText(request)
    w.batch_timer.stop()
    w.detail.setPlainText(request)
    w.tabs.setCurrentIndex(1)
    ongoing = w.thread = object()
    scan = w.scan = {"rows": []}
    w.log_event("正在处理 1/3 · C1:fusion", algorithm=True)
    message = w.workflow_log.toPlainText()
    initial = w.model_button.text()
    w.language_button.click()
    assert not re.search("[一-龥]", w.model_button.text())
    assert "Processing 1 of 3" in w.workflow_log.toPlainText()
    w.language_button.click()
    assert w.model_button.text() == initial
    assert w.workflow_log.toPlainText() == message
    assert w.thread is ongoing and w.scan is scan and w.decision_model == model
    assert w.tabs.currentIndex() == 1
    assert w.target_grid_input.text() == "0.1,0.1"
    assert w.target_time_input.currentText() == "3h"
    assert w.target_fmt_input.currentData() == "CSV"
    assert not w.dynamic_regime_check.isChecked()
    assert w.decision_json.toPlainText() == request == w.detail.toPlainText()
    assert not w.batch_timer.isActive()


def test_generated_options_and_validation_details_keep_originals(window, monkeypatch):
    w = window
    w.language_button.click()
    rows = [dict(task="C1:fusion", title=title, rank=i+1, selected=not i,
                 source_type=kind, key=str(i), phase="mutation", parameters={},
                 reference_basis="PRIMARY_GRID_RECONSTRUCTION_PROXY",
                 metrics=dict(MAE=0.7, RMSE=1.23, count=12))
            for i, (title, kind) in enumerate([("保留单源", "单源"), ("加权融合", "融合")])]
    monkeypatch.setattr(result_summary, "candidate_options", lambda _: rows)
    w.set_candidate_options({"rows": rows})
    w.candidate_select.setCurrentIndex(1)
    assert "Fusion" in w.candidate_select.currentText()
    assert "1.23" in w.candidate_select.currentText()
    w.present_issues([dict(stage="输入检查", status="未通过", target="观测.csv",
                           problem="未提供目标网格、时间范围、垂直层和单位定义", action="核对输入文件")])
    w.problem_table.setCurrentCell(0, 0)
    assert "观测.csv" in w.issue_detail.toPlainText()
    assert "Target grid" in w.issue_detail.toPlainText()
    w.language_button.click()
    assert "核对输入文件" in w.issue_detail.toPlainText()
    assert w.problem_table.horizontalHeaderItem(1).text() == "状态"
    assert w.candidate_select.currentIndex() == 1
    assert w.candidate_select.currentData() == rows[1]
    assert "加权融合" in w.candidate_select.currentText()
    assert rows[0]["selected"] is True


def test_dialog_keeps_branch_keys_and_help_translates(window, monkeypatch):
    w = window
    w.language_button.click()
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: (args[3][1], True))
    assert w.ui.choice(w, "定向补样", "分组方式", ["站点", "工作表"]) == ("工作表", True)
    assert w.principles_button.dialog.windowTitle() == "How EcoData Engine works"
    for label in w.principles_button.dialog.findChildren(QLabel):
        assert not re.search("[一-龥]", label.text())
    assert english("正在扫描归档 · 站点观测.zip").endswith("站点观测.zip")
    assert english("RMSE 0.01 K") == "RMSE 0.01 K"


def test_inspection_log_and_open_views_follow_language_without_touching_json(window):
    raw = '{"description":"读取说明与依赖","file":"检查完成.json"}'
    window.detail.setPlainText(raw)
    window.auto_run = True
    window.wrf_nomination_running = True
    events = [
        "DeepSeek 文件分类 · 第 1/3 次尝试 · 已连接，等待思考结果 · 已等待 0 秒",
        "DeepSeek 文件分类 · 第 1/3 次尝试 · 已连接，正在思考 · 已等待 1 秒",
        "DeepSeek 文件分类 · 第 1/3 次尝试 · 正在生成结果 · 已等待 1 秒",
        "DeepSeek按需检查文件 · 第1轮",
        "DeepSeek file_tools · 第 1/3 次尝试 · 正在连接官网 · 已等待 0 秒",
        "DeepSeek file_tools · 第 1/3 次尝试 · 已连接，等待思考结果 · 已等待 0 秒",
        "读取说明与依赖 · README.md",
        "检查完成 · README.md · 6.6秒",
        "读取说明与依赖 · CMAQ-TEMP2-fusion-task.json",
        "检查完成 · CMAQ-TEMP2-fusion-task.json · 6.6秒",
    ]
    window.show_progress(events[0])
    window.language_button.click()
    for event in events[1:]:
        window.show_progress(event)
    views = [window.workflow_log, window.workflow_steps, window.wrf_nomination_view]
    for view in views:
        rendered = view.toPlainText()
        assert not re.search("[一-龥]", rendered)
        assert "Attempt 1 of 3" in rendered and "Round 1" in rendered
        assert "Check complete · CMAQ-TEMP2-fusion-task.json · 6.6 s" in rendered
        assert "file_tools" not in rendered
    assert window.workflow_status.text() == "Check complete · CMAQ-TEMP2-fusion-task.json · 6.6 s"
    assert window.detail.toPlainText().startswith(raw + "\nDeepSeek · File classification")
    window.auto_run = window.wrf_nomination_running = False
    window.tabs.setCurrentIndex(2)
    window.show_progress(events[4])
    assert "Connecting to the API" in window.result_cards.progress_log.toPlainText()
    window.language_button.click()
    for view in views:
        assert all(event in view.toPlainText() for event in events)
    assert window.detail.toPlainText().startswith(raw + "\n" + events[0])
    assert events[4] in window.result_cards.progress_log.toPlainText()
    window.language_button.click()
    assert window.detail.toPlainText().startswith(raw + "\nDeepSeek · File classification")
    assert not re.search("[一-龥]", window.workflow_log.toPlainText())


def test_streaming_status_from_transport_is_english_without_network():
    from io import BytesIO
    from ecodata.desktop.deepseek_transport import STAGES, read_reply, waiting

    for stage in [*STAGES, "file_tools", "registered_graph", "station_proposal"]:
        messages = []
        with waiting(messages.append, stage, 2, attempt_limit=5) as update:
            update("已连接，等待思考结果")
            read_reply(BytesIO(
                b'data: {"choices":[{"delta":{"reasoning_content":"sample"}}]}\n'
                b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n'
                b'data: [DONE]\n'
            ), update)
        translated = list(map(english, messages))
        assert len(translated) == 4
        assert all("Attempt 2 of 5" in line and "Elapsed " in line for line in translated)
        assert not re.search("[一-龥]", "\n".join(translated))
        for line, phase in zip(translated, ["Connecting", "waiting for a response", "reasoning", "Generating"]):
            assert phase in line


def test_inspection_labels_preserve_arbitrary_file_names_and_retry_details():
    path = "资料 包.zip!/气温/检查完成 · 数据核验.md"
    assert english(f"检查完成 · {path} · 12.0秒") == f"Check complete · {path} · 12.0 s"
    assert english(f"该文件暂不能读取 · {path} · 0.1秒") == f"Unable to read this file · {path} · 0.1 s"
    assert english(f"复用已核验的文件检查：read_header · {path}").endswith(path)
    assert english("列出工程目录 · 输入根目录") == "Listing the project directory · Input root"
    assert english("检查字段、单位与维度 · A.nc") == "Checking fields, units and dimensions · A.nc"
    assert english("DeepSeek 官网返回 HTTP 429 · 2 秒后自动重试（第 2/3 次）") == (
        "DeepSeek API returned HTTP 429 · Retrying in 2 s · Attempt 2 of 3")
    assert english("DeepSeek HTTP 401：密钥无效；共尝试 1 次，耗时 0.5 秒。") == (
        "DeepSeek HTTP 401: Invalid API key · Attempts: 1 · Elapsed 0.5 s")
