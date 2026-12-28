"""Headless live acceptance: drive the real desktop window offscreen with the live DeepSeek API.

Usage:
    python tools/live_desktop_run.py <data path> <model id> <output folder> [--execute] [--timeout 1800]

The script uses exactly the same Window methods as clicking the buttons:
start_workflow -> (auto) send_decision -> recommendations -> continue_recommendations.
It never enables the mock checkbox.  It records the status text, every
recommendation row, every visible issue and (optionally) the execution result.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _short(row):
    from ecodata.desktop.release_gate import selectable
    return dict(
        task=row.get("task"), name=row.get("name"), steps=list(row.get("steps", ())),
        selectable=bool(selectable(row)), advisory=bool(row.get("advisory_only")),
        station_baseline=bool(row.get("station_baseline")),
        grouped=bool(row.get("allow_grouped_regime_mutation")),
        release=(row.get("execution_release") or {}).get("status"),
        blockers=[b.get("reason") for b in (row.get("execution_release") or {}).get("blockers", ())][:6],
        source=row.get("recommendation_source") or row.get("source"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    # Never block on modal dialogs in an unattended run.
    QMessageBox.critical = staticmethod(lambda *a, **k: None)
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QMessageBox.information = staticmethod(lambda *a, **k: None)

    from ecodata.desktop.__main__ import Window
    app = QApplication([])
    window = Window()
    errors, logs = [], []
    original_error = window.error

    def capture_error(exc):
        errors.append("".join(traceback.format_exception(exc))[-4000:])
        try:
            original_error(exc)
        except Exception:  # noqa: BLE001
            pass
    window.error = capture_error
    original_log = window.log_event

    def capture_log(message, **kw):
        logs.append(str(message)[:2000])
        return original_log(message, **kw)
    window.log_event = capture_log

    window.mock.setChecked(False)
    if not window.effective_api_key():
        raise SystemExit("NO_API_KEY: DeepSeek key is not configured on this machine")
    window.set_decision_model(args.model)
    window.path.setText(args.path)
    started = time.time()

    def pump(predicate, limit):
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: loop.quit() if predicate() or time.time() - started > limit else None)
        timer.start(250)
        loop.exec()
        timer.stop()

    def idle():
        return (window.thread is None and not window.auto_run and not window.recommendation_review_busy
                and not window.batch_timer.isActive())

    window.start_workflow()
    # Wait until the automatic chain has finished and stays idle for a few seconds.
    stable = [0.0]

    def settled():
        if idle():
            stable[0] = stable[0] or time.time()
            return time.time() - stable[0] > 4
        stable[0] = 0.0
        return False
    pump(settled, args.timeout)
    recommend_seconds = round(time.time() - started, 1)
    rows = list(window.recommendation_rows)
    report = dict(
        path=args.path, model=args.model, recommend_seconds=recommend_seconds,
        status=window.recommendation_status.text(), button=window.search_button.text(),
        button_enabled=window.search_button.isEnabled(),
        rows=[_short(r) for r in rows],
        issues=[dict(problem=i.get("problem"), action=i.get("action")) for i in window.current_issues][:20],
        errors=errors,
    )
    rec_file = Path(window.task.name) / "algorithm-recommendation.json"
    if rec_file.exists():
        try:
            data = json.loads(rec_file.read_text(encoding="utf8"))
            receipt = data.get("receipt") or {}
            report["receipt_status"] = receipt.get("status")
            report["catalog"] = {k: receipt.get(k) for k in ("catalog_size", "catalog_offered", "catalog_coverage")
                                 if k in receipt}
            (out / "algorithm-recommendation.json").write_text(rec_file.read_text(encoding="utf8"), encoding="utf8")
        except Exception as exc:  # noqa: BLE001
            report["receipt_error"] = str(exc)
    if args.execute and window.search_button.isEnabled():
        before = time.time()
        window.result = None
        try:
            window.continue_recommendations()
        except Exception as exc:  # noqa: BLE001
            capture_error(exc)
        stable[0] = 0.0
        pump(lambda: settled() and (getattr(window, "result", None) is not None or errors), args.timeout * 2)
        result = getattr(window, "result", None)
        report["execute_seconds"] = round(time.time() - before, 1)
        report["executed"] = result is not None
        if result is not None:
            report["result_keys"] = sorted(result)[:40]
            report["files"] = [name for name, _ in result.get("files", [])][:40]
            report["processing_completed"] = result.get("processing_completed")
        report["errors"] = errors
        report["status_after"] = window.recommendation_status.text()
    report["log_tail"] = logs[-25:]
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "log_tail"}, ensure_ascii=False, indent=1, default=str)[:12000])
    window.close()


if __name__ == "__main__":
    main()
