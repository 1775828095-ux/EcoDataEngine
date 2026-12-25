"""Read back one actual case file and one native log per model, without a network or a solver run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch


def tail(lines, model):
    if model == "wrf":
        useful = [s for s in lines if s.startswith(("Completed ", "GUEST_EXIT="))]
        assert useful[-1] == "GUEST_EXIT=0" and "Completed wrf" in useful
        return useful[-7:]
    if model == "swat_plus":
        useful = [s for s in lines if "Original Simulation" in s or "Execution successfully completed" in s]
        assert "Execution successfully completed" in useful[-1]
        return useful[-5:]
    assert model == "camx" and any("END SIMULATION" in s for s in lines)
    return [s for s in lines if s.strip()][-6:]


def capture(output, model, case, data, log):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QPlainTextEdit
    from PySide6.QtTest import QTest
    from ecodata.core import credentials
    from ecodata.desktop.__main__ import Window, discovery
    from ecodata.desktop.file_agent import scan_index

    # Keep the desktop user's credentials, preferences and archive out of the audit.
    with patch.object(credentials, "load", return_value=""):
        window = Window(settings=QSettings(str(output / "local.ini"), QSettings.IniFormat))
    window.resize(1280, 800)
    window.set_decision_model(model)
    window.path.setText(data.name)
    window.show()
    scanned, metrics = scan_index(str(data), progress=window.log_event, model=model)
    summary, choices = discovery.discover(scanned, model, task_goal="evaluate_gain")
    summary["task_requirements"] = window.task_requirements()
    window.show_scan((scanned, metrics, summary, choices))
    if not scanned.get("file_cards"):
        raise ValueError(f"No file registered for {case}")
    window.open_logs()
    QTest.qWait(450)
    name = f"{model}-{case}"
    if not window.grab().save(str(output / (name + "-index.png"))):
        raise OSError("Cannot save scan")
    window.close()

    raw = log.read_bytes()
    lines = tail(raw.decode("utf8", errors="replace").splitlines(), model)
    viewer = QPlainTextEdit()
    viewer.setReadOnly(True)
    viewer.setWindowTitle("Native log excerpts")
    viewer.setStyleSheet("font: 16px Consolas; padding: 18px; color: #e8fffc; background: #123331")
    viewer.setPlainText("\n".join([f"{model}   /   {case}   /   {log.name}", "", *lines]))
    viewer.resize(1160, 285)
    viewer.show()
    QTest.qWait(100)
    if not viewer.grab().save(str(output / (name + "-log.png"))):
        raise OSError("Cannot save log excerpt")
    viewer.close()
    return dict(case=case, model=model, file=data.name, registered=len(scanned["file_cards"]),
                file_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), log=log.name,
                log_sha256=hashlib.sha256(raw).hexdigest(), lines=lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swat", required=True, type=Path)
    parser.add_argument("--followup", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["ECODATA_ARCHIVE_ENABLED"] = "0"
    os.environ["ECODATA_DS_MAX_CALLS"] = "0"
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFontDatabase, QFont
    app = QApplication([])
    if os.name == "nt":
        fonts = Path(os.environ["WINDIR"]) / "Fonts"
        for file in ("msyh.ttc", "msyhbd.ttc", "consola.ttf", "segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(fonts / file))
        app.setFont(QFont("Microsoft YaHei", 10))
        if "Microsoft YaHei" not in QFontDatabase.families():
            raise RuntimeError("No CJK font available for desktop captures")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = []
    wrf = args.followup / "wrf/20230517/review"
    camx = args.followup / "camx/original/outputs"
    for row in [
        ("swat_plus", "07020010-2019", args.swat / "delivered/070200100606.pcp", args.swat / "delivered.log"),
        ("wrf", "20230517", wrf / "reviewed_sst.nc", wrf / "model/run.log"),
        ("camx", "20160610-02", next(camx.glob("*.avrg.grd01.nc")), next(camx.glob("*.out"))),
    ]:
        record = capture(args.output, *row)
        print(record["model"], record["file"], flush=True)
        cases.append(record)
    (args.output / "inspections.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf8")
