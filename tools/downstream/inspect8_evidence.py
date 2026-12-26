"""Capture real offline file registration and verbatim end-of-run excerpts."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch


def tail(lines, model):
    if model=="modflow6":
        if lines[-1].strip()!="Normal termination of simulation.":
            raise ValueError("No MF6 normal termination")
        return [s for s in lines[-12:] if s.strip()][-5:]
    if model=="calpuff":
        block=[s for s in lines[-15:] if s.strip()]
        if not any("End of run --" in s for s in block) or not any(
                "Julian day: 269" in s and "Hour: 17" in s for s in block):
            raise ValueError("Missing CAPTEX 2 end time")
        return block[-6:]
    raise ValueError("Unknown case")


def run(mf6,cal,output):
    os.environ["ECODATA_SCRATCH_ROOT"]=str(output.absolute()/"temporary-v1")
    os.environ.update(QT_QPA_PLATFORM="offscreen",ECODATA_ARCHIVE_ENABLED="0",ECODATA_DS_MAX_CALLS="0")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont, QFontDatabase
    import inspect_evidence as archive
    app=QApplication([])
    if os.name=="nt":
        for name in ("msyh.ttc","msyhbd.ttc","consola.ttf","segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"])/"Fonts"/name))
        app.setFont(QFont("Microsoft YaHei",10))
    output.mkdir(exist_ok=False,parents=True)
    records=[]
    with patch.object(archive,"tail",tail):
        for model,case,data,log in [
            ("modflow6","HUC06",mf6/"case/mfsim.nam",mf6/"stdout.log"),
            ("calpuff","CAPTEX2-CALMET",cal/"SURF.DAT",cal/"cmet.lst"),
            ("calpuff","CAPTEX2-CALPUFF",cal/"CPUF.INP",cal/"CPUF.LST"),
        ]:
            records.append(archive.capture(output,model,case,data,log))
            print(case,records[-1]["registered"],flush=True)
    (output/"inspections.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",
                                           encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("mf6","cal","output"):
        cli.add_argument(k,type=Path)
    run(**vars(cli.parse_args()))
