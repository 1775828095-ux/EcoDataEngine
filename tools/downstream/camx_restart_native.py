"""Run the pinned 01 UTC CAMx 7.40 experiment outside the original input tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

from netCDF4 import Dataset
import numpy as np

if __package__:
    from . import camx_public as public
else:
    import camx_public as public

digest = public.digest
PLAN = Path(__file__).resolve().parents[2] / "docs/validation/downstream/camx/restart_protocol.md"
PLAN_SHA = "48ce7dd593542969f371759c9eab5ad015c69a9e4fd364c423d7f68d845ec13d"
DECISION_SHA = "eeb0e81e834b3c7f7f4b5b041957e29ae1a187cd70e709323a1a29c626f013e3"
RECEIPT_SHA = "c681940d7018966ca23c0f32bfa61b081a1ba029bcd8faafca22d98567bdf151"
PREFIX = public.PREFIX + "20160610."
ARMS = ("original", "fixed", "full", "trial", "default")
DAY = "20160610"


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def source(root):
    if hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PLAN_SHA:
        raise ValueError("Changed 01 UTC research plan")
    run = root / "public740/runs/master05"
    if digest(run / "run.json") != RECEIPT_SHA:
        raise ValueError("Expected archived master05 receipt")
    return run, json.loads((run / "run.json").read_bytes())


def native_state(root, path):
    """Validate full binary layout, transform only for reporting, reproduce 01 UTC mass."""
    if __package__:
        from . import camx_restart_audit as audit
    else:
        import camx_restart_audit as audit
    run, receipt = source(root)
    met = receipt["days"][0]["inputs"]["Met3D_Grid(1)"]
    met_path = run / DAY / met["path"]
    if digest(met_path) != met["sha256"]:
        raise ValueError("Changed 01 UTC meteorology")
    with path.open("rb") as stream:
        field = audit.read_instant(stream)
    with Dataset(met_path) as ds:
        mass, ppb = audit.convert(field, ds)
        _, factor = audit.convert(np.ones_like(field), ds)
    return field, mass, ppb, factor


def build_control(root, folder, restart):
    run, receipt = source(root)
    day = receipt["days"][0]
    original = run / DAY / "CAMx.in"
    script = root / "public740/runfiles" / public.JOB
    text = public.control(script, 10, True, True)
    if digest(original) != day["control_sha256"] or original.read_text(encoding="ascii") != text:
        raise ValueError("Unexpected baseline control")
    text = text.replace("2016,06,10,0100,", "2016,06,10,0200,")
    if restart is not None:
        text = text.replace("Restart          = .false.", "Restart          = .true.")
        text = text.replace("2016,06,10,0000,", "2016,06,10,0100,")
        text = text.replace("../outputs/" + public.PREFIX + "20160609.inst", "../input.inst")
    files = {}
    for key, old in day["inputs"].items():
        path = (run / DAY / old["path"]).resolve(strict=True)
        rel = Path(os.path.relpath(path, folder)).as_posix()
        text = text.replace("'" + old["path"] + "'", "'" + rel + "'")
        if key == "Initial_Conditions" and restart is not None:
            key, path, rel = "Master_Grid_Restart", restart, "../input.inst"
        sha = digest(path)
        if (key != "Master_Grid_Restart" and sha != old["sha256"]) or text.count("'" + rel + "'") != 1:
            raise ValueError(f"Changed dependency {key}")
        files[key] = dict(path=rel, bytes=path.stat().st_size, sha256=sha)
    return text, files


WINDOW_SHA = "701feabd4f00f4d95f11703e888eacdce359e63ebab0e58c1aea4f10535b08fa"


def solve(root, out, arm, *, extended=False):
    if extended:
        plan = PLAN.parents[1] / "followup/camx_window.md"
        if arm not in ARMS[:4] or hashlib.sha256(plan.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != WINDOW_SHA:
            raise ValueError("Changed window or unexpected arm")
    root, out = root.resolve(), out.resolve()
    run, receipt = source(root)
    exe = root / "src.v7.40" / public.EXE
    if arm not in (*ARMS, "continuous") or digest(exe) != receipt["sha256"]:
        raise ValueError("Unexpected model or arm")
    folder = out / DAY
    folder.mkdir(parents=True)
    (out / "outputs").mkdir()
    report = dict(arm=arm, plan_sha256=PLAN_SHA, command=[str(exe)], exe_sha256=digest(exe),
                  previous_run_sha256=RECEIPT_SHA, completed=False)
    try:
        restart = None
        if arm != "continuous":
            if __package__:
                from . import camx_restart_audit as audit
            else:
                import camx_restart_audit as audit
            restart = out / "input.inst"
            original = run / "outputs" / (PREFIX + "inst")
            if digest(original) != audit.INSTANT:
                raise ValueError("Changed archived restart")
            if arm == "original":
                data, expected = original, audit.INSTANT
            else:
                lock = out.parent / "review/decision.json"
                if digest(lock) != DECISION_SHA:
                    raise ValueError("Changed frozen platform review")
                review = json.loads(lock.read_bytes())
                if review["plan_sha256"] != PLAN_SHA or review["arms"][arm]["solve_as"] != arm:
                    raise ValueError("Unexpected duplicate or unregistered arm")
                data = out.parent / "review" / (arm + ".inst")
                expected = review["arms"][arm]["sha256"]
            with restart.open("xb") as dest:
                dest.write(data.read_bytes())
            if digest(restart) != expected:
                raise ValueError("Changed restart input")
            _, mass, _, _ = native_state(root, restart)
            report.update(restart_mol=mass, restart_sha256=expected)
        control, report["inputs"] = build_control(root, folder, restart)
        end = 13 if extended else 2
        if extended:
            if control.count("2016,06,10,0200,") != 1:
                raise ValueError("Unexpected restart end time")
            control = control.replace("2016,06,10,0200,", "2016,06,10,1300,")
            report.update(window_sha256=WINDOW_SHA, end_utc=end)
        cfg = folder / "CAMx.in"
        cfg.write_text(control, encoding="ascii", newline="\n")
        report["control_sha256"] = digest(cfg)
        env = dict(os.environ, PATH=str(root / "cyg/bin") + os.pathsep + os.environ["PATH"],
                   HOME="/home/model", TMPDIR=".", TEMP=str(folder), TMP=str(folder),
                   LANG="C", LC_ALL="C", OMP_NUM_THREADS="1", NCPUS="1")
        deadline = time.monotonic() + 900
        while min(public.available_memory()) < 5120 and time.monotonic() < deadline:
            time.sleep(5)
        public.execute(exe, folder, env, report, True)
        log = (out / "outputs" / (PREFIX + "out")).read_text(encoding="ascii", errors="replace")
        if ("END SIMULATION" not in log or f"Date/time: 16/06/10 {end:02d}:00:00" not in log
                or "CB6R5" not in log or "Diagnostic Initialization Test Complete" in log
                or any(item["path"] not in log for item in report["inputs"].values())):
            raise ValueError("Incomplete execution or missing input in native log")
        if restart is not None and (digest(restart) != expected or not re.search(
                r"Read initial condition file at\s+100\.\s+16162\s+110\.\s+16162", log)):
            raise ValueError("Restart not read at 01 UTC")
        report["files"] = {suffix: digest(out / "outputs" / (PREFIX + suffix))
                           for suffix in ("out", "mass", "inst", "avrg.grd01.nc")}
        report["stdout_sha256"] = digest(folder / "stdout.log")
        report["completed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        save(out / "run.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("arm", choices=(*ARMS, "continuous"))
    cli.add_argument("--extended", action="store_true", help="Run the frozen 01–13 UTC window")
    args = cli.parse_args()
    solve(args.root, args.work / args.arm, args.arm, extended=args.extended)
