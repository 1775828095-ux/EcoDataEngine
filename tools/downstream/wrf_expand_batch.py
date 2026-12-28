"""Single-process, restartable W23 queue. Only run previously screened UTC dates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from . import wrf_expansion as plan
    from . import wrf_portable as portable
else:
    import wrf_expansion as plan
    import wrf_portable as portable

HERE = Path(__file__).resolve().parent


def stage_list(root, day, weather, buoys):
    run = root/day
    single = run/"single/run.tar"
    folder, trial = run/"review", run/"trial"
    stamp = datetime.strptime(day, "%Y%m%d")-timedelta(days=16)
    aux = root/"sst"/f"oisst-avhrr-v02r01.{stamp:%Y%m%d}.nc"
    native = weather/"native"

    def solve(mode, src, dest):
        return ("wrf_portable.py", mode, native, src, dest, "--wait-resources", "600")

    return [
        ("forcing", None, ("wrf_expand_fetch.py", root)),
        ("single", single, solve("single", run/"forcing", run/"single")),
        ("default_input", folder/"inputs/seed.tar",
         ("wrf_reviewed.py", "prepare", single, aux, folder)),
        ("trial_input", trial/"staged.json", ("wrf_trial.py", "prepare", root, trial)),
        ("review", folder/"model/run.tar", solve("review", folder/"inputs", folder/"model")),
        ("trial", trial/"model/run.tar", solve("trial", trial/"inputs", trial/"model")),
        ("default_readback", folder/"metrics/platform.json",
         ("wrf_reviewed.py", "verify", single, aux, folder, weather)),
        ("trial_readback", trial/"metrics/trial.json",
         ("wrf_trial.py", "verify", root, trial, weather, buoys)),
    ]


def audit(root, day):
    if __package__:
        from . import wrf_trial_report as report
    else:
        import wrf_trial_report as report
    directory = root/day
    metrics = directory/"trial/metrics"
    info = report.check_case(metrics, day)
    pins = json.loads(plan.ORIGINS.read_text("utf8"))
    if info["expansion_protocol_sha256"] != plan.PROTOCOL_HASH or info["origin"] != pins[day]:
        raise ValueError("changed selection receipt")
    for guest, location in zip(info["guests"], ("single", "review/model", "trial/model"), strict=True):
        path = directory/location
        if (guest["run_sha256"] != plan.digest(path/"run.tar")
                or guest["log_sha256"] != plan.digest(path/"run.log")):
            raise ValueError("native run changed")
    scores, pairs, buoys = report.scores_for_day(metrics, day, info)
    selected = [r for r in scores if r["qc"] == "passed"]
    if len(selected) != 4 or any(int(r["paired"]) == 0 for r in selected):
        raise ValueError("no common passed observations")
    return info, scores, pairs, buoys


def check_memory():
    deadline = time.monotonic()+600
    while portable.available_memory() < 4096:
        if time.monotonic() >= deadline:
            raise RuntimeError("memory gate expired")
        time.sleep(15)


def emit(root, day, stage, status, **data):
    event = dict(utc=datetime.now(timezone.utc).isoformat(), cycle=day, stage=stage, status=status, **data)
    with (root/"queue.jsonl").open("a", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False)+"\n")
    print(day, stage, status, flush=True)


def run_cycle(root, day, weather, buoys):
    env = dict(os.environ, EDE_WRF_DAY=day, ECODATA_DS_MAX_CALLS="0", PYTHONDONTWRITEBYTECODE="1",
               TEMP=str(root), TMP=str(root), TMPDIR=str(root), MPLCONFIGDIR=str(root/"mpl"),
               XDG_CACHE_HOME=str(root/"cache"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join((str(HERE.parents[1]/"src"), str(HERE.parents[1]/"integrations/existing_air"))))
    for stage, receipt, command in stage_list(root, day, weather, buoys):
        if (root/"STOP").exists():
            raise RuntimeError("STOP marker present")
        if shutil.disk_usage(root).free < 32*1024**3:
            raise RuntimeError("preserve 32 GiB free space")
        if receipt is not None and receipt.is_file():
            if stage in ("single", "review", "trial"):
                log = (receipt.parent/"run.log").read_text(errors="replace").splitlines()
                if "GUEST_EXIT=0" not in log or not log[0].startswith(f"EDE_WRF_DAY {day} mode {stage} "):
                    raise ValueError("incomplete native archive retained, inspect before resuming")
            emit(root, day, stage, "REUSED")
            continue
        check_memory()
        args = [sys.executable, "-B", str(HERE/command[0]), *map(str, command[1:])]
        emit(root, day, stage, "START", command=args)
        started = time.monotonic()
        with (root/"console.log").open("a", encoding="utf8") as log:
            print(day, stage, file=log, flush=True)
            result = subprocess.run(args, cwd=HERE.parents[1], env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        emit(root, day, stage, "OK" if not result.returncode else "FAILED",
             exit_code=result.returncode, elapsed_seconds=round(time.monotonic()-started, 2))
        result.check_returncode()


def run(root, weather, buoys, until):
    if not 1 <= until <= plan.TARGET:
        raise ValueError("until must be between 1 and the 24-process target")
    if os.name != "nt":
        raise RuntimeError("this queue uses the verified Windows WHPX backend")
    import msvcrt

    count = 0
    with (root/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for day in plan.eligible():
            if count >= until:
                break
            try:
                fresh = not (root/day/"trial/metrics/trial.json").is_file()
                if fresh:
                    run_cycle(root, day, weather, buoys)
                audit(root, day)
                count += 1
                emit(root, day, "complete", "VERIFIED" if fresh else "RECHECKED", validated=count)
            except Exception as exc:
                emit(root, day, "queue", "PAUSED", reason=str(exc)[:350], validated=count)
                raise
    if count != until:
        raise RuntimeError("insufficient accepted dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "weather", "buoys"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--until", type=int, default=1,
                        help="cumulative completed new cycles, from 1 to 24 (default 1)")
    options = parser.parse_args()
    run(options.root.resolve(), options.weather.resolve(), options.buoys.resolve(), options.until)
