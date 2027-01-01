"""Run the published NAM UMRB SWAT+ engine in a separate fresh folder per arm."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from zipfile import ZipFile

ENGINE = "817b633197b318343960ebdeb92504eea48df461c95136018de62de70d3568a0"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(p):
    return [line.split() for line in p.read_text(encoding="latin1").splitlines() if line.strip()]


def prepare(source, root):
    """Keep the published inputs. Never accept completion flags or results from the archive."""
    if not re.fullmatch(r"07[0-9]{6}", source.stem):
        raise ValueError("Require an original Upper Mississippi HUC8 ZIP")
    root.mkdir(parents=True, exist_ok=False)
    engine = root / (source.stem + "_swat.exe")
    with ZipFile(source) as z:
        # SWIFT/ contains a separate archived run, including same-named upstream files.
        names = [n for n in z.namelist() if not n.startswith("SWIFT/")]
        (root / "SWIFT").mkdir()
        if len(set(n.lower() for n in names)) != len(names):
            raise ValueError("Duplicate project files")
        for n in names:
            if not re.fullmatch(r"[A-Za-z0-9_+ .()-]+", n) or n.endswith((".", " ")):
                raise ValueError(f"Unexpected archive path {n!r}")
        if sum(m.file_size for m in z.infolist()) > 2**30:
            raise ValueError("Project exceeds extraction budget")
        recall = {x.split()[-1].lower() for x in z.read("recall.rec").decode("latin1").splitlines()[2:] if x.strip()}
        for n in names:
            if n.lower().endswith((".out", ".fin", ".log", ".swf", ".png", ".txt", ".csv")) and n.lower() not in recall:
                continue
            (root / n).write_bytes(z.read(n))
    if digest(engine) != ENGINE:
        raise ValueError("Unexpected executable version")
    if not all((root / n).is_file() for n in recall):
        raise ValueError("Missing upstream or point source input")
    return engine


def launch(engine, arm, archive, timeout=1800):
    root = engine.parent
    if digest(engine) != ENGINE or any((root / n).exists() for n in ("success.fin", "files_out.out", "basin_wb_yr.txt")):
        raise ValueError("Require the published engine and fresh run folder")
    meta = root.parent / (arm + ".json")
    trace = root.parent / (arm + ".log")
    files = {f.name: digest(f) for f in root.iterdir() if f.is_file()}
    record = dict(huc=archive.stem, archive_sha256=digest(archive), arm=arm, command=[engine.name],
                  time_sim=rows(root / "time.sim")[-1], inputs=files, success=False)
    meta.write_text(json.dumps(record, indent=2), encoding="utf8")
    t = time.monotonic()
    try:
        with trace.open("xb") as log:
            p = subprocess.run([str(engine.resolve())], cwd=root, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                               env={k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP", "WINDIR")
                                    if k in os.environ})
        record["exit"] = p.returncode
        outputs = ["success.fin", "files_out.out", "basin_wb_yr.txt"]
        record["outputs"] = {n: digest(root/n) for n in outputs if (root/n).is_file()}
        record["changed_inputs"] = [n for n, h in files.items() if not (root/n).exists() or digest(root/n) != h]
        record["success"] = (p.returncode == 0 and len(record["outputs"]) == len(outputs)
                             and "successfully completed" in (root/"success.fin").read_text(encoding="latin1").lower()
                             and not record["changed_inputs"])
    except (OSError, subprocess.TimeoutExpired) as e:
        record["failure"] = str(e)
    finally:
        record["seconds"] = round(time.monotonic() - t, 3)
        meta.write_text(json.dumps(record, indent=2), encoding="utf8")
    if not record["success"]:
        raise RuntimeError(f"Inspect {meta} and {trace}")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    opts = parser.parse_args()
    exe = prepare(opts.source, opts.work / opts.source.stem / "original")
    print(launch(exe, "original", opts.source)["seconds"])
