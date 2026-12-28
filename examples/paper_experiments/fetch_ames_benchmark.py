"""Fetch unmodified official SWAT+ Ames_sub1 reference watershed from swat-model/swatplus."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "examples" / "swatplus_ames_benchmark"
DEST_OSU = ROOT / "examples" / "swatplus_osu_benchmark"
API_URL = "https://api.github.com/repos/swat-model/swatplus/contents/refdata/Ames_sub1"
API_URL_OSU = "https://api.github.com/repos/swat-model/swatplus/contents/refdata/Osu_1hru"
EXE_62 = ROOT / "runtime" / "swatplus-62.0.0.exe"
EXE_60 = ROOT / "runtime" / "rev60.5.7_64rel.exe"

# Exclude pre-generated simulation output files; keep pure model inputs & control files.
_OUTPUT_PREFIXES = (
    "basin_", "hru_", "aqu_", "res_", "channel_", "lsunit_", "ru_", "recall_",
)
_OUTPUT_FILES = {
    "area_calc.out", "checker.out", "co2.out", "crop_yld_aa.txt", "crop_yld_yr.txt",
    "deposition_aa.txt", "diagnostics.out", "erosion.out", "erosion.txt", "files_out.out",
    "fort.7777", "hydin_aa.txt", "hydout_aa.txt", "lu_change_out.txt", "mgt_out.txt",
    "reservoir_sed.txt", "sd_chanbud_aa.txt", "simulation.out", "success.fin",
    "wetland_aa.txt", "yield.out", ".testfiles.txt",
}


def _fetch_refdata(api_url: str, dest: Path, rel_path: str, force: bool = False) -> Path:
    manifest_path = dest / "source_manifest.json"
    if manifest_path.is_file() and not force:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    items = resp.json()
    saved = []
    for item in items:
        if item.get("type") != "file":
            continue
        name = item["name"]
        if name.startswith(_OUTPUT_PREFIXES) or name in _OUTPUT_FILES:
            continue
        dl_url = item["download_url"]
        r = requests.get(dl_url, timeout=30)
        r.raise_for_status()
        target = dest / name
        target.write_bytes(r.content)
        saved.append({
            "file": name,
            "bytes": len(r.content),
            "sha256": hashlib.sha256(r.content).hexdigest(),
            "url": dl_url,
        })
    manifest = {
        "source_repo": "https://github.com/swat-model/swatplus",
        "source_path": rel_path,
        "unchanged": True,
        "file_count": len(saved),
        "files": saved,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def fetch_ames(force: bool = False) -> Path:
    """Fetch official US Midwest Ames_sub1 watershed for SWAT+ 62.0.0."""
    return _fetch_refdata(API_URL, DEST, "refdata/Ames_sub1", force=force)


def fetch_osu(force: bool = False) -> Path:
    """Fetch official South Korea Osu_1hru river-routed watershed for SWAT+ 60.5.x."""
    return _fetch_refdata(API_URL_OSU, DEST_OSU, "refdata/Osu_1hru", force=force)


def smoke_run() -> None:
    folder = fetch_ames()
    work = ROOT / "output" / "paper_experiments" / "_ames_smoke"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(folder, work)
    (work / "source_manifest.json").unlink(missing_ok=True)
    # Trim simulation period to 2017-2018 (2 years) and turn off verbose carbon dump for fast hydrological smoke run
    (work / "time.sim").write_text(
        "time.sim: trimmed 2017-2018\nday_start  yrc_start   day_end   yrc_end      step  \n       1      2017       365      2018         0  \n",
        encoding="utf-8",
    )
    (work / "print.prt").write_text(
        "print.prt: fast hydro benchmark\n"
        "nyskip      day_start  yrc_start  day_end   yrc_end   interval  \n"
        "0           1               2017       365     2018         1         \n"
        "aa_int_cnt  \n0           \n"
        "csvout        use_obj_lbls  cdfout        \n"
        "n             y             n             \n"
        "crop_yld      mgtout        hydcon        fdcout        \n"
        "n             n             n             n             \n"
        "objects                  daily       monthly        yearly         avann\n"
        "basin_wb                     y             y             y             y  \n"
        "hru_wb                       y             n             n             n  \n",
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    proc = subprocess.run([str(EXE_62)], cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    elapsed = time.perf_counter() - t0
    print("RETURNCODE:", proc.returncode, "ELAPSED:", f"{elapsed:.2f}s")
    print("SUCCESS_FIN:", (work / "success.fin").exists())
    if (work / "success.fin").exists():
        print((work / "success.fin").read_text(errors="replace").strip())
    outputs = sorted(p.name for p in work.glob("*_wb_day.txt"))
    print("DAILY_OUTPUTS:", outputs)
    for out_name in outputs:
        lines = (work / out_name).read_text(errors="replace").splitlines()
        print(f"--- {out_name} (lines={len(lines)}) ---")
        for line in lines[:5]:
            print(line)


if __name__ == "__main__":
    smoke_run()
