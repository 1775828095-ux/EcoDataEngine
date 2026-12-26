"""Reproduce the 2024 WRF cohort in a private dated copy of the 2023 templates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from . import wrf_round3_sources as inputs
else:
    import wrf_round3_sources as inputs

HERE = Path(__file__).resolve().parent
OLD = inputs.old
ROOT = HERE.parents[1]
ORIGIN_HASH = "318a287229633bd7979e07aff8b0210a1ce897b554dd3f831cf381e0dee66369"
LOCK_HASH = "d8d61e6370b0d928080ec36f9862802d119e83cad5cb13057f023cf351e80790"
WEATHER_HASH = "debc80e3b4e717c3f34adc6e4e33bcf5d7c908bf96e21b912fd80dfb133e45f0"
TEMPLATE_HASH = "da1a56031c5447d26e8375a8ee2a803fe09a0eb02b1efc31ecdf5f63b5f96726"
BUOY_HASH = "4aeda5998f790ed601630ca7598dafec0af3878d9e77ab298c4028a7422bedce"
MODULES = """archive asof baseline cycle expand_batch expand_fetch expand_report expansion
gfs input_audit oisst portable retro reviewed reviewed_report skin sst_history trial trial_report update""".split()
TEMPLATES = [f"wrf_{k}.py" for k in MODULES] + ["wrf_skin.sh", "wrf_d01.sh"]


def pin(path, expected):
    if OLD.digest(path) != expected:
        raise ValueError(f"source fingerprint changed: {path.name}")


def selection(root):
    inputs.protocol()
    pin(OLD.DOC/"platform_review.json", LOCK_HASH)
    pin(root/"origins.json", ORIGIN_HASH)
    cases = json.loads((root/"origins.json").read_text("utf8"))
    if tuple(cases) != inputs.DAYS:
        raise ValueError("changed calendar order")
    return tuple(day for day, row in cases.items() if row["status"]=="ACCEPTED")[:3]


def replace_once(body, before, after):
    if body.count(before) != 1:
        raise ValueError(f"unexpected W23 template for {before!r}")
    return body.replace(before, after)


def dated(name, body, days):
    """Change year identifiers, calendar, inventory hashes and paths only; keep scores and solver settings."""
    stem = Path(name).stem
    if stem == "wrf_d01":
        begin = body.index('case "${EDE_WRF_DAY')
        end = body.index('stamp="2023-')
        allowed = "".join(f"    {day}) month={day[4:6]}; day={day[6:]} ;;\n" for day in days)
        body = (body[:begin] + 'case "${EDE_WRF_DAY:-}" in\n' + allowed +
                '    *) echo "Unregistered UTC cycle" >&2; exit 2 ;;\nesac\n' + body[end:])
        body = body.replace("2023","2024")
    elif stem == "wrf_expansion":
        body = replace_once(body, OLD.PROTOCOL_HASH, inputs.PROTOCOL_HASH)
        body = replace_once(body, OLD.ORIGIN_HASH, ORIGIN_HASH)
        body = replace_once(body, "TARGET = 24", "TARGET = 3")
    elif stem == "wrf_expand_fetch":
        body = replace_once(body, "MAX_REQUESTS = 4800", "MAX_REQUESTS = 700")
        body = replace_once(body, "MAX_BYTES = 9 *", "MAX_BYTES = 2 *")
    elif stem == "wrf_expand_batch":
        # Keep importing the real repository, never an installed/older platform.
        repo = repr(ROOT.as_posix())
        body = replace_once(body, 'native = weather/"native"', 'native = Path(os.environ["W24_NATIVE"])')
        body = replace_once(body, 'str(HERE.parents[1]/"src")', f'str(Path({repo})/"src")')
        body = replace_once(body, 'str(HERE.parents[1]/"integrations/existing_air")',
                            f'str(Path({repo})/"integrations/existing_air")')
    elif stem in {"wrf_baseline","wrf_trial"}:
        body = replace_once(body, "_2023.psv", "_2024.psv")
        if stem == "wrf_trial":
            body = replace_once(body, OLD.PROTOCOL_HASH, inputs.PROTOCOL_HASH)
    elif stem == "wrf_input_audit":
        body = replace_once(body, "h2023.nc", "h2024.nc")
    elif stem in {"wrf_cycle","wrf_trial_report"}:
        body = replace_once(body, "W23_", "W24_")
    return body


def keep(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("changed run material: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(data)


def prepare(root, days):
    if tuple(days) != selection(root):
        raise ValueError("unexpected 2024 cycle list")
    manifest_pin = inputs.DOC/"templates.json"
    pin(manifest_pin, TEMPLATE_HASH)
    expected = json.loads(manifest_pin.read_text("utf8"))
    private = root/"runner"
    scripts = private/"tools/downstream"
    docs = private/"docs/validation/downstream/wrf"
    for folder in (scripts, docs):
        folder.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for name in TEMPLATES:
        source = HERE/name
        pin(source,expected[name]["original"])
        data = dated(name, source.read_text("utf8"), days).encode()
        if name != "wrf_expand_batch.py" and hashlib.sha256(data).hexdigest() != expected[name]["dated"]:
            raise ValueError(f"unexpected template conversion for {name}")
        keep(scripts/name, data)
        manifest[name] = {"original": OLD.digest(source), "dated": hashlib.sha256(data).hexdigest()}
    keep(private/"templates.json", (json.dumps(manifest, indent=2)+"\n").encode())
    for name in ("portable.json","platform_review.json","trial_protocol.md","trial_origins.json"):
        keep(docs/name, (OLD.DOC/name).read_bytes())
    keep(docs/"expand_protocol.md", inputs.PROTOCOL.read_bytes())
    keep(docs/"expand_origins.json", (root/"origins.json").read_bytes())
    return scripts


def environment(root, native, day):
    return dict(os.environ, EDE_WRF_DAY=day, ECODATA_DS_MAX_CALLS="0", PYTHONDONTWRITEBYTECODE="1",
                TEMP=str(root), TMP=str(root), TMPDIR=str(root), MPLCONFIGDIR=str(root/"mpl"),
                XDG_CACHE_HOME=str(root/"cache"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", W24_NATIVE=str(native), MPLBACKEND="Agg")


def run(root, native, command, until, report):
    if shutil.disk_usage(root).free < 32 * 1024**3:
        raise RuntimeError("reserve 32 GiB free")
    days = selection(root)
    scripts = prepare(root, days)
    def invoke(day, module, *args):
        if (root/"STOP").exists():
            raise RuntimeError("STOP marker present")
        subprocess.run([sys.executable, "-B", scripts/("wrf_"+module+".py"), *args],
                       env=environment(root,native,day), check=True, cwd=root)
    labels(root)
    keep(root/"runner/docs/validation/downstream/wrf/platform_buoy_sources.json",
         (root/"verification/inventory.json").read_bytes())
    if command == "run":
        invoke(days[0], "expand_batch",root,root,root,"--until",str(until))
    else:
        if report is None:
            raise ValueError("a fresh report directory is required")
        invoke(days[0], "expand_report",root,report.resolve())


def labels(root):
    weather = root/"weather.json"
    water = root/"verification/inventory.json"
    pin(weather,WEATHER_HASH)
    pin(water,BUOY_HASH)
    for inventory, sites in [(weather, (*inputs.archive.SITES,*inputs.EXTRA)), (water,inputs.history.SITES)]:
        for row, site in zip(json.loads(inventory.read_text("utf8")), sites, strict=True):
            if row["key"] != site:
                raise ValueError("wrong station order")
            if row["status"] == "AVAILABLE":
                path = root/f"GHCNh_{site}_2024.psv" if inventory == weather else water.parent/(site+".nc")
                pin(path,row["source"]["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("run","report"))
    cli.add_argument("root", type=Path)
    cli.add_argument("native", type=Path)
    cli.add_argument("--until", type=int, choices=(1,2,3), default=1)
    cli.add_argument("--report", type=Path)
    opt = cli.parse_args()
    run(opt.root.resolve(strict=True), opt.native.resolve(strict=True), opt.command, opt.until, opt.report)
