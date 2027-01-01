"""Run only the eight 2024 dates left after the initial WRF cohort and OISST screening."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from . import wrf_round3 as prior, wrf_published_audit as published
else:
    import wrf_round3 as prior, wrf_published_audit as published

DOC = prior.inputs.DOC.parent / "wrf17"
PROTOCOL_HASH = "30d366526d98a604a21d616b3277b8eb27aa2b1ce195fc93e3de8fb963c6e0a1"
ORIGIN_HASH = "a84bcfb6e9ecfdac0d2d7c7abc29112eb75de1a67d90daa71f0e4dccf9457690"


def serialized(value):
    return (json.dumps(value, indent=2) + "\n").encode()


def selected():
    protocol = DOC / "protocol.md"
    prior.pin(protocol, PROTOCOL_HASH)
    past = prior.selection(prior.inputs.DOC)
    days = tuple(protocol.read_text("utf8").split("```text\n")[1].split("\n```")[0].split())
    all_cases = json.loads((prior.inputs.DOC / "origins.json").read_bytes())
    remaining = tuple(day for day, row in all_cases.items() if row["status"] == "ACCEPTED" and day not in past)
    if len(days) != 8 or days != remaining:
        raise ValueError("Differing calendar or prior weather reused")
    pins = {day: all_cases[day] for day in days}
    if hashlib.sha256(serialized(pins)).hexdigest() != ORIGIN_HASH:
        raise ValueError("Changed first-stage OISST screening")
    return pins


def adapt(name, source, days):
    """Preserve the pinned W24 templates, with a new calendar and bounded resources."""
    body = prior.dated(name, source, days)
    edits = {
        "wrf_expansion.py": [(prior.inputs.PROTOCOL_HASH, PROTOCOL_HASH),
                             (prior.ORIGIN_HASH, ORIGIN_HASH), ("TARGET = 3", "TARGET = 8")],
        "wrf_trial.py": [(prior.inputs.PROTOCOL_HASH, PROTOCOL_HASH)],
        "wrf_expand_batch.py": [("32*1024**3", "64*1024**3"), ("32 GiB", "64 GiB")],
        "wrf_expand_fetch.py": [("MAX_REQUESTS = 700", "MAX_REQUESTS = 1600"),
                                ("MAX_BYTES = 2 *", "MAX_BYTES = 3 *"),
                                ("32*1024**3", "64*1024**3"), ("32 GiB", "64 GiB")],
    }
    for before, after in edits.get(name, ()):
        body = prior.replace_once(body, before, after)
    return body.encode()


def prepare(root, archive):
    if shutil.disk_usage(root).free < 64 * 1024**3:
        raise RuntimeError("Preserve 64 GiB free space before each stage")
    pins = selected()
    prior.labels(archive)
    template = prior.inputs.DOC / "templates.json"
    prior.pin(template, prior.TEMPLATE_HASH)
    hashes = json.loads(template.read_bytes())
    scripts = root / "runner/tools/downstream"
    docs = root / "runner/docs/validation/downstream/wrf"
    for folder in (scripts, docs, root / "sst"):
        folder.mkdir(exist_ok=True, parents=True)
    for day, record in pins.items():
        path = archive / "sst" / record["source"].split("/")[-1]
        published.validate_vintage(day, record, record["dates"], path)
        prior.keep(root / "sst" / path.name, path.read_bytes())
    manifest = {}
    for name in prior.TEMPLATES:
        path = prior.HERE / name
        prior.pin(path, hashes[name]["original"])
        code = adapt(name, path.read_text("utf8"), tuple(pins))
        prior.keep(scripts / name, code)
        manifest[name] = dict(original=hashes[name]["original"], dated=hashlib.sha256(code).hexdigest())
    prior.keep(root / "runner/templates.json", serialized(manifest))
    for name in ("portable.json", "platform_review.json", "trial_protocol.md", "trial_origins.json"):
        prior.keep(docs / name, (prior.OLD.DOC / name).read_bytes())
    prior.keep(docs / "expand_protocol.md", (DOC / "protocol.md").read_bytes())
    prior.keep(docs / "expand_origins.json", serialized(pins))
    prior.keep(docs / "platform_buoy_sources.json", (archive / "verification/inventory.json").read_bytes())
    return scripts


def run(root, archive, native, until, report):
    root.mkdir(exist_ok=True, parents=True)
    scripts = prepare(root, archive)
    env = prior.environment(root, native, next(iter(selected())))
    if report is None:
        args = [scripts / "wrf_expand_batch.py", root, archive, archive, "--until", str(until)]
    else:
        args = [scripts / "wrf_expand_report.py", root, report.resolve()]
    subprocess.run([sys.executable, "-B", *args], env=env, check=True, cwd=root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("native", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--until", type=int, choices=range(1, 9))
    mode.add_argument("--report", type=Path)
    opt = cli.parse_args()
    run(opt.root.resolve(), opt.archive.resolve(strict=True), opt.native.resolve(strict=True), opt.until, opt.report)
