"""Inspect start fields without running or extracting anything from the official example ZIPs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

if __package__:
    from .air5_reference import STARTS
    from .cmaq_inventory import parse_head
else:
    from air5_reference import STARTS
    from cmaq_inventory import parse_head


def inspect_ic(stream, size, model, name):
    sample = stream.read(192 * 1024)
    meta = parse_head(sample, size)
    # CAMx test run 7.40 reports ITZON=0. Do not infer UTC from another time zone.
    starts = [ts for ts in STARTS.values() if ts.year == {"CAMx": 2019, "CMAQ": 2018}[model]]
    fields = ("SDATE", "STIME", "ITZON", "NCOLS", "NROWS", "NLAYS", "records", "fields")
    reasons = []
    if model == "CAMx" and meta.get("ITZON") != 0:
        reasons.append("time_zone_unverified")
    if model == "CMAQ" and (meta.get("NCOLS"), meta.get("NROWS"), meta.get("NLAYS")) != (459, 299, 35):
        reasons.append("not_12US1_shape")
    if meta.get("records") != 1:
        reasons.append("not_single_record")
    if "O3" not in meta.get("fields", "").split():
        reasons.append("no_O3")
    results = {}
    for t in starts:
        failures = list(reasons)
        if (meta.get("SDATE"), meta.get("STIME")) != (int(t.strftime("%Y%j")), int(t.strftime("%H%M%S"))):
            failures.append("wrong_start")
        results[t.isoformat()] = failures or ["complete_project_review_required"]
    return dict(model=model, member=name, header_bytes=len(sample),
                header_sha256=hashlib.sha256(sample).hexdigest(), file_bytes=size,
                metadata={key:meta[key] for key in fields if key in meta}, screening=results)


def examples(cmaq, camx):
    with zipfile.ZipFile(cmaq) as files:
        (ic,) = [e for e in files.infolist() if "/icbc/CCTM_ICON_" in e.filename]
        with files.open(ic) as stream:
            us = inspect_ic(stream, ic.file_size, "CMAQ", ic.filename)
    with zipfile.ZipFile(camx) as files:
        (archive,) = [e for e in files.infolist() if "test_run-inputs_other-" in e.filename
                      and e.filename.endswith(".tgz")]
        with files.open(archive) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tgz:
            first = next(e for e in tgz if e.isfile())
            if not first.name.startswith("icbc/ic.36km."):
                raise ValueError("First CAMx parent IC member changed")
            with tgz.extractfile(first) as nc:
                tx = inspect_ic(nc, first.size, "CAMx", archive.filename + "/" + first.name)
    return [us, tx]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("cmaq", "camx", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    result = examples(args.cmaq, args.camx)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
