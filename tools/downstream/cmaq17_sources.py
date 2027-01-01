"""Verify the EQUATES 12US1 build and audit dates without staging or running CCTM."""
import argparse
from hashlib import md5, sha256
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

from ecodata.models import cmaq7_restart as ic
if __package__:
    from . import cmaq_ozone_windows as study
else:
    import cmaq_ozone_windows as study

HERE = study.HERE.parent
DOI = "10.15139/S3/F2KJSK"
API = "https://dataverse.unc.edu/api"
FILE = 7519825
URL = f"{API}/access/datafile/{FILE}"
NAME = "EQUATES_CMAQv5321_12US1_bld.zip"
SIZE = 3435847
DIGEST = "43cbb1f7403a28cfb81ae4d90b204147738b65ea02f16f2b0ee21880fefbd764"
FOLDER = "BLD_CCTM_v532_intel18.0_STAGE/"
REQUIRED = ("CCTM_v532.cfg", "Makefile", "Makefile.intel18.0", "AE_cb6r3_ae7_aq.nml",
            "GC_cb6r3_ae7_aq.nml", "EmissCtrl_cb6r3_ae7_aq.nml", "mech_cb6r3_ae7_aq.def",
            "STAGE_DATA.F", "STAGE_MOD.F")


def verify_build(meta, blob):
    if len(blob) != SIZE or sha256(blob).hexdigest() != DIGEST:
        raise ValueError("EQUATES build snapshot changed")
    entry, = [f for f in meta["files"] if f["dataFile"]["id"] == FILE]
    state = entry["dataFile"]
    if (entry["restricted"] or state["filename"] != NAME or state["filesize"] != SIZE
            or "CMAQv5.3.2.1 12US1" not in entry["description"]
            or state["checksum"] != dict(type="MD5", value=md5(blob, usedforsecurity=False).hexdigest())):
        raise ValueError("Unexpected Dataverse version or checksum")
    with ZipFile(io.BytesIO(blob)) as archive:
        files = archive.namelist()
        if len(files) != len(set(files)) or archive.testzip() is not None:
            raise ValueError("Duplicate or corrupt build member")
        identities = {k: sha256(archive.read(FOLDER+k)).hexdigest() for k in REQUIRED}
        cfg = archive.read(FOLDER+"CCTM_v532.cfg").decode("latin1")
        active = {" ".join(row.split()) for row in cfg.splitlines()}
        directives = ["mechanism cb6r3_ae7_aq;", "Module vdiff/acm2_stage;", "Module depv/stage;",
                      "f_compiler mpiifort;", "c_compiler icc;"]
        if not set(directives) <= active:
            raise ValueError("Unexpected mechanism, deposition or compiler")
    return dict(doi=DOI, version=f'{meta["versionNumber"]}.{meta["versionMinorNumber"]}',
                file=NAME, source=URL, bytes=SIZE, sha256=DIGEST, checksum=state["checksum"],
                description=entry["description"], directory=FOLDER, members=len(files),
                checked_members_sha256=identities, cfg=directives, compiled=False, native_runs=0)


def build(cache, fetch):
    zip_path, index = cache / NAME, cache / "dataverse.json"
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"{API}/datasets/:persistentId/", params={"persistentId": "doi:"+DOI}, timeout=45)
        r.raise_for_status()
        meta = r.json()["data"]["latestVersion"]
        with requests.get(URL, timeout=45, stream=True) as response:
            response.raise_for_status()
            blob = response.raw.read(SIZE+1, decode_content=True)
        info = verify_build(meta, blob)
        zip_path.write_bytes(blob)
        index.write_text(json.dumps(meta), encoding="utf8")
        return info
    return verify_build(json.loads(index.read_bytes()), zip_path.read_bytes())


BENCHMARK = "https://drive.google.com/drive/folders/1jAKw1EeEzxLSsmalMplNwYtUv08pwUYk"


def catalog(cache, fetch):
    # Store only public file names, not drive pages or transient session fields.
    path = cache / "directories.json"
    if not fetch:
        return json.loads(path.read_bytes())
    directories = {}
    for url in (ic.FOLDER, BENCHMARK):
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        if url == ic.FOLDER:
            labels = sorted(set(re.findall(r"CCTM_CGRID_" + re.escape(ic.RELEASE) + r"_(2018\d{4})\.nc", r.text)))
            if not set(ic.OBJECTS).issubset(labels):
                raise ValueError("CGRID listing missing expected objects")
            directories["cgrid"] = dict(source=url, visible_file_dates=labels)
        else:
            names = sorted(set(re.findall(r"CMAQv5\.3\.2_Benchmark_2Day_\w+\.tar\.gz", r.text)))
            if not names or not any(n.endswith("_Input.tar.gz") for n in names):
                raise ValueError("Official example not listed")
            directories["benchmark"] = dict(source=url, names=names, downloaded=False)
    path.write_text(json.dumps(directories), encoding="utf8")
    return directories


def available(data, start):
    previous = data[data.end_utc.eq(start)]
    target = data[data.start_utc.between(start, start+pd.Timedelta(days=1), inclusive="left")]
    hours = target.groupby(["role", "site"]).size()
    held = hours[hours.index.get_level_values("role") == "holdout"]
    return dict(start=start.isoformat(), previous_hour_development=previous.role.eq("development").sum().item(),
                review_complete=int(((hours.index.get_level_values("role") == "review") & hours.eq(24)).sum()),
                holdout_sites=data.loc[data.role.eq("holdout"), "site"].nunique(),
                holdout_with_hours=len(held), holdout_hours=int(held.sum()), holdout_complete=int(held.eq(24).sum()))


def audit(archive, cache):
    locked = json.loads((study.HERE / "aqs.json").read_bytes())
    if study.aqs.digest(archive) != locked["sha256"]:
        raise ValueError("2018 AQS source changed")
    data = study.aqs.clean(study.aqs.read_texas(archive, year=2018)[0], year=2018)
    if [available(data, start) for start in study.WINDOWS] != locked["coverage"]["windows"]:
        raise ValueError("Original four target windows changed")
    checks = pd.read_csv(HERE / "cmaq8/clocks.csv", dtype={"date": str})
    bc = json.loads((HERE / "cmaq8/boundary.json").read_bytes())["records"]
    records = []
    for label in sorted(ic.OBJECTS):
        row = ic.check(cache, label)
        start = pd.Timestamp(row["start_utc"])
        target = pd.Timestamp(row["target_utc"])
        if target not in study.WINDOWS or (target-start)/pd.Timedelta(hours=1) != row["offset_hours"]:
            raise ValueError("Unexpected protocol clock")
        matches = checks[checks.date.eq(start.strftime("%Y%m%d")) & checks.times.eq(25)]
        bcon = any(pd.Timestamp(v["time_utc"]) == start for v in bc[start.strftime("%m")]["samples"])
        records.append(dict(file_date=label, protocol_target=target.isoformat(), action=row["action"],
                            offset_hours=row["offset_hours"], full_restart=row["full_file_present"],
                            header_sha256=row["header_sha256"], boundary_sample_checked=bcon,
                            met_clock_checked=matches.source.str.startswith("METCRO3D_").any(),
                            emissions_clock_checked=matches.source.str.startswith("emis_mole_").any(),
                            **available(data, start)))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "archive", "ic", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    report = build(args.cache, args.fetch)
    report.update(catalog(args.cache, args.fetch))
    result = audit(args.archive, args.ic)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cmaq_build.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8", newline="\n")
    result.to_csv(args.output / "cmaq_starts.csv", index=False, lineterminator="\n")
    print(result.drop(columns=["header_sha256"]).to_string(index=False))
