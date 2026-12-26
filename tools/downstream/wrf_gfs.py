"""Fetch and verify two W23 development GFS frames, without running WPS or WRF."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import local
from time import sleep

import requests

if __package__:
    from .wrf_cycle import DAY, START, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS
else:
    from wrf_cycle import DAY, START, REVIEW_DAYS, FOLLOWUP_DAYS, EXTRA_DAYS, EXPANSION_DAYS

S3 = "s3.us-east-1.amazonaws.com" if DAY in {"20230930", "20231231", *REVIEW_DAYS, *FOLLOWUP_DAYS, *EXTRA_DAYS, *EXPANSION_DAYS} else "s3.amazonaws.com"
SOURCE = f"https://noaa-gfs-bdp-pds.{S3}/gfs.{DAY}/00/atmos/gfs.t00z.pgrb2.0p25.f"
_worker = local()
LEVELS = (10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500,
          550, 600, 650, 700, 750, 800, 850, 900, 925, 950, 975, 1000)
FIELDS = {f"{n} mb": "TMP HGT UGRD VGRD RH".split() for n in LEVELS}
FIELDS.update({f"{layer} m below ground": ["TSOIL", "SOILW"]
               for layer in ("0-0.1", "0.1-0.4", "0.4-1", "1-2")})
FIELDS.update({"surface": "PRES HGT TMP LAND ICEC WEASD SNOD".split(),
               "mean sea level": ["MSLET", "PRMSL"], "2 m above ground": ["TMP", "RH"],
               "10 m above ground": ["UGRD", "VGRD"], "max wind": "PRES HGT TMP UGRD VGRD".split(),
               "tropopause": "PRES HGT TMP UGRD VGRD".split()})


def select(index, lead):
    expected = {(var, level) for level, names in FIELDS.items() for var in names}
    label = "anl" if lead == 0 else f"{lead} hour fcst"
    lines = [line.split(":") for line in index.splitlines()]
    records = []
    for line, following in zip(lines, lines[1:]):
        number, offset, date, var, level, time = line[:6]
        if var not in FIELDS.get(level, []):
            continue
        if date != f"d={DAY}00" or time != label or (var, level) not in expected:
            raise ValueError(f"unexpected or duplicate GFS record {line}")
        expected.remove((var, level))
        begin, end = int(offset), int(following[1]) - 1
        if not (0 <= begin <= end < 600_000_000 and 100 < end-begin < 6_000_000):
            raise ValueError("invalid GFS byte range")
        records.append(dict(number=int(number), field=var, level=level, begin=begin, end=end))
    if expected:
        raise ValueError(f"missing GFS fields {sorted(expected)}")
    return records


def check_message(raw, lead, *, start=START):
    if (raw[:4] != b"GRIB" or raw[7:8] != b"\x02" or raw[-4:] != b"7777"
            or int.from_bytes(raw[8:16], "big") != len(raw)):
        raise ValueError("GRIB2 signature or length mismatch")
    sections = {}
    pos = 16
    while pos < len(raw)-4:
        size = int.from_bytes(raw[pos:pos+4], "big")
        if size < 5 or pos+size > len(raw)-4:
            raise ValueError("broken GRIB2 section")
        sections[raw[pos+4]] = raw[pos:pos+size]
        pos += size
    if not {1, 3, 4, 5, 6, 7} <= sections.keys() or pos != len(raw)-4:
        raise ValueError("incomplete GRIB2 message")
    if sections[1][12:19] != start.year.to_bytes(2, "big") + bytes([start.month, start.day, 0, 0, 0]):
        raise ValueError("wrong GFS run time")
    if sections[3][30:38] != (1440).to_bytes(4, "big") + (721).to_bytes(4, "big"):
        raise ValueError("expected the global quarter-degree grid")
    if sections[4][17:22] != b"\x01" + lead.to_bytes(4, "big"):
        raise ValueError("wrong GFS lead")


def fetch(url, directory, lead, item):
    start, end = item["begin"], item["end"]
    path = directory / f"{item['number']:04d}.grib2"
    if path.exists():
        data = path.read_bytes()
    else:
        requested = f"bytes={start}-{end}"
        if not hasattr(_worker, "http"):
            _worker.http = requests.Session()
        for attempt in range(3):
            try:
                with _worker.http.get(url, headers={"Range": requested}, timeout=(15, 45), stream=True) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                        raise ValueError("server did not return requested byte range")
                    if int(r.headers["Content-Length"]) != end-start+1:
                        raise ValueError("unexpected GFS response length")
                    data = r.content
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(1 + attempt)
    if len(data) != end-start+1:
        raise ValueError("wrong GFS record length")
    check_message(data, lead)
    if not path.exists():
        path.write_bytes(data)
    return dict(item, sha256=hashlib.sha256(data).hexdigest())


def run(root, lead):
    url = SOURCE + f"{lead:03d}"
    prefix = url.rsplit("/", 1)[1]
    directory = root / (prefix + ".parts")
    directory.mkdir(parents=True, exist_ok=True)
    index = root / (prefix + ".idx")
    if not index.exists():
        response = requests.get(url + ".idx", timeout=(15, 45))
        response.raise_for_status()
        select(response.text, lead)
        index.write_bytes(response.content)
    items = select(index.read_text(encoding="ascii"), lead)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda item: fetch(url, directory, lead, item), items))
    target = root / (prefix + ".wps.grib2")
    digest = hashlib.sha256()
    with target.open("wb") as out:
        for record in records:
            data = (directory / f"{record['number']:04d}.grib2").read_bytes()
            out.write(data)
            digest.update(data)
    result = dict(url=url, lead_hours=lead, index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
                  selected_bytes=target.stat().st_size, selected_sha256=digest.hexdigest(), records=records)
    (root / (prefix + ".json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(prefix, len(records), result["selected_bytes"], digest.hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for hour in (0, 3):
        run(args.directory, hour)
