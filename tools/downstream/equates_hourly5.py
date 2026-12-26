"""Reproducible range extraction of EQUATES hourly site output, with immutable input checks."""
import argparse
import csv
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
WINDOWS = ((2018, 1), (2018, 4), (2018, 7), (2018, 10), (2019, 5), (2019, 7), (2019, 9))
ROOT = "https://cmas-equates.s3.amazonaws.com/equates-site-compare"
CHUNK = 131072
LOCAL = threading.local()


def targets():
    with (HERE / "cmaq4/aqs_hours.csv").open(encoding="utf-8") as file:
        a = {r["site"] for r in csv.DictReader(file) if r["role"] == "holdout"}
    with (HERE / "tx19/coverage.csv").open(encoding="utf-8") as file:
        b = {r["site"] for r in csv.DictReader(file)}
    if a != b or len(a) != 9:
        raise ValueError("Held-out stations changed")
    return sorted("48" + site[3:].replace("-", "") for site in a)


def check_range(response, start, end):
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if (response.status_code != 206 or match is None or not response.headers.get("ETag")
            or (start, end) != tuple(map(int, match.groups()[:2])) or int(match[3]) <= end
            or len(response.content) != end-start+1):
        raise ValueError("Unexpected byte range, size or identity")
    return response.content, response.headers["ETag"], int(match[3])


class Archive:
    def __init__(self, folder, year, month):
        self.key = f"{year}{month:02}"
        self.url = f"{ROOT}/{year}/{month:02}/AQS_Hourly_CMAQv532_12US1_{year}.csv"
        self.base = folder / self.key
        self.base.mkdir(parents=True, exist_ok=True)
        self.etag = None
        self.records = {}
        header, self.etag, self.size = self.fetch(0, 4095)
        lines = header.decode("latin1").splitlines()
        if not (f"12US1_{self.key}.nc" in lines[1] and "v532" in lines[1]
                and lines[3].split(",")[21:23] == ["ppb", "ppb"]):
            raise ValueError("Unrecognized source, mechanism or units")
        self.columns = next(csv.reader([lines[5]]))
        if self.columns[21:23] != ["O3_ob", "O3_mod"]:
            raise ValueError("Unexpected ozone fields")

    def fetch(self, lo, hi):
        p = self.base / f"{lo}-{hi}"
        info = p.with_suffix(".json")
        if p.exists() and info.exists():
            meta = json.loads(info.read_bytes())
            body = p.read_bytes()
            if (self.etag and meta["etag"] != self.etag or meta["sha256"] != hashlib.sha256(body).hexdigest()
                    or len(body) != hi-lo+1):
                raise ValueError("Cached range changed")
            self.records[lo, hi] = meta["sha256"]
            return body, meta["etag"], meta["size"]
        if not hasattr(LOCAL, "session"):
            LOCAL.session = requests.Session()
        h = {"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"}
        if self.etag:
            h["If-Match"] = self.etag
        for attempt in range(4):
            try:
                with LOCAL.session.get(self.url, headers=h, timeout=(14, 60), stream=True) as response:
                    response.raise_for_status()
                    body, tag, size = check_range(response, lo, hi)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
        if self.etag and (tag != self.etag or size != self.size):
            raise ValueError("Object changed during extraction")
        self.records[lo, hi] = digest = hashlib.sha256(body).hexdigest()
        p.write_bytes(body)
        info.write_text(json.dumps(dict(etag=tag, size=size, sha256=digest)), encoding="utf8")
        return body, tag, size

    def cut(self, ids):
        # Inspect whole interior lines of each block, and include both
        # bounding stations before accepting a complete site run.
        reads = {}
        found = []
        def edges(block):
            if block not in reads:
                start = block*CHUNK
                data = self.fetch(start, min(self.size, start+CHUNK)-1)[0]
                rows = data.splitlines()[1:-1]
                keys = [r.split(b",", 1)[0].decode("ascii") for r in rows if re.match(rb"^\d{9},", r)]
                if not keys or keys != sorted(keys):
                    raise ValueError("Site order not monotonic")
                reads[block] = (keys[0], keys[-1], data)
            return reads[block]
        for site in ids:
            low, high = 0, (self.size - 1)//CHUNK
            while low+1 < high:
                k = (low+high)//2
                if edges(k)[1] < site:
                    low = k
                else:
                    high = k
            while low and edges(low)[1] >= site:
                low -= 1
            while edges(high)[0] <= site:
                high += 1
            span = b"".join(edges(k)[2] for k in range(low, high+1))
            rows = span.splitlines()[1:-1]
            keys = [r[:9].decode("ascii") for r in rows]
            if not (keys[0] < site < keys[-1]) or keys != sorted(keys):
                raise ValueError("Incomplete station bracket")
            found.extend(r for r in rows if r.startswith((site+",1,").encode("ascii")))
        meta = dict(url=self.url, etag=self.etag, size=self.size, records=len(found),
                    ranges=len(self.records), bytes=sum(b-a+1 for a,b in self.records),
                    checked_ranges_sha256=hashlib.sha256(json.dumps(sorted(self.records.items())).encode()).hexdigest())
        return b"\n".join([",".join(self.columns).encode("ascii"), *found])+b"\n", meta


def extract(cache, window):
    obj = Archive(cache, *window)
    data, meta = obj.cut(targets())
    meta["sha256"] = hashlib.sha256(data).hexdigest()
    (cache / (obj.key+".csv")).write_bytes(data)
    (cache / (obj.key+".json")).write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(obj.key, meta["ranges"], meta["records"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cache = cli.parse_args().cache
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(lambda w: extract(cache, w), WINDOWS))
