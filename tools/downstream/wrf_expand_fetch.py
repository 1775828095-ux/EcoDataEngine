"""Bounded GFS preparation. Request each contiguous block once, check every GRIB2 record."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time

import requests

if __package__:
    from . import wrf_cycle as cycle, wrf_expansion as plan, wrf_gfs as gfs
else:
    import wrf_cycle as cycle, wrf_expansion as plan, wrf_gfs as gfs

MAX_REQUESTS = 4800
MAX_BYTES = 9 * 1024**3
MAX_FRAME = 165_000_000
BLOCK = 7_000_000
LOCK = threading.Lock()
WORKER = threading.local()


def groups(items):
    """Never fetch intervening unselected products."""
    batch = []
    for item in items:
        if batch and (batch[-1]["end"]+1 != item["begin"]
                      or item["end"]-batch[0]["begin"]+1 > BLOCK):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


class Budget:
    """Persist reservations before sending requests. The queue permits one downloader."""
    def __init__(self, ledger):
        self.path = ledger
        self.count = self.reserved = 0
        if ledger.exists():
            for line in ledger.read_text("utf8").splitlines():
                self.count += 1
                self.reserved += json.loads(line)["bytes"]

    def debit(self, url, size, section):
        with LOCK:
            if self.count >= MAX_REQUESTS or self.reserved+size > MAX_BYTES:
                raise RuntimeError("download allowance exhausted")
            record = dict(utc=datetime.now(timezone.utc).isoformat(), url=url, bytes=size, section=section)
            with self.path.open("a", encoding="utf8", newline="\n") as stream:
                stream.write(json.dumps(record)+"\n")
            self.count += 1
            self.reserved += size


def request(url, size, budget, section=None):
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
    for attempt in range(3):
        budget.debit(url, size, section)
        try:
            headers = {"Range":"bytes="+section} if section else {}
            with WORKER.session.get(url, headers=headers, stream=True, timeout=(12, 45),
                                    allow_redirects=False) as response:
                response.raise_for_status()
                if section:
                    if (response.status_code != 206 or not response.headers["Content-Range"].startswith(
                            "bytes "+section+"/") or int(response.headers["Content-Length"]) != size):
                        raise ValueError("wrong GFS byte range")
                elif response.status_code != 200:
                    raise ValueError("unexpected index response")
                body = bytearray()
                for chunk in response.iter_content(128*1024):
                    body.extend(chunk)
                    if len(body) > size:
                        raise ValueError("oversized GFS response")
                if section and len(body) != size:
                    raise ValueError("short GFS response")
                return bytes(body)
        except requests.RequestException as exc:
            if attempt == 2 or (exc.response is not None and exc.response.status_code in (403, 404)):
                raise
            time.sleep(2**attempt)


def frame(root, lead, budget):
    url = gfs.SOURCE + f"{lead:03d}"
    stem = url.rsplit("/", 1)[1]
    index = root/(stem+".idx")
    if not index.exists():
        content = request(url+".idx", 250000, budget)
        gfs.select(content.decode("ascii"), lead)
        with index.open("xb") as stream:
            stream.write(content)
    items = gfs.select(index.read_text("ascii"), lead)
    if len(items) != 171 or sum(i["end"]-i["begin"]+1 for i in items) > MAX_FRAME:
        raise ValueError("unexpected GFS selection")
    cache = root/(stem+".blocks")
    cache.mkdir(exist_ok=True)

    def retrieve(batch):
        first, last = batch[0]["begin"], batch[-1]["end"]
        section = f"{first}-{last}"
        destination = cache/(section+".grib2")
        raw = destination.read_bytes() if destination.exists() else request(
            url, last-first+1, budget, section)
        if len(raw) != last-first+1:
            raise ValueError("wrong GFS block length")
        records = []
        for item in batch:
            payload = raw[item["begin"]-first:item["end"]-first+1]
            gfs.check_message(payload, lead)
            records.append(dict(item, sha256=hashlib.sha256(payload).hexdigest()))
        if not destination.exists():
            temp = destination.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(destination)
        return destination, records

    target, receipt = root/(stem+".wps.grib2"), root/(stem+".json")
    if target.is_file() and receipt.is_file():
        saved = json.loads(receipt.read_text("utf8"))
        if (saved["selected_sha256"] != plan.digest(target) or saved["url"] != url
                or saved["index_sha256"] != plan.digest(index) or saved["lead_hours"] != lead
                or [{k:v for k,v in r.items() if k != "sha256"} for r in saved["records"]] != items):
            raise ValueError("GFS cache changed")
        with target.open("rb") as stream:
            for item in saved["records"]:
                raw = stream.read(item["end"]-item["begin"]+1)
                gfs.check_message(raw, lead)
                if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError("changed cached GRIB message")
            if stream.read(1):
                raise ValueError("trailing bytes after selected records")
        return saved
    if target.exists() or receipt.exists():
        raise ValueError("incomplete prior GFS output, retain for inspection")
    staged = target.with_suffix(".part")
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool, staged.open("wb") as stream:
        for part, rows in pool.map(retrieve, groups(items)):
            stream.write(part.read_bytes())
            records.extend(rows)
    staged.replace(target)
    data = dict(url=url, lead_hours=lead, index_sha256=plan.digest(index), selected_bytes=target.stat().st_size,
                selected_sha256=plan.digest(target), records=records)
    with receipt.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data,stream,indent=2)
        stream.write("\n")
    return data


def prepare(root):
    day = cycle.DAY
    if day not in plan.DAYS:
        raise ValueError("unregistered date")
    pins = plan.DOC/"expand_origins.json"
    if not pins.is_file():
        pins = plan.DOC/"expand_first.json"
    meta = json.loads(pins.read_text("utf8"))[day]
    if (meta["status"] != "ACCEPTED" or meta["sha256"] != plan.digest(root/"sst"/meta["source"].split("/")[-1])):
        raise ValueError("SST vintage failed or missing")
    if shutil.disk_usage(root).free < 32*1024**3:
        raise RuntimeError("preserve 32 GiB free space")
    dest = root/day/"forcing"
    dest.mkdir(parents=True, exist_ok=True)
    budget = Budget(root/"requests.jsonl")
    for hour in (0, 3):
        data = frame(dest, hour, budget)
        print(day, hour, data["selected_bytes"], data["selected_sha256"], budget.count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
