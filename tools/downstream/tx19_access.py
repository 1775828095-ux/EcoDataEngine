"""Check public TCEQ release links without credentials or solver invocation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import requests

PAGE = "https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019"
REL = "/TXO3/camx/dfw_hgb_fy26_s08/"
URLS = {"page": PAGE, "official": "https://amdaftp.tceq.texas.gov"+REL,
        "alternate": "https://amdaftp1.tceq.texas.gov"+REL,
        "camx_code": "https://amdaftp.tceq.texas.gov"+REL+"camx_code/"}
for key in ("met", "ei/bc19", "icbctc", "other"):
    URLS[key.replace("/", "_")] = URLS["official"] + "input/" + key + "/"


def probe(name, cache):
    row = dict(name=name, url=URLS[name], utc=datetime.now(timezone.utc).isoformat())
    try:
        with requests.get(row["url"], timeout=(10, 30), stream=True) as response:
            row["status"] = response.status_code
            if response.ok:
                chunk = response.raw.read(2_000_001, decode_content=True)
                row.update(complete=len(chunk) <= 2_000_000,
                           sha256=sha256(chunk).hexdigest(), bytes=len(chunk),
                           path_in_text=REL.rstrip("/").encode() in chunk)
                (cache/(name+".html")).write_bytes(chunk)
    except requests.RequestException as err:
        row["error_type"] = type(err).__name__
        if "11001" in str(err) or "NameResolutionError" in str(err):
            row["stage"] = "DNS"
        elif isinstance(err, requests.exceptions.SSLError):
            row["stage"] = "TLS"
        else:
            row["stage"] = "connection"
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("record", type=Path)
    args = cli.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        rows = list(executor.map(lambda k: probe(k, args.cache), URLS))
    args.record.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8", newline="\n")
    print(rows)
