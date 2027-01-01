"""Fetch only the preselected third panel of NOAA GHCNh observations."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import json
import requests

SITES = ("USW00013878", "USW00093718", "USW00093719", "USW00093765", "USW00013786", "USW00093739")
SOURCE = "https://noaa-ghcnh-pds.s3.us-east-1.amazonaws.com/hourly/access/by-year"


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)

    def get(item):
        year, site = item
        dest = root / f"GHCNh_{site}_{year}.psv"
        url = f"{SOURCE}/{year}/psv/{dest.name}"
        if not dest.exists():
            response = requests.get(url, timeout=(10, 60))
            response.raise_for_status()
            if not response.content.startswith(b"STATION|") or len(response.content) > 40 * 1024**2:
                raise ValueError("Unexpected GHCNh data or size")
            dest.write_bytes(response.content)
        info = dict(url=url, bytes=dest.stat().st_size, sha256=sha256(dest.read_bytes()).hexdigest())
        print(dest.name, info["bytes"], flush=True)
        return dest.name, info

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(get, [(y, s) for y in (2023, 2024) for s in SITES]))
    (root / "weather.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
