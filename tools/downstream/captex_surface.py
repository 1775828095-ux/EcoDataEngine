"""Audit CAPTEX native hourly surface grids. Does not rotate winds or write CALMET files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import captex_inputs as data
else:
    import captex_inputs as data

NX, NY = 217, 226
RECORD = 50 + NX * NY
KEYS = ("PRSS", "T02M", "U10M", "V10M")


def decode(record, label, expected):
    """NOAA ARL S141 UNPACK. Rows start at the first value of the preceding row."""
    if len(record) != RECORD or record[:18] != label:
        raise ValueError("Wrong ARL time, level, field or length")
    raw = np.frombuffer(record, dtype=np.uint8, offset=50)
    total = int(raw.sum())
    if (1 + (total - 1) % 255 if total else 0) != expected:
        raise ValueError("ARL checksum mismatch")
    exponent, origin = int(record[18:22]), float(record[36:50])
    if not -120 <= exponent <= 120 or not np.isfinite(origin) or raw[0] != 127:
        raise ValueError("Invalid packed origin or scale")
    delta = np.ldexp(raw.reshape(NY, NX).astype(np.float64) - 127, exponent - 7)
    delta[:, 0] = origin + delta[:, 0].cumsum()
    values = delta.cumsum(axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Invalid surface data")
    return values


def unpack(block, index):
    if len(block) != len(KEYS) * RECORD:
        raise ValueError("Incomplete surface block")
    results = {}
    for i, key in enumerate(KEYS):
        start = 166 + 8 * (9+i)
        label = index[start:start+4]
        if label != key.encode("ascii"):
            raise ValueError("Different surface inventory")
        results[key] = decode(block[i*RECORD:(i+1)*RECORD], index[:14]+label,
                              int(index[start+4:start+7]))
    return results


def audit(folder, n):
    import requests
    headers = folder / f"headers{n}"
    cache = folder / f"surface{n}"
    cache.mkdir(exist_ok=True)
    url = data.MET.format(n)
    meta = json.loads((headers / "size.json").read_bytes())
    first, stride, profile = data.parse_header((headers / "000.dat").read_bytes())
    count, rem = divmod(meta["bytes"], stride)
    if meta["url"] != url or rem or not 1 <= count <= 120:
        raise ValueError("Invalid file size or source")
    rows = []
    with requests.Session() as session:
        for i in range(count):
            index = (headers / f"{i:03d}.dat").read_bytes()
            stamp = first + data.HOUR*i
            if data.parse_header(index) != (stamp, stride, profile):
                raise ValueError("Unexpected ARL inventory")
            name = cache / f"{i:03d}.dat"
            if name.exists():
                raw = name.read_bytes()
            else:
                raw, size = data.request(session, url, i*stride + 10*RECORD, len(KEYS)*RECORD)
                if size != meta["bytes"]:
                    raise ValueError("Archive changed")
            fields = unpack(raw, index)
            if not name.exists():
                name.write_bytes(raw)
            row = dict(release=n, time_utc=stamp.isoformat()+"Z", sha256=data.sha(raw))
            for key, values in fields.items():
                row[key+"_min"] = float(values.min())
                row[key+"_max"] = float(values.max())
            rows.append(row)
        print(n, count, "hours verified", flush=True)
    return rows


def main(folder, output):
    with ThreadPoolExecutor(max_workers=2) as pool:
        series = list(pool.map(lambda n: audit(folder, n), data.RELEASES))
    with output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0][0]), lineterminator="\n")
        writer.writeheader()
        for rows in series:
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    main(**vars(parser.parse_args()))
