"""Audit public 12US1 CMAQ inputs with bounded HTTP Range requests, never full simulations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
from urllib.parse import quote
from xml.etree import ElementTree as ET

BENCH = "https://cmas-cmaq.s3.amazonaws.com/"
ANNUAL = "https://cmas-cmaq-modeling-platform-2018.s3.amazonaws.com/"
BENCH_PREFIX = "CMAQv5.4_2018_12US1_Benchmark_2Day_Input_uncompressed/"
YEAR_PREFIX = "2018_12US1/"
PREFIXES = (
    "met/WRFv4.3.3_LTNG_MCIP5.3.3_compressed/", "icbc/",
    "emis/cb6r3_ae6_20200131_MYR/", "epic/", "surface/", "misc/",
    "CMAQ_v54+_cb6r5_scripts/", "emis/emis_dates/", "nldn/",
)
LIMIT = 192 * 1024


def list_keys(url, prefix):
    import requests

    params = {"list-type": "2", "prefix": prefix}
    result = []
    for _ in range(40):
        r = requests.get(url, params=params, timeout=45)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for item in root.findall("{*}Contents"):
            size = int(item.findtext("{*}Size"))
            key = item.findtext("{*}Key")
            if not key.startswith(prefix):
                raise ValueError(f"Unexpected key {key}")
            if size:
                result.append((key, size, item.findtext("{*}ETag")))
        if root.findtext("{*}IsTruncated") == "false":
            if not result or len({row[0] for row in result}) != len(result):
                raise ValueError(f"Empty or duplicate listing for {prefix}")
            return result
        params["continuation-token"] = root.findtext("{*}NextContinuationToken")
    raise ValueError("Listing exceeded 40 pages")


def read_range(url, row):
    import requests

    key, total, etag = row
    size = min(LIMIT, total)
    headers = {"Range": f"bytes=0-{size-1}", "If-Match": etag, "Accept-Encoding": "identity"}
    with requests.get(url + quote(key, safe="/"), headers=headers,
                      stream=True, timeout=(12, 35)) as resp:
        return validate_response(resp, key, total, etag, size)


def validate_response(resp, key, total, etag, size):
    if (resp.status_code != 206 or resp.headers.get("ETag") != etag
            or resp.headers.get("Content-Range") != f"bytes 0-{size-1}/{total}"):
        raise ValueError(f"Range, object size or ETag mismatch for {key}")
    data = resp.raw.read(size + 1)
    if len(data) != size:
        raise ValueError(f"Truncated or oversized response for {key}")
    return data


class PrefixFile(io.BytesIO):
    """Report the remote EOF, but never synthesize or download any missing bytes."""

    def __init__(self, data, length):
        super().__init__(data)
        self.length = length

    def seek(self, offset, whence=0):
        if whence == 2:
            return super().seek(self.length + offset)
        return super().seek(offset, whence)


def hdf_metadata(data, length):
    import h5py

    with h5py.File(PrefixFile(data, length), "r") as source:
        attrs = source.attrs
        result = {"format": "HDF5"}
        for key in ("SDATE", "STIME", "TSTEP", "NCOLS", "NROWS", "NLAYS"):
            result[key] = int(attrs[key].item())
        if result["SDATE"] > 0:
            result["records"] = source["TFLAG"].shape[0]
        if "VAR-LIST" in attrs:
            raw = attrs["VAR-LIST"]
            if hasattr(raw, "item"):
                raw = raw.item()
            if isinstance(raw, bytes):
                raw = raw.decode("ascii")
            result["fields"] = select_fields(raw)
    return result


def select_fields(text):
    return " ".join(sorted(set(text.split()) & {"O3", "NO2", "TEMP2", "TA", "PRES", "NO", "SO2"}))


def decode_date(value):
    parsed = datetime.strptime(str(value), "%Y%j").date()
    if parsed.strftime("%Y%j") != str(value):
        raise ValueError("Invalid Julian date")
    return parsed.isoformat()


def parse_head(data, length):
    """Inspect I/O API metadata only, without reading any field arrays."""
    if data.startswith(b"\x89HDF\r\n\x1a\n"):
        meta = hdf_metadata(data, length)
    else:
        meta = classic_metadata(data)
    if meta.get("SDATE", 0) > 0:
        meta["date"] = decode_date(meta["SDATE"])
    return meta


def classic_metadata(data):
    if data[:4] not in (b"CDF\x01", b"CDF\x02"):
        if not data or b"\0" in data:
            raise ValueError("Unknown binary input")
        data.decode("ascii")
        return {"format": "text"}
    pos = 4

    def take(n):
        nonlocal pos
        chunk = data[pos:pos+n]
        pos += (n + 3) // 4 * 4
        if pos > len(data):
            raise ValueError("Truncated classic metadata")
        return chunk

    def number():
        return struct.unpack(">I", take(4))[0]

    def name():
        return take(number()).decode("ascii")

    def count(tag):
        kind, size = number(), number()
        if kind != tag and (kind or size):
            raise ValueError("Invalid NetCDF list tag")
        return size

    meta = {"format": f"CDF{data[3]}", "records": number()}
    for _ in range(count(10)):
        label = name()
        meta[label] = number()
    for _ in range(count(12)):
        label, kind, size = name(), number(), number()
        raw = take({1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}[kind] * size)
        if kind == 4 and size == 1:
            meta[label] = struct.unpack(">i", raw)[0]
        if label == "VAR-LIST":
            meta["fields"] = select_fields(raw.decode("ascii"))
    return meta


def seasonal(rows):
    """Use quarter starts and the predeclared 15th UTC evaluation windows. Do not use any model scores to choose dates."""
    patterns = [r"CCTM_CGRID_v532_.*mapped_to_cracmm1_aq.*20171221\.nc",
                r"CCTM_CGRID_v54_cb6r5_.*20171221\.nc"]
    for month in ("201801", "201804", "201807", "201810"):
        patterns.extend((rf"METCRO3D_{month}15\.nc4", rf"METCRO2D_{month}15\.nc4",
                         rf"emis_mole_all_{month}15_.*\.nc4", rf"NLDN_12km_60min_{month}15\.ioapi",
                         rf"METCRO3D_{month}01\.nc4", rf"METCRO2D_{month}01\.nc4",
                         rf"emis_mole_all_{month}01_.*\.nc4",
                         rf"BCON_CONC_12US1_CMAQv54_2018_108NHEMI_M3DRY_regrid_{month}\.nc",
                         rf"smk_merge_dates_{month}\.txt",
                         rf"NLDN_12km_60min_{month}01\.ioapi"))
    selected = []
    for pattern in patterns:
        matches = [r for r in rows if re.fullmatch(pattern, Path(r[0]).name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one file for {pattern}, got {len(matches)}")
        selected.append(matches[0])
    return selected


def acquire(cache, url, row, refresh):
    key, length, etag = row
    cache_key = sha256(json.dumps([url, key, length, etag]).encode()).hexdigest()
    target = cache / (cache_key + ".bin")
    if refresh:
        data = read_range(url, row)
        target.write_bytes(data)
    else:
        data = target.read_bytes()
    if len(data) != min(length, LIMIT):
        raise ValueError(f"Incomplete cache for {key}")
    meta = parse_head(data, length)
    return {"url": url + quote(key, safe="/"), "bytes": length, "prefix_bytes": len(data),
            "prefix_sha256": sha256(data).hexdigest(), "etag": etag.strip('"'), **meta}


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coverage(rows):
    days = {(datetime(2018, 1, 1) + timedelta(days=d)).strftime("%Y%m%d") for d in range(365)}
    patterns = {
        "METCRO2D": r"METCRO2D_(2018\d{4})\.nc4",
        "METCRO3D": r"METCRO3D_(2018\d{4})\.nc4",
        "merged_emissions": r"emis_mole_all_(2018\d{4})_12US1_nobeis_norwc_WR413_MYR_2018\.nc4",
        "NLDN": r"NLDN_12km_60min_(2018\d{4})\.ioapi",
        "EPIC": r"2018r1_EPIC0509_12US1_time(2018\d{4})\.nc4",
        "BCON": r"BCON_CONC_12US1_CMAQv54_2018_108NHEMI_M3DRY_regrid_(2018\d{2})\.nc",
    }
    for family, pattern in patterns.items():
        expected = {day[:6] for day in days} if family == "BCON" else days
        found = {}
        for key, size, _ in rows:
            match = re.fullmatch(pattern, Path(key).name)
            if match and match[1] in expected:
                if match[1] in found:
                    raise ValueError(f"Ambiguous input for {family} {match[1]}")
                found[match[1]] = size
        yield {"family": family, "expected": len(expected), "unique": len(found),
               "bytes": sum(found.values()), "missing": " ".join(sorted(expected - found.keys()))}


def check_windows(rows):
    for month in ("201801", "201804", "201807", "201810"):
        for day in ("01", "15"):
            stamp = month + day
            start = datetime.strptime(stamp, "%Y%m%d")
            for prefix, layers, hours, fields in (
                ("METCRO2D_", 1, 25, {"TEMP2"}), ("METCRO3D_", 35, 25, {"TA", "PRES"}),
                ("emis_mole_all_", 1, 25, {"NO", "NO2"}), ("NLDN_12km_60min_", 1, 24, set()),
                ("BCON_CONC_", 35, int(day) * 24 + 1, {"O3", "NO2"}),
            ):
                boundary = prefix == "BCON_CONC_"
                matches = [r for r in rows if Path(r["url"]).name.startswith(
                    prefix if boundary else prefix + stamp) and month in Path(r["url"]).name]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous or missing {prefix} {stamp}")
                r = matches[0]
                date = start.replace(day=1) if boundary else start
                if (r["date"] != date.date().isoformat() or r["records"] < hours
                        or (r["NCOLS"], r["NROWS"], r["NLAYS"]) != (459, 299, layers)
                        or (r["STIME"], r["TSTEP"]) != (0, 10000)
                        or not fields.issubset(r["fields"].split())):
                    raise ValueError(f"Incorrect I/O API metadata for {prefix} {stamp}")


def main(cache, output, refresh):
    cache.mkdir(parents=True, exist_ok=True)
    snapshot = cache / "listing.json"
    if refresh:
        bench = list_keys(BENCH, BENCH_PREFIX)
        annual = {p: list_keys(ANNUAL, YEAR_PREFIX + p) for p in PREFIXES}
        snapshot.write_text(json.dumps([bench, annual]), encoding="utf8")
    else:
        bench, annual = json.loads(snapshot.read_text(encoding="utf8"))
    full = [r for p in PREFIXES for r in annual[p]]
    if len(bench) > 200:
        raise ValueError("Unexpected benchmark size; review before retrieving headers")
    with ThreadPoolExecutor(5) as pool:
        heads = list(pool.map(lambda r: acquire(cache, BENCH, r, refresh), bench))
        samples = list(pool.map(lambda r: acquire(cache, ANNUAL, r, refresh), seasonal(full)))
    check_windows(samples)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "inventory_heads.csv", heads + samples, [
        "url", "bytes", "prefix_bytes", "prefix_sha256", "etag", "format", "date", "SDATE",
        "STIME", "TSTEP", "records", "NCOLS", "NROWS", "NLAYS", "fields"])
    save_csv(output / "inventory_year.csv", coverage(full),
             ["family", "expected", "unique", "bytes", "missing"])
    scopes = {BENCH + BENCH_PREFIX: bench, **{ANNUAL + YEAR_PREFIX + p: annual[p] for p in PREFIXES}}
    save_csv(output / "inventory_prefixes.csv",
             ({"url": key, "objects": len(items), "bytes": sum(i[1] for i in items)}
              for key, items in scopes.items()), ["url", "objects", "bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--refresh", action="store_true", help="Fetch public listings and prefixes")
    opts = cli.parse_args()
    main(opts.cache, opts.output, opts.refresh)
