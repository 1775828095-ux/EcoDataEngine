"""Fetch the NAM UMRB projects by byte range and verify the full release.

The two independent LZMA2 streams start at the offsets of the published archive.
Read the stored CRC of every member before publishing it as a local ZIP.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import lzma
import subprocess
import time
import zlib

from nam_fetch import ARCHIVE_SIZE, BLOCK, MD5, OFFSET, URL

DIRECTORY = Path(__file__).with_name("nam_members.txt")


def ranges():
    for stream, start, end in [(0, 0, OFFSET), (1, OFFSET, ARCHIVE_SIZE)]:
        for j, pos in enumerate(range(start, end, BLOCK)):
            yield stream, j, pos, min(end, pos + BLOCK)


def files(folder, record):
    stream, j, _, _ = record
    p = folder / f"{stream}-{j:03}.bin"
    return p, p.with_suffix(".txt")


def valid(folder, record):
    dest, hdr = files(folder, record)
    _, _, a, b = record
    marker = f"content-range: bytes {a}-{b-1}/{ARCHIVE_SIZE}"
    return (dest.is_file() and dest.stat().st_size == b-a and hdr.is_file()
            and marker in hdr.read_text(encoding="latin1").lower().splitlines())


def fetch(folder, record):
    if valid(folder, record):
        return
    dest, hdr = files(folder, record)
    if dest.exists():
        raise ValueError(f"Inspect existing invalid cache {dest}")
    _, _, a, b = record
    partial = dest.with_suffix(".part")
    marker = f"content-range: bytes {a}-{b-1}/{ARCHIVE_SIZE}"
    for attempt in range(6):
        cmd = ["curl.exe", "-fLsS", "--connect-timeout", "20", "--max-time", "200",
               "--range", f"{a}-{b-1}", "--max-filesize", str(b-a),
               "-D", str(hdr), "-o", str(partial), URL]
        p = subprocess.run(cmd, timeout=220, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if (not p.returncode and partial.is_file() and partial.stat().st_size == b-a
                and marker in hdr.read_text(encoding="latin1").lower().splitlines()):
            partial.rename(dest)
            print(time.ctime(), dest.name, flush=True)
            return
        time.sleep(min(70, 4 * 2**attempt))
    raise OSError(f"Missing or incorrect byte range {a}-{b-1}")


def extract(work, partial=False, *, stream_only=None, wait_seconds=0):
    folder = work/"parts"
    out = work/"basins"
    out.mkdir(exist_ok=True)
    entries = [line.split() for line in DIRECTORY.read_text(encoding="ascii").splitlines()]
    digest = hashlib.md5(usedforsecurity=False)
    total = 0
    for stream, first, last in [(0, 0, 93), (1, 93, 132)]:
        if stream_only is not None and stream != stream_only:
            continue
        i = first
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW,
                       filters=[dict(id=lzma.FILTER_LZMA2, dict_size=2**24)])
        buf = bytearray()
        for rec in ranges():
            if rec[0] != stream:
                continue
            deadline = time.monotonic() + wait_seconds
            while wait_seconds and not valid(folder, rec) and time.monotonic() < deadline:
                time.sleep(5)
            if not valid(folder, rec):
                if partial:
                    break
                raise ValueError(f"Missing range {rec}")
            data = files(folder, rec)[0].read_bytes()
            digest.update(data)
            if decoder.eof:
                continue
            buf.extend(decoder.decompress(data[32:] if rec[2] == 0 else data))
            while i < last and len(buf) >= int(entries[i][2]):
                idx, name, size, crc = entries[i]
                size = int(size)
                if (i != int(idx) or not name.endswith(".zip") or len(name) != 12
                        or not name[:-4].isdigit() or zlib.crc32(buf[:size]) != int(crc)):
                    raise ValueError(f"Member CRC or name mismatch at {i}")
                path = out/name
                if path.exists():
                    if path.read_bytes() != buf[:size]:
                        raise ValueError(f"Existing archive differs: {path}")
                else:
                    tmp = path.with_suffix(".recovering")
                    tmp.write_bytes(buf[:size])
                    tmp.rename(path)
                    print("verified", name, flush=True)
                del buf[:size]
                i += 1
                total += 1
        if not partial and (i != last or buf):
            raise ValueError(f"Incomplete stream {stream}")
    if not partial and stream_only is None and digest.hexdigest() != MD5:
        raise ValueError("Archive MD5 differs from Zenodo")
    print(total, "ZIPs", "partial" if partial or stream_only is not None else digest.hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if not args.offline:
        folder = args.work/"parts"
        folder.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda rec: fetch(folder, rec),
                          sorted(ranges(), key=lambda r: r[1])))
    extract(args.work, args.partial)
