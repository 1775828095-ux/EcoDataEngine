"""NOAA CAPTEX receiver and hourly ARL index audit. Does not run CALMET or infer concentration units."""
import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import time

# NOAA ERL ARL-142, table 1. Longitude east positive. Release 6 has no DATEM file here.
RELEASES = {1: ("09181700", 39.80, -84.05, 208), 2: ("09251705", 39.90, -84.22, 201),
            3: ("10021900", 39.90, -84.22, 201), 4: ("10141600", 39.90, -84.22, 199),
            5: ("10260345", 46.62, -80.78, 180), 7: ("10290600", 46.62, -80.78, 183)}
REV = "4af3981b9f910278817c25b7316f026d71a04d69"
MET = "https://www.ready.noaa.gov/data/archives/datem/captex{0}/aer_captex{0}_PBL1A.d02"
OBS = "https://api.github.com/repos/noaa-oar-arl/hysplit_gmm/contents/Data/captex{}.txt?ref=" + REV
HOUR = timedelta(hours=1)
INDEX = 5502


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse_header(data):
    if len(data) != INDEX or data[14:18] != b"INDX" or data[50:54] != b"AWRF":
        raise ValueError("Missing NOAA AWRF index")
    stamp = datetime(1900 + int(data[:2]), int(data[2:4]), int(data[4:6]), int(data[6:8]), int(data[57:59]))
    if stamp.year != 1983 or stamp.minute or int(data[154:158]) + 50 != INDEX:
        raise ValueError("Unsupported ARL time or index length")
    nx, ny, nz = [int(data[j:j+3]) for j in (143,146,149)]
    if (nx,ny,nz) != (217,226,44):
        raise ValueError("Unexpected CAPTEX grid")
    pos, count, levels = 158, 1, []
    for layer in range(nz):
        n = int(data[pos+6:pos+8])
        pos += 8
        keys = [data[p:p+4].decode("ascii") for p in range(pos, pos+n*8, 8)]
        need = {"PRSS","T02M","U10M","V10M"} if not layer else {"UWND","VWND","THET","PRES"}
        if len(set(keys)) != n or not need.issubset(keys):
            raise ValueError("Missing pressure, temperature or wind")
        levels.append((data[pos-8:pos-2], keys))
        pos += 8*n
        count += n
    if pos != INDEX:
        raise ValueError("Unconsumed ARL inventory")
    return stamp, (50+nx*ny)*count, (data[59:154], levels)


def receivers(data):
    rows = data.decode("ascii").splitlines()
    if len(rows) < 3 or rows[1].split() != "year mn dy shr dur lat lon pmch stn".split():
        raise ValueError("Changed DATEM fields")
    by_key, duplicates = {}, 0
    locations = {}
    for line in rows[2:]:
        if not line.strip():
            continue
        year, month, day, hhmm, hours, lat, lon, value, station = line.split()
        stamp = datetime(int(year), int(month), int(day), int(hhmm[:2]), int(hhmm[2:]))
        lat, lon, value = float(lat), float(lon), float(value)
        if (year != "1983" or stamp.minute or hours not in ("0300","0600") or not -90 <= lat <= 90
                or not -180 <= lon <= 180 or not math.isfinite(value) or value < 0):
            raise ValueError("Unexpected time window, coordinate or concentration")
        if locations.setdefault(station, (lat,lon)) != (lat,lon):
            raise ValueError("Moved receiver")
        key = station, stamp, int(hours[:2])
        if key in by_key:
            if by_key[key] != value:
                raise ValueError("Conflicting duplicate")
            duplicates += 1
        by_key[key] = value
    if not by_key:
        raise ValueError("Empty observation file")
    return by_key, duplicates


def request(session, url, offset=None, length=INDEX):
    import requests
    headers = {"Accept":"application/vnd.github.raw+json"} if offset is None else {
        "Range":f"bytes={offset}-{offset+length-1}", "Accept-Encoding":"identity"}
    for trial in range(3):
        try:
            with session.get(url, headers=headers, timeout=(12,35), stream=True) as r:
                r.raise_for_status()
                if offset is None:
                    if r.status_code != 200:
                        raise ValueError("Incomplete receiver series")
                    return r.content, None
                interval, size = r.headers.get("Content-Range","/").split("/")
                if r.status_code != 206 or interval != headers["Range"].replace("=", " "):
                    raise ValueError("Server did not return the requested ARL index")
                data = r.content
                if len(data) != length:
                    raise ValueError("Truncated ARL range")
                if length == INDEX:
                    parse_header(data)
                return data, int(size)
        except requests.RequestException as exc:
            if trial == 2 or (exc.response is not None and exc.response.status_code in (403, 429)):
                raise
            time.sleep(2 ** trial)


def obtain(folder, n, session):
    folder.mkdir(parents=True, exist_ok=True)
    datapath = folder / f"captex{n}.txt"
    if not datapath.exists():
        observations, _ = request(session, OBS.format(n))
        receivers(observations)
        datapath.write_bytes(observations)
    url = MET.format(n)
    index = folder / f"headers{n}"
    index.mkdir(exist_ok=True)
    summary = index / "size.json"
    if not summary.exists():
        block, size = request(session, url, 0)
        (index / "000.dat").write_bytes(block)
        summary.write_text(json.dumps(dict(bytes=size, url=url)), encoding="utf8")
    meta = json.loads(summary.read_bytes())
    initial = (index / "000.dat").read_bytes()
    start, stride, profile = parse_header(initial)
    number, rem = divmod(meta["bytes"], stride)
    if rem or not 1 <= number <= 120 or meta["url"] != url:
        raise ValueError("Unexpected ARL file length or source")
    h = hashlib.sha256()
    for i in range(number):
        path = index / f"{i:03d}.dat"
        if path.exists():
            raw = path.read_bytes()
        else:
            raw, length = request(session, url, stride*i)
            if length != meta["bytes"]:
                raise ValueError("Remote length changed")
        if parse_header(raw) != (start+i*HOUR, stride, profile):
            raise ValueError(f"Changed meteorology or missing hour {n}/{i}")
        if not path.exists():
            path.write_bytes(raw)
        h.update(raw)
    obs = datapath.read_bytes()
    rows, duplicates = receivers(obs)
    day, lat, lon, kg = RELEASES[n]
    release = datetime.strptime("1983"+day,"%Y%m%d%H%M")
    last = start + (number-1)*HOUR
    if not start <= release < release + 3*HOUR <= last:
        raise ValueError("Meteorology does not bracket release")
    # Conservative time match only. Both endpoints require meteorological frames.
    complete = sum(start <= t and t+d*HOUR <= last for _, t, d in rows)
    return dict(release=n, start_utc=release.isoformat()+"Z", duration_min=180, lat=lat, lon=lon,
                mass_kg=kg, sites=len({s for s,_,_ in rows}), observations=len(rows), duplicates=duplicates,
                windows_3h=sum(d==3 for _,_,d in rows), windows_6h=sum(d==6 for _,_,d in rows),
                bracketed=complete, unbracketed=len(rows)-complete, met_hours=number,
                met_first_utc=start.isoformat()+"Z", met_last_utc=last.isoformat()+"Z",
                met_bytes=meta["bytes"], index_sha256=h.hexdigest(), obs_sha256=sha(obs),
                met_url=url, status="INDEX_ONLY")


def main(folder, output):
    import requests
    with requests.Session() as session:
        results = []
        for key in RELEASES:
            row = obtain(folder, key, session)
            print(key, row["met_hours"], row["bracketed"], row["unbracketed"], flush=True)
            results.append(row)
    with output.open("x", encoding="utf8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    main(**vars(cli.parse_args()))
