"""Isolate the effect of a predeclared equal-weight surface vector/temperature blend."""
import argparse
from datetime import datetime
import gzip
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import captex5_native as native
else:
    import captex5_native as native

NOAA = "https://www.ncei.noaa.gov/pub/data/noaa/1983/745700-13840-1983.gz"
DIGEST = "265e8ca556db46da3333e504c86e61ef66e973cd327f7cc14fc76897868a5989"


def decode_record(line, day=False):
    station = (("72429093815", "+39900-084200", "+0303DAY", "555") if day else
               ("74570013840", "+39833-084050", "+0251FFO", "111"))
    if (line[4:15], line[28:41], line[46:54], line[63] + line[69] + line[92]) != station:
        raise ValueError("Station, coordinates or ISD quality flags changed")
    speed = int(line[65:69])/10
    angle = int(line[60:63])
    temp = int(line[87:92])/10 + 273.15
    if not 200 < temp < 330 or speed >= 999.9:
        raise ValueError("Missing ISD observation")
    if angle == 999 and speed == 0 and line[64] == "C":
        return (0.0, 0.0, temp)
    if not 0 <= angle <= 360 or line[64] != "N":
        raise ValueError("Invalid or variable direction")
    direction = math.radians(angle)
    return (-speed*math.sin(direction), -speed*math.cos(direction), temp)


def observations(cache):
    path = cache / NOAA.split("/")[-1]
    if not path.exists():
        import requests
        response = requests.get(NOAA, timeout=40)
        response.raise_for_status()
        if native.arl.sha(gzip.decompress(response.content)) != DIGEST:
            raise ValueError("Unexpected NOAA archive")
        path.write_bytes(response.content)
    content = gzip.decompress(path.read_bytes())
    if native.arl.sha(content) != DIGEST:
        raise ValueError("Unexpected station records")
    times = [native.START + i*native.arl.HOUR for i in range(native.HOURS + 1)]
    result = {}
    for line in content.decode("ascii").splitlines():
        dt = datetime.strptime(line[15:27], "%Y%m%d%H%M")
        if dt in times:
            if dt in result:
                raise ValueError("Duplicate station time")
            result[dt] = decode_record(line)
    if set(result) != set(times):
        raise ValueError("No interpolation across missing station hours")
    return np.asarray([result[t] for t in times])


def compare(folder, cache, reference, output, evidence):
    cache.mkdir(exist_ok=True, parents=True)
    data = observations(cache)
    runs = []
    for name, obs in (("grid", None), ("blend", data)):
        native.run(folder, cache, reference, output/name, evidence/name, obs)
        runs.append(json.loads((evidence/name/"run.json").read_text(encoding="utf8")))
    if (runs[0]["sha256"]["CPUF.INP"] != runs[1]["sha256"]["CPUF.INP"]
            or runs[0]["source_obs_sha256"] != runs[1]["source_obs_sha256"]
            or runs[0]["sha256"]["ISCMET.DAT"] == runs[1]["sha256"]["ISCMET.DAT"]
            or runs[0]["sha256"]["CPUF.CON"] == runs[1]["sha256"]["CPUF.CON"]):
        raise ValueError("Unmatched controls or no change to meteorology or outputs")
    native.write_csv(evidence/"station.csv", [
        dict(utc=(native.START+i*native.arl.HOUR).isoformat()+"Z", east_ms=round(u, 6),
             north_ms=round(v, 6), temp_k=round(k, 2)) for i, (u, v, k) in enumerate(data)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "cache", "reference", "output", "evidence"):
        cli.add_argument(key, type=Path)
    compare(**vars(cli.parse_args()))
