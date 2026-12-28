"""Audit the first AWRF atmospheric layer and surface at the release hour. No CALMET export."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import captex_inputs as inputs, captex_surface as surface
else:
    import captex_inputs as inputs
    import captex_surface as surface


def sample(raw, header, overlapping):
    size = surface.RECORD
    if (len(raw)!=37*size or raw[:inputs.INDEX]!=header or raw[10*size:14*size]!=overlapping):
        raise ValueError("Index, sample length or surface cross-check failed")
    stamp, _, (_,levels) = inputs.parse_header(header)
    if [len(keys) for _,keys in levels[:2]] != [22,14]:
        raise ValueError("Unexpected first two levels")
    offset, j = 158, 1
    values = {}
    for level, (_,names) in enumerate(levels[:2]):
        offset += 8
        for key in names:
            label = header[:10]+f"{level:2d}".encode("ascii")+header[12:14]+key.encode("ascii")
            a = surface.decode(raw[j*size:(j+1)*size], label, int(header[offset+4:offset+7]))
            values[level,key] = a
            offset += 8
            j += 1
    result = dict(hour_utc=stamp.isoformat()+"Z", sha256=inputs.sha(raw),
                  fields=len(values), first_level=levels[1][0].decode("ascii"))
    for level,key in [(0,"MUU0"),(0,"MUV0"),(0,"U10M"),(0,"V10M"),(1,"UWND"),(1,"VWND"),
                      (1,"THET"),(1,"PRES"),(1,"SPHU")]:
        a = values[level,key]
        result[key+"_min"] = float(a.min())
        result[key+"_max"] = float(a.max())
    if any(np.any(values[0,k]<=0) for k in ("MUU0","MUV0","MSFU","MSFV","PRSS")):
        raise ValueError("Nonpositive pressure, map or mass field")
    # Keep packed AWRF quantities unconverted. No unverified unit substitution.
    result["status"] = "BLOCKED_UNVERIFIED_UPPER_WIND_CONVERSION"
    return result


def audit(folder, n, session):
    headers = folder/f"headers{n}"
    meta = json.loads((headers/"size.json").read_bytes())
    start, stride, _ = inputs.parse_header((headers/"000.dat").read_bytes())
    stamp = datetime.strptime("1983"+inputs.RELEASES[n][0],"%Y%m%d%H%M")
    hour = (stamp-start)//inputs.HOUR
    if not 0 <= hour < meta["bytes"]//stride or meta["url"]!=inputs.MET.format(n):
        raise ValueError("Unexpected origin or release time")
    header = (headers/f"{hour:03d}.dat").read_bytes()
    if inputs.parse_header(header)[0]!=start+hour*inputs.HOUR:
        raise ValueError("Mismatched release frame")
    overlap = (folder/f"surface{n}"/f"{hour:03d}.dat").read_bytes()
    path = folder/f"sample{n}.dat"
    if path.exists():
        raw = path.read_bytes()
    else:
        raw, size = inputs.request(session,meta["url"],hour*stride,37*surface.RECORD)
        if size!=meta["bytes"]:
            raise ValueError("Source changed")
    stats = sample(raw,header,overlap)
    if not path.exists():
        path.write_bytes(raw)
    return dict(release=n, **stats)


def main(folder, output):
    import requests
    with requests.Session() as session:
        rows = [audit(folder,n,session) for n in inputs.RELEASES]
    with output.open("x",encoding="utf8",newline="") as dst:
        writer = csv.DictWriter(dst,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","output"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
