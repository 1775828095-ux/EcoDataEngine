"""Compare preregistered EQUATES restart, boundary and meteorology level metadata."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import argparse

from netCDF4 import Dataset
import numpy as np

from cmaq8_inventory import ROOT


def compare(cache, restarts):
    reports = json.loads((ROOT.parent/"cmaq7/restart.json").read_bytes())["records"]
    bcon = json.loads((cache/"boundary.json").read_bytes())["records"]
    with (cache/"clocks.csv").open(encoding="utf8") as stream:
        met = [x for x in csv.DictReader(stream) if x["source"].startswith("METCRO3D_")]
    results = {}
    for month in ("01","04","07","10"):
        date = "2018"+month+"01"
        rec, = [x for x in reports if x["file"].endswith(date+".nc")]
        raw = (restarts/(rec["file"]+".bin")).read_bytes()
        if sha256(raw).hexdigest()!=rec["header_sha256"]:
            raise ValueError("Unverified restart header")
        with Dataset("restart",memory=raw) as ds:
            levels = np.asarray(ds.VGLVLS,dtype="<f4")
            ident = sha256(levels.tobytes()).hexdigest()
            top,kind = float(ds.VGTOP),int(ds.VGTYP)
        span = [x for x in met if x["date"].startswith(date[:6])]
        if [x["date"] for x in span]!=[date[:6]+f"{day:02d}" for day in range(2,16)]:
            raise ValueError("Missing dates in MCIP sequence")
        b=bcon[month]
        match = (levels.size==36 and b["levels_sha256"]==ident and top==b["top"]
                 and all(r["levels_sha256"]==ident and float(r["vgtop"])==top for r in span))
        types = sorted({kind,b["vertical_type"],*(int(r["vgtyp"]) for r in span)})
        results[month]=dict(interface_count=int(levels.size),levels_sha256=ident,
                            identical_interfaces_and_top=match,top=top,vertical_types=types,
                            vertical_type_resolved=len(types)==1 and types[0]>0,
                            met_days=len(span))
    return dict(native_input_ready=False,months=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("restarts",type=Path)
    args=cli.parse_args()
    output=compare(args.cache,args.restarts)
    (args.cache/"vertical.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8",newline="\n")
    print("Matching interfaces",sum(r["identical_interfaces_and_top"] for r in output["months"].values()))
