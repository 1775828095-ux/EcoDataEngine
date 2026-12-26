"""Check three clocks per season in public EQUATES boundary files, not complete runs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import argparse
import json
import struct

import numpy as np
from ecodata.models import cmaq7_restart as ic

BFILES = {"10":"1-m5hN87dgzuwplez2uEfxJulEBvEVf2i","01":"1M0Ex4qCW0wJsdO-FjYDQf41h0CYclbH3","04":"1MOPrH_9hwA5KEly3n7-gLVUU3bk9ZFge","07":"1q3u2eh4-ZEitMqRiOTfcB03oY93OL5Rl"}
FLAGS, OZONE, PERIM, SPECIES = 73484, 713948, 1520, 258
STRIDE = SPECIES*(35*PERIM*4+8)
COUNT = OZONE-FLAGS+35*PERIM*4
HOURS = (24, 336, 360)


def check_header(buf, month):
    from netCDF4 import Dataset
    steps = 721 if month=="04" else 745
    stamp = datetime(2018,int(month),1)
    if (len(buf)!=ic.HEADER or buf[:4]!=b"CDF\2" or buf[14980:14985]!=b"TFLAG"
            or buf[15880:15882]!=b"O3" or struct.unpack_from(">Q",buf,16092)[0]!=OZONE
            or struct.unpack_from(">Q",buf,14980+216)[0]!=FLAGS):
        raise ValueError("Unknown BCON layout")
    with Dataset("boundary",memory=buf) as ds:
        if (any(getattr(ds,k,None)!=v for k,v in ic.GRID.items())
                or ds.SDATE!=int(stamp.strftime("%Y%j")) or ds.STIME!=0 or ds.TSTEP!=10000
                or ds["TFLAG"].shape!=(steps,SPECIES,2) or ds["O3"].shape!=(steps,35,PERIM)
                or ds["O3"].dimensions!=("TSTEP","LAY","PERIM") or ds["O3"].units.strip()!="ppmV"):
            raise ValueError("Inconsistent grid, units or time")
        levels = np.asarray(ds.VGLVLS, dtype="<f4")
        if levels.shape != (36,) or not np.isfinite(levels).all() or not np.all(np.diff(levels)<0):
            raise ValueError("Unexpected BCON levels")
        return dict(steps=steps, vertical_type=int(ds.VGTYP), top=float(ds.VGTOP),
                    levels_sha256=sha256(levels.tobytes()).hexdigest(), header_sha256=sha256(buf).hexdigest())


def decode(buf, month, hour):
    if len(buf)!=COUNT:
        raise ValueError("Truncated boundary")
    when = datetime(2018,int(month),1)+timedelta(hours=hour)
    flags = np.frombuffer(buf,">i4",2*SPECIES).reshape(SPECIES,2)
    if not np.all(flags==[int(when.strftime("%Y%j")),int(when.strftime("%H%M%S"))]):
        raise ValueError("One or more species have incorrect times")
    a = np.frombuffer(buf,">f4",35*PERIM,offset=OZONE-FLAGS).reshape(35,PERIM).astype(float)*1000
    if not np.isfinite(a).all() or a.min()<0 or a.max()>1e20:
        raise ValueError("Invalid O3")
    return dict(time_utc=when.isoformat()+"Z", bytes_sha256=sha256(buf).hexdigest(),
                cells=int(a.size), surface_mean_ppbv=float(a[0].mean()),
                min_ppbv=float(a.min()), max_ppbv=float(a.max()))


def get_part(folder, month, hour, fetch):
    steps = 721 if month=="04" else 745
    full_size = FLAGS+STRIDE*steps
    start, size = (0,ic.HEADER) if hour is None else (FLAGS+STRIDE*hour,COUNT)
    name = month+(".head" if hour is None else f"-{hour}.part")
    path = folder/name
    if fetch and not path.exists():
        import requests
        oid = BFILES[month]
        params = dict(id=oid,export="download")
        span = f"{start}-{start+size-1}"
        with requests.Session() as session:
            for _ in range(2):
                with session.get(ic.URL,params=params,stream=True,timeout=60,headers={
                        "Range":"bytes="+span,"Accept-Encoding":"identity"}) as resp:
                    resp.raise_for_status()
                    if resp.status_code==206 and resp.headers.get("Content-Range")==f"bytes {span}/{full_size}":
                        buf = resp.raw.read(size+1)
                        if hour is None:
                            check_header(buf,month)
                        else:
                            decode(buf,month,hour)
                        path.write_bytes(buf)
                        break
                    form=ic._Form()
                    form.feed(resp.raw.read(65536).decode("utf8","ignore"))
                    if form.action!=ic.URL or form.fields.get("id")!=oid:
                        raise ValueError("Invalid public file reference or byte range")
                    params=form.fields
    return path.read_bytes()


def run(folder,fetch):
    folder.mkdir(exist_ok=True,parents=True)
    data = {}
    for month,oid in BFILES.items():
        meta = check_header(get_part(folder,month,None,fetch),month)
        data[month] = dict(meta,object_id=oid,bytes=FLAGS+STRIDE*meta["steps"],samples=[])
    def load(pair):
        month,hour=pair
        return month,decode(get_part(folder,month,hour,fetch),month,hour)
    with ThreadPoolExecutor(3) as pool:
        for month,info in pool.map(load,[(m,h) for m in data for h in HOURS]):
            print(month,info["time_utc"],info["surface_mean_ppbv"],flush=True)
            data[month]["samples"].append(info)
    return dict(source=ic.FOLDER,complete=False,records=data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    result=run(args.folder,args.fetch)
    (args.folder/"boundary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
