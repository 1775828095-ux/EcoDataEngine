"""Check actual MCIP and emission clocks using bounded ranges from public EQUATES tar files."""
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import csv
import io
import json
import tarfile
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from ecodata.models import cmaq7_restart as ic
import cmaq8_inventory as inv


def grab(client, params, start, length, end):
    span = f"{start}-{start+length-1}"
    for _ in range(2):
        with client.get(ic.URL, params=params, stream=True, timeout=40,
                        headers={"Range":"bytes="+span, "Accept-Encoding":"identity"}) as reply:
            reply.raise_for_status()
            info = reply.headers.get("Content-Range","")
            if (reply.status_code == 206 and info.startswith(f"bytes {span}/")
                    and int(info.split("/")[-1]) >= end):
                data = reply.raw.read(length+1)
                if len(data)!=length:
                    raise ValueError("Incomplete range")
                return data
            form = ic._Form()
            form.feed(reply.raw.read(65536).decode("utf8","ignore"))
            if form.action != ic.URL or form.fields.get("id") != params["id"]:
                raise ValueError("Unrecognized range response")
            params.update(form.fields)
    raise ValueError("No valid public range")


class Prefix(io.BytesIO):
    """Seek against the true member size. Never supply zeros for unobserved bytes."""
    def __init__(self, data, size):
        super().__init__(data)
        self.full = size
        self.limit = len(data)
        self.extra = {}

    def seek(self, offset, whence=0):
        if whence == io.SEEK_END:
            return super().seek(self.full + offset, io.SEEK_SET)
        return super().seek(offset, whence)

    def readinto(self, buf):
        if self.tell()+len(buf) > self.limit:
            offset = self.tell()
            for pos, values in self.extra.items():
                index = offset-pos
                if index >= 0 and index+len(buf) <= len(values):
                    buf[:] = values[index:index+len(buf)]
                    self.seek(offset+len(buf))
                    return len(buf)
            raise OSError(f"Outside verified ranges: {self.tell()}, {len(buf)}")
        return super().readinto(buf)

def check_member(raw, name, size, length):
    if len(raw)!=length:
        raise ValueError("Incomplete read")
    member = tarfile.TarInfo.frombuf(raw[:512],"utf-8","strict")
    if not member.isfile() or Path(member.name).name != name or member.size != size:
        raise ValueError(f"Unexpected archive position for {name}, found {member.name}")
    return raw[512:]


def tasks(folder, fetch):
    with (inv.ROOT/"manifest.csv").open(encoding="utf8") as stream:
        objs = list(csv.DictReader(stream))
    special = json.loads((folder/"april12.json").read_bytes())
    objs.append(dict(archive_id=special["object_id"]))
    for obj in objs:
        members = inv.listing(folder,obj,fetch) if "name" in obj else special["entries"]
        offset = 0
        for name,size in members.items():
            if name.startswith(("METCRO3D_", "emis_mole_all_")):
                date = name[9:17] if name.startswith("MET") else name[14:22]
                if 2<=int(date[-2:])<=15:
                    yield date, (folder, obj, offset, name, size, fetch)
            offset += 512 + 512 * ((size+511)//512)

def clocks(flags, date, species):
    stamp = datetime.strptime(date, "%Y%m%d")
    sequence = [stamp + timedelta(hours=i) for i in range(25)]
    expected = np.array([[int(d.strftime("%Y%j")), d.hour*10000] for d in sequence])
    if flags.shape != (25,species,2) or not np.all(flags==expected[:,None,:]):
        raise ValueError("Skipped, mismatched or repeated timestamps")


def check(item):
    from contextlib import nullcontext
    date, (folder, obj, start, name, size, fetch) = item
    met = name.startswith("MET")
    length = 512+384*1024
    head, clock = folder/(name+".head"), folder/(name+".ticks")
    if fetch:
        import requests
        session = requests.Session()
    else:
        session = nullcontext()
    params = dict(id=obj["archive_id"], export="download")
    end = start+512+size
    with session as client:
        raw = grab(client,params,start,length,end) if fetch and not head.exists() else head.read_bytes()
        payload = check_member(raw,name,size,length)
        if not head.exists():
            head.write_bytes(raw)
        stream = Prefix(payload, size)
        with h5py.File(stream,"r") as f:
            def scalar(key):
                return np.asarray(f.attrs[key]).item()
            expected = dict(ic.GRID, NROWS=299, NCOLS=459, STIME=0, TSTEP=10000,
                            SDATE=int(datetime.strptime(date,"%Y%m%d").strftime("%Y%j")),
                            NLAYS=35 if met else 1, NVARS=15 if met else 63)
            for key, value in expected.items():
                if scalar(key) != value:
                    raise ValueError(f"{key} is {scalar(key)}, expected {value}")
            a = f["TFLAG"]
            if a.shape != (25, expected["NVARS"], 2) or a.id.get_num_chunks()!=25:
                raise ValueError("Unexpected hourly layout")
            chunks = [a.id.get_chunk_info(i) for i in range(25)]
            low = min(c.byte_offset for c in chunks)
            high = max(c.byte_offset+c.size for c in chunks)
            if low < len(payload) or high > size or high-low > 65536:
                raise ValueError("Clock records outside bounded range")
            ticks = (grab(client,params,start+512+low,high-low,end) if fetch and not clock.exists()
                     else clock.read_bytes())
            if len(ticks)!=high-low:
                raise ValueError("Truncated TFLAG data")
            stream.extra[low] = ticks
            clocks(a[:],date,expected["NVARS"])
            levels=np.asarray(f.attrs["VGLVLS"],dtype="<f4")
            if met:
                if levels.shape!=(36,) or np.any(np.diff(levels)>=0) or scalar("VGTOP")!=5000:
                    raise ValueError("Invalid MCIP layer coordinates")
            if not clock.exists():
                clock.write_bytes(ticks)
            return dict(date=date, source=name, archive_id=obj["archive_id"], archive_offset=start,
                        member_size=size, prefix_sha256=sha256(raw).hexdigest(), tflag_offset=low,
                        tflag_length=len(ticks), tflag_sha256=sha256(ticks).hexdigest(),
                        times=a.shape[0], variables=a.shape[1], layers=scalar("NLAYS"),
                        vgtyp=scalar("VGTYP"), vgtop=scalar("VGTOP"),
                        levels_sha256=sha256(levels.tobytes()).hexdigest())


def collect(folder, fetch, probe=False):
    work = list(tasks(folder,fetch))
    if len(work)!=112 or len({(d,v[3][:3]) for d,v in work})!=112:
        raise ValueError("Expected two archives per day")
    def attempt(item):
        try:
            return check(item)
        except Exception as exc:
            print(item[1][3],type(exc).__name__,str(exc)[:180],flush=True)
    if probe:
        work = [entry for entry in work if entry[0]=="20180102"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for r in pool.map(attempt,work) if r]
    if len(rows)!=len(work):
        raise ValueError(f"Validated {len(rows)}/{len(work)} records")
    if not probe:
        with (folder/"clocks.csv").open("w",encoding="utf8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(rows,key=lambda row:(row["date"],row["source"])))
    print(len(rows),"files and",sum(r["times"]*r["variables"] for r in rows),"timestamp pairs verified.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    collect(**vars(args))
