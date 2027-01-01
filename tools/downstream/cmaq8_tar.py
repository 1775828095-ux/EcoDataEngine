"""Recover the missing April MCIP list from the official uncompressed tar headers."""
from pathlib import Path
import argparse
import json
import tarfile

from ecodata.models.cmaq7_restart import _Form, URL

OBJECT = "1X_ii4CNlwYl1I67SNtn3s7TCpgRTXq_w"


def header(client, params, start, total):
    span = f"{start}-{start+511}"
    for _ in range(2):
        with client.get(URL,params=params,headers={"Range":"bytes="+span,"Accept-Encoding":"identity"},
                        stream=True,timeout=60) as r:
            r.raise_for_status()
            info = r.headers.get("Content-Range","")
            if r.status_code==206 and info.startswith("bytes "+span+"/"):
                count = int(info.split("/")[-1])
                raw = r.raw.read(513)
                if len(raw)!=512 or (total is not None and total!=count) or start+512>count:
                    raise ValueError("Range mismatch")
                return raw,count
            form = _Form()
            form.feed(r.raw.read(65536).decode("utf8","ignore"))
            if form.action!=URL or form.fields.get("id")!=OBJECT:
                break
            params.update(form.fields)
    raise ValueError("Invalid download response")


def inspect(folder, fetch):
    import requests
    folder.mkdir(parents=True, exist_ok=True)
    off = 0
    total = None
    entries = {}
    params = dict(id=OBJECT,export="download")
    with requests.Session() as s:
        for _ in range(32):
            part = folder/f"mc-{off}.hdr"
            if fetch and not part.exists():
                buf,total = header(s,params,off,total)
                part.write_bytes(buf)
            buf = part.read_bytes()
            if buf == bytes(512):
                return dict(object_id=OBJECT, entries=entries)
            member = tarfile.TarInfo.frombuf(buf,"utf-8","strict")
            name = member.name.removeprefix("./")
            if (not member.isfile() or "/" in name or name in entries or member.size<=0
                    or not name.endswith("_20180412.nc4")):
                raise ValueError("Unexpected archive member")
            print(off,name,member.size,flush=True)
            entries[name] = member.size
            off += 512+512*((member.size+511)//512)
    raise ValueError("No archive terminator")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--fetch",action="store_true")
    args=cli.parse_args()
    result=inspect(args.folder,args.fetch)
    (args.folder/"april12.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
