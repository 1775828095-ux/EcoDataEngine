"""Check the independent Figshare v9 manifest against each existing NAM file."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from swat6_area import HUC, ROOT, OLD, digest, rows, table
from swat_forcing_coverage import parse_annual

SUMS = "4ad5e5b3c0b28553c0933e6bf5d8cda5c7ae4874c2127f5edf462bcfa6f4eb08"
DOI = "10.6084/m9.figshare.35018494.v9"


def manifest(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            value,name=line.strip().split(maxsplit=1)
            yield name,value


def canonical(data):
    """Apply the publisher's changed title line only. Never change counts or payload."""
    title,separator,rest=data.partition(b"\r\n")
    if not separator or not title.lower().startswith(b"atmo_cli"):
        raise ValueError("Different source format")
    return b"atmo_cli\r\n"+rest


def inspect(archive, folder, output):
    meta=json.loads((folder/"swatrust.json").read_bytes())
    if meta["doi"]!=DOI or digest(folder/"SHA256SUMS")!=SUMS:
        raise ValueError("Not the verified v9 release")
    files={r["name"]:r for r in meta["files"]}
    expected=dict(manifest(folder/"SHA256SUMS"))
    expected["SHA256SUMS"]=SUMS
    inputs=[]
    for key in ("SHA256SUMS","catalog.tsv","MANIFEST_unrouted.sha256",
                "MANIFEST_routed_addon.sha256","README.md"):
        path=folder/key
        if digest(path)!=expected[key] or path.stat().st_size!=files[key]["size"]:
            raise ValueError("Release member mismatch")
        inputs.append(dict(name=key,url=files[key]["download_url"],bytes=files[key]["size"],
                           sha256=expected[key],offset=0))
    with (folder/"catalog.tsv").open(encoding="utf8") as f:
        catalog={r["huc8"]:r for r in csv.DictReader(f,delimiter="\t") if r["set"]=="unrouted"}
    atmospheric={k.split("/")[0]:v for k,v in manifest(folder/"MANIFEST_unrouted.sha256")
                 if k.endswith("/atmo.cli")}
    changes={k.split("/")[0] for k,_ in manifest(folder/"MANIFEST_routed_addon.sha256")
             if k.endswith("/atmo.cli")}
    if len(catalog)!=2121 or HUC not in atmospheric:
        raise ValueError("Unexpected model release")
    base=rows(OLD.parent/"calendar/2020/forcing_coverage.csv")
    results=[]
    for r in base:
        h=r["huc"]
        with ZipFile(archive/"basins"/(h+".zip")) as z:
            data=z.read("atmo.cli")
        if sha256(data).hexdigest()!=r["atmo_sha256"]:
            raise ValueError("Original input changed")
        candidate=sha256(canonical(data)).hexdigest()
        agrees=candidate==atmospheric.get(h)
        results.append(dict(huc=h,selected=r["enrolled"],zones=r["stations"],nam_sha256=r["atmo_sha256"],
                            with_v9_title=candidate,figshare_v9=atmospheric.get(h,""),
                            payload_matches=agrees,routed_replacement=h in changes,
                            last_verified_year=r["last_year"] if agrees and h not in changes else ""))
    record=catalog[HUC]
    sample=folder/record["basin_archive"]
    if digest(sample)!=record["archive_sha256"] or sample.stat().st_size!=int(record["archive_bytes"]):
        raise ValueError("Wrong range or basin")
    inputs.append(dict(name=sample.name,url=files[record["region_file"]]["download_url"],
                       bytes=sample.stat().st_size,sha256=digest(sample),offset=record["offset"]))
    with tarfile.open(sample,"r:xz") as t:
        b=t.extractfile(HUC+"/atmo.cli").read()
        sim=t.extractfile(HUC+"/time.sim").read().decode("ascii").splitlines()[-1].split()
    if sha256(b).hexdigest()!=atmospheric[HUC]:
        raise ValueError("Manifest differs from archived forcing")
    first,last,stations,extras=parse_annual(b,archival=True)
    audit=dict(doi=DOI,huc=HUC,sim_first=int(sim[1]),sim_last=int(sim[3]),first=first,last=last,
               stations=len(stations),trailing_equal=sum(extras),trailing=len(extras),
               published_basins=len(catalog),atmo_files=len(atmospheric),routed_updates=len(changes),
               original_basins=len(results),matched=sum(r["payload_matches"] for r in results))
    table(output/"archive_inputs.csv",inputs)
    table(output/"manifest_check.csv",results)
    (output/"archive.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8",newline="\n")
    print(audit)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("snapshot",type=Path)
    p.add_argument("--out",type=Path,default=ROOT)
    args=p.parse_args()
    inspect(args.archive,args.snapshot,args.out)
