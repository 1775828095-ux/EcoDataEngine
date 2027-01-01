"""Inventory archived EQUATES members. No assumption of continuous hourly data."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/cmaq8"
MCIP = "GRIDBDY2D GRIDCRO2D GRIDDOT2D LUFRAC_CRO METBDY3D METCRO2D METCRO3D METDOT3D SOI_CRO".split()


def listing(folder, obj, fetch):
    name = obj["name"]
    if Path(name).name != name or not name.endswith(".contents.txt"):
        raise ValueError("Unsafe filename")
    path = folder / name
    if fetch and not path.exists():
        import requests
        from ecodata.models.cmaq7_restart import URL
        with requests.get(URL, params={"id": obj["object_id"], "export": "download"},
                          stream=True, timeout=45) as reply:
            reply.raise_for_status()
            buf = reply.raw.read(2_000_001, decode_content=True)
    else:
        buf = path.read_bytes()
    if len(buf) > 2_000_000 or sha256(buf).hexdigest() != obj["sha256"]:
        raise ValueError("Changed inventory: " + name)
    if not path.exists():
        path.write_bytes(buf)
    entries = {}
    for line in buf.decode().splitlines():
        if not line.startswith("-"):
            continue
        parts = line.split()
        member = PurePosixPath(parts[-1]).name
        if member in entries or int(parts[2]) <= 0:
            raise ValueError("Duplicate or empty member: " + member)
        entries[member] = int(parts[2])
    return entries


def coverage(entries):
    for month in ("01", "04", "07", "10"):
        for day in range(2, 16):
            date = f"2018{month}{day:02d}"
            met = [entries[f"{field}_{date}.nc4"] for field in MCIP]
            epic = entries[f"2018r1_EPIC0509_12US1_time{date}.nc4"]
            emissions = entries[f"emis_mole_all_{date}_12US1_nobeis_norwc_WR413_MYR_2018.nc4"]
            if min(*met, epic, emissions) <= 0:
                raise ValueError("Empty member for " + date)
            yield dict(date=date, met_count=len(met), met_bytes=sum(met),
                       epic_bytes=epic, merged_bytes=emissions,
                       met_evidence="tar_headers" if date == "20180412" else "listing")


def inventory(folder, fetch):
    folder.mkdir(parents=True, exist_ok=True)
    special = json.loads((folder/"april12.json").read_bytes())
    if special != json.loads((ROOT/"april12.json").read_bytes()):
        raise ValueError("Unverified archive headers")
    entries = dict(special["entries"])
    with (ROOT/"manifest.csv").open(encoding="utf8", newline="") as stream:
        for obj in csv.DictReader(stream):
            data = listing(folder, obj, fetch)
            if entries.keys() & data.keys():
                raise ValueError("Multiple archives for the same member")
            entries.update(data)
    return list(coverage(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rows = inventory(args.folder, args.fetch)
    with (args.folder/"coverage.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "days,", sum(sum(v for k,v in row.items() if k.endswith("_bytes"))
                                 for row in rows), "member bytes. Inventory only.")
