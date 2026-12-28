"""Check whether the public PDDS example identifies calibration targets for our evaluation."""
from argparse import ArgumentParser
from decimal import Decimal
import json
from pathlib import Path
from zipfile import ZipFile

from swat17_extend import OLD, expansion, rows
from swat_native import digest

FILES = {
    "GageListSelected.txt": "2b9290d2ca537c0428ed18d472bd91b01d10e98ce4f1bd9e6bb8682cbbfcb253",
    "huc8_list.txt": "b24df06e7084df1b8a1c6cee8691f35f20e05227e026e106f44ed6e57be97351",
    "lookup_example.csv": "4a397950c36de7fcaad31ef37b173c76cccf0fe31d9498a3ba560d549ee9c91a",
}


def records(z, filename):
    return [line.split() for line in z.read(filename).decode("latin1").splitlines()[2:] if line.strip()]


def bind(channels, entry):
    """Channel numbers can change between model builds. Require unique geographic evidence."""
    matches = [r for r in channels if r[2] == entry["UN_CHA_ID"]]
    if (len(matches) != 1 or matches[0][4] != entry["HUC12"]
            or Decimal(matches[0][8]) != Decimal(entry["DA_ha_SWAT+"])):
        raise ValueError("Non-unique COMID, changed HUC12 or drainage area")
    return matches[0][0]


def check(basins, demo, out):
    if any(digest(demo / name) != sha for name, sha in FILES.items()):
        raise ValueError("The public calibration example has changed")
    ids = (demo / "huc8_list.txt").read_text().split()
    selected = (demo / "GageListSelected.txt").read_text().split()
    stations = {r["station_id"]: (r["huc8"], r["channel"], r["comid"]) for r in rows(OLD / "cases.csv")}
    stations.update({r["site"]: (r["huc"], r["channel"], r["comid"]) for r in expansion()})
    evidence = dict(example_selected_overlap=sorted(set(selected) & stations.keys()), basins=[])
    for h in ids:
        zip_path = basins / (h + ".zip")
        example = [r for r in rows(demo / "lookup_example.csv") if r["HUC12"].startswith(h)]
        with ZipFile(zip_path) as z:
            channels = records(z, "cha.key")
            mapped = {r["STATIONID"]: bind(channels, r) for r in example}
            target, = set(selected) & mapped.keys()
            entry = dict(huc=h, project_sha256=digest(zip_path), count=len(example),
                         unique_comids=len(set(r["UN_CHA_ID"] for r in example)),
                         renumbered=sum(mapped[r["STATIONID"]] != r["CHA_NUMB"] for r in example),
                         example_target=target, shared_sites=[])
            for r in example:
                site = r["STATIONID"]
                if site in stations:
                    if (h, mapped[site], r["UN_CHA_ID"]) != stations[site]:
                        raise ValueError("Published gauge binding differs from the original NAM channel")
                    entry["shared_sites"].append(dict(site=site, comid=r["UN_CHA_ID"], nam=mapped[site],
                                                      example=r["CHA_NUMB"]))
            evidence["basins"].append(entry)
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("basins", "demo", "out"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
