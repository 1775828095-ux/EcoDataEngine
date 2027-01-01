"""Check the TDep importer against every archived Upper Mississippi project."""
import argparse
from pathlib import Path
import json
from zipfile import ZipFile

from ecodata.models import swat7_tdep as dep
from swat_forcing_coverage import parse_annual, verify_extension
from swat_native import digest
from swat_round3 import rows, table

BASE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"


def inventory(archive, grids, output):
    manifest = rows(BASE / "swat6/manifest_check.csv")
    known = {row["huc"]: row for row in rows(BASE / "swat4/coverage.csv")}
    if len({r["huc"] for r in manifest}) != len(manifest) or len(manifest) != 132:
        raise ValueError("Unexpected basin roster")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in manifest:
        huc = row["huc"]
        project = archive / "basins" / (huc + ".zip")
        folder = output / huc
        dep.export_scenario(project, grids, folder)
        result = json.loads((folder / "forcing.json").read_bytes())
        if result["input_sha256"] != row["nam_sha256"] or result["same_source"]:
            raise ValueError("Wrong source or provenance")
        new = (folder / "atmo.cli").read_bytes()
        with ZipFile(project) as source:
            original = source.read("atmo.cli")
        if verify_extension(original, new, result["output_sha256"]) != 2020:
            raise ValueError("Unverified time span")
        _, _, data, _ = parse_annual(new)
        if len(data) != int(row["zones"]) or len(data) != result["station_count"]:
            raise ValueError("Wrong station count")
        if any(result["stations"][k][name] != values[name][-1]
               for k, values in data.items() for name in dep.SPECIES):
            raise ValueError("Derived forcing differs from input audit")
        if huc in known and result["output_sha256"] != known[huc]["derived_atmo"]:
            raise ValueError("Mismatch with the original point-sampling pilot")
        records.append(dict(huc=huc, zones=len(data), inputs=4*len(data),
                            previous_pilot=int(huc in known), same_source=result["same_source"],
                            original=result["input_sha256"], derived=result["output_sha256"],
                            receipt=digest(folder / "forcing.json")))
        if len(records) % 10 == 0:
            print(huc, len(records), flush=True)
    table(output / "coverage.csv", records)
    print(len(records), sum(r["zones"] for r in records), sum(r["inputs"] for r in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "grids", "output"):
        cli.add_argument(arg, type=Path)
    inventory(**vars(cli.parse_args()))
