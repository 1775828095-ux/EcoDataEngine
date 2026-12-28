"""Confirm the exported atmo.cli with four native runs from read-only original archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from swat7_inventory import BASE
from swat_arms import configure
from swat_expand import targets
from swat_forcing_coverage import verify_extension
from swat_native import ENGINE, digest, prepare, launch
from swat_results import discharge_path
from swat_round3 import table, rows
from swat_weather import BASINS


def rerun(record, archive, scenarios, output):
    huc = record["huc"]
    source = archive / "basins" / (huc + ".zip")
    if digest(source) != record["original_zip_sha256"] or record["engine_sha256"] != ENGINE:
        raise ValueError("Unexpected project or engine")
    root = output / huc / "single"
    engine = prepare(source, root)
    site = record["site"]
    comid, channel = int(record["comid"]), int(record["channel"])
    deposition = (scenarios / huc / "atmo.cli").read_bytes()
    verified = json.loads((scenarios / huc / "forcing.json").read_bytes())
    if verified["same_source"] or verified["output_sha256"] != record["atmo_sha256"]:
        raise ValueError("Unexpected deposition provenance")
    atmo = root / "atmo.cli"
    verify_extension(atmo.read_bytes(), deposition, record["atmo_sha256"])
    atmo.write_bytes(deposition)
    configure(root, huc, (site, comid, channel),
              extra_outputs=() if huc in BASINS else targets(archive, huc), year=2020)
    manifest = launch(engine, "single", source)
    flow = digest(discharge_path(root, comid, channel))
    lsu = digest(root / "lsunit_wb_day.txt")
    if (flow != record["flow_sha256"] or lsu != record["LSU_sha256"]
            or manifest["inputs"]["atmo.cli"] != record["atmo_sha256"]
            or manifest["archive_sha256"] != digest(source)):
        raise ValueError("Native outputs or forcing differ from the original pilot")
    print(huc, manifest["success"], flush=True)
    return dict(huc=huc, site=site, engine_sha256=ENGINE, exit=manifest["exit"],
                success=manifest["success"], same_source=False,
                original_zip_sha256=record["original_zip_sha256"],
                atmo_sha256=digest(atmo), flow_sha256=flow, LSU_sha256=lsu)


def main(archive, scenarios, output):
    cases = [r for r in rows(BASE / "swat4/2020/receipts.csv") if r["arm"] == "single"]
    if len(cases) != 4:
        raise ValueError("Unexpected pilot roster")
    output.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda row: rerun(row, archive, scenarios, output), cases))
    table(output / "native.csv", runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "scenarios", "output"):
        cli.add_argument(key, type=Path)
    main(**vars(cli.parse_args()))
