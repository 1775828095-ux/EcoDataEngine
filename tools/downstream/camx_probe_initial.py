"""Read-only platform preflight on the unchanged 7.40 public master case.

Never launch CAMx or create an input for a corrected run. A CSV header alone
tests the mechanism gate, never a full conversion or a scientific candidate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from netCDF4 import Dataset

if __package__:
    from .camx_ozone import digest
else:
    from camx_ozone import digest


def chemistry(folder):
    """Compare the exact 7.40 release pair, without changing adapter dispatch."""
    from ecodata.models.adapters.camx_emissions import AEROSOLS, GASES

    hashes = {
        "SIMPLE_NoEvap": "e83131c8ca7dc5c7fcc636740577ba4e36eee813f627c977eb328aaf05a76854",
        "COMPLX": "281afaab09021fd6c500844254ed683c131e6305c5b0b54a9aec54dceb219f36",
    }
    tables, records = [], []
    for suffix, checksum in hashes.items():
        path = folder / ("CAMx7.40.chemparam.CB6r5_CF3_" + suffix)
        if digest(path) != checksum:
            raise ValueError("Changed 7.40 CHEMPARAM " + suffix)
        lines = path.read_text(encoding="ascii").splitlines()
        header = dict(line.split("|", 1) for line in lines[:8])
        counts = {key.strip(): value for key, value in header.items()}
        ng, na = int(counts["Num gas"]), int(counts["Num PM, dt, sz bins"].split()[0])
        start = lines.index("Species Records") + 2
        pm = start + ng + 1
        gases = [line.split()[0] for line in lines[start:start + ng]]
        aerosols = [line.split()[0] for line in lines[pm:pm + na]]
        if (lines[pm + na] != "Reaction Records" or set(gases) != GASES or set(aerosols) != AEROSOLS
                or len(set(gases)) != ng or len(set(aerosols)) != na):
            raise ValueError("Mismatch between release and adapter species")
        tables.append(lines)
        records.append((gases, aerosols))
    differing = [i for i, (left, right) in enumerate(zip(*tables, strict=True), 1) if left != right]
    return {"sha256": hashes, "differing_lines": differing, "same_order": records[0] == records[1],
            "gas": len(records[0][0]), "aerosol": len(records[0][1])}


def probe(run):
    from ecodata.core.exceptions import SchemaError
    from ecodata.interface import camx_runner
    from ecodata.interface.camx_external_project import inspect
    from ecodata.interface.registered_conversion import compatible_netcdf
    from ecodata.models.adapters.camx_emissions import AEROSOLS, GASES
    from ecodata.round1 import convert

    receipt = json.loads((run / "run.json").read_text(encoding="utf8"))
    if not receipt["completed"] or receipt["scope"] != "master_only_first_hour":
        raise ValueError("Require a completed 36 km first-hour run")
    day, = receipt["days"]
    control = run.resolve() / "20160610/CAMx.in"
    if day["control_sha256"] != digest(control) or day["exit_code"] != 0:
        raise ValueError("Failed run or changed control file")
    report = inspect(control)
    inputs = {item["key"]: item for item in report["inputs"]}
    if ({k: v["sha256"] for k, v in inputs.items()}
            != {k: v["sha256"] for k, v in day["inputs"].items()}):
        raise ValueError("Changed input files")
    if (inputs["Initial_Conditions"]["sha256"] != "93f57e7af295b031f67ae6973789ced8bfb3cd607a2c6b57c0610d76c271d7df"
            or inputs["Chemistry_Parameters"]["sha256"] != "281afaab09021fd6c500844254ed683c131e6305c5b0b54a9aec54dceb219f36"):
        raise ValueError("Expected the unmodified official initial field and chemistry")
    original = Path(inputs["Initial_Conditions"]["path"])
    audit = {"control_sha256": digest(control), "number_of_inputs": len(inputs),
             "chemistry": chemistry(Path(inputs["Chemistry_Parameters"]["path"]).parent),
             "completeness": report["completeness"], "candidate_created": False,
             "initial_ozone": report["initial_ozone"],
             "registered_exe_exists": camx_runner.EXE.is_file(),
             "registered_pin_matches_native_run": camx_runner.PIN == receipt["sha256"]}
    with Dataset(original) as ds:
        fields = set(ds.getncattr("VAR-LIST").split()) - {"z"}
        audit.update(variables=len(ds.variables), o3_units=ds["O3"].units.strip(),
                     o3_description=ds["O3"].var_desc.strip(),
                     initial_gases=len(fields & GASES), initial_aerosols=len(fields & AEROSOLS),
                     other_initial_fields=sorted(fields - GASES - AEROSOLS),
                     o3_shape=ds["O3"].shape, tflag=ds["TFLAG"][0, 0, :].tolist(),
                     etflag=ds["ETFLAG"][0, 0, :].tolist(),
                     coordinate_min={k: float(ds[k][:].min()) for k in ("X", "Y", "longitude")})
    cfg = {"mode": "initial_concentrations", "version": "CAMx-7.40", "mechanism": "CB6r5_CF3_COMPLX"}
    try:
        convert("camx", b"time,row,col,layer,O3\n", cfg)
    except SchemaError as exc:
        audit["header_only_conversion_message"] = str(exc)
    try:
        audit["identity_check"] = compatible_netcdf(original.read_bytes(), original)
    except ValueError as exc:
        audit["identity_error"] = str(exc)
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = probe(args.run)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
