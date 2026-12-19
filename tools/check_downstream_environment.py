"""Controlled MODFLOW 6 experiment using the platform's static-grid delivery path."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import xarray as xr
from flopy.mf6 import MFSimulation
from flopy.utils import HeadFile

from ecodata.desktop import modflow6
from ecodata.desktop.modflow6_fusion import _nearest
from ecodata.desktop.scan import Scanner

K = "hydraulic_conductivity"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/modflow6/benchmark.zip"


def solve(folder, name, fields):
    """Use a fresh scan, independent model workspace and real native outputs per arm."""
    archive = folder / f"{name}.zip"
    with ZipFile(archive, "x") as z:
        for path, dataset in fields.items():
            z.writestr(path, bytes(dataset.to_netcdf(engine="scipy")))
    scan, _ = Scanner().scan(str(archive), shallow=True)
    prepared = modflow6.prepare(scan, lambda _: None)
    result = modflow6.execute(scan, prepared, lambda _: None, solve=True)
    files = dict(result["files"])
    manifest = json.loads(files["modflow6_manifest.json"])
    report = manifest["solver"]
    if not report["normal_termination"] or not report["boundary_match"]:
        raise RuntimeError("Unverified simulation")
    path = folder / f"{name}.hds"
    path.write_bytes(files["groundwater.hds"])
    with HeadFile(path) as reader:
        head = reader.get_data()[0, ::-1].copy()  # model north first, benchmark south first
    native = folder / name
    native.mkdir()
    for item in manifest["files"]:
        if Path(item).name != item:
            raise ValueError("Unexpected native filename")
        (native / item).write_bytes(files[item])
    model = MFSimulation.load(sim_ws=native, verbosity_level=0).get_model()
    conductivity = model.npf.k.array[0, ::-1].copy()
    selected = prepared[1][0].dataset
    np.testing.assert_allclose(conductivity, selected[K if K in selected else "hk"].values,
                               rtol=1.e-7, atol=0.)
    audit = dict(version=report["version"], normal=report["normal_termination"],
                 budget_percent=report["abs_budget_discrepancy_percent"])
    if prepared[3]:
        row = prepared[3]["fields"][0]
        audit.update({key: row[key] for key in (
            "default", "comparison_source", "confirmation_count", "selection_count",
            "overlap", "pairs_before", "pairs_after", "selected_graph")})
        audit["review"] = row["review"]["status"]
        if manifest["fusion_fields"] != ([K] if row["default"] == "fusion" else []):
            raise RuntimeError("Native delivery does not match the selected field")
    return conductivity, head, audit


def experiment(work, regional):
    work.mkdir(parents=True, exist_ok=False)
    with ZipFile(EXAMPLE) as z:
        fields = {n: xr.load_dataset(io.BytesIO(z.read(n)), engine="scipy") for n in z.namelist()}
    aquifer = fields["aquifer.nc"]
    if regional:
        # Fixed stress: donor gets an additional +0.60 m/day in the northern half.
        fields["additional.nc"].k.values[:] += 60.  # cm/day
    donor = fields["survey.nc"].k.fillna(fields["additional.nc"].k).values / 100.
    xy = np.column_stack([axis.ravel() for axis in np.meshgrid(aquifer.x, aquifer.y)])
    primary = _nearest(aquifer.hk, xy).values
    equal = np.where(np.isnan(aquifer.hk.values), donor, .5 * (aquifer.hk.values + donor))
    reference = fields["benchmark.nc"][K].values
    free = ~np.isfinite(aquifer.constant_head.values)
    if not free.any() or not np.isfinite(donor).all():
        raise ValueError("Incomplete control")
    # Do not expose the reference head to any selection step.
    delivered = solve(work, "platform", fields)

    def single(name, conductivity):
        source = aquifer.copy(deep=True)
        source.hk.values[:] = conductivity
        values, head, audit = solve(work, name, {"aquifer.nc": source})
        np.testing.assert_allclose(values, conductivity)
        return values, head, audit

    _, target, reference_audit = single("reference", reference)
    result = {"reference": reference_audit, "free_cells": int(free.sum())}
    for name, field in (("primary", primary), ("donor", donor), ("equal", equal), ("platform", None)):
        try:
            values, head, audit = delivered if name == "platform" else single(name, field)
        except ValueError as exc:
            if "末步水量收支相对差" not in str(exc):
                raise
            result[name] = {"status": "failed_water_budget", "reason": str(exc)}
            continue
        residual = (head - target)[free]
        audit.update(k_rmse_m_day=float(np.sqrt(np.mean((values - reference)**2))),
                     head_rmse_m=float(np.sqrt(np.mean(residual**2))),
                     head_max_abs_m=float(np.max(np.abs(residual))))
        result[name] = audit
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    root = parser.parse_args().work
    root.mkdir(parents=True, exist_ok=False)
    summary = {"benchmark_sha256": hashlib.sha256(EXAMPLE.read_bytes()).hexdigest(),
               "basis": "synthetic paired steady-state projects, same reference model"}
    for scenario in ("benchmark", "regional"):
        summary[scenario] = experiment(root / scenario, scenario == "regional")
    output = root / "downstream.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(output)
