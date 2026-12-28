"""Verify the 2016 CAMx master05 initial snapshot without editing the native case."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ecodata.interface.camx_initial_contract import grid_conflicts, utc_flag

if __package__:
    from .camx_probe_initial import digest, probe
    from .camx_public import read_ozone
else:
    from camx_probe_initial import digest, probe
    from camx_public import read_ozone


START = datetime(2016, 6, 10, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def initial_moles(o3, met):
    """7.40 ncf_readcnc, grdprep, massum and wrtmass. Exclude the outer ring."""
    def field(name, unit):
        v = met[name]
        if v.units.strip() != unit or v[0].shape != o3.shape or np.ma.is_masked(v[0]):
            raise ValueError("Unexpected meteorology for " + name)
        return np.asarray(v[0], dtype=float)

    temperature, pressure = field("temperature", "K"), field("pressure", "mb")
    thickness = np.diff(field("z", "m AGL"), axis=0, prepend=0.)
    if any(not np.isfinite(a).all() or a.min() <= 0 for a in (temperature, pressure, thickness)):
        raise ValueError("Invalid CAMx meteorology")
    a, b = np.deg2rad([90-met.P_ALP, 90-met.P_BET])
    x = np.deg2rad(90-np.asarray(met["latitude"][:], dtype=float))
    exponent = np.log(np.sin(a)/np.sin(b)) / np.log(np.tan(a/2)/np.tan(b/2))
    scale = np.sin(b) / np.sin(x) * (np.tan(x/2)/np.tan(b/2))**exponent
    volume = met.XCELL * met.YCELL * thickness / scale**2
    concentration = o3 * 44.9 * 273 / temperature * pressure / 1013
    return float((volume * concentration * 1e-6)[:, 1:-1, 1:-1].sum())


def station_windows(run):
    """Only check identity, cell isolation and times. Do not train on hourly means."""
    frozen = run / "predefined"
    scope = json.loads((frozen / "scope.json").read_text(encoding="utf8"))
    if scope["run_sha256"] != digest(run / "run.json"):
        raise ValueError("AQS split belongs to a different baseline")
    counts, used_cells, used_sites = {}, set(), set()
    for role in ("development", "review", "evaluation"):
        is_eval = role == "evaluation"
        path = frozen / role / ("pairs.csv" if is_eval else "prior.csv")
        group = scope["groups"][role]
        if digest(path) != group["sha256"]:
            raise ValueError("Changed AQS partition " + role)
        begin = START if is_eval else START-HOUR
        cells, sites = set(), set()
        with path.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if (datetime.fromisoformat(row["start_utc"]) != begin or
                        datetime.fromisoformat(row["end_utc"]) != begin+HOUR):
                    raise ValueError("Wrong AQS averaging period in " + role)
                cell = (int(row["row_0"]), int(row["col_0"]))
                if row["site"] in sites or row["site"] in used_sites or cell in used_cells:
                    raise ValueError("Repeated AQS site or cross-partition grid cell")
                cells.add(cell)
                sites.add(row["site"])
        if len(cells) != group["cells"] or len(sites) != group["sites"]:
            raise ValueError("Changed AQS sample size")
        used_sites.update(sites)
        used_cells.update(cells)
        counts[role] = dict(sites=len(sites), cells=len(cells), start_utc=begin.isoformat(),
                            end_utc=(begin+HOUR).isoformat(), eligible_as_instantaneous=0)
    return counts


def audit(run, output):
    run, output = run.resolve(), output.resolve()
    receipt = json.loads((run / "run.json").read_text(encoding="utf8"))
    if receipt["sha256"] != "b239f3c4b18a672efdb8e40841949dd26924c30da03fc2878f723ffe9692bf2e":
        raise ValueError("Expected the original public 7.40 executable receipt")
    report = probe(run)
    check = report["initial_ozone"]
    if (check["snapshot_utc"] != START.isoformat() or check["control_start_utc"] != START.isoformat()
            or check["record_end_utc"] != (START+6*HOUR).isoformat() or check["allow_ozone_change"]):
        raise ValueError("Not the original 2016 INITIAL contract")
    day, = receipt["days"]
    paths = {key: (run / "20160610" / day["inputs"][key]["path"]).resolve()
             for key in ("Initial_Conditions", "Met3D_Grid(1)")}
    log, mass, average = [run / "outputs" / ("CAMx.v7.40.36.12.20160610." + ext)
                          for ext in ("out", "mass", "avrg.grd01.nc")]
    if (digest(log) != day["runlog_sha256"] or digest(average) != day["ozone"][0]["sha256"]
            or digest(mass) != "05783ca78107dccdfa9a21cdc86110e906e966f119374cc6a05a90c82b0f74b7"):
        raise ValueError("Changed native CAMx artifacts")
    text = log.read_text(encoding="ascii", errors="replace")
    if any(s not in text for s in ("Read initial condition file at      0.   16162",
                                   "Date/time: 16/06/10 00:00:00", "END SIMULATION")):
        raise ValueError("Missing native initial read evidence")
    native, = [line.split()[4] for line in mass.read_text(encoding="ascii").splitlines()
               if line.split()[:4] == ["O3", "1", "16/06/10", "01:00:00"]]
    read_ozone(average, 10, 1, 1)
    groups = station_windows(run)
    with Dataset(paths["Initial_Conditions"]) as ic, Dataset(paths["Met3D_Grid(1)"]) as met, Dataset(average) as avg:
        if any(utc_flag(met, k) != START for k in ("TFLAG", "ETFLAG")):
            raise ValueError("Need instantaneous 00 UTC meteorology")
        for ds in (met, avg):
            if (grid_conflicts(ds) or
                    any(getattr(ic, k) != getattr(ds, k) for k in
                        "NCOLS NROWS XCENT YCENT P_GAM XCELL YCELL XORIG YORIG".split()) or
                    sorted((ic.P_ALP, ic.P_BET)) != sorted((ds.P_ALP, ds.P_BET))):
                raise ValueError("Unconfirmed master grid")
            for axis in ("X", "Y"):
                if (ic[axis].units.strip() != "km" or ds[axis].units.strip() != "km" or
                        not np.allclose(ic[axis][:], ds[axis][:], rtol=0, atol=.001)):
                    raise ValueError("Unconfirmed grid centres")
        if ic["z"].units.strip() != "m" or not np.array_equal(ic["z"][0], met["z"][0]):
            raise ValueError("Layer heights disagree")
        values = np.asarray(ic["O3"][0], dtype=float)
        total = initial_moles(values, met)
        if f"{total:.4E}" != native:
            raise ValueError("Initial O3 mass disagrees with native mass balance")
        output.mkdir(parents=True, exist_ok=False)
        diagnostic = output / "solver_ozone.nc"
        with Dataset(diagnostic, "w") as ds:
            ds.title = "Solver interpretation only. Not a native initial file or fusion candidate."
            ds.source_initial_sha256 = day["inputs"]["Initial_Conditions"]["sha256"]
            ds.source_declared_unit = check["declared_unit"]
            ds.geometry = "Master grid verified against instantaneous meteorology and native hourly output"
            for dim, size in zip(("layer", "row", "col"), values.shape, strict=True):
                ds.createDimension(dim, size)
            time = ds.createVariable("time", "i4", ())
            time.units = "seconds since 2016-06-10 00:00:00 UTC"
            time.assignValue(0)
            for key, unit in (("longitude", "degrees_east"), ("latitude", "degrees_north")):
                var = ds.createVariable(key, "f8", ("row", "col"))
                var.units = unit
                var[:] = met[key][:]
            var = ds.createVariable("O3_as_read", "f8", ("layer", "row", "col"))
            var.units, var.cell_methods, var.coordinates = "ppmv", "time: point", "time latitude longitude"
            var[:] = values
        with Dataset(diagnostic) as ds:
            if not np.array_equal(ds["O3_as_read"][:], values):
                raise ValueError("Diagnostic copy changed O3 values")
    result = dict(initial=check, native_start_mol=float(native), calculated_start_mol=total,
                  station_windows=groups, source_hashes={k: day["inputs"][k]["sha256"] for k in paths},
                  mass_sha256=digest(mass), output_sha256=digest(average), diagnostic_sha256=digest(diagnostic),
                  native_run_repeated=False, candidate_created=False, producer_unit_confirmed=False,
                  texas_2019=False)
    (output / "evidence.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.output), indent=2))
