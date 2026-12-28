"""Read-only cross-check of the 01 UTC CAMx 7.40 master05 restart against its mass budget."""
import argparse
import json
from pathlib import Path
import struct

from netCDF4 import Dataset
import numpy as np
import pandas as pd

from ecodata.interface.camx_initial_contract import grid_conflicts

if __package__:
    from .camx_aqs2016 import metrics
    from .camx_initial_audit import START, HOUR, digest, read_ozone, station_windows
else:
    from camx_aqs2016 import metrics
    from camx_initial_audit import START, HOUR, digest, read_ozone, station_windows


# Only this archived run has a known binary layout, species order and mass record.
GRID = (-97., 40., 0, -2556000., -1872000., 36000., 36000., 158, 91, 20, 2, 0, 33., 45., 0.)
STAMP = struct.pack(">ifif", 16162, 1., 16162, 1.1)  # wrtcon.f sets etim3 = etim + .1
INSTANT = "33d269173620311d27259b057cf8c8e7fe5221c74aa6c28be1e282d26178b86b"
MASS = "05783ca78107dccdfa9a21cdc86110e906e966f119374cc6a05a90c82b0f74b7"


def record(stream, size):
    """Read a bounded sequential big-endian Fortran record."""
    marker = struct.pack(">I", size)
    if stream.read(4) != marker:
        raise ValueError("Unexpected CAMx record length")
    data = stream.read(size)
    if len(data) != size or stream.read(4) != marker:
        raise ValueError("Truncated or damaged CAMx record")
    return data


def read_instant(stream):
    """Stream all species, retaining only O3 in native micromoles per cubic metre."""
    header = record(stream, 304)
    if (header[:40:4].decode("ascii").strip() != "INSTANT" or
            header[280:] != struct.pack(">ii", 0, 116) + STAMP):
        raise ValueError("Expected the 01 UTC master05 INSTANT record")
    if (struct.unpack(">ffiffffiiiiifff", record(stream, 60)) != GRID or
            struct.unpack(">iiii", record(stream, 16)) != (1, 1, 158, 91)):
        raise ValueError("Wrong master05 grid")
    packed = record(stream, 116 * 40)
    names = [packed[i:i+40:4].decode("ascii").strip() for i in range(0, len(packed), 40)]
    if len(set(names)) != 116 or "" in names or "O3" not in names or record(stream, 16) != STAMP:
        raise ValueError("Missing species or wrong restart time")
    ozone = np.empty((20, 91, 158), dtype=float)
    for name in names:
        for layer in range(len(ozone)):
            data = record(stream, 44 + 91*158*4)
            if data[:4] != struct.pack(">I", 1) or data[4:44:4].decode("ascii").strip() != name:
                raise ValueError("Wrong segment or out-of-order CAMx restart species")
            if name == "O3":
                ozone[layer] = np.frombuffer(data, dtype=">f4", offset=44).reshape(91, 158)
    if stream.read(1) or not np.isfinite(ozone).all() or ozone.min() < 0:
        raise ValueError("Unexpected trailing records or invalid O3")
    return ozone


def convert(ozone, met):
    """Compare mass in native units and convert the near-surface field at the same instant."""
    if ((met.XCENT, met.YCENT, met.XORIG, met.YORIG, met.XCELL, met.YCELL) != GRID[:2]+GRID[3:7]
            or sorted([met.P_ALP, met.P_BET]) != [33., 45.] or met.ITZON != 0 or grid_conflicts(met)):
        raise ValueError("Meteorology grid differs from the restart")
    for key in ("TFLAG", "ETFLAG"):
        flag = met[key][1]
        if np.ma.is_masked(flag) or not np.all(flag == [2016162, 10000]):
            raise ValueError("Expected instantaneous meteorology at 01 UTC")

    def field(name, unit):
        raw = met[name][1]
        if (met[name].units.strip() != unit or raw.shape != ozone.shape or
                np.ma.is_masked(raw) or not np.isfinite(raw).all() or raw.min() <= 0):
            raise ValueError("Invalid meteorology for " + name)
        return np.asarray(raw, dtype=float)

    temp, pressure = field("temperature", "K"), field("pressure", "mb")
    thickness = np.diff(field("z", "m AGL"), axis=0, prepend=0.)
    if thickness.min() <= 0:
        raise ValueError("Invalid layer thickness")
    a, b = np.deg2rad([90-met.P_ALP, 90-met.P_BET])
    x = np.deg2rad(90-np.asarray(met["latitude"][:], dtype=float))
    exponent = np.log(np.sin(a)/np.sin(b)) / np.log(np.tan(a/2)/np.tan(b/2))
    scale = np.sin(b) / np.sin(x) * (np.tan(x/2)/np.tan(b/2))**exponent
    volume = met.XCELL * met.YCELL * thickness / scale**2
    # massum excludes the outer ring. Invert the 7.40 readcnc non-restart conversion for ppb.
    total = float((volume * ozone * 1e-6)[:, 1:-1, 1:-1].sum())
    return total, ozone[0] * 1000 * temp[0] * 1013 / (44.9 * 273 * pressure[0])


def compare(pairs, hourly, instant):
    """Observations score the hourly field only. Compare the two model fields separately."""
    rows, cols = pairs.row_0.to_numpy(), pairs.col_0.to_numpy()
    if (instant.shape != hourly.shape or (pairs.model_layer != 1).any() or
            any(n.min() < 0 or n.max() >= bound for n, bound in zip((rows, cols), hourly.shape))):
        raise ValueError("Wrong evaluation cells")
    model = hourly[rows, cols]
    if not np.allclose(pairs.model_ppb, model, rtol=0, atol=1e-10):
        raise ValueError("AQS evaluation requires the matching hourly mean")
    measured = pairs.observed_ppb.to_numpy()
    diff = np.abs(instant[rows, cols] - model)
    if not np.isfinite(measured).all() or not np.isfinite(diff).all():
        raise ValueError("Invalid matched values")
    scores = metrics(pairs.assign(model_ppb=model, delta_ppb=model-measured))
    return {"hourly_baseline_vs_aqs": scores,
            "model_only_abs_endpoint_minus_hourly_ppb": {
                "mean": float(diff.mean()), "median": float(np.median(diff)),
                "p95": float(np.quantile(diff, .95)), "max": float(diff.max())}}


def audit(run):
    run = run.resolve()
    receipt = json.loads((run / "run.json").read_bytes())
    day, = receipt["days"]
    if day["exit_code"] or receipt["sha256"] != "b239f3c4b18a672efdb8e40841949dd26924c30da03fc2878f723ffe9692bf2e":
        raise ValueError("Expected a successful native 7.40 run")
    windows = station_windows(run)
    met = day["inputs"]["Met3D_Grid(1)"]
    met_path = (run / "20160610" / met["path"]).resolve()
    restart, mass, average = [run / "outputs" / ("CAMx.v7.40.36.12.20160610." + ext)
                              for ext in ("inst", "mass", "avrg.grd01.nc")]
    if (digest(restart) != INSTANT or digest(mass) != MASS or digest(met_path) != met["sha256"]
            or digest(average) != day["ozone"][0]["sha256"]):
        raise ValueError("Changed master05 artifacts")
    with restart.open("rb") as stream:
        ozone = read_instant(stream)
    with Dataset(met_path) as ds:
        total, instant = convert(ozone, ds)
    native, = [line.split()[5] for line in mass.read_text(encoding="ascii").splitlines()
               if line.split()[:4] == ["O3", "1", "16/06/10", "01:00:00"]]
    if f"{total:.4E}" != native:
        raise ValueError("O3 restart mass differs from the native budget")
    hourly = read_ozone(average, 10, 1, 1)[0, 0]
    pairs = pd.read_csv(run / "predefined/evaluation/pairs.csv")
    return {"case": "CAMx 7.40 master05", "run_sha256": digest(run / "run.json"),
            "restart_sha256": INSTANT, "mass_sha256": MASS, "met_sha256": met["sha256"],
            "average_sha256": day["ozone"][0]["sha256"], "snapshot_utc": (START+HOUR).isoformat(),
            "native_o3_unit": "umol m-3", "restart_mol": total, "native_mol": native,
            "station_windows": windows, **compare(pairs, hourly, instant),
            "eligible_for_00_utc_initial_update": False,
            "scope": "Later native snapshot only. Hourly AQS cannot verify instantaneous O3."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                              encoding="utf8")
    print(json.dumps(result, indent=2, allow_nan=False))
