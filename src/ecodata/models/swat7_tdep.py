"""Build a separate SWAT+ annual deposition file for a 2020 TDep hindcast.

Run as python -m ecodata.models.swat7_tdep PROJECT.zip TDEP_FOLDER NEW_DIRECTORY.
No extraction, executable invocation, model calendar edits or default overrides.
"""
import argparse
import hashlib
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from zipfile import ZipFile


# EPA Output_v2026.01, 2020 only. Pin the physical fields, units and period.
LAYERS = {
    "nh4_ww": "a5ccbd29f47caa486d32ee95d526dd399e55f91502326429b57178f5015e1289",
    "no3_ww": "160765757b4569419dba1f3aad74dc835750975d630a4cbf10b2bbce810f1f8e",
    "nh4_dw": "4c9aa62699ff8e9cdb8b0ae89c7fc804adfc4f86d5cc41108d45a95aa2e4a0dc",
    "no3_dw": "3137811272d1d1444093ffdad73a156448c3407a0ff55ad78209820a76101a24",
    "precip_ww": "d3b0489f20e3484ce58db3cccb7a35c9d16e04aea731f4d34677e8553f544c7e",
}
SPECIES = ("nh4_wet", "no3_wet", "nh4_dry", "no3_dry")
HEADER = "NUM_STA TIMESTEP MO_INIT YR_INIT NUM_AA"
MAX_METADATA = 8 * 1024**2


def parse_history(blob):
    """Only accept the original NAM annual format, with or without copied end padding."""
    lines = [line.split() for line in blob.decode("latin1").splitlines() if line.strip()]
    if len(lines) < 8 or lines[1] != HEADER.split():
        raise ValueError("Invalid atmo.cli header")
    count, *calendar = lines[2]
    if calendar != ["yr", "0", "1960", "60"] or len(lines) != 3 + 5 * int(count):
        raise ValueError("Expected annual atmospheric records for 1960 through 2019")
    history = {}
    for pos in range(3, len(lines), 5):
        key, = lines[pos]
        if key in history or not re.fullmatch("[0-9]{12}", key):
            raise ValueError("Duplicate or malformed HUC12")
        history[key] = {}
        for label, row in zip(SPECIES, lines[pos+1:pos+5], strict=True):
            if len(row) not in (61, 62) or row[-1] != label:
                raise ValueError("Missing or reordered atmospheric series")
            data = tuple(map(float, row[:-1]))
            if not all(isfinite(v) and v >= 0 for v in data):
                raise ValueError("Invalid historical deposition")
            if len(data) == 61 and data[60] != data[59]:
                raise ValueError("Unidentified extra atmospheric value")
            history[key][label] = data[:60]
    return history


def read_project(project):
    """Only read the binding, labelled history and station positions."""
    def metadata(name):
        if bundle.getinfo(name).file_size > MAX_METADATA:
            raise ValueError("Oversized station metadata")
        return bundle.read(name)

    with ZipFile(project) as bundle:
        names = [entry.casefold() for entry in bundle.namelist()]
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous project member")
        climate = [r.split() for r in metadata("file.cio").splitlines()
                   if r.split()[:1] == [b"CLIMATE"]]
        if (len(climate) != 1 or climate[0][1:2] != [b"weather-sta.cli"]
                or climate[0][4:5] != [b"pcp.cli"] or climate[0][9:] != [b"atmo.cli"]):
            raise ValueError("Unresolved climate binding")
        original = metadata("atmo.cli")
        history = parse_history(original)
        rows = [r.split() for r in metadata("weather-sta.cli").decode("latin1").splitlines()
                if r.strip()]
        if len(rows) != 2 + len(history) or rows[1] != "NAME WGN PCP TMP SLR HMD WND WND_DIR ATMO_DEP".split():
            raise ValueError("Unexpected weather station table")
        catalogue = [r.split() for r in metadata("pcp.cli").decode("latin1").splitlines()
                     if r.strip()]
        expected = {k + ".pcp" for k in history}
        if (len(catalogue) != 2 + len(expected) or catalogue[1] != ["PCP_FILE"]
                or any(len(r) != 1 for r in catalogue[2:])
                or {r[0] for r in catalogue[2:]} != expected):
            raise ValueError("Unbound precipitation file catalogue")
        points = {}
        for row in rows[2:]:
            if (len(row) != 9 or row[0] != row[8] or row[0] not in history
                    or row[2] != row[0] + ".pcp" or row[0] in points):
                raise ValueError("Inconsistent station, precipitation or deposition identifier")
            with bundle.open(row[2]) as pcp:
                name, fields, geo = [pcp.readline(1024).split() for _ in range(3)]
            if (name != [row[2].encode()] or fields != b"NBYR TSTEP LAT LONG ELEV".split()
                    or len(geo) != 5 or geo[1] != b"0"):
                raise ValueError("Unexpected precipitation metadata")
            lat, lon = map(float, geo[2:4])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Invalid station coordinates")
            points[row[0]] = (lon, lat)
    return history, points, hashlib.sha256(original).hexdigest()


def annual_values(wet_nh4, wet_no3, dry_nh4, dry_no3, rain_cm):
    """Convert wet kg N/ha to mg N/L. Keep particulate dry kg N/ha/year."""
    if rain_cm <= 0 or not all(isfinite(x) and x >= 0 for x in
                               (wet_nh4, wet_no3, dry_nh4, dry_no3, rain_cm)):
        raise ValueError("Invalid TDep annual value")
    return 10 * wet_nh4 / rain_cm, 10 * wet_no3 / rain_cm, dry_nh4, dry_no3


def sample(grids, points):
    """Project each point independently into each pinned EPA grid."""
    from rasterio.io import MemoryFile
    from rasterio.warp import transform

    if not points:
        raise ValueError("No station positions")
    values = {key: [] for key in points}
    for layer, expected in LAYERS.items():
        stem = layer + "-2020"
        archive = Path(grids) / (stem + ".zip")
        if archive.stat().st_size > 8 * 1024**2:
            raise ValueError("Oversized TDep archive")
        body = archive.read_bytes()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError("Unexpected TDep input " + stem)
        with ZipFile(BytesIO(body)) as bundle, MemoryFile(bundle.read(stem + ".tif")) as mem, mem.open() as grid:
            if grid.count != 1 or grid.crs.to_epsg() != 5070 or grid.scales != (1.,) or grid.offsets != (0.,):
                raise ValueError("Unexpected grid or scaling")
            xy = list(zip(*transform("EPSG:4326", grid.crs, *zip(*points.values()))))
            for key, loc, cell in zip(points, xy, grid.sample(xy, masked=True), strict=True):
                i, j = grid.index(*loc)
                if not (0 <= i < grid.height and 0 <= j < grid.width) or cell.mask.any():
                    raise ValueError(f"Missing TDep grid cell for {key}")
                values[key].append(float(cell[0]))
    return {key: annual_values(*row) for key, row in values.items()}


def render(history, forcing):
    if not history or set(history) != set(forcing):
        raise ValueError("Different atmospheric stations")
    lines = ["Independent EPA TDep sensitivity 2020; not historical NAM", HEADER,
             f"{len(history)} yr 0 1960 61"]
    changed = False
    for key, series in history.items():
        lines.append(key)
        for label, value in zip(SPECIES, forcing[key], strict=True):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid derived flux or concentration")
            text = f"{value:.9f}"
            changed |= float(text) != series[label][-1]
            lines.append(" ".join(map(str, series[label])) + " " + text + " " + label)
    if not changed:
        raise ValueError("No independent 2020 information")
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def export_scenario(project, grids, destination):
    """Create a new evidence directory and return the run metadata."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    history, points, source = read_project(project)
    forcing = sample(grids, points)
    result = render(history, forcing)
    receipt = {
        "source": "EPA TDep Output_v2026.01",
        "mode": "sensitivity_hindcast_only",
        "same_source": False, "added_year": 2020,
        "sampling": "cell containing WGS84 precipitation station",
        "station_count": len(points), "input_sha256": source,
        "output_sha256": hashlib.sha256(result).hexdigest(),
        "layers_sha256": LAYERS, "units": ["mg N/L", "mg N/L", "kg N/ha/y", "kg N/ha/y"],
        "stations": {k: dict(lon_lat=points[k], **{name: float(f"{v:.9f}") for name, v in
                                                      zip(SPECIES, forcing[k], strict=True)})
                     for k in history},
    }
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "atmo.cli").open("xb") as out:
        out.write(result)
    with (destination / "forcing.json").open("x", encoding="utf8", newline="\n") as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write("\n")
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "grids", "destination"):
        cli.add_argument(arg, type=Path)
    cfg = cli.parse_args()
    print(export_scenario(**vars(cfg))["output_sha256"])
