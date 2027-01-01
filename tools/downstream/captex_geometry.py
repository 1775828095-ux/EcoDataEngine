"""Spatial coverage of six CAPTEX releases. No wind conversion or concentration scoring."""
import argparse
import csv
from pathlib import Path

import numpy as np
from pyproj import Proj

if __package__:
    from . import captex_inputs as inputs, captex_surface as surface
else:
    import captex_inputs as inputs
    import captex_surface as surface

# This layout is specific to the stored AWRF 10 km nest, not a general ARL decoder.
GRID = (-999.99, -999.99, -999.99, -80, 10, 1, 33, 108.5, 113, 43.5, -77.58, 45)
NX, NY = surface.NX - 1, surface.NY - 1
PROJ = Proj(proj="lcc", R=6370000, lat_1=GRID[6], lat_2=GRID[11],
            lat_0=GRID[9], lon_0=GRID[3])
CX, CY = PROJ(GRID[10], GRID[9])
STEP = GRID[4] * 1000


def check_maps(raw):
    header = raw[:inputs.INDEX]
    _, _, (_, levels) = inputs.parse_header(header)
    if tuple(float(header[i:i+7]) for i in range(59, 143, 7)) != GRID:
        raise ValueError("Unknown AWRF projection")
    errors = {}
    for key, dx, dy in (("MSFT", 0, 0), ("MSFU", .5, 0), ("MSFV", 0, .5)):
        k = levels[0][1].index(key)
        offset = (k + 1) * surface.RECORD
        checksum = int(header[170+8*k:173+8*k])
        field = surface.decode(raw[offset:offset+surface.RECORD], header[:14]+key.encode(), checksum)
        if not dx and not np.array_equal(field[:, -1], field[:, -2]):
            raise ValueError("Unexpected map column padding")
        if not dy and not np.array_equal(field[-1], field[-2]):
            raise ValueError("Unexpected map row padding")
        width, height = NX + int(bool(dx)), NY + int(bool(dy))
        y, x = np.mgrid[1:height+1, 1:width+1]
        lon, lat = PROJ(CX + STEP*(x-GRID[7]-dx), CY + STEP*(y-GRID[8]-dy), inverse=True)
        factors = PROJ.get_factors(lon, lat).meridional_scale
        err = np.max(np.abs(field[:height, :width] - factors))
        if not np.isfinite(err) or err > 1e-5:
            raise ValueError(f"{key} map factors do not match the expected grid")
        errors[key+"_max_abs"] = format(err, ".8g")
    return errors


def cell_margin(lat, lon):
    """Distance in cells to the closest outer mass-point line (positive inside)."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid coordinate")
    x, y = PROJ(lon, lat, errcheck=True)
    i, j = GRID[7] + (x-CX)/STEP, GRID[8] + (y-CY)/STEP
    return min(i-1, NX-i, j-1, NY-j)


def audit(folder, evidence):
    def read(name):
        with (evidence/name).open(encoding="utf8") as f:
            return {int(r["release"]): r for r in csv.DictReader(f)}
    series, samples = read("captex.csv"), read("captex_sample.csv")
    rows = []
    for n, (_, lat, lon, _) in inputs.RELEASES.items():
        obs = (folder/f"captex{n}.txt").read_bytes()
        raw = (folder/f"sample{n}.dat").read_bytes()
        if inputs.sha(raw) != samples[n]["sha256"] or inputs.sha(obs) != series[n]["obs_sha256"]:
            raise ValueError("Input differs from archived release")
        windows, _ = inputs.receivers(obs)
        locations = {}
        for line in obs.decode("ascii").splitlines()[2:]:
            if line.strip():
                fields = line.split()
                locations[fields[-1]] = cell_margin(float(fields[5]), float(fields[6]))
        if len(windows) != int(series[n]["observations"]) or len(locations) != int(series[n]["sites"]):
            raise ValueError("Unexpected receiver coverage")
        rows.append(dict(release=n, source_margin_cells=round(cell_margin(lat, lon), 4),
                         receivers=len(locations), min_receiver_margin_cells=round(min(locations.values()), 4),
                         inside_sites=sum(m >= 0 for m in locations.values()),
                         inside_windows=sum(locations[station] >= 0 for station, _, _ in windows),
                         **check_maps(raw)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "evidence", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    results = audit(args.folder, args.evidence)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
