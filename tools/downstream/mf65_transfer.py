"""HUC06 parameter transfer without scoring inputs on a connected surficial geology unit.

This is an adjacent-model sensitivity test, NOT site measurements of conductivity.
The test well was scored in round 4 and must not be counted as a new blind replicate.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import mf6_usgs_baseline as base
else:
    import mf6_usgs_baseline as base

ID = base.ID
DONOR = "0304_0305_0306"
TARGET, AUX = 60137, 30537
I, J = 909, 2226
MODEL = base.MODEL
K = MODEL + "_1.hk"
SITE = "351808082374302"
WBD = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/6/query?geometry=-82.6283333%2C35.3027778&inSR=4326&spatialRel=esriSpatialRelIntersects&geometryType=esriGeometryPoint&outFields=*&outSR=4326&f=geojson"
WBD_HASH = "bd45b8fbe96ea1627929aaf73b61d1c3c2722d14c7edb07521f58ae876e281b3"


def require(cond, desc):
    if not cond:
        raise ValueError(desc)


def connected(primary, auxiliary, well):
    from scipy.ndimage import label
    require(primary.shape == auxiliary.shape and not ((primary != 0) & (auxiliary != 0)).any(),
            "Overlapping domains")
    require(primary[well] == TARGET, "Well outside expected zone")
    # Default two-dimensional scipy connectivity is edge-only, excluding corner contacts.
    labels, _ = label((primary == TARGET) | (auxiliary == AUX))
    component = labels == labels[well]
    rows, cols = np.where(component & (auxiliary == AUX))
    require(rows.size, "No connected counterpart in adjacent subdomain")
    d = np.hypot(rows - well[0], cols - well[1])
    k = d.argmin()
    return component & (primary == TARGET), (int(rows[k]), int(cols[k])), float(d[k] * 250)


def grid(archive, ident, name):
    from rasterio.io import MemoryFile
    with MemoryFile(archive.read(ident + "_250_" + name + ".tif")) as mem, mem.open() as raster:
        return raster.read(1), raster.transform, raster.crs


def zones(archive, ident):
    a, tr, crs = grid(archive, ident, "surfgeo_transformedID_huc4")
    b, bt, bc = grid(archive, ident, "idomain")
    require((tr, crs, a.shape) == (bt, bc, b.shape) and (tr.a, tr.b, tr.d, tr.e) == (250, 0, 0, -250),
            "Geometry mismatch")
    return np.where(b == 1, a, 0), tr, crs


def observations(archive, ident):
    table = archive.read(ident + "_250_wl.csv").decode("ascii")
    return {r[""] for r in csv.DictReader(io.StringIO(table)) if r[""].startswith("w_")}


def parameter(archive, ident, zone):
    # Fitted PEST HK scalars, not a converted intrinsic permeability or vertical conductivity.
    key = f"hk_{zone:06d}"
    lines = archive.read(ident + "_250_opt.par").decode("ascii").splitlines()
    value, = [float(r.split()[1]) for r in lines if r.split() and r.split()[0] == key]
    lines = archive.read(ident + "_250_opt.pst").decode("ascii").splitlines()
    spec, = [r.split() for r in lines if r.split() and r.split()[0] == key]
    require(spec[1] == "log" and spec[6] == "hk" and float(spec[3]) == value and
            float(spec[4]) <= value <= float(spec[5]) and value > 0, "Parameter mismatch")
    return value


def transfer(data, boundary, case):
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    with ZipFile(data/"Data_Subdomain.zip") as arc:
        a, tr, crs = zones(arc, ID)
        b, tb, cb = zones(arc, DONOR)
        x, y = observations(arc, ID), observations(arc, DONOR)
        require(x.isdisjoint(y) and "w_" + SITE not in (x | y) and (len(x), len(y)) == (332, 739),
                "Calibration overlap or changed cohort")
    require(crs == cb and a.shape == base.SHAPE, "Projection or extent mismatch")
    with ZipFile(data/"PEST_Subdomain.zip") as arc:
        kh = parameter(arc, ID, TARGET)
        support = parameter(arc, DONOR, AUX)
    # Embed the overlap of the two bounding boxes on the original 250 m lattice.
    dx, dy = (~tr) * (tb.c, tb.f)
    require(np.allclose((dx, dy), (1884, 187), atol=1e-9, rtol=0), "Changed cell alignment")
    peer = np.zeros_like(a)
    peer[187:, 1884:] = b[:a.shape[0]-187, :a.shape[1]-1884]
    local, nearest, distance = connected(a, peer, (I, J))
    require(base.sha(boundary) == WBD_HASH, "Changed WBD extract")
    feat, = json.loads(boundary.read_bytes())["features"]
    props = feat["properties"]
    require(props["huc12"] == "060101050206", "Changed watershed")
    inside = geometry_mask([transform_geom("EPSG:4326", crs, feat["geometry"])],
                           a.shape, tr, invert=True, all_touched=False)
    mask = local & inside
    require(mask[I, J] and mask.sum() >= 4, "Well not supported")
    primary = np.loadtxt(case/K)
    require(np.all(primary[mask] == kh) and np.all(np.loadtxt(case/(MODEL+".idomain"),
            dtype=int)[mask] == 1), "Wrong HK or inactive cell")
    xx, yy = tr * tuple(np.asarray(np.where(mask)[::-1]) + 0.5)
    evidence = dict(primary=ID, support=DONOR, wells=[len(x), len(y)], overlapping_well_ids=0,
                    zones=[TARGET, AUX], hk_m_day=[kh, support], nearest_m=distance,
                    nearest_donor_row_col=[nearest[0]-187, nearest[1]-1884],
                    huc12=props["huc12"], watershed=props["name"], boundary=WBD,
                    boundary_sha256=WBD_HASH, cells_in_watershed=int(inside.sum()),
                    cells_in_transfer=int(mask.sum()), connected_target_cells=int(local.sum()))
    return mask, (xx, yy), crs.to_wkt(), evidence


def platform(data, mask, xy, crs, values):
    import xarray as xr
    from ecodata.desktop.modflow6_sources import Field
    from ecodata.desktop.modflow6_fusion import fuse
    name = "hydraulic_conductivity"
    cells = np.flatnonzero(mask)
    fields = []
    for source, role, value in zip((ID, DONOR), ("primary", "support"), values, strict=True):
        a = xr.DataArray(np.full(cells.size, value), name=name, coords={"cell": cells},
                         dims=("cell",), attrs={"units": "m/day"})
        fields.append(Field(name, source, role, a, source+"_250_opt.par", "hk",
                            base.sha(data/"PEST_Subdomain.zip"), {}))
    grid_data = fields[0].values.to_dataset().assign_attrs(crs=crs)
    out, report = fuse(grid_data, (*fields, None, []), None, print, centers=xy)
    require(report["overlap"] == 0 and report["pairs_after"] == cells.size and
            report["original_gaps"] == 0 and report["default"] == "single" and
            (out.values == values[0]).all(), "Check platform choice or changed coverage")
    return report


def write_fixed(path, mask, kh, support):
    # The published HK file has fixed-width fields. Preserve every byte outside the test cells.
    before = np.loadtxt(path)
    require(mask.shape == before.shape and np.all(before[mask] == kh)
            and np.isfinite(support) and support > 0, "Invalid transfer")
    replacement = f"{(kh + support)/2:15.8e}".encode()
    width = 16*mask.shape[1]
    require(path.stat().st_size == width*mask.shape[0] and len(replacement) == 15, "Wrong layout")
    with path.open("r+b") as fh:
        for r, c in zip(*np.where(mask), strict=True):
            fh.seek(int(r*width + c*16))
            require(float(fh.read(15)) == kh, "Unexpected input value")
            fh.seek(-15, 1)
            fh.write(replacement)
    after = np.loadtxt(path)
    require(np.array_equal(before != after, mask) and np.all(after[mask] == float(replacement)),
            "Writeback changed the wrong cells")
    return float(replacement)

def save(path, d):
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf8", newline="\n")


def main(data, baseline, work, exe):
    prior = json.loads((baseline/"audit.json").read_bytes())
    case = baseline/"case"
    require(prior["solver_sha256"] == base.sha(exe) and prior["normal"] and prior["exit"] == 0
            and prior["inputs"] == {k:base.sha(case/k) for k in base.input_names()}
            and prior["archives"] == {k:base.sha(data/k) for k in base.FILES}, "Changed original inputs")
    if not (work/"huc.json").exists():
        import requests
        r = requests.get(WBD, timeout=60)
        r.raise_for_status()
        (work/"huc.json").write_bytes(r.content)
    mask, xy, crs, evidence = transfer(data, work/"huc.json", case)
    print(evidence, flush=True)
    save(work/"mapping.json", evidence)
    review = platform(data, mask, xy, crs, evidence["hk_m_day"])
    save(work/"review.json", review)
    for arm in ("fixed", "platform"):
        folder = work/arm
        folder.mkdir()
        for f in base.input_names():
            shutil.copyfile(case/f, folder/f)
        k = evidence["hk_m_day"][0]
        if arm == "fixed":
            k = write_fixed(folder/K, mask, *evidence["hk_m_day"])
        digests = {f:base.sha(folder/f) for f in base.input_names()}
        changed = [f for f, h in digests.items() if h != prior["inputs"][f]]
        require(changed == ([K] if arm == "fixed" else []), "Changed other input")
        report = dict(arm=arm, solver_sha256=base.sha(exe), inputs=digests, changed=changed,
                      k_m_day=k, modified_cells=int(mask.sum()) if arm == "fixed" else 0)
        save(work/(arm+".json"), report)
        with (folder/"stdout.log").open("xb") as fp:
            proc = subprocess.run([str(exe.resolve(strict=True))], cwd=folder,
                                  stdout=fp, stderr=subprocess.STDOUT, timeout=1200)
        raw = (folder/"stdout.log").read_text("ascii", errors="replace")
        require(proc.returncode == 0 and "Normal termination of simulation" in raw, "Solver failure")
        require(digests == {f:base.sha(folder/f) for f in base.input_names()}, "Inputs modified")
        listing = (folder/(MODEL+".lst")).read_text("ascii", errors="replace")
        budgets = re.findall(r"PERCENT DISCREPANCY\s*=\s*([-+.0-9Ee]+)", listing)
        require(len(budgets) == 2 and np.isfinite(list(map(float, budgets))).all(), "Missing budget")
        report.update(exit=proc.returncode, normal=True, discrepancy_percent=budgets,
                      executed_version=re.search(r"VERSION\s+([\d.]+)", raw).group(1),
                      head_sha256=base.sha(folder/(MODEL+".hds")), budget_sha256=base.sha(folder/(MODEL+".cbc")),
                      stdout_sha256=base.sha(folder/"stdout.log"), listing_sha256=base.sha(folder/(MODEL+".lst")))
        save(work/(arm+".json"), report)
        print(arm, budgets, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "work", "exe"):
        cli.add_argument(key, type=Path)
    main(**vars(cli.parse_args()))
