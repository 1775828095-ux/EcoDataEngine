"""Audit GLHYMPS v1 at USGS HUC06 cell centres. Does not write to the calibrated model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from .mf6_usgs_baseline import MODEL, SHAPE, sha
else:
    from mf6_usgs_baseline import MODEL, SHAPE, sha

FIELD = "Permeability_permafrost"
LAYER = "Final_GLHYMPS_Polygon"
DB = "GLHYMPS.gdb"
MD5 = "0282ddc6f873a98a66d26894ed8ad7ee"


def conductivity(values, column):
    # The GDB contains log10(k) as floats. The legacy shapefile column was 100*log10(k).
    x = np.asarray(values, dtype=float)
    if column == "logK_Ice_x100_INT":
        if np.any(x != np.rint(x)):
            raise ValueError("Expected integer encoding")
        x = x / 100
    elif column != FIELD:
        raise ValueError("Unknown permeability encoding")
    if not np.all(np.isfinite(x) & (x >= -20) & (x <= -8)):
        raise ValueError("Check missing values or log permeability scale")
    return 10.**x * 999.97 * 9.8 / 0.001 * 86400


def unpack(archive, folder):
    if sha(archive, "md5") != MD5:
        raise ValueError("Expected Borealis datafile 72026")
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        for info in z.infolist():
            if not re.fullmatch(r"GLHYMPS/GLHYMPS\.gdb/[a-zA-Z0-9._]+", info.filename):
                continue
            path = folder / Path(info.filename).name
            if path.parent != folder or path.name in {".", ".."}:
                raise ValueError("Unexpected database member")
            with z.open(info) as src:
                if path.exists():
                    if sha(path) != hashlib.file_digest(src, "sha256").hexdigest():
                        raise ValueError("Cached database differs from archive")
                else:
                    import shutil
                    with path.open("xb") as dst:
                        shutil.copyfileobj(src, dst)


def grid(case):
    ref = (case/"usgs.model.reference").read_text(encoding="ascii")
    dis = (case/(MODEL+".dis")).read_text(encoding="ascii")
    if (not all(s in ref.splitlines() for s in ("xul 644955.000000", "yul 1672785.000000",
                                                "rotation 0", "length_units meters", "time_units days"))
            or not all(re.search(axis+r"\s+CONSTANT\s+2\.50000e\+02\s", dis)
                       for axis in ("DELR", "DELC"))):
        raise ValueError("Unexpected projection, grid spacing or units")
    return ref.split("proj4 ")[1].strip()


def raster(frame, shape, transform):
    from rasterio.features import rasterize
    from rasterio.enums import MergeAlg
    if frame.empty or frame.geometry.is_empty.any() or frame.geometry.isna().any():
        raise ValueError("Missing geometry")
    good = frame.geometry.is_valid
    valid = frame[good]
    kw = dict(out_shape=shape, transform=transform, all_touched=False)
    hits = rasterize(valid.geometry, dtype="int32", merge_alg=MergeAlg.add, **kw)
    # No automatic geometry repair or precedence by row order. Exclude suspect envelopes.
    suspect = np.zeros(shape, dtype=bool)
    if not good.all():
        parts = frame[~good].geometry.explode(index_parts=False)
        suspect = rasterize(parts.envelope, dtype="uint8", **kw).astype(bool)
    k = conductivity(valid[FIELD].to_numpy(), FIELD)
    field = rasterize(zip(valid.geometry, k), dtype="float64", fill=np.nan, **kw)
    field[(hits != 1) | suspect] = np.nan
    return hits, suspect, field


def main(data, case, output):
    import pyogrio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    archive, folder = data/"GLHYMPS.zip", data/"glmap"/DB
    unpack(archive, folder)
    target = grid(case)
    meta = pyogrio.read_info(folder, layer=LAYER)
    bounds = Transformer.from_crs(target, meta["crs"], always_xy=True).transform_bounds(
        644955, 1672785-SHAPE[0]*250, 644955+SHAPE[1]*250, 1672785, densify_pts=201)
    frame = pyogrio.read_dataframe(folder, layer=LAYER, columns=[FIELD], bbox=bounds)
    values = np.unique(frame[FIELD].to_numpy()).astype(float)
    active = np.loadtxt(case/(MODEL+".idomain"), dtype=np.int32) == 1
    model = np.loadtxt(case/(MODEL+"_1.hk"))
    if active.shape != SHAPE or model.shape != SHAPE or not np.all(
            np.isfinite(model[active]) & (model[active] > 0)):
        raise ValueError("Invalid model K or grid")
    projected = frame.to_crs(target)
    hits, suspect, k = raster(projected, SHAPE, from_origin(644955, 1672785, 250, 250))
    common = active & np.isfinite(k)
    if not common.any():
        raise ValueError("No unambiguous cells")
    def describe(array):
        return dict(zip(("min", "median", "max"), np.quantile(array[common], [0,.5,1]).tolist()))
    audit = dict(source="https://doi.org/10.5683/SP2/DLGXYO", file_id=72026,
                 archive_md5=MD5, field=FIELD, log10_m2=values.round(2).tolist(),
                 formula_m_day="10**log10_m2 * 999.97 * 9.8 / 0.001 * 86400",
                 model=MODEL, source_features=meta["features"], intersect_bbox=len(frame),
                 invalid_projected=int((~projected.geometry.is_valid).sum()),
                 active=int(active.sum()), suspect_envelope=int((active & suspect).sum()),
                 uncovered_elsewhere=int((active & ~suspect & (hits == 0)).sum()),
                 multiple_elsewhere=int((active & ~suspect & (hits > 1)).sum()),
                 unique=int(common.sum()), original_m_day=describe(model), auxiliary_m_day=describe(k),
                 aquifer_match_confirmed=False, model_overwritten=False)
    np.savez_compressed(data/"gl_screen.npz", common=common, suspect=suspect, k=k)
    output.write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "case", "output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
