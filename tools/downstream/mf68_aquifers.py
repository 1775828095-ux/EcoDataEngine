"""Check the CyVerse continental aquifer archive against the USGS HUC06 model."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import mf6_glhymps as gl, mf6_usgs_baseline as base
else:
    import mf6_glhymps as gl
    import mf6_usgs_baseline as base

HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
ROOT = "https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/deGraaf_hyper-resolution_parameterizition/"
README_SHA = "3963cb54f1786bb294a2342408e28e6039cada71762f9fce573d9114c713fda6"
# Explicit manifest from the release's ReadMe. Do not infer the variable from units.
FILES = {
    "250m/thickness_shallow_aquifers_250": (
        "thickness", "shallow", "a7ca998b0ecc9e904587b900355a4b22f26fd8f3d3cd0841df3f69f86dde8b95"),
    "250m/total_thickness_aquifers_250": (
        "thickness", "total", "90708776dcce1f35bf7fc9bfc48c847c5feabd020fa908dd6f61ce828b5b2174"),
    "1km/thickness_shallow_aquifers_1": (
        "thickness", "shallow", "dd07c2be231acb8cefb25917c4086c97b696fcfb516c2f857e5742e9d2924c54"),
    "1km/total_thickness_aquifers_1": (
        "thickness", "total", "8e2969166c8217a88f2c6dea7cae74f2f22334ac2fb69c017e0ea3360e2160f7"),
    "1km/deGraaf2020_transmissivity_totalaquifer": (
        "transmissivity", "total", "e6a5db8508544dffea8dfc0774dca9b00bbff0ccd189bbd4dc9b805ddc87b530"),
    "1km/GLHYMPS_transmissivity_totalaquifer": (
        "transmissivity", "total", "15a98e8ee91e5d1fcf9c2f1c4cd0e3b9ade75d3006cb515b36aa42d3703b37ff"),
}


def checked_file(path, url, digest, fetch, byte_range=None):
    if not path.exists() and fetch:
        import requests
        with TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "download"
            headers = {"Range": "bytes="+byte_range} if byte_range else {}
            with requests.get(url, stream=True, headers=headers, timeout=(20, 90)) as response, part.open("wb") as out:
                response.raise_for_status()
                if byte_range and response.status_code != 206:
                    raise ValueError("Server did not honour the byte range")
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
            if base.sha(part) != digest:
                raise ValueError(f"Source changed: {url}")
            part.replace(path)
    if base.sha(path) != digest:
        raise ValueError(f"Invalid cache: {path.name}")
    return path


def inspect_archive(path, spacing):
    """Read every grid cell in bounded windows. Never unpack a path supplied by the archive."""
    import rasterio
    from rasterio.windows import Window

    with TemporaryDirectory(dir=path.parent) as tmp, ZipFile(path) as archive:
        if archive.namelist() != [path.stem]:
            raise ValueError("Unexpected archive member or sidecar")
        raw = Path(tmp) / "grid.map"
        with archive.open(path.stem) as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        with rasterio.open(raw) as ds:
            transform = ds.transform
            if (ds.driver != "PCRaster" or ds.dtypes != ("float32",)
                    or ds.tags().get("PCRASTER_VALUESCALE") != "VS_SCALAR"
                    or (transform.a, transform.b, transform.d, transform.e) != (spacing, 0, 0, -spacing)):
                raise ValueError("Unexpected PCRaster field or spacing")
            count = positive = 0
            low, high = np.inf, -np.inf
            for offset in range(0, ds.height, 32):
                window = Window(0, offset, ds.width, min(32, ds.height-offset))
                data = ds.read(1, window=window, masked=True).compressed()
                if not np.isfinite(data).all():
                    raise ValueError("Nonfinite unmasked data")
                if data.size:
                    count += data.size
                    positive += int(np.count_nonzero(data > 0))
                    low, high = min(low, float(data.min())), max(high, float(data.max()))
            if not count:
                raise ValueError("Empty grid")
            return dict(rows=ds.height, cols=ds.width, spacing_m=spacing,
                        west=transform.c, north=transform.f, crs=ds.crs.to_string() if ds.crs else None,
                        valid=count, positive=positive, minimum=low, maximum=high)


def audit_maps(work, fetch):
    readme = checked_file(work/"readme", ROOT+"ReadMe.txt", README_SHA, fetch).read_text(encoding="utf8")
    for name, (quantity, extent, digest) in FILES.items():
        file = Path(name).name + ".map"
        if file not in readme:
            raise ValueError(f"Missing definition of {file}")
        url = ROOT+name+".map.zip"
        path = checked_file(work/(file+".zip"), url, digest, fetch)
        grid = inspect_archive(path, 250 if name.startswith("250m/") else 1000)
        problems = []
        if quantity == "thickness":
            problems.append("thickness_is_not_conductivity")
        elif quantity == "transmissivity":
            problems.extend(["transmissivity_is_not_conductivity", "readme_unit_conflict"])
        else:
            raise ValueError("Unreviewed release variable")
        if grid["spacing_m"] != 250:
            problems.append("coarser_than_target")
        if not grid["crs"]:
            problems.append("crs_not_embedded")
        problems.append("total_aquifer" if extent == "total" else "shallow_interval_unverified")
        yield dict(url=url, sha256=digest, bytes=path.stat().st_size, grid=grid, quantity=quantity,
                   readme_units="m/d" if quantity == "transmissivity" else "m", extent=extent,
                   exclusions=problems)


def verify_baseline(work):
    audit = json.loads((work/"base/audit.json").read_bytes())
    previous = json.loads((HERE/"mf67/baseline.json").read_bytes())
    case = work/"base/case"
    if not audit["normal"] or audit["exit"] != 0 or audit["fusion"]:
        raise ValueError("Need the original baseline")
    for key in ("solver_sha256", "inputs", "head_sha256", "budget_sha256"):
        if previous[key] != audit[key]:
            raise ValueError(f"Baseline mismatch: {key}")
    outputs = {base.MODEL+".hds": audit["head_sha256"], base.MODEL+".cbc": audit["budget_sha256"]}
    for name, digest in (previous["inputs"] | outputs).items():
        if base.sha(case/name) != digest:
            raise ValueError(f"Changed grid or solver output: {name}")
    reference = json.loads((HERE/"mf64/verification.json").read_bytes())
    if reference["released_baseline_sha256"] != audit["head_sha256"] or reference["model"] != base.MODEL:
        raise ValueError("Wrong reference grid")
    well = reference["well"]
    head = float(base.read_head(case/(base.MODEL+".hds"))[reference["row0"], reference["col0"]])
    site = dict(crs=gl.grid(case), spacing_m=250, quantity="effective_horizontal_conductivity",
                unit="m/d", site=well["site"], aquifer=well["aquifer"], datum=well["vertical_datum"],
                top_m=well["layer_top_m"], bottom_m=well["layer_bottom_m"],
                simulated_head_m=head, observed_head_m=reference["observed_head_m"],
                rmse_m=abs(head-reference["observed_head_m"]))
    return audit, site


def run(work, dest, fetch=False):
    audit, site = verify_baseline(work)
    maps = list(audit_maps(work, fetch))
    report = dict(dataset="https://doi.org/10.25739/e2fw-fe79", readme=ROOT+"ReadMe.txt",
                  readme_sha256=README_SHA, maps=maps, target=site,
                  verified_auxiliary_fields=sum(not record["exclusions"] for record in maps),
                  fusion_comparisons=0)
    dest.mkdir(exist_ok=True, parents=True)
    for name, contents in (("verification", report), ("baseline", audit)):
        (dest/(name+".json")).write_text(json.dumps(contents, indent=2, allow_nan=False)+"\n",
                                        encoding="utf8", newline="\n")
    print(len(maps), report["verified_auxiliary_fields"], site["rmse_m"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fetch", action="store_true")
    run(**vars(parser.parse_args()))
