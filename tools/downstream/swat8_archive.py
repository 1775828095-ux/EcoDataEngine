"""Retrospective TDep v2022.02 check. Never use as original NAM 2020 forcing."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from swat6_area import BOUNDARY, HUC, ROOT, SPECIES, average, build, coverage, digest, parse_annual, rows, solve, table

OUTPUT = ROOT.parent / "swat8"
BASE = "https://gaftp.epa.gov/castnet/tdep/Archived_grids/2022_02_archive_grids/"
LAYERS = ("nh4_ww", "no3_ww", "nred_dw", "noxi_dw", "precip_ww")
YEARS = (2000, 2015, 2020)


def inputs(cache, boundaries, year):
    from rasterio.io import MemoryFile
    if year not in YEARS:
        raise ValueError("Unregistered year")
    source = {r["file"]: r for r in rows(OUTPUT / "sources.csv")}
    if digest(boundaries / BOUNDARY) != source[BOUNDARY]["sha256"]:
        raise ValueError("Boundary mismatch")
    wbd = json.loads((boundaries / BOUNDARY).read_bytes())
    zones = {r["attributes"]["huc12"]: r["geometry"]["rings"] for r in wbd["features"]}
    if (wbd["spatialReference"]["wkid"] != 5070 or wbd.get("exceededTransferLimit")
            or len(zones) != len(wbd["features"]) or len(zones) != 20):
        raise ValueError("Unexpected WBD extent")
    masks, values = {}, {k: {} for k in zones}
    for layer in LAYERS:
        name = f"{layer}-{year}"
        path = cache / (name + ".zip")
        if source[path.name]["url"] != BASE + path.name or digest(path) != source[path.name]["sha256"]:
            raise ValueError("Unrecognized grid " + name)
        with ZipFile(path) as z:
            if b"Output_v2022.02" not in z.read(name + ".tif.xml"):
                raise ValueError("Incorrect EPA version")
            with MemoryFile(z.read(name + ".tif")) as mem, mem.open() as grid:
                if (grid.crs.to_epsg() != 5070 or grid.count != 1 or grid.scales != (1.,)
                        or grid.offsets != (0.,)):
                    raise ValueError("Invalid grid")
                idx = grid.transform, grid.shape
                if idx not in masks:
                    masks[idx] = {k: coverage(rings, *idx) for k, rings in zones.items()}
                data = grid.read(1, masked=True)
                for key in zones:
                    values[key][layer] = average(data, masks[idx][key])
    return values


def prepare(archive, cache, boundaries, out):
    from swat_tdep_pilot import annual_values
    with ZipFile(archive / "basins" / (HUC + ".zip")) as z:
        atmo = z.read("atmo.cli")
    first, last, stations, _ = parse_annual(atmo, archival=True)
    if not (first == 1960 and last == 2019 and len(stations) == 20):
        raise ValueError("Unexpected NAM source")
    details = []
    for year in YEARS:
        data = inputs(cache, boundaries, year)
        if data.keys() != stations.keys():
            raise ValueError("HUC12s changed")
        for site, values in sorted(data.items()):
            annual = annual_values(tuple(values[k] for k in LAYERS))
            for field, value in zip(SPECIES, annual, strict=True):
                old = stations[site][field][year-first] if year <= last else None
                details.append(dict(year=year, zone=site, field=field, nam=old, epa=value,
                                    match=round(value, 3) == old if old is not None else None))
    table(out / "historical.csv", details)
    build(atmo, data, "area_total")
    return data


def audit(previous, work):
    """Confirm the 2020 basin's input-only change and compare all five daily series."""
    import pandas as pd
    from swat6_area import ARMS, SITE, score_basin
    from swat6_report import differences

    current = work / "area_total"
    folder = current / "swat" / HUC
    prior = previous / "area_total" / "swat" / HUC
    orders = {r["arm"]: r for r in rows(ROOT / "receipts.csv") if r["scenario"] == "area_total"}
    old = {r["arm"]: r for r in rows(ROOT / "scores.csv") if r["scenario"] == "area_total"}
    files = {r["arm"]: r for r in rows(folder / "receipts.csv")}
    link = SITE, int(orders["single"]["comid"]), int(orders["single"]["channel"])
    scores, runs = score_basin(current, HUC, link, year=2020, verify_pairs=True)
    if {s["arm"] for s in scores} != set(ARMS) or len(runs) != len(ARMS):
        raise ValueError("Missing arm")
    for r in runs:
        k = r["arm"]
        record = files[k]
        new = json.loads((folder / (k + ".json")).read_bytes())
        before = json.loads((prior / (k + ".json")).read_bytes())
        if (r["exit"] != 0 or set(new["inputs"]) != set(before["inputs"])
                or {name for name, val in new["inputs"].items() if before["inputs"][name] != val} != {"atmo.cli"}
                or any(r[field] != orders[k][field] for field in ("observations_sha256", "engine_sha256"))
                or any(r[field] != record[field] for field in ("flow_sha256", "LSU_sha256", "log_sha256"))
                or before["inputs"]["atmo.cli"] != orders[k]["atmo_sha256"]
                or new["inputs"]["atmo.cli"] != record["atmo_sha256"]
                or record["policy_sha256"] != orders[k]["policy_sha256"]):
            raise ValueError("Unexpected change to model or observations")
        record["scenario"] = "v2022.02_area_total"
    daily = [pd.read_csv(p / "pairs.csv", index_col="date", parse_dates=["date"]) for p in (prior, folder)]
    delta = differences(*daily)
    if len(delta) != 366:
        raise ValueError("Incomplete daily record")
    for score in scores:
        k = score["arm"]
        if int(old[k]["n"]) != score["n"]:
            raise ValueError("Observation coverage changed")
        score.update(previous_rmse=old[k]["rmse"], delta_rmse=score["rmse"] - float(old[k]["rmse"]),
                     unequal_days=int(delta[k].gt(0).sum()), max_abs_delta=delta[k].max())
    table(work / "scores.csv", scores)
    table(work / "receipts.csv", list(files.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "cache", "boundaries", "previous", "work"):
        p.add_argument(k, type=Path)
    p.add_argument("--solve", action="store_true")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    result = prepare(a.archive, a.cache, a.boundaries, a.work)
    if a.solve:
        solve(a.archive, a.previous, a.work, result, "area_total")
        audit(a.boundaries, a.work)
