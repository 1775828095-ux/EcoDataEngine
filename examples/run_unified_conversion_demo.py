"""Run and independently re-read a representative unified conversion chain."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ecodata.interface.workflow import TrialRequest, run_structure_trial
from ecodata.io.structures import StructureRequest, read_structure
from ecodata.task import ConversionTaskEngine


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source_path = root.parent / "EcoData Engine 1.0" / "格式转换示例" / "01_混合字段表格.csv"
    target = root / "output" / "unified_platform" / "conversion_results"
    target.mkdir(parents=True, exist_ok=True)
    source = read_structure(source_path.name, source_path.read_bytes())
    source.attrs["grid_resolution_km"] = 10.0
    engine = ConversionTaskEngine()
    grid = engine.execute(
        [source],
        StructureRequest(operation="table_to_grid", variable="value", x="longitude", y="latitude", crs="EPSG:4326", unit="ug m-3"),
        TrialRequest(variable="value", unit="ug m-3", output_format="NetCDF"),
    )
    nc, nc_name, _ = grid.export("NetCDF")
    (target / nc_name).write_bytes(nc)
    reopened_nc = read_structure(nc_name, nc)
    tif_result = run_structure_trial(reopened_nc, StructureRequest(variable="value"), "GeoTIFF")
    tif, tif_name, _ = tif_result.export("GeoTIFF")
    (target / tif_name).write_bytes(tif)
    reopened_tif = read_structure(tif_name, tif)
    points = run_structure_trial(reopened_tif, StructureRequest(operation="grid_points", variable="value"), "GeoJSON")
    geojson, geojson_name, _ = points.export("GeoJSON")
    (target / geojson_name).write_bytes(geojson)
    reopened_geojson = read_structure(geojson_name, geojson)
    report = {
        "chain": ["CSV table", "NetCDF grid", "GeoTIFF grid", "GeoJSON point features"],
        "netcdf_dimensions": dict(reopened_nc.sizes),
        "geotiff_dimensions": dict(reopened_tif.sizes),
        "geojson_features": reopened_geojson.sizes[reopened_geojson.attrs["row_dimension"]],
        "unit": reopened_tif["value"].attrs.get("units"),
        "crs_preserved": bool(reopened_tif.attrs.get("crs")),
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in target.iterdir() if path.is_file() and path.name != "conversion_report.json"},
    }
    (target / "conversion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
