"""Run the same model scenario backend used by the Streamlit page, offline."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecodata.models import RequirementStore
from ecodata.models.scenario import recognise_inputs, suggest_roles, execute_scenario

CASE = ROOT / "examples/cmaq_case"


def main(prepare=False, output_dir=None):
    if prepare:
        source = ROOT / "examples/engineering_case_air_quality"
        originals = {"pm25_station.csv": "observation/pm25_station.csv", "geos_cf_meteorology.nc": "meteorology/era5_sample.nc",
                     "dem.tif": "terrain/dem.tif", "pm25_background.nc": "background/pm25_background.nc"}
        (CASE / "input").mkdir(parents=True, exist_ok=True)
        for name, relative in originals.items():
            shutil.copyfile(source / relative, CASE / "input" / name)
        shutil.copyfile(source / "source_manifest.json", CASE / "source_manifest.json")
    files = [(path.name, path.read_bytes()) for path in sorted((CASE / "input").iterdir()) if path.suffix in {".csv", ".nc", ".tif"}]
    profile = RequirementStore().get("cmaq")
    inputs = recognise_inputs(files, {"pm25_station.csv": {"temporal_semantics": "mean", "evidence": "AirNow official Hourly Data Fact Sheet; hourly observation intervals"}})
    roles = suggest_roles(profile, inputs)
    result = execute_scenario(profile, inputs, roles)
    destination = Path(output_dir) if output_dir else CASE / "output"
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in result.files.items():
        (destination / name).write_bytes(content)
    print(json.dumps({"assignments": roles, "quality_passed": result.quality["passed"], "native_model_input": False,
                      "negative_fused_cells": result.quality["negative_fused_cells"], "runtime": result.plan["runtime_seconds"],
                      "completion": result.quality["completion"], "output": str(destination)}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Copy existing small real inputs; no network downloads")
    parser.add_argument("--output", help="Optional new result directory; preserve previous experiment outputs")
    args = parser.parse_args()
    main(args.prepare, args.output)
