"""Run the built-in PM2.5 neural reconstruction experiment and save outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import xarray as xr

from ecodata.fusion.neural_reconstruction import NeuralReconstructionConfig, run_neural_reconstruction


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "datasets"
OUTPUT = ROOT / "output" / "neural_reconstruction_demo"


def main() -> None:
    background = xr.load_dataset(DATA / "p3_pm25_coarse_10km_48h.nc", engine="h5netcdf")
    truth = xr.load_dataset(DATA / "p3_pm25_truth_2p5km_48h.nc", engine="h5netcdf")
    stations = pd.concat([
        pd.read_csv(DATA / "p3_pm25_train_stations.csv"),
        pd.read_csv(DATA / "p3_pm25_validation_stations.csv"),
    ], ignore_index=True)
    result = run_neural_reconstruction(
        background, stations, evaluation_truth=truth,
        config=NeuralReconstructionConfig(epochs=40),
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.field.to_netcdf(OUTPUT / "reconstructed_pm25.nc", engine="h5netcdf")
    result.station_predictions.to_csv(OUTPUT / "validation_station_predictions.csv", index=False)
    (OUTPUT / "evaluation_report.json").write_text(
        json.dumps(result.report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result.report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
