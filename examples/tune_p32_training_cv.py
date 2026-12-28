from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.optimization.downscaling import ConstrainedDownscaler, DownscalingConfig


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "datasets"
OUTPUT = ROOT / "output" / "p3_2"


def refined_centres(values: np.ndarray, factor: int) -> tuple[float, ...]:
    step = float(np.diff(values).mean())
    start, end = values[0] - step / 2, values[-1] + step / 2
    fine_step = (end - start) / (len(values) * factor)
    return tuple(start + (np.arange(len(values) * factor) + 0.5) * fine_step)


def cv_rmse(coarse: xr.Dataset, train: pd.DataFrame, *, strength: float, tolerance: float | None) -> float:
    station_ids = sorted(train.station_id.unique())
    errors = []
    for fold in range(3):
        held_ids = set(station_ids[fold::3])
        fit = train.loc[~train.station_id.isin(held_ids)]
        held = train.loc[train.station_id.isin(held_ids)]
        config = DownscalingConfig(
            target_lat=refined_centres(coarse.lat.values, 4),
            target_lon=refined_centres(coarse.lon.values, 4),
            adaptive=False,
            adaptive_smoothing=True,
            trusted_peak_constraints=tolerance is not None,
            adaptive_smoothing_strength=strength,
            observation_tolerance=tolerance if tolerance is not None else 2.0,
        )
        output = ConstrainedDownscaler(config).apply(EcoDataBundle(coarse), fit).data.dataset["value"].values
        for row in held.itertuples():
            time_index = int(np.where(coarse.time.values == np.datetime64(row.time))[0][0])
            errors.append(output[time_index, row.grid_y_index, row.grid_x_index] - row.value)
    return float(np.sqrt(np.mean(np.square(errors))))


def main() -> None:
    coarse = xr.load_dataset(DATA / "p3_pm25_coarse_10km_48h.nc", engine="h5netcdf")
    train = pd.read_csv(DATA / "p3_pm25_train_stations.csv", parse_dates=["time"])
    rows = []
    strengths = (0.10, 0.20, 0.35, 0.50)
    for strength in strengths:
        rows.append({"stage": "adaptive_smoothing", "strength": strength, "tolerance": np.nan, "training_cv_rmse": cv_rmse(coarse, train, strength=strength, tolerance=None)})
    best_strength = min(rows, key=lambda row: row["training_cv_rmse"])["strength"]
    for tolerance in (0.35, 0.70, 1.00, 1.50):
        rows.append({"stage": "adaptive_peak", "strength": best_strength, "tolerance": tolerance, "training_cv_rmse": cv_rmse(coarse, train, strength=best_strength, tolerance=tolerance)})
    results = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "training_only_cv.csv", index=False)
    print(results.to_string(index=False))
    print("SELECTED", min(rows[:len(strengths)], key=lambda row: row["training_cv_rmse"]), min(rows[len(strengths):], key=lambda row: row["training_cv_rmse"]))


if __name__ == "__main__":
    main()
