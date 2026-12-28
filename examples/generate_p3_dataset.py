from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "examples" / "datasets"
SEED = 20260929
FACTOR = 4


def generate() -> None:
    rng = np.random.default_rng(SEED)
    hours = pd.date_range("2026-01-01", periods=48, freq="1h")
    fine_step_deg = 0.0225
    fine_lat = 30.0 + (np.arange(24) + 0.5) * fine_step_deg
    fine_lon = 110.0 + (np.arange(24) + 0.5) * fine_step_deg
    coarse_lat = fine_lat.reshape(6, FACTOR).mean(axis=1)
    coarse_lon = fine_lon.reshape(6, FACTOR).mean(axis=1)
    yy, xx = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")

    fields = []
    for hour in range(48):
        background = 10.0 + 0.20 * yy + 0.10 * xx + 1.5 * np.sin(2 * np.pi * hour / 24)
        amplitude_1 = 58.0 * (0.72 + 0.28 * np.sin(2 * np.pi * (hour - 4) / 24))
        amplitude_2 = 38.0 * (0.75 + 0.25 * np.cos(2 * np.pi * (hour - 2) / 24))
        peak_1 = amplitude_1 * np.exp(-((yy - 8.0) ** 2 + (xx - 9.0) ** 2) / (2 * 1.15**2))
        peak_2 = amplitude_2 * np.exp(-((yy - 16.0) ** 2 + (xx - 15.0) ** 2) / (2 * 1.55**2))
        ridge = 7.0 * np.exp(-((yy - 12.0) ** 2) / (2 * 3.5**2))
        fields.append(background + peak_1 + peak_2 + ridge)
    truth = np.stack(fields)
    coarse = truth.reshape(48, 6, FACTOR, 6, FACTOR).mean(axis=(2, 4))

    common_attrs = {
        "dataset_id": "p3-synthetic-pm25-48h",
        "crs": "EPSG:4326",
        "temporal_semantics": "instantaneous",
        "spatial_semantics": "cell_mean",
        "data_kind": "continuous",
        "synthetic_truth_known": "true",
        "random_seed": SEED,
    }
    variable_attrs = {
        "units": "ug m-3",
        "long_name": "synthetic PM2.5 mass concentration",
        "physical_variable": "PM2.5",
        "data_kind": "continuous",
        "temporal_semantics": "instantaneous",
        "spatial_semantics": "cell_mean",
    }
    truth_ds = xr.Dataset(
        {"value": (("time", "lat", "lon"), truth)},
        coords={"time": hours, "lat": fine_lat, "lon": fine_lon},
        attrs={**common_attrs, "grid_resolution_km": 2.5, "role": "independent reference truth"},
    )
    truth_ds["value"].attrs.update(variable_attrs)
    coarse_ds = xr.Dataset(
        {"value": (("time", "lat", "lon"), coarse)},
        coords={"time": hours, "lat": coarse_lat, "lon": coarse_lon},
        attrs={**common_attrs, "grid_resolution_km": 10.0, "role": "downscaling input"},
    )
    coarse_ds["value"].attrs.update(variable_attrs)

    train_cells = [(8, 9), (16, 15), (7, 9), (9, 8), (15, 16), (17, 15), (3, 3), (3, 19), (12, 4), (12, 20), (20, 5), (21, 20)]
    validation_cells = [(8, 8), (8, 10), (16, 14), (16, 16), (6, 12), (10, 6), (14, 18), (18, 12), (2, 12), (21, 10)]
    assert set(train_cells).isdisjoint(validation_cells)

    def station_frame(cells: list[tuple[int, int]], split: str, noise_sd: float) -> pd.DataFrame:
        rows = []
        for station_index, (iy, ix) in enumerate(cells):
            station_id = f"{split.upper()}_{station_index:02d}"
            noise = rng.normal(0.0, noise_sd, size=len(hours))
            for time_index, time in enumerate(hours):
                rows.append(
                    {
                        "station_id": station_id,
                        "time": time,
                        "latitude": fine_lat[iy],
                        "longitude": fine_lon[ix],
                        "grid_y_index": iy,
                        "grid_x_index": ix,
                        "variable": "PM2.5",
                        "value": max(0.0, truth[time_index, iy, ix] + noise[time_index]),
                        "unit": "ug m-3",
                        "qc_flag": "VALID",
                        "split": split,
                    }
                )
        return pd.DataFrame(rows)

    train = station_frame(train_cells, "train", noise_sd=0.35)
    validation = station_frame(validation_cells, "validation", noise_sd=0.0)
    TARGET.mkdir(parents=True, exist_ok=True)
    truth_path = TARGET / "p3_pm25_truth_2p5km_48h.nc"
    coarse_path = TARGET / "p3_pm25_coarse_10km_48h.nc"
    train_path = TARGET / "p3_pm25_train_stations.csv"
    validation_path = TARGET / "p3_pm25_validation_stations.csv"
    truth_ds.to_netcdf(truth_path, engine="h5netcdf")
    coarse_ds.to_netcdf(coarse_path, engine="h5netcdf")
    train.to_csv(train_path, index=False)
    validation.to_csv(validation_path, index=False)

    files = [truth_path, coarse_path, train_path, validation_path]
    manifest = {
        "seed": SEED,
        "hours": 48,
        "coarse_resolution_km": 10.0,
        "fine_resolution_km": 2.5,
        "training_station_count": len(train_cells),
        "validation_station_count": len(validation_cells),
        "training_grid_cells": train_cells,
        "validation_grid_cells": validation_cells,
        "overlap_count": len(set(train_cells) & set(validation_cells)),
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
        },
    }
    (TARGET / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    generate()

