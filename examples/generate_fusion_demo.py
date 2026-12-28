from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


OUTPUT = Path(r"D:\codex\EcoData Engine 1.0\测试数据")


def source(values: np.ndarray, uncertainty: float, source_name: str) -> xr.Dataset:
    time = pd.date_range("2026-01-01", periods=6, freq="h")
    lat = 30.0 + np.arange(4) * 0.09
    lon = 110.0 + np.arange(4) * 0.09
    dataset = xr.Dataset(
        {
            "value": (("time", "lat", "lon"), values),
            "uncertainty": (("time", "lat", "lon"), np.full_like(values, uncertainty)),
        },
        coords={"time": time, "lat": lat, "lon": lon},
        attrs={
            "Conventions": "CF-1.10",
            "grid_resolution_km": 10.0,
            "source": source_name,
            "dataset_purpose": "synthetic fusion demonstration",
        },
    )
    dataset["value"].attrs.update(
        units="ug m-3",
        physical_variable="PM2.5",
        temporal_semantics="instantaneous",
        spatial_semantics="cell_center",
    )
    dataset["uncertainty"].attrs.update(units="ug m-3", description="one standard deviation")
    return dataset


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    hour = np.arange(6)[:, None, None]
    y, x = np.mgrid[0:4, 0:4]
    truth = 25.0 + 1.2 * hour + 4.0 * np.exp(-((x - 2.0) ** 2 + (y - 1.0) ** 2) / 1.5)
    a = source(truth + 2.0, 3.0, "synthetic_sensor_A")
    b = source(truth - 1.0, 1.5, "synthetic_sensor_B")
    a.to_netcdf(OUTPUT / "融合数据_A_NetCDF3.nc", engine="scipy")
    b.to_netcdf(OUTPUT / "融合数据_B_HDF5.h5", engine="h5netcdf")


if __name__ == "__main__":
    main()
