"""Small known-truth fixture. Synthetic DEM/PM25, explicitly not real observations."""
import numpy as np
import pandas as pd
import xarray as xr
from ecodata.io.structures import table_dataset


def kriging_fixture():
    rng = np.random.default_rng(710)
    x, y = np.meshgrid(np.linspace(0, 10000, 21), np.linspace(0, 10000, 21))
    dem = 200 + 400*np.sin(x/2000)*np.cos(y/1800)
    truth = 30 + .07*dem + 2*np.sin(x/3000)
    coords = {"x": x[0], "y": y[:, 0]}
    target = xr.Dataset({"PM25": (("y", "x"), np.full(x.shape, 45.), {
        "units": "ug/m3", "physical_variable": "PM25", "data_kind": "continuous", "spatial_semantics": "cell_mean"})},
        coords=coords, attrs={"crs": "EPSG:3857", "structure": "grid", "data_role": "target_state", "source": "synthetic test, not real background"})
    auxiliary = xr.Dataset({"elevation": (("y", "x"), dem, {"units": "m", "data_kind": "continuous"})},
        coords=coords, attrs={"crs": "EPSG:3857", "structure": "grid", "data_role": "static_constraint",
                            "covariate_variables": "elevation", "source": "synthetic terrain, not downloaded DEM"})
    indices = rng.choice(x.size, 85, replace=False)
    frame = pd.DataFrame({"station_id": [f"S{i}" for i in range(85)], "x": x.ravel()[indices], "y": y.ravel()[indices],
        "PM25": truth.ravel()[indices], "split": ["train"]*60+["validation"]*25, "qc_flag": "VALID"})
    stations = table_dataset(frame, crs="EPSG:3857")
    stations.PM25.attrs.update(units="ug/m3", physical_variable="PM25", data_kind="continuous")
    stations.attrs.update(data_role="observation", source="synthetic stations; explicit train/validation split")
    return target, stations, auxiliary, xr.DataArray(truth, dims=("y", "x"), coords=coords)
