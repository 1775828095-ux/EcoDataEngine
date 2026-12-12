import numpy as np
import xarray as xr
import pandas as pd
from contextlib import ExitStack

from ecodata.desktop.scan import Scanner, member_identity
from ecodata.desktop import station_grid
from ecodata.desktop.station_workflow_views import read_training_view


def test_shared_cell_axis_preserves_native_indices_and_missing_values(tmp_path):
    times = pd.date_range("2018-07-01", periods=3, freq="h")
    values = np.array([[280, 281, 282, 283], [284, 285, 286, np.nan], [287, 288, 289, 290.]])
    coords = {"time": times,
              "lon": ("cell", [5., 3., 3., 5.], {"units": "degrees_east"}),
              "lat": ("cell", [7., 5., 7., 5.], {"units": "degrees_north"})}
    xr.Dataset({"air_temperature": (("time", "cell"), values, {"units": "K"})}, coords=coords).to_netcdf(tmp_path / "grid.nc")
    table = pd.DataFrame({"station_id": ["B", "A", "B"], "time_utc": times.astype(str),
                          "longitude": 5., "latitude": [7., 5., 5.], "obs": [279., 284., 291.]})
    table.to_csv(tmp_path / "stations.csv", index=False)
    scan, _ = Scanner().scan(tmp_path)
    grid = next(i for i,r in enumerate(scan["rows"]) if r["format"] == "NetCDF")
    station = next(i for i,r in enumerate(scan["rows"]) if r["format"] == "CSV")
    field = next(f for f in scan["rows"][grid]["fields"] if f["name"] == "air_temperature")
    assert station_grid.eligible(scan["rows"][grid], field, scan["rows"][station])
    task = dict(grid_index=grid, table_index=station, grid_name="air_temperature",
                table_name="obs", quantity="air_temperature", unit="K", obs_unit="K")
    paired = station_grid.load(scan, task, methods=(station_grid.EXACT,))[station_grid.EXACT]
    assert list(paired.background) == [280., 290.]
    assert list(paired.native_x) == [0, 3]
    assert paired.attrs["matching_audit"]["missing_background"] == 1
    update = station_grid.native_update(scan, task, paired, paired.observed, "OK", "T")
    assert [r["index"] for r in update["points"]] == [[0, 0], [2, 3]]
    assert not station_grid.grid_geometry_eligible(dict(format="NetCDF", fields=[]), field)
    assert not station_grid.grid_geometry_eligible(scan["rows"][grid], {**field, "spatial_semantics": "point"})
    source = scan["rows"][grid]
    fid = f"D{grid+1}.F{1+source['fields'].index(field)}"
    revision = {path: stamp for path, *stamp in scan["signature"]}
    binding = dict(field_id=fid, variable=field["name"], member_token=member_identity(source, revision),
                   training_view={"role": "background"})
    scan["station_workflow_views"] = {"T": {fid: (binding, grid, paired, "K")}}
    with ExitStack() as stack:
        _, _, ds = read_training_view(scan, "T", binding, stack)
        np.testing.assert_equal(ds.air_temperature.values, [[280., np.nan], [np.nan, 290.]])
        np.testing.assert_equal(ds.lat.values, [7., 5.])


def test_chunked_hull_keeps_full_grid_extent():
    xy = np.random.default_rng(33).uniform(-1, 1, size=(12000, 2))
    xy[[0, 4274, 6281, -1]] = [[-2, 0], [2, 0], [0, 2], [0, -2]]
    hull = station_grid.grid_hull(xy)
    probes = [[0, 0], [1.9, 0], [1, 1], [1, 1.02]]
    assert list(hull.find_simplex(probes) >= 0) == [True, True, True, False]
