"""Daily recovery validates original values and clocks before aggregation."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.daily_resources import CPC_CLOCK, CPC_PRODUCT, resolve_daily_window
from ecodata.algorithms.uploaded_resources import resource_scope
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.interface.engineering_upload import LocalUpload


def _sample():
    times = pd.date_range("2024-02-01", periods=4)
    data = xr.Dataset(
        {"p": (("time", "lat", "lon"), np.arange(16, dtype=float).reshape(4, 2, 2),
               {"units": "mm", "physical_variable": "precipitation_amount", "spatial_semantics": "cell_mean",
                "temporal_semantics": "interval_total"})},
        coords={"time": times, "lat": [10., 11.], "lon": [0., 1.]},
        attrs={"crs": "EPSG:4326", "time_basis": CPC_CLOCK, "source_id": "daily"})
    data["time_bounds"] = (("time", "bounds"), np.stack(
        [times.values, (times + pd.Timedelta(days=1)).values], axis=1))
    return data


def _context(data, catalogue):
    return AlgorithmContext((EcoDataBundle(data),), "p", "continuous", parameters={
        "ape_complete_periods": True,
        "ape_daily_window": {"start": "2024-02-01", "end": "2024-02-05", "clock": CPC_CLOCK},
        "resource_catalog_directory": str(catalogue)})


def _archive(data, path, *, split="application"):
    data.assign_attrs(ecodata_resource_role="daily_archive", ecodata_resource_for="daily",
                      ecodata_resource_variable="p", ecodata_resource_provenance="measured",
                      split=split).to_netcdf(path, engine="h5netcdf")


def test_daily_upload_recovers_only_missing_original_values(tmp_path):
    data = _sample()
    short = data.isel(time=[0, 2, 3])
    folder = tmp_path / "catalogue"
    folder.mkdir()
    path = tmp_path / "original.nc"
    _archive(data, path)
    with resource_scope([LocalUpload(path.name, path)]) as (regular, _):
        assert not regular
        result = resolve_daily_window(_context(short, folder))
    np.testing.assert_array_equal(result.sources[0].dataset.p, data.p)
    np.testing.assert_array_equal(result.sources[0].dataset.time_bounds, data.time_bounds)
    assert short.sizes["time"] == 3
    evidence = result.parameters["resource_preparation"]["daily_archive"]
    assert evidence["restored_dates"] == ["2024-02-02T00:00:00"]
    assert evidence["method"] == "uploaded"


def test_daily_clock_cannot_come_from_a_peer_alone(tmp_path):
    unknown = _sample().assign_attrs(time_basis="")
    with pytest.raises(SchemaError, match="credible time basis"):
        resolve_daily_window(_context(unknown, tmp_path))
    documented = unknown.assign_attrs(source=CPC_PRODUCT)
    result = resolve_daily_window(_context(documented, tmp_path))
    assert result.sources[0].dataset.attrs["time_basis"] == CPC_CLOCK
    assert not unknown.attrs["time_basis"]
    assert "daily_archive" not in result.parameters["resource_preparation"]


def test_daily_archive_rejects_held_out_and_conflicting_values(tmp_path):
    data = _sample()
    short = data.isel(time=[0, 2, 3])
    _archive(data, tmp_path / "holdout.nc", split="final_test")
    with pytest.raises(SchemaError, match="original daily archive for 2024-02-02"):
        resolve_daily_window(_context(short, tmp_path))
    _archive(data, tmp_path / "compatible.nc")
    conflict = data.copy(deep=True)
    conflict.p.values[1] += 5
    _archive(conflict, tmp_path / "conflicting.nc")
    with pytest.raises(SchemaError, match="archives disagree"):
        resolve_daily_window(_context(short, tmp_path))
