"""Regression cases for CF fill markers and packed fields in time-slab deployment."""
import netCDF4 as nc
import numpy as np
import pytest

from ecodata.algorithms.streaming_deployment import stream_frozen_graph
from ecodata.desktop.sampled_grid import _graph


def inputs(root, packed, *, double_gap=False, absent_axis=False):
    paths = []
    for j in (0, 1):
        path = root / f"grid{j}.nc"
        paths.append(path)
        with nc.Dataset(path, "w") as ds:
            for key, n in (("time", 5), ("point", 3)):
                ds.createDimension(key, n)
                axis = ds.createVariable(key, "i4", (key,), fill_value=-9999)
                axis[:] = np.arange(n)
                if absent_axis and key == "point":
                    axis[1] = -9999
            var = ds.createVariable("pm", "i2" if packed else "f8",
                                    ("time", "point"), fill_value=-9999)
            var.setncatts(dict(physical_variable="PM10", units="ug/m3",
                               spatial_semantics="grid_estimate", temporal_semantics="instantaneous"))
            var.missing_value = np.array([-8888, -7777], dtype=var.dtype)
            if packed:
                var.scale_factor = .25
                var.add_offset = 30.
                var.set_auto_maskandscale(False)
            values = np.full((5, 3), 5 + 2*j, dtype=var.dtype)
            values[1:4, j] = [-9999, -8888, -7777]
            if double_gap:
                values[3, 0] = -9999
            var[:] = values
    return paths


@pytest.mark.parametrize("block", [1, 2, 5])
@pytest.mark.parametrize("packed", [False, True])
def test_mask_before_scale_and_reopen_without_raw_storage_codes(tmp_path, block, packed):
    paths = inputs(tmp_path, packed)
    result = stream_frozen_graph(paths, "pm", _graph(0, False), tmp_path/"out.nc",
                                 block_frames=block)
    expected = np.full((5, 3), 5.)
    expected[1:4, 0] = 7.
    if packed:
        expected = expected*.25 + 30.
    with nc.Dataset(result["output"]) as ds:
        assert not np.ma.is_masked(ds["pm"][:])
        np.testing.assert_array_equal(ds["pm"][:], expected)
        assert ds["pm"].units == "ug/m3"
        assert not set(ds["pm"].ncattrs()) & {"_FillValue", "missing_value", "scale_factor", "add_offset"}


def test_packed_weighted_fraction_survives_output(tmp_path):
    result = stream_frozen_graph(inputs(tmp_path, True), "pm", _graph(0, False, .75),
                                 tmp_path/"out.nc", block_frames=2)
    with nc.Dataset(result["output"]) as ds:
        np.testing.assert_allclose(ds["pm"][:, 2], 31.375, atol=1.e-12, rtol=0.)


def test_both_sources_missing_cannot_pass_quality(tmp_path):
    with pytest.raises(ValueError, match="Incomplete/nonfinite"):
        stream_frozen_graph(inputs(tmp_path, True, double_gap=True), "pm", _graph(0, False),
                            tmp_path/"out.nc", block_frames=2)
    assert not (tmp_path/"out.receipt.json").exists()


def test_same_missing_axis_code_in_both_files_is_not_a_coordinate(tmp_path):
    with pytest.raises(ValueError, match="coordinate"):
        stream_frozen_graph(inputs(tmp_path, False, absent_axis=True), "pm", _graph(0, False),
                            tmp_path/"out.nc")
