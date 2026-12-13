"""A real selected metre layer survives sampling and a distinct new gridding."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import griddata

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_areal_support_boundaries import operation, run
from test_level_point_and_pchip_routes import TARGET, _point_geometry
from test_selected_kriging_level_consumers import HEIGHT, O3, base, readback


def test_verified_kriging_grid_keeps_native_scalar_height_then_grids_new_points():
    context, training = base(TARGET)
    a = operation("A", O3, ["source:0"])
    original = run(context, a)
    native = original.x.isel(z=0)
    yy, xx = np.meshgrid(native.lat.values, native.lon.values, indexing="ij")
    geo = _point_geometry(context.sources[0].dataset, yy, xx).drop_vars("x")
    context = replace(context, sources=(*context.sources, EcoDataBundle(geo)))
    sample = operation("samples", "bridge.grid_to_points", ["A", "source:1"], method="linear")
    b = operation("B", "bridge.points_to_grid", ["samples"], method="linear")
    sampled = run(context, a, sample)
    assert sampled.x.dims == ("point",) and sampled.z.dims == () and sampled.z.item() == HEIGHT
    np.testing.assert_allclose(sampled.x, native.values.ravel(), atol=1e-10)
    ready = run(context, a, sample, b)
    assert ready.x.shape == (4, 4) and ready.x.attrs["spatial_semantics"] == "grid_estimate"
    y, x = np.meshgrid(TARGET, TARGET, indexing="ij")
    expected = griddata(np.column_stack([xx.ravel(), yy.ravel()]), native.values.ravel(), (x, y), method="linear")
    np.testing.assert_allclose(ready.x, expected, atol=1e-10)
    readback(ready)
    alt = training.copy()
    alt.loc[0, "value"] += 3.
    assert abs(run(replace(context, observations=alt), a, sample, b).x-ready.x).max().item() > .05

    with pytest.raises(DAGError, match="no implicit layer selection"):
        run(replace(context, parameters=dict(context.parameters, target_z=[HEIGHT,450.])), a, sample, b)

    forged = replace(context, sources=(EcoDataBundle(original), EcoDataBundle(geo)))
    with pytest.raises(DAGError, match="actual upstream execution record"):
        run(forged, dict(sample, parents=["source:0", "source:1"]), b)
