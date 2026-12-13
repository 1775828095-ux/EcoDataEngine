from dataclasses import replace

import numpy as np
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run
from test_dot_integration_weighted import sampled_models


def native_setup():
    ctx, _, _, _ = sampled_models()
    raw, geom = ctx.sources
    ds = raw.dataset.copy(deep=True)
    var = ctx.variable
    ds[var].attrs.update(spatial_semantics="grid_estimate", physical_definition="air temperature at a model grid centre")
    ds.attrs.update(source_id="native-input", source_role="simulation")
    return replace(ctx, sources=(EcoDataBundle(ds), geom)), ds


def get_sample(ctx):
    return run(ctx, graph(("sample", "bridge.grid_to_points", ["source:0", "source:1"],
                          {"method": "linear"}))).data.dataset


def test_native_grid_centres_keep_estimand_geometry_and_quality_for_blending():
    ctx, grid = native_setup()
    grid["qc_flag"] = ("time", ["VALID"] * grid.sizes["time"])
    field = get_sample(ctx)
    out = field[ctx.variable]
    assert out.attrs["spatial_semantics"] == "point_estimate"
    assert out.attrs["source_spatial_semantics"] == "grid_estimate"
    assert out.attrs["source_role"] == "model_estimate"
    assert out.attrs["units"] == grid[ctx.variable].attrs["units"]
    np.testing.assert_array_equal(field.qc_flag, grid.qc_flag)
    np.testing.assert_array_equal(field.time, grid.time)
    np.testing.assert_array_equal(field.lat, ctx.sources[1].dataset.lat)
    np.testing.assert_array_equal(field.lon, ctx.sources[1].dataset.lon)


@pytest.mark.parametrize("missing", ["source_id", "source_role", "conflicting_role", "invalid_qc", "spatial_qc", "unknown_ancillary"])
def test_native_grid_centres_require_model_identity_and_transferable_quality(missing):
    ctx, ds = native_setup()
    if missing in {"source_id", "source_role"}:
        ds.attrs.pop(missing)
        ds[ctx.variable].attrs.pop("source_role", None)
        ds.attrs.pop("ecodata_resource_provenance", None)
        ds[ctx.variable].attrs.pop("ecodata_resource_provenance", None)
    elif missing == "conflicting_role":
        ds[ctx.variable].attrs["source_role"] = "observation"
    elif missing == "invalid_qc":
        ds["qc_flag"] = ("time", ["INVALID"] + ["VALID"] * (ds.sizes["time"] - 1))
    elif missing == "spatial_qc":
        ds["qc_flag"] = (("lat","lon"), np.full((ds.sizes["lat"], ds.sizes["lon"]), "INVALID"))
    else:
        ds[ctx.variable].attrs["ancillary_variables"] = "unmapped_quality"
    out = get_sample(ctx)
    assert out[ctx.variable].attrs["spatial_semantics"] == "point"
    if missing == "invalid_qc":
        np.testing.assert_array_equal(out.qc_flag, ds.qc_flag)



@pytest.mark.parametrize("issue", ["unknown_crs", "different_time", "held_geometry"])
def test_native_grid_centres_only_certify_declared_target_geometry(issue):
    ctx, ds = native_setup()
    geom = ctx.sources[1].dataset.copy()
    if issue == "unknown_crs":
        del geom.attrs["crs"]
    elif issue == "different_time":
        geom = geom.assign_coords(time=ds.time + np.timedelta64(1, "h"))
    else:
        geom.attrs["partition"] = "holdout"
    ctx = replace(ctx, sources=(ctx.sources[0], EcoDataBundle(geom)))
    field = get_sample(ctx)[ctx.variable]
    assert field.attrs["spatial_semantics"] == "point"
