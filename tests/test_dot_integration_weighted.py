from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, run
from test_batch027_affine_and_eqm_physical_routes import VAR, physical_grid
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds


def sampled_models():
    grid = genuine_spatial_bounds(physical_grid("2025-07-13T09", 5, instantaneous=True))
    grid[VAR].attrs.update(spatial_semantics="cell_mean", physical_definition="area-mean air temperature")
    geometry = xr.Dataset(
        coords={"lat": ("point", [30.16, 31.41]), "lon": ("point", [110.22, 111.32])},
        attrs={"crs": "EPSG:4326", "source_id": "survey", "source_role": "target_geometry"},
    )
    context = AlgorithmContext((EcoDataBundle(grid), EcoDataBundle(geometry)), VAR, "continuous")
    sample = ("sample", "bridge.grid_to_points", ["source:0", "source:1"], {"method": "linear"})
    sampled = run(context, graph(sample)).data.dataset
    peer = sampled.copy(deep=True).assign_attrs(source_id="independent-model", source_role="forecast")
    peer[VAR] = xr.full_like(sampled[VAR], 290, dtype=np.int16)
    blend = ("blend", "fusion.primary_weighted_mean", ["sample", "source:2"],
             {"primary_index": 0, "primary_share": 0.7})
    return context, sampled, peer, graph(sample, blend)


def test_sampled_primary_uses_the_declared_weights_for_integer_peer():
    context, sampled, peer, workflow = sampled_models()
    result = run(replace(context, sources=(*context.sources, EcoDataBundle(peer))), workflow)
    np.testing.assert_allclose(result.data.dataset[VAR], 0.7 * sampled[VAR] + 0.3 * peer[VAR], rtol=0, atol=1e-10)


@pytest.mark.parametrize("key", ["data_role", "workflow_resource_role"])
def test_sampled_primary_rejects_protected_peer_rows(key):
    context, _, peer, workflow = sampled_models()
    protected = peer.assign({key: ("time", ["train"] * 4 + ["validation_reference"])})
    with pytest.raises(ValueError, match="protected evaluation references"):
        run(replace(context, sources=(*context.sources, EcoDataBundle(protected))), workflow)


def test_grid_sampling_preserves_the_input_role_for_each_timestamp():
    context, sampled, peer, workflow = sampled_models()
    raw, geometry = context.sources
    labels = ["train"] * 4 + ["validation_reference"]
    tagged = raw.dataset.assign(data_role=("time", labels))
    tagged_context = replace(context, sources=(EcoDataBundle(tagged), geometry, EcoDataBundle(peer)))
    sample = workflow["nodes"][0]
    out = run(tagged_context, {"nodes": [sample], "output": sample["id"]}).data.dataset
    np.testing.assert_array_equal(out.data_role.values, labels)
    np.testing.assert_array_equal(out.time, sampled.time)
    with pytest.raises(ValueError, match="protected evaluation references"):
        run(tagged_context, workflow)


def test_spatial_role_labels_cannot_be_silently_discarded_by_interpolation():
    context, _, peer, workflow = sampled_models()
    raw, geometry = context.sources
    grid = raw.dataset
    labels = np.full((grid.sizes["lat"], grid.sizes["lon"]), "holdout")
    tagged = grid.assign(data_role=(("lat","lon"), labels))
    with pytest.raises(ValueError, match="cannot resolve original input role labels"):
        run(replace(context, sources=(EcoDataBundle(tagged), geometry, EcoDataBundle(peer))), workflow)
