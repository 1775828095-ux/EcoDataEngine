"""Registered-graph regression for recipe-bound spike-QC output uncertainty."""

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle

QC = "quality.robust_spike_mask"
WEIGHTED = "fusion.uncertainty_weighted"
FP = "uncertainty_recipe_fingerprint"


def graph(params=None, *, weighted=True):
    nodes = [dict(id="actual", algorithm=QC, parents=["source:0"], parameters=params or {})]
    if weighted:
        nodes.append(dict(id="fused", algorithm=WEIGHTED, parents=["actual", "source:1"], parameters={}))
    return {"nodes": nodes, "output": nodes[-1]["id"]}


def inputs():
    lat, lon = np.linspace(43.0, 43.5, 6), np.linspace(116.0, 116.5, 6)
    yi, xi = np.indices((6, 6))
    a = .24 + .007 * yi + .005 * xi
    a[2, 4] = 3.2
    b = .26 + .007 * yi + .012 * xi
    return tuple(xr.Dataset({"aod": (("lat", "lon"), values, dict(
                       units="1", physical_variable="aerosol_optical_depth", temporal_semantics="instantaneous",
                       spatial_semantics="grid_estimate", time_basis="UTC"))},
                       coords=dict(lat=lat, lon=lon, time=np.datetime64("2025-08-15T10:00:00","ns")),
                       attrs=dict(crs="EPSG:4326", source_id=source_id, time_basis="UTC"))
                 for values, source_id in ((a, "first-sensor"), (b, "independent-other-sensor")))


def contextual(*sources, candidates=(), **workflow):
    return AlgorithmContext(tuple(EcoDataBundle(a) for a in sources), "aod", "continuous",
        parameters={"workflow_application_start": "2025-08-15T10:00:00",
                    "workflow_uncertainty_candidates": candidates, **workflow})


def earlier_error(shape, seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    return np.std((.017 + .001 * y + .001 * x) * rng.normal(size=(18,*shape)), axis=0, ddof=1)


def recipe(registry, original, params=None, **workflow):
    out, trace = execute_field_graph(graph(params, weighted=False), registry, contextual(original, **workflow))
    report = trace[-1]["outputs"]["field"]["metadata"]["report"]
    assert report["quarantined"] == 1
    return out, report


def setup(params=None, **workflow):
    registry = platform_registry()
    original, peer = inputs()
    actual, reports = recipe(registry, original, params, **workflow)
    sigma_a, sigma_b = earlier_error(actual.aod.shape, 700), earlier_error(actual.aod.shape, 701)
    sigma_attrs = {"units": "1", "uncertainty_kind": "standard_deviation"}
    peer["uncertainty"] = (peer.aod.dims, sigma_b, sigma_attrs)
    sigma = actual.rename(aod="uncertainty").copy(deep=True)
    sigma.uncertainty.values = sigma_a
    sigma.uncertainty.attrs.update(sigma_attrs)
    sigma.attrs.update(ecodata_resource_role="output_uncertainty", ecodata_resource_for=original.attrs["source_id"],
        ecodata_resource_variable="aod", ecodata_resource_provenance="independent_calibration",
        uncertainty_for_algorithm=QC, calibration_end="2024-12-31", source_id="earlier-independent-aod-check",
        **{FP: reports[FP]})
    return registry, original, peer, actual, sigma


def test_actual_qc_recipe_sidecar_matches_and_gives_correct_value_and_sigma():
    registry, original, peer, actual, sidecar = setup({"k_sigma": 4., "clip_mode": "nan"})
    out, trace = execute_field_graph(graph({"k_sigma":4., "clip_mode":"nan"}), registry,
                                    contextual(original, peer, candidates=(sidecar,)))
    receipt = trace[-1]["outputs"]["field"]["metadata"]["report"]["uncertainty_bindings"][0]
    assert receipt[FP] == sidecar.attrs[FP]
    assert receipt["provenance"] == "independent_calibration"
    sa, sb = sidecar.uncertainty.values, peer.uncertainty.values
    wa, wb = np.where(np.isfinite(actual.aod), 1/sa**2, 0), 1/sb**2
    np.testing.assert_allclose(out.aod, (wa*actual.aod.fillna(0.) + wb*peer.aod)/(wa+wb))
    np.testing.assert_allclose(out.uncertainty, np.sqrt(1/(wa+wb)))
    assert out.aod.values[2,4] == peer.aod.values[2,4]


@pytest.mark.parametrize("params", [
    {"k_sigma": 4., "clip_mode": "median"},
    {"k_sigma": 5., "clip_mode": "nan"},
])
def test_same_qc_algorithm_wrong_mode_or_threshold_rejected_even_when_raw_attrs_spoof_it(params):
    registry, original, peer, _, sidecar = setup({"k_sigma": 4., "clip_mode": "nan"})
    original = original.assign_attrs({FP: sidecar.attrs[FP]})
    with pytest.raises(ValueError, match="does not match the actual recipe fingerprint"):
        execute_field_graph(graph(params), registry, contextual(original, peer, candidates=(sidecar,)))


def test_missing_recipe_rejected_and_actual_runtime_defaults_are_hashed():
    registry, original, peer, _, sidecar = setup()
    _, explicit = recipe(registry, original, {"k_sigma": 8.5, "clip_mode": "nan"})
    assert sidecar.attrs[FP] == explicit[FP]
    missing = sidecar.copy(deep=True)
    missing.attrs.pop(FP)
    with pytest.raises(ValueError, match="requires a recipe fingerprint"):
        execute_field_graph(graph(), registry, contextual(original, peer, candidates=(missing,)))
    # The graph omits mode. The local execution context changes its effective
    # value, proving the matcher isn't reviewing only JSON request defaults.
    with pytest.raises(ValueError, match="does not match the actual recipe fingerprint"):
        execute_field_graph(graph(), registry, contextual(original, peer, candidates=(sidecar,), clip_mode="median"))


def test_qc_replaced_value_cannot_inherit_stale_native_sigma_without_sidecar():
    registry, original, peer, _, sidecar = setup({"k_sigma": 4., "clip_mode": "nan"})
    stale = original.assign(uncertainty=sidecar.uncertainty)
    with pytest.raises(ValueError, match="Missing evidenced output uncertainty"):
        execute_field_graph(graph({"k_sigma":4., "clip_mode":"median"}), registry, contextual(stale,peer))
