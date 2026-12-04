"""End-to-end tests for Pydantic port contracts, cross-morphology bridges, and cross-library DAG composition."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import xarray as xr
import pytest

from ecodata.algorithms import platform_search as api
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.plugins import CatalogOnlyPlugin
from ecodata.algorithms.port_contracts import (
    KIND_POINT_TABLE,
    KIND_RECTILINEAR,
    KIND_TIMED_GRID,
    PortState,
    contract_for_spec,
    executable_catalog,
    propagate_graph_states,
)
from ecodata.algorithms.registered_graph import catalogue, discover, resolve_bridges, validate
from ecodata.core.schemas import EcoDataBundle


def _grid_bundle(
    values: np.ndarray,
    *,
    unit: str = "K",
    crs: str = "EPSG:4326",
    lat=None,
    lon=None,
    times=None,
    source_id: str = "src",
    spatial_semantics: str = "cell_mean",
) -> EcoDataBundle:
    ny, nx = values.shape[-2:]
    lat_arr = np.linspace(30.0, 33.0, ny) if lat is None else np.asarray(lat, dtype=float)
    lon_arr = np.linspace(110.0, 113.0, nx) if lon is None else np.asarray(lon, dtype=float)
    dims = ("time", "lat", "lon") if times is not None else ("lat", "lon")
    coords = {"lat": lat_arr, "lon": lon_arr}
    if times is not None:
        coords["time"] = times
    attrs = {
        "units": unit,
        "physical_variable": "air_temperature",
        "physical_definition": "synthetic air temperature field",
        "data_kind": "continuous",
        "spatial_semantics": spatial_semantics,
        "temporal_semantics": "instantaneous",
    }
    ds = xr.Dataset(
        {"temperature": (dims, np.asarray(values, dtype=float), attrs)},
        coords=coords,
        attrs={"crs": crs, "source_id": source_id},
    )
    return EcoDataBundle(ds)


def test_pydantic_contracts_and_executable_catalogue():
    registry = api.platform_registry()
    contracts = executable_catalog(registry)
    cat = catalogue(registry)

    assert set(contracts) == {s.id for s in registry.specs()}
    assert set(cat) == set(contracts)

    for bridge_id in ("units.harmonize", "bridge.reproject_crs", "bridge.grid_to_points", "bridge.points_to_grid"):
        assert bridge_id in contracts
        assert contracts[bridge_id].executable is True
        assert cat[bridge_id]["executable"] is True
        assert "properties" in cat[bridge_id]["parameter_json_schema"]

    for spec in registry.specs():
        plugin = registry.get(spec.id)
        if isinstance(plugin, CatalogOnlyPlugin):
            assert contracts[spec.id].executable is False
            assert cat[spec.id]["executable"] is False
            with pytest.raises(ValueError):
                validate(
                    {"nodes": [{"id": "n0", "algorithm": spec.id, "parents": ["source:0"], "parameters": {}}], "output": "n0"},
                    registry,
                    1,
                )

    assert "variogram_model" in cat["station.pykrige_ordinary"]["input_contract"]["parameter_domains"]
    assert "power" in cat["fusion.idw"]["input_contract"]["parameter_domains"]
    assert "primary_share" in cat["fusion.primary_weighted_mean"]["input_contract"]["parameter_domains"]


def test_cross_library_bridges_and_unified_pipeline_dag():
    registry = api.platform_registry()
    pipeline = UnifiedAlgorithmPipeline(registry)

    base_c = _grid_bundle(np.full((6, 6), 20.0), unit="degC", crs="EPSG:4326", source_id="degc_field")
    other_k = _grid_bundle(np.full((6, 6), 298.15), unit="K", crs="EPSG:4326", source_id="k_field")
    ctx = AlgorithmContext(
        (base_c, other_k),
        "temperature",
        "continuous",
        model_constraints={"unit": "K"},
    )

    graph = {
        "nodes": [
            {"id": "to_k", "algorithm": "units.harmonize", "parents": ["source:0"], "parameters": {"target_unit": "K"}},
            {
                "id": "fuse",
                "algorithm": "fusion.primary_weighted_mean",
                "parents": ["to_k", "source:1"],
                "parameters": {"primary_index": 0, "primary_share": 0.75},
            },
            {
                "id": "clip",
                "algorithm": "constraint.declared_range_projection",
                "parents": ["fuse"],
                "parameters": {"target_valid_range": [250.0, 320.0]},
            },
        ],
        "output": "clip",
    }
    res = pipeline.run_graph(ctx, graph)
    out = res.data.dataset["temperature"]
    assert out.attrs["units"] == "K"
    # 20 degC = 293.15 K; 0.75 * 293.15 + 0.25 * 298.15 = 294.40 K
    np.testing.assert_allclose(out.values, 294.40, rtol=1e-6)

    # Test grid_to_points -> points_to_grid morphology bridge round-trip.
    pts_ds = xr.Dataset(
        {"temperature": ("point", np.full(5, np.nan), dict(units="K", data_kind="continuous"))},
        coords={
            "point": np.arange(5),
            "lat": ("point", np.array([30.5, 31.0, 31.5, 32.0, 32.5])),
            "lon": ("point", np.array([110.5, 111.0, 111.5, 112.0, 112.5])),
        },
        attrs={"crs": "EPSG:4326"},
    )
    linear_vals = np.add.outer(np.linspace(280.0, 290.0, 6), np.linspace(0.0, 2.0, 6))
    src_grid = _grid_bundle(linear_vals, unit="K", crs="EPSG:4326", source_id="linear_src")
    roundtrip_ctx = AlgorithmContext(
        (src_grid, EcoDataBundle(pts_ds)),
        "temperature",
        "continuous",
        target_lat=tuple(float(v) for v in src_grid.dataset.lat.values),
        target_lon=tuple(float(v) for v in src_grid.dataset.lon.values),
        model_constraints={"unit": "K"},
    )
    morph_graph = {
        "nodes": [
            {"id": "pts", "algorithm": "bridge.grid_to_points", "parents": ["source:0", "source:1"], "parameters": {"method": "linear"}},
            {"id": "back", "algorithm": "bridge.points_to_grid", "parents": ["pts", "source:0"], "parameters": {"method": "idw", "power": 2.0}},
        ],
        "output": "back",
    }
    morph_res = pipeline.run_graph(roundtrip_ctx, morph_graph)
    assert morph_res.data.dataset["temperature"].dims == ("lat", "lon")
    assert np.isfinite(morph_res.data.dataset["temperature"].values).all()


def test_discovery_reports_composable_via_bridge_and_auto_bridge():
    registry = api.platform_registry()
    base_k = _grid_bundle(np.full((6, 6), 290.0), unit="K", crs="EPSG:4326", source_id="k_src")
    alt_c = _grid_bundle(np.full((6, 6), 15.0), unit="degC", crs="EPSG:4326", source_id="c_src")

    ctx = AlgorithmContext((base_k, alt_c), "temperature", "continuous", model_constraints={"unit": "K"})
    disc = discover(registry, ctx)
    by_id = {row["id"]: row for row in disc["algorithms"]}
    pw = by_id["fusion.primary_weighted_mean"]
    assert pw["root_eligible"] is False
    assert pw["candidate_status"] == "COMPOSABLE_VIA_BRIDGE"
    assert any(b["algorithm"] == "units.harmonize" for b in pw["suggested_bridges"])

    unbridged = {
        "nodes": [
            {
                "id": "fuse",
                "algorithm": "fusion.primary_weighted_mean",
                "parents": ["source:0", "source:1"],
                "parameters": {"primary_index": 0, "primary_share": 0.75},
            }
        ],
        "output": "fuse",
    }
    src_states = PortState.from_context(ctx)
    assert src_states[0].kind == KIND_RECTILINEAR
    with pytest.raises(ValueError, match="Port contract mismatch"):
        validate(unbridged, registry, 2, source_states=src_states, strict_ports=True)

    bridged = resolve_bridges(unbridged, registry, ctx)
    assert any(n["algorithm"] == "units.harmonize" for n in bridged["nodes"])
    states, diagnostics = propagate_graph_states(bridged, registry, source_states=src_states)
    assert not diagnostics
    assert states["fuse"].unit == "K"

    out = UnifiedAlgorithmPipeline(registry).run_graph(ctx, unbridged, auto_bridge=True)
    # 290 K and 15 degC (= 288.15 K) with 0.75 share -> 289.5375 K
    np.testing.assert_allclose(out.data.dataset["temperature"].values, 289.5375, rtol=1e-6)


def test_spatial_graph_composes_parameterized_station_and_constraints(tmp_path):
    from ecodata.algorithms.spatial_fusion_task import SpatialGraph, graph_components

    registry = api.platform_registry()
    components = graph_components(registry, allow_training=False, has_auxiliary=False)
    assert "variogram_model" in components["station.pykrige_ordinary"]["parameter_domains"]
    assert "constraint.series_nonnegative" in components
    assert "fusion.primary_weighted_mean" in components

    request = {
        "task": "multisource",
        "variable": "precipitation",
        "physical_variable": "precipitation",
        "unit": "mm",
        "semantic_type": "continuous",
        "nonnegative": True,
        "registry_expansion": True,
    }
    sg = SpatialGraph(request, {"objective_limit": 64, "wall_seconds": 30})
    s0 = sg.intern("spatial.source", [], {"index": 0})
    comp, resources = sg.recommendation_ports(0)
    assert "constraint.series_nonnegative" in comp

    graph = {
        "nodes": [
            {
                "id": "krige",
                "algorithm": "station.pykrige_ordinary",
                "parents": ["observations"],
                "parameters": {"variogram_model": "linear"},
            },
            {
                "id": "blend",
                "algorithm": "spatial.blend",
                "parents": ["krige", "source:0"],
                "parameters": {"weight": 0.5},
            },
            {
                "id": "nonneg",
                "algorithm": "constraint.series_nonnegative",
                "parents": ["blend"],
                "parameters": {},
            },
        ],
        "output": "nonneg",
    }
    sink = sg.bind_recommendation(graph, [s0], comp, resources)
    sxy = np.array([[110.0, 30.0], [111.0, 30.0], [110.0, 31.0], [111.0, 31.0]])
    qxy = np.array([[110.5, 30.5]])
    allxy = np.vstack([qxy, sxy])
    cohort = {
        "query_count": len(qxy),
        "allxy": allxy,
        "sxy": sxy,
        "sources": [np.full((2, len(allxy)), -10.0)],
        "y": np.array([[2.0, 4.0, 6.0, 8.0], [3.0, 5.0, 7.0, 9.0]]),
        "aux": [],
    }
    run_out = sg.executor(cohort, "deploy").run(sg.nodes(sink), sink)
    values = run_out["outputs"]["field"].value
    trace = run_out["trace"]
    ops = [row["operation"] for row in trace]
    assert np.all(values >= 0.0)
    assert "station.pykrige_ordinary" in ops
    assert ops[-2:] == [
        "spatial.blend",
        "constraint.series_nonnegative",
    ]


def test_desktop_alignment_and_fusion_routes_emit_graph_protocol_and_execute(tmp_path):
    from ecodata.desktop import pair_processing, recommendations, service

    # Build two small synthetic NetCDF files on disk with matching quantity in degC and K.
    lat = np.linspace(30.0, 31.0, 6)
    lon = np.linspace(110.0, 111.0, 6)
    times = pd.date_range("2024-01-01", periods=3, freq="D")

    ds_a = xr.Dataset(
        {
            "air_temperature": (
                ("time", "lat", "lon"),
                np.full((3, 6, 6), 10.0),
                dict(
                    units="degC",
                    physical_variable="air_temperature",
                    data_kind="continuous",
                    spatial_semantics="cell_mean",
                    temporal_semantics="instantaneous",
                ),
            )
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": "file_a"},
    )
    ds_b = xr.Dataset(
        {
            "air_temperature": (
                ("time", "lat", "lon"),
                np.full((3, 6, 6), 293.15),
                dict(
                    units="K",
                    physical_variable="air_temperature",
                    data_kind="continuous",
                    spatial_semantics="cell_mean",
                    temporal_semantics="instantaneous",
                ),
            )
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": "file_b"},
    )
    p_a = tmp_path / "a.nc"
    p_b = tmp_path / "b.nc"
    ds_a.to_netcdf(p_a, engine="scipy")
    ds_b.to_netcdf(p_b, engine="scipy")

    from ecodata.desktop.scan import inventory

    scan = {
        "path": str(tmp_path),
        "signature": tuple(inventory(tmp_path)),
        "rows": [
            {"name": "a.nc", "path": str(p_a), "ref": (p_a, None, None, None), "format": "NetCDF", "bytes": p_a.stat().st_size},
            {"name": "b.nc", "path": str(p_b), "ref": (p_b, None, None, None), "format": "NetCDF", "bytes": p_b.stat().st_size},
        ],
    }

    # Test budget_recommendation handles enriched shared_algorithm_catalogue cleanly.
    protocol_comps = recommendations.alignment_graph_components(api.platform_registry())
    assert {"units.harmonize", "bridge.reproject_crs", "spatial.bilinear", "fusion.primary_weighted_mean"}.issubset(protocol_comps)

    align_task = {
        "id": "P1:align_space",
        "operation": "align_space",
        "route": "pair_processing",
        "allowed_recipes": [{"id": "baseline", "steps": ["spatial.regrid.bilinear"]}],
        "context": {"fields": [{"id": "F1", "physical_family": "air_temperature"}, {"id": "F2", "physical_family": "air_temperature"}]},
        "graph_protocol": {
            "version": "registered_graph_v1",
            "mode": "alignment_graph",
            "source_count": 2,
            "variable": "air_temperature",
            "sources": [{"id": "source:0", "role": "prepared_input"}, {"id": "source:1", "role": "prepared_input"}],
            "resources": [],
            "components": protocol_comps,
        },
    }
    summary = {
        "stage": "recommendation",
        "tasks": [align_task],
        "shared_algorithm_catalogue": recommendations.shared_algorithm_catalogue(),
    }
    pv = service.preview(summary)
    assert pv.digest
    assert json.loads(pv.body.decode("utf8"))["model"]

    ds_reply = {
        "recommendations": [
            {
                "task": "P1:align_space",
                "recipe": "generated_graph",
                "reason": "Harmonize degC to K then average the aligned grids",
                "graph": {
                    "nodes": [
                        {"id": "to_k", "algorithm": "units.harmonize", "parents": ["source:0"], "parameters": {"target_unit": "K"}},
                        {
                            "id": "blend",
                            "algorithm": "fusion.primary_weighted_mean",
                            "parents": ["to_k", "source:1"],
                            "parameters": {"primary_index": 0, "primary_share": 0.75},
                        },
                    ],
                    "output": "blend",
                },
            }
        ]
    }
    validated = recommendations.validate(ds_reply, summary)
    assert validated[0]["id"] == "generated_graph"
    assert validated[0]["steps"] == ["units.harmonize", "fusion.primary_weighted_mean"]

    exec_task = {
        "action": "align_space",
        "quantity": "air_temperature",
        "unit": "K",
        "fields": [(0, "air_temperature"), (1, "air_temperature")],
        "recipes": [],
        "recommended_graphs": [
            {"id": validated[0]["id"], "graph": validated[0]["graph"], "scope": validated[0]["scope"]}
        ],
    }
    result = pair_processing.run(scan, "P1:align_space", exec_task, tmp_path / "run_out", None, None)
    assert len(result["files"]) == 1
    assert "method-1-product-1.nc" == result["files"][0][0]
    import io
    with xr.open_dataset(io.BytesIO(result["files"][0][1])) as out_ds:
        # 10 degC = 283.15 K; 0.75*283.15 + 0.25*293.15 = 285.65 K
        np.testing.assert_allclose(out_ds["air_temperature"].values, 285.65, rtol=1e-6)
