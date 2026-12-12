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


def test_registered_station_affine_binding_reports_count_and_wrong_port():
    import pytest

    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.port_contracts import KIND_RECTILINEAR, KIND_STATION_TABLE, PortState

    registry = platform_registry()
    algorithm = "fusion.station_grid_affine"
    binding = catalogue(registry)[algorithm]["parent_bindings"]
    assert binding == dict(minimum=2, maximum=2, port_order=["grid", "observations"], named_bindings=True)
    node = dict(id="fit", algorithm=algorithm, parameters={}, parents=["source:0", "source:1", "source:2"])
    graph = dict(nodes=[node], output="fit")
    with pytest.raises(ValueError, match=r"requires 2 input.*received 3"):
        validate(graph, registry, 3, for_recommendation=True)
    node["parents"] = {"grid": "source:1", "observations": "source:0"}
    states = [PortState(kind=KIND_RECTILINEAR), PortState(kind=KIND_STATION_TABLE)]
    with pytest.raises(ValueError, match=r"Port contract mismatch at fit.grid<-source:1"):
        validate(graph, registry, 2, source_states=states, strict_ports=True, for_recommendation=True)


def test_cross_library_bridges_and_unified_pipeline_dag():
    registry = api.platform_registry()
    pipeline = UnifiedAlgorithmPipeline(registry)

    base_c = _grid_bundle(np.full((6, 6), 20.0), unit="degC", crs="EPSG:4326", source_id="degc_field")
    other_k = _grid_bundle(np.full((6, 6), 298.15), unit="K", crs="EPSG:4326", source_id="k_field")
    ctx = AlgorithmContext(
        (base_c, other_k),
        "temperature",
        "continuous",
        parameters={"target_valid_range": [250.0, 320.0]},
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


def test_alignment_graph_passes_review_holdouts_and_release_gate(tmp_path):
    from ecodata.desktop import discovery, recommendations, release_gate
    from ecodata.desktop.scan import inventory

    lat = np.linspace(30.0, 31.0, 4)
    lon = np.linspace(110.0, 111.0, 4)
    times = pd.date_range("2024-01-01", periods=3, freq="D")
    ds_a = xr.Dataset(
        {
            "air_temperature": (
                ("time", "lat", "lon"),
                np.full((3, 4, 4), 285.0),
                dict(units="K", physical_variable="air_temperature", data_kind="continuous",
                     spatial_semantics="cell_mean", temporal_semantics="instantaneous"),
            )
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": "a"},
    )
    ds_b = xr.Dataset(
        {
            "air_temperature": (
                ("time", "lat", "lon"),
                np.full((3, 6, 6), 290.0),
                dict(units="K", physical_variable="air_temperature", data_kind="continuous",
                     spatial_semantics="cell_mean", temporal_semantics="instantaneous"),
            )
        },
        coords={"time": times, "lat": np.linspace(30.0, 31.0, 6), "lon": np.linspace(110.0, 111.0, 6)},
        attrs={"crs": "EPSG:4326", "source_id": "b"},
    )
    p_a, p_b = tmp_path / "a.nc", tmp_path / "b.nc"
    ds_a.to_netcdf(p_a, engine="scipy")
    ds_b.to_netcdf(p_b, engine="scipy")
    from ecodata.desktop.file_agent import FileTools

    tools = FileTools(tmp_path)
    tools.call("read_header", {"path": "a.nc"})
    tools.call("read_header", {"path": "b.nc"})
    scan = tools.scan()
    tools.close()

    approved, candidates = discovery.discover(scan, "data_only")
    checked, gated = discovery.check(
        scan,
        candidates,
        dict(decisions=[dict(candidate="C1", action="align_space", goal="grid_comparison", physical_quantity="air_temperature", reason="align")]),
        approved,
        sampled_workflow=True,
    ) if candidates else ([], {})
    # Build C1 directly when catalog_first=True returned empty candidates list
    if not candidates:
        from ecodata.desktop import catalog_decision
        originals, details = catalog_decision.local_fields(scan, approved)
        fids = [f["id"] for s in approved["sources"] for f in s["fields"] if not f.get("axis")]
        candidates, approved, _ = catalog_decision.materialize(
            scan, approved, originals, details, [(set(originals), dict(decisions=[dict(fields=fids[:2], action="align_space", goal="grid_comparison", physical_quantity="air_temperature", reason="align")], questions=[]))],
            ask_implicit=False,
        )
        checked, gated = discovery.check(
            scan, candidates,
            dict(decisions=[dict(candidate="C1", action="align_space", goal="grid_comparison", physical_quantity="air_temperature", reason="align")]),
            approved, sampled_workflow=True,
        )

    plan = recommendations.make_request(scan, approved, checked, gated, include_samples=False)
    align_task = next(t for t in plan["tasks"] if t["operation"] == "align_space")
    assert align_task.get("graph_protocol", {}).get("mode") == "alignment_graph"

    rows = recommendations.validate(
        {
            "recommendations": [
                {
                    "task": align_task["id"],
                    "recipe": "generated_graph",
                    "reason": "Cross-grid weighted average",
                    "graph": {
                        "nodes": [
                            {"id": "regrid", "algorithm": "spatial.regrid.bilinear", "parents": ["source:1"], "parameters": {}},
                            {"id": "fuse", "algorithm": "fusion.primary_weighted_mean", "parents": ["source:0", "regrid"], "parameters": {"primary_index": 0, "primary_share": 0.75}},
                        ],
                        "output": "fuse",
                    },
                }
            ]
        },
        plan,
    )
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    assert release_gate.allowed(rows[0]) is True
    assert release_gate.selectable(rows[0]) is True
    release_gate.require([rows[0]], allow_search=True)


def test_validate_graph_option_auto_repairs_bridges_and_recommend_plan_self_repairs(monkeypatch):
    from ecodata.desktop import recommendations, service

    comps = recommendations.alignment_graph_components(api.platform_registry())
    protocol = {
        "version": "registered_graph_v1",
        "mode": "alignment_graph",
        "source_count": 2,
        "variable": "air_temperature",
        "source_states": [
            PortState(kind=KIND_RECTILINEAR, dims=("lat", "lon"), unit="K", crs="EPSG:4326").model_dump(),
            PortState(kind=KIND_RECTILINEAR, dims=("lat", "lon"), unit="degC", crs="EPSG:4326").model_dump(),
        ],
        "resources": [],
        "components": comps,
    }
    # Missing units.harmonize between source:1 (degC) and fusion.primary_weighted_mean (expects matching unit K).
    option = recommendations.validate_graph_option(
        {
            "task": "C1:align_space",
            "recipe": "generated_graph",
            "graph": {
                "nodes": [
                    {
                        "id": "fuse",
                        "algorithm": "fusion.primary_weighted_mean",
                        "parents": ["source:0", "source:1"],
                        "parameters": {"primary_index": 0, "primary_share": 0.75},
                    }
                ],
                "output": "fuse",
            },
        },
        protocol,
    )
    assert option.get("auto_repaired") is True
    assert option["preview_planner"] == "APE"
    assert "units.harmonize" in option["steps"]

    # Test 1-turn DS repair loop when first reply omits a required parameter (`primary_share`).
    seen_payloads = []
    replies = iter(
        [
            {
                "recommendations": [
                    {
                        "task": "C1:align_space",
                        "recipe": "generated_graph",
                        "reason": "Forgot primary_share",
                        "graph": {
                            "nodes": [
                                {"id": "fuse", "algorithm": "fusion.primary_weighted_mean", "parents": ["source:0", "source:1"], "parameters": {"primary_index": 0}},
                            ],
                            "output": "fuse",
                        },
                    }
                ]
            },
            {
                "recommendations": [
                    {
                        "task": "C1:align_space",
                        "recipe": "generated_graph",
                        "reason": "Fixed with primary_share=0.75",
                        "graph": {
                            "nodes": [
                                {"id": "fuse", "algorithm": "fusion.primary_weighted_mean", "parents": ["source:0", "source:1"], "parameters": {"primary_index": 0, "primary_share": 0.75}},
                            ],
                            "output": "fuse",
                        },
                    }
                ]
            },
        ]
    )
    monkeypatch.setattr(service, "preview", lambda payload: type("P", (), {"summary": json.dumps(payload, default=str), "digest": "d1"})())
    monkeypatch.setattr(service, "send", lambda draft, digest, mock, **kw: seen_payloads.append(json.loads(draft.summary)) or next(replies))

    plan = {
        "stage": "recommendation",
        "tasks": [
            {
                "id": "C1:align_space",
                "operation": "align_space",
                "route": "pair_processing",
                "allowed_recipes": [{"id": "R1", "steps": ["spatial.regrid.bilinear"]}],
                "context": {"fields": [{"id": "D1.F1", "physical_family": "air_temperature"}, {"id": "D2.F1", "physical_family": "air_temperature"}]},
                "graph_protocol": protocol,
            }
        ],
        "shared_algorithm_catalogue": recommendations.shared_algorithm_catalogue(),
    }
    rows, receipt = recommendations.recommend_plan(plan, [], api_key="test-key")
    assert receipt["status"] == "COMPLETED"
    assert receipt.get("graph_repair_attempted") is True
    assert "repair_feedback" in seen_payloads[1]
    fuse_node = next(n for n in rows[0]["graph"]["nodes"] if n["algorithm"] == "fusion.primary_weighted_mean")
    assert fuse_node["parameters"]["primary_share"] == 0.75
    assert "units.harmonize" in rows[0]["steps"]


def test_mock_file_agent_and_single_source_end_to_end(tmp_path):
    from ecodata.desktop import file_agent, recommendations, release_gate, selected_processing, three_phase

    lat = np.linspace(30.0, 31.0, 5)
    lon = np.linspace(110.0, 111.0, 5)
    times = pd.date_range("2024-01-01", periods=3, freq="D")
    ds = xr.Dataset(
        {
            "air_temperature": (
                ("time", "lat", "lon"),
                np.full((3, 5, 5), 288.0),
                dict(units="K", physical_variable="air_temperature", data_kind="continuous",
                     spatial_semantics="cell_mean", temporal_semantics="instantaneous"),
            )
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": "single"},
    )
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    nc_path = in_dir / "single.nc"
    ds.to_netcdf(nc_path, engine="scipy")

    scan, _ = file_agent.scan_index(in_dir, model="data_only")
    summary = {
        "stage": "decision",
        "catalog_first": True,
        "target_model": {"id": "data_only", "name": "仅数据处理（融合/对齐，不生成模型工程）"},
        "sources": [],
        "candidates": [],
        "engineering_documents": [],
        "engineering_inventory": [],
    }
    reply, checked, gated, candidates, approved, full_scan = three_phase.run(
        scan, summary, {}, mock=True, key="", progress=lambda _: None, feedback=lambda _: None
    )
    assert reply["mode"] == "模拟；真实 API 未调用"
    assert not reply["failures"]
    assert any(c["status"] == "通过" for c in checked)

    plan = recommendations.make_request(full_scan, approved, checked, gated, include_samples=False)
    single_task = plan["tasks"][0]
    assert single_task.get("graph_protocol", {}).get("source_count") == 1

    rows = recommendations.validate(
        {
            "recommendations": [
                {
                    "task": single_task["id"],
                    "recipe": "generated_graph",
                    "reason": "Single source unit conversion K -> degC",
                    "graph": {
                        "nodes": [
                            {"id": "to_c", "algorithm": "units.harmonize", "parents": ["source:0"], "parameters": {"target_unit": "degC"}},
                        ],
                        "output": "to_c",
                    },
                }
            ]
        },
        plan,
    )
    recommendations.review_holdouts(full_scan, approved, plan, rows, gated)
    assert release_gate.selectable(rows[0]) is True
    exec_task = dict(
        gated[(single_task["candidate"], single_task["operation"])],
        recipes=[],
        recommended_graphs=[{"id": rows[0]["id"], "graph": rows[0]["graph"], "scope": rows[0]["scope"]}],
    )
    out = selected_processing.run(full_scan, [(rows[0]["task"], exec_task)], tmp_path / "single_out", mock=True)
    assert out["processing_completed"] is True
    assert len(out["files"]) == 1


def test_independent_alignment_executes_recommended_graphs(monkeypatch, tmp_path):
    from ecodata.desktop import independent_alignment

    lat = np.linspace(20.0, 21.0, 5)
    lon = np.linspace(110.0, 111.0, 5)
    t0 = pd.Timestamp("2025-01-01")
    times = pd.date_range(t0, periods=2, freq="D")
    bnds = np.column_stack([times.to_numpy(), (times + pd.Timedelta(days=1)).to_numpy()])
    def make_ds(val, sid):
        ds = xr.Dataset(
            {
                "precipitation": (
                    ("time", "lat", "lon"),
                    np.full((2, 5, 5), val),
                    dict(units="mm", physical_variable="precipitation", data_kind="continuous",
                         spatial_semantics="cell_mean", temporal_semantics="accumulation"),
                ),
                "time_bounds": (("time", "bounds"), bnds),
            },
            coords={"time": times, "lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326", "source_id": sid},
        )
        ds.time.attrs["bounds"] = "time_bounds"
        return ds

    ds0, ds1 = make_ds(4.0, "s0"), make_ds(8.0, "s1")
    target = xr.Dataset(coords={"lat": lat, "lon": lon}, attrs={"crs": "EPSG:4326"})
    monkeypatch.setattr(independent_alignment, "assert_current", lambda _: None)
    monkeypatch.setattr(
        independent_alignment,
        "prepare",
        lambda *args: (
            [{"product": "p0", "dataset": ds0}, {"product": "p1", "dataset": ds1}],
            [],
            [ds0, ds1],
            [ds0, ds1],
            target,
            {"method": "conservative"},
            0,
            times.to_numpy(),
            times.to_numpy(),
        ),
    )
    task = {
        "route": "independent_alignment",
        "recommended_graphs": [
            {
                "id": "g1",
                "graph": {
                    "nodes": [
                        {
                            "id": "blend",
                            "algorithm": "fusion.primary_weighted_mean",
                            "parents": ["source:0", "source:1"],
                            "parameters": {"primary_index": 0, "primary_share": 0.75},
                        }
                    ],
                    "output": "blend",
                },
            }
        ],
    }
    res = independent_alignment.run({"rows": [{"format": "NetCDF"}, {"format": "NetCDF"}]}, [("C1:align_space", task)], tmp_path)
    assert res["original_report"][0]["gap_filling"]["graph_execution"] is True
    assert len(res["files"]) == 1
    import io
    with xr.open_dataset(io.BytesIO(res["files"][0][1])) as out_ds:
        # 0.75 * 4.0 + 0.25 * 8.0 = 5.0 mm
        np.testing.assert_allclose(out_ds["precipitation"].values, 5.0, rtol=1e-6)
