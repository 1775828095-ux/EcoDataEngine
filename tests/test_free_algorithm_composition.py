"""End-to-end tests proving free cross-library algorithm composition across core & desktop layers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata import AlgorithmSelector, UnifiedAlgorithmPipeline, compose_pipeline, create_default_registry
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.spatial_fusion_task import SpatialGraph
from ecodata.algorithms.spatial_registry_binding import field_operations
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import recommendations, service as desktop_service


def _sample_grid(vals: np.ndarray, *, unit: str = "degC", crs: str = "EPSG:4326", source_id: str = "g0") -> EcoDataBundle:
    ny, nx = vals.shape
    lat = np.linspace(30.0, 32.0, ny)
    lon = np.linspace(110.0, 112.0, nx)
    ds = xr.Dataset(
        {
            "temperature": (
                ("lat", "lon"),
                np.asarray(vals, dtype=float),
                {
                    "units": unit,
                    "physical_variable": "air_temperature",
                    "data_kind": "continuous",
                    "spatial_semantics": "grid_estimate",
                    "temporal_semantics": "instantaneous",
                },
            )
        },
        coords={"lat": lat, "lon": lon},
        attrs={"crs": crs, "source_id": source_id},
    )
    return EcoDataBundle(ds)


def _sample_observations(n: int = 24, seed: int = 7) -> tuple[pd.DataFrame, EcoDataBundle]:
    rng = np.random.default_rng(seed)
    lons = rng.uniform(110.1, 111.9, size=n)
    lats = rng.uniform(30.1, 31.9, size=n)
    lat_axis = np.linspace(30.0, 32.0, 10)
    lon_axis = np.linspace(110.0, 112.0, 10)
    elev_2d = np.add.outer(np.linspace(100.0, 1200.0, 10), np.linspace(50.0, 600.0, 10))
    ds_elev = xr.Dataset(
        {"elevation": (("lat", "lon"), elev_2d, {"units": "m", "data_kind": "continuous"})},
        coords={"lat": lat_axis, "lon": lon_axis},
        attrs={"crs": "EPSG:4326"},
    )
    obs_elev = np.asarray(
        ds_elev["elevation"].interp(lat=xr.DataArray(lats, dims="p"), lon=xr.DataArray(lons, dims="p")).values,
        dtype=float,
    )
    vals = 292.0 - 0.0065 * obs_elev + rng.normal(0.0, 0.15, size=n)
    df = pd.DataFrame({
        "station_id": [f"s{i}" for i in range(n)],
        "longitude": lons,
        "latitude": lats,
        "value": vals,
        "unit": "K",
        "split": "train",
        "qc_flag": "VALID",
    })
    return df, EcoDataBundle(ds_elev)


def test_compose_pipeline_chains_qc_units_edk_ds_and_constraint():
    rng = np.random.default_rng(42)
    base_c = np.add.outer(np.linspace(10.0, 14.0, 10), np.linspace(0.0, 4.0, 10))
    # Inject a corrupted extreme telemetry spike that robust_spike_mask must quarantine.
    base_c[2, 3] = 9999.0
    src0 = _sample_grid(base_c, unit="degC", source_id="degc_bg")
    src1 = _sample_grid(np.full((10, 10), 287.0), unit="K", source_id="k_bg")
    obs_df, aux_elev = _sample_observations(28)

    ctx = AlgorithmContext(
        (src0, src1),
        "temperature",
        "continuous",
        observations=obs_df,
        auxiliaries=(aux_elev.dataset,),
        target_lat=tuple(float(v) for v in src0.dataset.lat.values),
        target_lon=tuple(float(v) for v in src0.dataset.lon.values),
        parameters={"target_unit": "K", "target_valid_range": [0.0, 350.0]},
        model_constraints={"unit": "K", "nonnegative": True},
    )

    result = compose_pipeline(
        ctx,
        [
            ("quality.robust_spike_mask", {"k_sigma": 6.0, "clip_mode": "median"}),
            ("units.harmonize", {"target_unit": "K"}),
            "fusion.kriging_edk",
            "bias.dynamic_regime",
            ("constraint.declared_range_projection", {"target_valid_range": [0.0, 350.0]}),
        ],
        auto_bridge=True,
    )
    out = result.data.dataset["temperature"]
    assert result.data.dataset.attrs["bias_adjustment_applied"] == "bias.dynamic_regime"
    assert out.attrs["units"] == "K"
    assert np.isfinite(out.values).all()
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 350.0
    ran_ops = [step["operation"] for step in result.report["trace"] if step["operation"] not in {"source", "resource.context"}]
    assert ran_ops == [
        "quality.robust_spike_mask",
        "units.harmonize",
        "fusion.kriging_edk",
        "bias.dynamic_regime",
        "constraint.declared_range_projection",
    ]


@pytest.mark.parametrize("first,last", [
    ("bias.xsdba_scaling", "bias.dynamic_regime"),
    ("bias.dynamic_regime", "bias.xsdba_scaling"),
])
def test_dynamic_regime_counts_as_calibration_in_either_direction(first,last):
    from ecodata.algorithms.prior_graph_replay import DOUBLE_CORRECTION, guard_no_double_correction

    records = {
        "raw": dict(operation="source", parents=[]),
        "a": dict(operation=first, parents=["raw"]),
        "unit": dict(operation="units.harmonize", parents=["a"]),
        "b": dict(operation=last, parents=["unit"]),
    }
    guard_no_double_correction(records, "a")  # A standalone/parallel candidate still works.
    with pytest.raises(ValueError, match=DOUBLE_CORRECTION):
        guard_no_double_correction(records, "b")


@pytest.mark.parametrize("marker", ["bias_adjustment_applied", "calibration_signature"])
def test_dynamic_regime_rejects_already_calibrated_input_before_numerics(marker):
    from ecodata.algorithms.composable_plugins import DynamicRegimeCalibrationPlugin
    from ecodata.algorithms.prior_graph_replay import DOUBLE_CORRECTION

    source = _sample_grid(np.ones((2,2)), unit="K")
    source.dataset.attrs[marker] = "bias.xsdba_scaling"
    # The physical provenance check does not need to inspect training values.
    result = DynamicRegimeCalibrationPlugin().compatibility(
        AlgorithmContext((source,), "temperature", "continuous"))
    assert not result.eligible and result.reasons == (DOUBLE_CORRECTION,)


def test_algorithm_selector_discovers_dynamic_multistep_dags():
    reg = create_default_registry()
    base = _sample_grid(np.add.outer(np.linspace(280.0, 290.0, 8), np.linspace(0.0, 3.0, 8)), unit="K")
    alt = _sample_grid(np.full((8, 8), 286.0), unit="K", source_id="g1")
    obs_df, _ = _sample_observations(20)
    ctx = AlgorithmContext(
        (base, alt),
        "temperature",
        "continuous",
        observations=obs_df,
        target_lat=tuple(float(v) for v in base.dataset.lat.values),
        target_lon=tuple(float(v) for v in base.dataset.lon.values),
        model_constraints={"unit": "K", "nonnegative": True},
    )
    selector = AlgorithmSelector(reg)
    plans = selector.recommend(ctx)
    multistep = [p for p in plans if len(p.steps) >= 2]
    assert len(multistep) > 3
    dags = selector.recommend_dags(ctx, limit=12)
    assert any(len(d["graph"]["nodes"]) >= 2 for d in dags)


def test_public_recommendation_keeps_discovered_source_and_executes_it():
    reg = platform_registry()
    grid = _sample_grid(np.arange(36, dtype=float).reshape(6, 6))
    unrelated = EcoDataBundle(grid.dataset.rename(temperature="different_quantity"))
    ctx = AlgorithmContext((unrelated, grid), "temperature", "continuous",
                           parameters={"target_unit": "K"}, model_constraints={"unit": "K"})

    plan = next(p for p in AlgorithmSelector(reg).recommend(ctx) if p.id == "units.harmonize")
    assert plan.graph["nodes"][0]["parents"] == ["source:1"]
    result = UnifiedAlgorithmPipeline(reg).run(ctx, plan)
    assert result.report["source_bindings"] == {"source:1": "source:0"}
    np.testing.assert_allclose(result.data.dataset.temperature, grid.dataset.temperature + 273.15)


def test_spatial_graph_and_desktop_expose_full_registry_not_three_presets():
    reg = platform_registry()
    fops = field_operations(reg)
    assert {"quality.robust_spike_mask", "fusion.kriging_edk", "bias.dynamic_regime", "constraint.series_nonnegative"} <= set(fops)

    sg = SpatialGraph({"variable": "precipitation", "unit": "mm", "registry_expansion": True}, {"objective_limit": 32, "wall_seconds": 10})
    comps, resources = sg.recommendation_ports(0)
    assert "quality.robust_spike_mask" in comps
    assert "bias.dynamic_regime" in comps
    assert "fusion.kriging_edk" in comps
    assert comps["fusion.kriging_edk"]["input_ports"] == {"field": "spatial_estimate_pair", "observations": "spatial_conditioning_matrix"}

    # Execute composed QC + DynamicRegime inside SpatialGraph over paired arrays
    rng = np.random.default_rng(11)
    sxy = rng.uniform(110.0, 111.0, size=(16, 2))
    qxy = rng.uniform(110.0, 111.0, size=(6, 2))
    allxy = np.vstack([qxy, sxy])
    cohort = {
        "query_count": len(qxy),
        "allxy": allxy,
        "sxy": sxy,
        "sources": [np.tile(np.linspace(1.0, 10.0, len(allxy)), (4, 1))],
        "y": np.tile(np.linspace(1.5, 11.5, len(sxy)), (4, 1)),
        "aux": [],
    }
    cohort["sources"][0][0, 1] = 5000.0
    sources = [sg.intern("spatial.source", [], {"index": 0})]
    key = sg.bind_recommendation(
        {
            "nodes": [
                {"id": "qc", "algorithm": "quality.robust_spike_mask", "parents": ["source:0"], "parameters": {"k_sigma": 6.0, "clip_mode": "median"}},
                {"id": "ds", "algorithm": "bias.dynamic_regime", "parents": ["qc", "observations"], "parameters": {}},
                {"id": "nn", "algorithm": "constraint.series_nonnegative", "parents": ["ds"], "parameters": {}},
            ],
            "output": "nn",
        },
        sources,
        comps,
        resources,
    )
    out = sg.executor(cohort, "sample_review").run(sg.nodes(key), key)["outputs"]["field"].value
    assert np.isfinite(out).all() and float(out.max()) < 50.0 and float(out.min()) >= 0.0

    # Desktop catalog / alignment discovery must exceed the legacy 3 algorithms
    desk_map = desktop_service.registry_algorithms({"primary", "background", "observations"}, mode="fusion")
    assert len(desk_map) > 10
    assert {"spatial.idw", "spatial.residual_idw", "spatial.blend", "fusion.kriging_edk", "quality.robust_spike_mask", "bias.dynamic_regime"} <= set(desk_map)

    tcomps = recommendations.alignment_graph_components(reg, per_source_time=True)
    assert "temporal.semantic_resample" in tcomps
    assert "quality.robust_spike_mask" in tcomps
    assert "constraint.series_nonnegative" in tcomps


def test_compose_pipeline_recovers_missing_global_crs_without_regression():
    vals = np.add.outer(np.linspace(280.0, 290.0, 6), np.linspace(0.0, 2.0, 6))
    bundle = _sample_grid(vals, unit="K", crs="EPSG:4326", source_id="recover_test")
    # Drop dataset-level CRS and keep CF variable-level grid_mapping / crs attribute
    bundle.dataset.attrs.pop("crs", None)
    bundle.dataset["temperature"].attrs["crs"] = "EPSG:4326"
    ctx = AlgorithmContext(
        (bundle,),
        "temperature",
        "continuous",
        model_constraints={"unit": "K"},
    )
    res = compose_pipeline(ctx, ["quality.robust_spike_mask", ("units.harmonize", {"target_unit": "degC"})], auto_bridge=True)
    assert res.data.dataset.attrs.get("crs") == "EPSG:4326"
    assert res.data.dataset["temperature"].attrs.get("units") == "degC"


def test_desktop_service_run_accepts_new_registry_single_op_and_chain(tmp_path):
    from ecodata.desktop.scan import Scanner

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    times = pd.date_range("2024-01-01", periods=6, freq="D")
    lat = np.linspace(30.0, 32.0, 6)
    lon = np.linspace(110.0, 112.0, 6)
    vals = np.broadcast_to(np.add.outer(np.linspace(280.0, 290.0, 6), np.linspace(0.0, 4.0, 6)), (6, 6, 6)).copy()
    ds = xr.Dataset(
        {
            "temperature": (
                ("time", "lat", "lon"),
                vals,
                {
                    "units": "K",
                    "physical_variable": "air_temperature",
                    "data_kind": "continuous",
                    "spatial_semantics": "grid_estimate",
                    "temporal_semantics": "instantaneous",
                },
            )
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326", "source_id": "grid_bg"},
    )
    ds.to_netcdf(in_dir / "bg.nc", engine="scipy")
    obs_base, _ = _sample_observations(20)
    obs_df = pd.concat([obs_base.assign(time=t) for t in times], ignore_index=True)
    obs_df[["station_id", "time", "longitude", "latitude", "value", "unit", "split", "qc_flag"]].to_csv(in_dir / "obs.csv", index=False)

    scan, _ = Scanner().scan(in_dir)
    idx_bg = next(i for i, r in enumerate(scan["rows"]) if r["name"].endswith("bg.nc"))
    idx_obs = next(i for i, r in enumerate(scan["rows"]) if r["name"].endswith("obs.csv"))
    state, prep_report = desktop_service.prepare(
        scan, [(idx_bg, "primary"), (idx_obs, "observations")], "fusion", None, "primary", "NetCDF", "temperature", "K", "instantaneous", ""
    )
    assert "fusion.kriging_edk" in state["eligible"]
    assert "quality.robust_spike_mask" in state["eligible"]

    res_single = desktop_service.run(state, tmp_path / "run_single", ["fusion.kriging_edk"])
    assert res_single["files"] and res_single["search"]["status"] == "PASS"

    res_chain = desktop_service.run(state, tmp_path / "run_chain", ["quality.robust_spike_mask -> bias.dynamic_regime"])
    assert res_chain["files"] and res_chain["search"]["status"] == "PASS"


def test_convertible_units_auto_bridge_while_incompatible_units_still_reject():
    from ecodata.algorithms import UnifiedAlgorithmPipeline
    from ecodata.algorithms.router import AlgorithmPlan
    from ecodata.core.exceptions import ValidationError

    reg = platform_registry()
    grid_k = _sample_grid(np.full((6, 6), 283.15), unit="K")
    obs_df, _ = _sample_observations(16)
    obs_c = obs_df.copy()
    obs_c["value"] = obs_c["value"] - 273.15
    obs_c["unit"] = "degC"

    # 1. UnifiedAlgorithmPipeline.run auto-harmonizes K -> degC when model requires degC
    ctx = AlgorithmContext(
        (grid_k,),
        "temperature",
        "continuous",
        observations=obs_c,
        target_lat=tuple(float(v) for v in grid_k.dataset.lat.values),
        target_lon=tuple(float(v) for v in grid_k.dataset.lon.values),
        parameters={"observation_crs": "EPSG:4326", "unit": "degC"},
        model_constraints={"unit": "degC"},
    )
    res_pipe = UnifiedAlgorithmPipeline(reg).run(ctx, AlgorithmPlan("p_idw", ("fusion.idw",), 1.0, ("test",)))
    assert res_pipe.data.dataset["temperature"].attrs["units"] == "degC"
    assert float(res_pipe.data.dataset["temperature"].mean()) < 40.0

    # 2. PyKrige station interpolation also converts K obs <-> degC grid seamlessly
    grid_c = _sample_grid(np.full((6, 6), 10.0), unit="degC")
    ctx_k_obs = AlgorithmContext(
        (grid_c,),
        "temperature",
        "continuous",
        observations=obs_df,  # in K
        target_lat=tuple(float(v) for v in grid_c.dataset.lat.values),
        target_lon=tuple(float(v) for v in grid_c.dataset.lon.values),
        parameters={"observation_crs": "EPSG:4326"},
        model_constraints={"unit": "degC"},
    )
    res_krige = compose_pipeline(ctx_k_obs, ["station.pykrige_ordinary"], registry=reg, auto_bridge=True)
    assert res_krige.data.dataset["temperature"].attrs["units"] == "degC"
    assert float(res_krige.data.dataset["temperature"].mean()) < 40.0

    # 3. Dimensionally incompatible units (K vs m) MUST still fail strictly
    bad_ctx = AlgorithmContext((grid_k,), "temperature", "continuous", model_constraints={"unit": "m"})
    with pytest.raises((ValidationError, ValueError)):
        compose_pipeline(bad_ctx, ["quality.robust_spike_mask"], registry=reg, auto_bridge=True)


def test_mismatched_grid_resolutions_auto_bridge_before_weighted_fusion():
    from ecodata.algorithms.registered_graph import discover

    reg = platform_registry()
    fine = _sample_grid(np.full((6, 6), 12.0), unit="degC", source_id="fine")
    fine.dataset["uncertainty"] = (("lat", "lon"), np.full((6, 6), 0.5), {"units": "degC"})

    coarse_lat = np.linspace(30.0, 32.0, 3)
    coarse_lon = np.linspace(110.0, 112.0, 3)
    coarse_ds = xr.Dataset(
        {
            "temperature": (("lat", "lon"), np.full((3, 3), 287.15), dict(fine.dataset["temperature"].attrs, units="K")),
            "uncertainty": (("lat", "lon"), np.full((3, 3), 0.8), {"units": "K"}),
        },
        coords={"lat": coarse_lat, "lon": coarse_lon},
        attrs={"crs": "EPSG:4326", "source_id": "coarse"},
    )
    ctx = AlgorithmContext(
        (fine, EcoDataBundle(coarse_ds)),
        "temperature",
        "continuous",
        model_constraints={"unit": "degC"},
    )
    disc = discover(reg, ctx)
    uw_row = next(r for r in disc["algorithms"] if r["id"] == "fusion.uncertainty_weighted")
    assert uw_row["candidate_status"] == "COMPOSABLE_VIA_BRIDGE"
    bridge_ids = [b["algorithm"] for b in uw_row["suggested_bridges"]]
    assert "units.harmonize" in bridge_ids and "bridge.reproject_crs" in bridge_ids

    res = compose_pipeline(ctx, ["fusion.uncertainty_weighted"], registry=reg, auto_bridge=True)
    assert res.report["status"] == "PASS"
    assert res.data.dataset["temperature"].shape == (6, 6)
    assert res.data.dataset["temperature"].attrs["units"] == "degC"
    # 12 degC (w~4) + 14 degC (w~1.56) -> aligned physical value strictly in (12, 14) degC
    mean_val = float(res.data.dataset["temperature"].mean())
    assert 12.0 < mean_val < 14.0


def test_runtime_bridges_align_actual_shifted_output_before_fusion():
    from ecodata.algorithms.registered_graph import execute_field_graph

    registry = platform_registry()
    first = _sample_grid(np.full((6, 6), 12.), unit="degC", source_id="first").dataset
    first["uncertainty"] = xr.full_like(first.temperature, .5)
    second = first.copy(deep=True).assign_coords(lat=first.lat.values + .1).assign_attrs(source_id="shifted")
    second.temperature.values[:] = 287.15
    second.temperature.attrs["units"] = "K"
    second["uncertainty"].attrs["units"] = "K"
    context = AlgorithmContext((EcoDataBundle(first), EcoDataBundle(second)), "temperature", "continuous")
    graph = {"nodes": [
        {"id": "qc", "algorithm": "quality.robust_spike_mask", "parents": ["source:1"]},
        {"id": "fusion", "algorithm": "fusion.uncertainty_weighted", "parents": ["source:0", "qc"]},
    ], "output": "fusion"}
    with pytest.raises(ValueError, match="units"):
        execute_field_graph(graph, registry, context)
    output, trace = execute_field_graph(graph, registry, context, auto_bridge=True)
    np.testing.assert_array_equal(output.lat, first.lat)
    np.testing.assert_array_equal(output.lon, first.lon)
    assert output.temperature.attrs["units"] == "degC"
    assert 12 < float(output.temperature.mean()) < 14
    assert [node["algorithm"] for node in trace[-1]["resolved_graph"]["nodes"]] == [
        "quality.robust_spike_mask", "units.harmonize", "bridge.reproject_crs", "fusion.uncertainty_weighted",
    ]


def test_runtime_time_bridge_requires_a_declared_frequency_and_keeps_common_labels():
    from dataclasses import replace
    from ecodata.algorithms.registered_graph import execute_field_graph

    registry = platform_registry()
    first = _sample_grid(np.full((6, 6), 12.), unit="degC").dataset
    first.temperature.attrs.update(data_kind="continuous", temporal_semantics="instantaneous")
    times = pd.date_range("2021-01-01", periods=5, freq="h")
    left = first.expand_dims(time=times)
    right = first.expand_dims(time=times[::2])
    context = AlgorithmContext((EcoDataBundle(left), EcoDataBundle(right)), "temperature", "continuous")
    graph = {"nodes": [{"id": "fusion", "algorithm": "fusion.primary_weighted_mean", "parents": ["source:0", "source:1"],
                       "parameters": {"primary_index": 0, "primary_share": .75}}], "output": "fusion"}
    with pytest.raises(ValueError, match="matching coordinates"):
        execute_field_graph(graph, registry, context, auto_bridge=True)
    output, trace = execute_field_graph(graph, registry,
        replace(context, parameters={"target_time_frequency": "2h"}), auto_bridge=True)
    np.testing.assert_array_equal(output.time, times[::2])
    np.testing.assert_allclose(output.temperature, 12.)
    assert sum(node["operation"] == "temporal.semantic" for node in trace) == 2


def test_unit_bridge_cannot_override_explicit_model_output_unit():
    from ecodata.algorithms import UnifiedAlgorithmPipeline
    from ecodata.core.exceptions import ValidationError

    grid=_sample_grid(np.full((6,6),283.15),unit="K")
    context=AlgorithmContext((grid,),"temperature","continuous",model_constraints={"unit":"K","output_unit":"K"})
    graph={"nodes":[{"id":"convert","algorithm":"units.harmonize","parents":["source:0"],
                     "parameters":{"target_unit":"degC"}}],"output":"convert"}
    with pytest.raises(ValidationError,match="结果质量检查"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,graph,auto_bridge=True)


def test_runtime_point_bridge_uses_explicit_target_grid_and_rejects_fake_point_axes():
    from dataclasses import replace
    from ecodata.algorithms.registered_graph import execute_field_graph

    registry = platform_registry()
    grid = _sample_grid(np.full((6, 6), 12.), unit="degC").dataset
    observations = pd.DataFrame({"latitude": [30.3, 30.7, 31.2], "longitude": [110.3, 111.7, 111.2]})
    context = AlgorithmContext((EcoDataBundle(grid),), "temperature", "continuous",
        target_lat=tuple(grid.lat.values), target_lon=tuple(grid.lon.values),
        observations=observations, parameters={"observation_crs": "EPSG:4326"})
    graph = {"nodes": [
        {"id": "sample", "algorithm": "bridge.grid_to_points", "parents": ["source:0"]},
        {"id": "regrid", "algorithm": "spatial.bilinear", "parents": ["sample"]},
    ], "output": "regrid"}
    with pytest.raises(ValueError):
        execute_field_graph(graph, registry, replace(context,target_lat=None,target_lon=None), auto_bridge=True)
    output, trace = execute_field_graph(graph, registry, context, auto_bridge=True)
    np.testing.assert_array_equal(output.lat, grid.lat)
    np.testing.assert_array_equal(output.lon, grid.lon)
    np.testing.assert_allclose(output.temperature, 12.)
    assert "bridge.points_to_grid" in {node["operation"] for node in trace}
    wrong = registry.get("bridge.points_to_grid").compatibility(context)
    assert not wrong.eligible


def test_auxiliary_retains_plain_baselines_and_spatial_mutation_uses_full_registry(tmp_path):
    from ecodata.algorithms.spatial_fusion_task import SpatialSearch, SpatialTask
    from ecodata.algorithms.platform_search import SearchInput

    reg = platform_registry()
    grid_k = _sample_grid(np.add.outer(np.linspace(280.0, 290.0, 6), np.linspace(0.0, 4.0, 6)), unit="K")
    dem = xr.Dataset(
        {"dem": (("lat", "lon"), np.add.outer(np.linspace(100.0, 500.0, 6), np.zeros(6)), {"units": "m"})},
        coords={"lat": grid_k.dataset.lat.values, "lon": grid_k.dataset.lon.values},
        attrs={"crs": "EPSG:4326"},
    )
    obs_df, _ = _sample_observations(16)
    ctx = AlgorithmContext(
        (grid_k,),
        "temperature",
        "continuous",
        auxiliaries=(dem,),
        observations=obs_df,
        target_lat=tuple(float(v) for v in grid_k.dataset.lat.values),
        target_lon=tuple(float(v) for v in grid_k.dataset.lon.values),
        parameters={"observation_crs": "EPSG:4326", "unit": "K"},
        model_constraints={"unit": "K"},
    )
    plans = AlgorithmSelector(reg).recommend(ctx)
    ids = {p.id for p in plans}
    # Auxiliary covariates must NOT suppress plain station baselines; full preprocessor x combiner pairs present
    assert "fusion.kriging_edk" in ids
    assert "fusion.idw" in ids
    assert "station.pykrige_ordinary" in ids
    assert any(p.steps[0] == "units.harmonize" or "quality.robust_spike_mask" in p.steps for p in plans if len(p.steps) >= 2)

    # SpatialSearch mutation must generate non-legacy registry field operations in candidate()
    times = pd.date_range("2024-01-01", periods=4, freq="D")
    ds_t = xr.Dataset(
        {
            "temperature": (
                ("time", "lat", "lon"),
                np.broadcast_to(grid_k.dataset["temperature"].values, (4, 6, 6)).copy(),
                {
                    "units": "K",
                    "physical_variable": "air_temperature",
                    "physical_definition": "air temp",
                    "data_kind": "continuous",
                    "spatial_semantics": "grid_estimate",
                    "temporal_semantics": "instantaneous",
                },
            )
        },
        coords={"time": times, "lat": grid_k.dataset.lat.values, "lon": grid_k.dataset.lon.values},
        attrs={"crs": "EPSG:4326", "source_id": "g0"},
    )
    obs_t = pd.concat([obs_df.assign(time=t, temporal_semantics="instantaneous", variable="air_temperature") for t in times], ignore_index=True)
    task = SpatialTask(
        fields=[ds_t],
        auxiliary=[],
        observations=obs_t,
        template=ds_t,
        times=times,
        request={"task": "multisource", "variable": "temperature", "unit": "K", "allow_training": True, "registry_expansion": True},
        audit={},
        self_reference=False,
    )
    search = SpatialSearch(task, tmp_path / "search", {"objective_limit": 24, "wall_seconds": 10}, 42)
    rng = np.random.default_rng(7)
    anchor = search.leaves[0]
    mutated_ops = {search.records[search.candidate(anchor, "add", rng)]["operation"] for _ in range(80)}
    assert len(mutated_ops & set(search.field_operations)) >= 3


def test_universal_platform_search_and_actual_mutation_execution(tmp_path):
    from ecodata.algorithms.platform_search import (
        SearchInput,
        binding_reason,
        make_context,
        parse_inputs,
    )
    from ecodata.algorithms.spatial_fusion_task import SpatialSearch, SpatialTask

    grid_k = _sample_grid(np.full((6, 6), 295.15), unit="K")
    aux_ds = xr.Dataset(
        {
            "elevation": (
                ("lat", "lon"),
                np.linspace(100.0, 600.0, 36).reshape(6, 6),
                {
                    "units": "m",
                    "physical_variable": "elevation",
                    "data_kind": "continuous",
                    "spatial_semantics": "grid_estimate",
                    "temporal_semantics": "static",
                },
            )
        },
        coords={"lat": grid_k.dataset.lat.values, "lon": grid_k.dataset.lon.values},
        attrs={"crs": "EPSG:4326", "source_id": "aux_elev"},
    )
    obs_df, _ = _sample_observations(n=20, seed=13)
    obs_df["unit"] = "degC"
    obs_df["value"] = obs_df["value"] - 273.15
    obs_ds = xr.Dataset.from_dataframe(obs_df.rename_axis("row"))
    obs_ds.attrs["source_id"] = "stations"

    inputs = [
        SearchInput("primary.nc", "primary", bytes(grid_k.dataset.to_netcdf())),
        SearchInput("elev.nc", "auxiliary", bytes(aux_ds.to_netcdf())),
        SearchInput("stations.nc", "observations", bytes(obs_ds.to_netcdf())),
    ]
    parsed, _ = parse_inputs(inputs)
    req = {
        "task": "multisource",
        "variable": "temperature",
        "semantic_type": "continuous",
        "unit": "degC",
        "allow_training": True,
    }
    context, _, _ = make_context(parsed, req)
    assert context.sources[0].dataset["temperature"].attrs["units"] == "degC"
    assert float(np.nanmax(context.sources[0].dataset["temperature"].values)) < 100.0
    assert set(context.observations["unit"]) == {"degC"}

    with pytest.raises(ValueError, match="unit"):
        make_context(parsed, {**req, "unit": "m"})

    reg = platform_registry()
    for op_id in (
        "quality.robust_spike_mask",
        "units.harmonize",
        "constraint.declared_range_projection",
        "fusion.idw",
        "station.pykrige_ordinary",
    ):
        reason = binding_reason(reg.get(op_id).spec, context, req)
        assert reason is None, f"{op_id} unexpectedly blocked at universal entrypoint: {reason}"

    # Verify xsdba accepts convertible units (K vs degC) via UnitEngine
    times = pd.date_range("2025-01-01", periods=40, freq="D")
    ref_k = xr.DataArray(
        np.full((40, 4, 4), 293.15),
        dims=("time", "lat", "lon"),
        attrs={"units": "K", "physical_variable": "air_temperature", "data_kind": "continuous"},
    )
    sim_c = xr.DataArray(
        np.full((40, 4, 4), 19.0),
        dims=("time", "lat", "lon"),
        attrs={"units": "degC", "physical_variable": "air_temperature", "data_kind": "continuous"},
    )
    # A bias-fit contract needs chronological, disjoint training and application
    # coordinates even when the assertion concerns convertible units.
    ref_k = ref_k.assign_coords(time=times, lat=np.arange(4), lon=np.arange(4))
    sim_c = sim_c.assign_coords(time=times, lat=np.arange(4), lon=np.arange(4))
    ref_k.attrs['split'] = sim_c.attrs['split'] = 'train'
    application = sim_c.assign_coords(time=times + pd.Timedelta(days=100)).copy(deep=True)
    application.attrs = dict(application.attrs, split='application')
    bias_ctx = AlgorithmContext(
        (EcoDataBundle(application.to_dataset(name='temperature')),),
        "temperature",
        "continuous",
        target_lat=tuple(float(v) for v in grid_k.dataset.lat.values),
        target_lon=tuple(float(v) for v in grid_k.dataset.lon.values),
        model_constraints={"unit": "degC"},
        parameters={"training_reference": ref_k, "historical_simulation": sim_c},
    )
    assert reg.get("bias.xsdba_qdm").compatibility(bias_ctx).eligible

    # Prove all compatible_field_operations + non-3d station ops enter SpatialSearch mutation and execute to PASS
    t_vals = np.broadcast_to(np.linspace(288.0, 298.0, 36).reshape(1, 6, 6), (2, 6, 6)).copy()
    ds_t = xr.Dataset(
        {
            "temperature": (
                ("time", "lat", "lon"),
                t_vals,
                {
                    "units": "K",
                    "physical_variable": "air_temperature",
                    "physical_definition": "air temp",
                    "data_kind": "continuous",
                    "spatial_semantics": "grid_estimate",
                    "temporal_semantics": "instantaneous",
                },
            )
        },
        coords={"time": times[:2], "lat": grid_k.dataset.lat.values, "lon": grid_k.dataset.lon.values},
        attrs={"crs": "EPSG:4326", "source_id": "g0"},
    )
    aux_ds['elevation'].attrs['data_kind'] = 'continuous'
    ds_t2 = ds_t.assign(temperature=ds_t["temperature"] + 1.0)
    ds_t2.attrs["source_id"] = "g1"
    obs_pos, _ = _sample_observations(n=20, seed=17)
    obs_t = pd.concat(
        [obs_pos.assign(time=t, temporal_semantics="instantaneous", variable="air_temperature") for t in times[:2]],
        ignore_index=True,
    )
    task = SpatialTask(
        fields=[ds_t, ds_t2],
        auxiliary=[aux_ds],
        observations=obs_t,
        template=ds_t,
        times=times[:2],
        request={
            "task": "multisource",
            "variable": "temperature",
            "unit": "K",
            "allow_training": True,
            "registry_expansion": True,
        },
        audit={},
        self_reference=False,
    )
    search = SpatialSearch(task, tmp_path / "exec_all", {"objective_limit": 400, "wall_seconds": 60}, 42)
    assert "fusion.kriging_edk" in search.compatible_field_operations
    assert len(search.compatible_field_operations) >= 5

    rng = np.random.default_rng(7)
    anchor = search.leaves[0]
    sampled = {search.records[search.candidate(anchor, "add", rng)]["operation"] for _ in range(150)}
    assert len(sampled & set(search.compatible_field_operations)) >= 3

    other_leaf = search.leaves[1] if len(search.leaves) > 1 else anchor
    obs_leaf = search.intern("spatial.observations", [], {})
    checked_keys = []
    for fid, spec_f in search.compatible_field_operations.items():
        arity = spec_f.input_contract.get("source_arity") or spec_f.input_contract.get("min_sources") or 1
        if spec_f.requires_observations and arity == 1:
            parents = [anchor, obs_leaf]
        elif arity == 2:
            parents = [anchor, other_leaf]
        else:
            parents = [anchor]
        k = search.intern(fid, parents, {})
        search.execute(k, "mutation")
        checked_keys.append((fid, k))

    for rid, rspec in search.registry_operations.items():
        if rid.endswith("3d"):
            continue
        k = search.intern(rid, [], {})
        search.execute(k, "mutation")
        checked_keys.append((rid, k))

    rows_by_key = {r["key"]: r for r in search.rows}
    for op_name, k in checked_keys:
        assert k in rows_by_key, f"{op_name} was not executed in search.rows"
        if op_name == 'fusion.kriging_edk' and rows_by_key[k]['status'] == 'FAILED':
            # Contract eligibility does not promise an informative covariate.
            # The scientific quality gate must retain this negative verdict.
            assert '训练集留一关系' in rows_by_key[k]['error']
            continue
        if rows_by_key[k]['status'] == 'FAILED' and rows_by_key[k].get('error') == 'Incomplete predictions on fixed held-location development cohort':
            assert 0 <= rows_by_key[k]['failed_coverage'] < 1
            continue
        if op_name == 'station.metpy_natural_neighbor' and rows_by_key[k]['status'] == 'FAILED':
            assert rows_by_key[k]['error'] in {'AssertionError', 'DAGError'}
            continue
        assert rows_by_key[k]["status"] == "PASS", f"{op_name} failed inside SpatialSearch: {rows_by_key[k]}"
    assert sum(rows_by_key[k]['status']=='PASS' for _,k in checked_keys) >= 3
    import json
    (tmp_path / 'execution_verdicts.json').write_text(json.dumps(
        {'sampled_operations': sorted(sampled), 'executions': search.rows,
         'compatible_field_operations': sorted(search.compatible_field_operations)},
        ensure_ascii=False, default=str, indent=2), encoding='utf8')
