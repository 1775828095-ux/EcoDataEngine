"""Tests for user-specified and data-recommended output temporal resolutions."""
import io
import os
import numpy as np
import pandas as pd
import pytest
import xarray as xr


def _make_instantaneous_grid(path, var_name, dates, *, val=15.0, unit="degC", source_id="SRC"):
    lats = np.linspace(30.0, 32.5, 6)
    lons = np.linspace(110.0, 112.5, 6)
    rng = np.random.default_rng(17 if source_id.startswith("A") else 29)
    data = (val + rng.normal(0.0, 1.5, size=(len(dates), 6, 6))).astype("float32")
    ds = xr.Dataset(
        {
            var_name: (
                ("time", "lat", "lon"),
                data,
                {
                    "units": unit,
                    "physical_variable": var_name,
                    "data_kind": "continuous",
                    "temporal_semantics": "instantaneous",
                    "spatial_semantics": "grid_estimate",
                },
            )
        },
        coords={"time": dates, "lat": lats, "lon": lons},
        attrs={"source_id": source_id, "crs": "EPSG:4326"},
    )
    ds.to_netcdf(path)


def test_normalize_frequency_and_partial_interval_aggregation():
    from ecodata.core.exceptions import SchemaError
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.temporal.semantic import SemanticTimeConfig, SemanticTimeResampler, normalize_frequency

    assert normalize_frequency("1d") == "1D"
    assert normalize_frequency("P1D") == "1D"
    assert normalize_frequency("PT6H") == "6h"
    assert normalize_frequency("P1M") == "1ME"
    with pytest.raises(SchemaError):
        normalize_frequency("not_a_freq")

    # 20 daily intervals -> 7D aggregation yields 2 complete 7-day weeks with conserved sums.
    edges = pd.date_range("2025-07-01", periods=21, freq="1D")
    bounds = np.column_stack([edges[:-1], edges[1:]]).astype("datetime64[ns]")
    vals = np.ones((20, 2, 2), dtype=float)
    ds = xr.Dataset(
        {
            "precipitation": (
                ("time", "lat", "lon"),
                vals,
                {"units": "mm", "data_kind": "continuous", "temporal_semantics": "accumulation"},
            ),
            "time_bounds": (("time", "bounds"), bounds),
        },
        coords={"time": bounds[:, 1], "lat": [30.0, 31.0], "lon": [110.0, 111.0], "bounds": [0, 1]},
        attrs={"crs": "EPSG:4326"},
    )
    weekly = SemanticTimeResampler(SemanticTimeConfig("7D", "precipitation")).apply(EcoDataBundle(ds)).data.dataset
    assert weekly.sizes["time"] == 2
    np.testing.assert_allclose(weekly["precipitation"].values, 7.0)

    # 20 days cannot cover a full calendar month (1ME) -> explicit honest error.
    with pytest.raises(SchemaError, match="does not cover any complete"):
        SemanticTimeResampler(SemanticTimeConfig("1ME", "precipitation")).apply(EcoDataBundle(ds))


def test_ui_task_requirements_and_port_contracts():
    from PySide6.QtWidgets import QApplication
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop.__main__ import Window
    from ecodata.desktop import recommendations

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.decision_model = "data_only"
    assert w.task_requirements() == {}

    w.target_time_input.setCurrentText("6h")
    assert w.task_requirements() == {"target_frequency": "6h"}

    w.target_grid_input.setText("0.25,0.25")
    w.target_time_input.setCurrentText("1d")
    req = w.task_requirements()
    assert req["target_frequency"] == "1D"
    assert req["target_grid"]["latitude_step"] == 0.25

    w.target_time_input.setCurrentText("bad_freq_xyz")
    with pytest.raises(ValueError, match="目标时间分辨率"):
        w.task_requirements()
    w.close()

    # Extended frequencies (e.g. 12h, 7D) pass contract validation, invalid ones still fail.
    comps = recommendations.alignment_graph_components(platform_registry(), per_source_time=True)
    protocol = dict(components=comps, source_count=1, variable="air_temperature")
    opt = recommendations.validate_graph_option(
        {
            "graph": {
                "nodes": [
                    {
                        "id": "t0",
                        "algorithm": "temporal.semantic_resample",
                        "parents": ["source:0"],
                        "parameters": {"target_time_frequency": "12H"},
                    }
                ],
                "output": "t0",
            }
        },
        protocol,
    )
    assert opt["graph"]["nodes"][0]["parameters"]["target_time_frequency"] == "12h"
    with pytest.raises(ValueError, match="Graph parameter outside registered domain"):
        recommendations.validate_graph_option(
            {
                "graph": {
                    "nodes": [
                        {
                            "id": "t0",
                            "algorithm": "temporal.semantic_resample",
                            "parents": ["source:0"],
                            "parameters": {"target_time_frequency": "invalid_xyz"},
                        }
                    ],
                    "output": "t0",
                }
            },
            protocol,
        )


def test_user_specified_vs_auto_recommended_align_time_and_fusion(tmp_path):
    from ecodata.desktop import catalog_decision, discovery, pair_processing, recommendations, selected_processing
    from ecodata.desktop.scan import Scanner

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    # Two instantaneous air_temperature sources at 1h and 6h cadences over 6 days.
    d1 = pd.date_range("2025-07-01T00:00", periods=145, freq="1h")
    d2 = pd.date_range("2025-07-01T00:00", periods=25, freq="6h")
    _make_instantaneous_grid(in_dir / "src_1h.nc", "air_temperature", d1, val=20.0, source_id="A_1H")
    _make_instantaneous_grid(in_dir / "src_6h.nc", "air_temperature", d2, val=22.0, source_id="B_6H")

    scan, _ = Scanner().scan(in_dir)
    summary, _ = discovery.discover(scan, "data_only")
    originals, details = catalog_decision.local_fields(scan, summary)
    obs = [v for v in originals.values() if not v[2].get("axis")]
    pair, local = discovery.describe_pair(scan, "C1", obs[0], obs[1], "data_only", details)

    # Case 2: User did NOT choose target_frequency -> platform recommends 6h from data type & cadence.
    approved_auto = dict(summary, candidates=[pair])
    prop_time = discovery.workflow_proposals([{"candidate": "C1", "action": "align_time"}], approved_auto)
    checked_auto, gated_auto = discovery.check(scan, {"C1": local}, {"decisions": prop_time}, approved_auto)
    t_auto = gated_auto[("C1", "align_time")]
    assert t_auto["target_time_frequency"] == "6h"
    assert t_auto["time_frequency_origin"] == "data_recommended"

    # Case 1: User explicitly chooses "1D" -> platform honors 1D in both align_time and fusion outputs!
    approved_1d = dict(summary, candidates=[pair], task_requirements={"target_frequency": "1D"})
    checked_1d, gated_1d = discovery.check(scan, {"C1": local}, {"decisions": prop_time}, approved_1d)
    t_1d = gated_1d[("C1", "align_time")]
    assert t_1d["target_time_frequency"] == "1D"
    assert t_1d["time_frequency_origin"] == "user_specified"

    datasets, _ = pair_processing.fields(scan, t_1d)
    out_align = pair_processing.run(
        scan, "C1:align_time", dict(t_1d, recipes=[["temporal.semantic"]]), tmp_path / "out_align", "data_only", lambda *_: None
    )
    assert out_align["original_report"][0]["frequency"] == "1D"
    with xr.open_dataset(io.BytesIO(out_align["files"][0][1])) as reopened:
        assert reopened.attrs["time_frequency"] == "1D"
        assert reopened.sizes["time"] == 7  # 2025-07-01..07-07

    # Also test user-specified 1D on 2-source fusion (both sources resampled to 1D before fusion!).
    prop_fus = discovery.workflow_proposals([{"candidate": "C1", "action": "fusion", "goal": "evaluate_gain"}], approved_1d)
    checked_fus, gated_fus = discovery.check(scan, {"C1": local}, {"decisions": prop_fus}, approved_1d)
    t_fus = gated_fus[("C1", "fusion")]
    assert t_fus["target_time_frequency"] == "1D"
    assert t_fus["time_methods"] == ["temporal.semantic", "temporal.semantic.nearest"]

    plan = recommendations.make_request(scan, approved_1d, checked_fus, gated_fus, sampled_workflow=False, prepared_graph_service=False)
    res_fus = selected_processing.run(
        scan,
        [("C1:fusion", dict(t_fus, recipes=[["temporal.semantic", "spatial.native_coordinates", "spatial.blend"]]))],
        tmp_path / "out_fus",
        model_id="data_only",
        mock=True,
    )
    assert res_fus["processing_completed"] is True
    nc_bytes = next(raw for name, raw in res_fus["files"] if name.endswith(".nc"))
    with xr.open_dataset(io.BytesIO(nc_bytes)) as fused_ds:
        assert fused_ds.sizes["time"] == 7


def test_daily_precipitation_route_honors_7d_and_blocks_subdaily(tmp_path):
    from ecodata.desktop import catalog_decision, discovery, recommendations, selected_processing
    from ecodata.desktop.scan import Scanner

    dates = pd.date_range("2025-07-01", periods=20, freq="D")
    tb = np.stack([dates.values, (dates + pd.Timedelta(days=1)).values], axis=1)
    lats, lons = np.array([30.0, 31.0]), np.array([114.0, 115.0])
    ds_a = xr.Dataset(
        {
            "precipitation": (("time", "lat", "lon"), np.full((20, 2, 2), 4.0), {
                "units": "mm", "physical_variable": "precipitation", "data_kind": "continuous",
                "spatial_semantics": "cell_mean", "temporal_semantics": "accumulation",
            }),
            "time_bnds": (("time", "nv"), tb),
        },
        coords={"time": ("time", dates, {"bounds": "time_bnds", "axis": "T"}),
                "lat": ("lat", lats, {"units": "degrees_north", "axis": "Y"}),
                "lon": ("lon", lons, {"units": "degrees_east", "axis": "X"})},
        attrs={"source_id": "A", "crs": "EPSG:4326", "time_basis": "UTC", "Conventions": "CF-1.8"},
    )
    ds_b = ds_a.copy(deep=True)
    ds_b["precipitation"] = ds_b["precipitation"] * 1.5
    ds_b.attrs["source_id"] = "B"
    for item in (ds_a, ds_b):
        item["time"].encoding.update(units="days since 2025-07-01 00:00:00", calendar="standard")
        item["time_bnds"].encoding.update(units="days since 2025-07-01 00:00:00", calendar="standard")
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    ds_a.to_netcdf(in_dir / "p_a.nc")
    ds_b.to_netcdf(in_dir / "p_b.nc")

    scan, _ = Scanner().scan(in_dir)
    summary, _ = discovery.discover(scan, "data_only")
    originals, details = catalog_decision.local_fields(scan, summary)
    obs = [v for v in originals.values() if not v[2].get("axis")]
    pair, local = discovery.describe_pair(scan, "C1", obs[0], obs[1], "data_only", details)

    # Subdaily 1h on daily precipitation must be rejected cleanly.
    approved_sub = dict(summary, candidates=[pair], task_requirements={"target_frequency": "1h"})
    prop = discovery.workflow_proposals([{"candidate": "C1", "action": "fusion", "goal": "evaluate_gain"}], approved_sub)
    checked_sub, _ = discovery.check(scan, {"C1": local}, {"decisions": prop}, approved_sub)
    assert checked_sub[0]["block_code"] == "target_frequency_unsupported"

    # Weekly 7D on daily precipitation is supported & conserved end-to-end.
    approved_7d = dict(summary, candidates=[pair], task_requirements={"target_frequency": "7D"})
    checked_7d, gated_7d = discovery.check(scan, {"C1": local}, {"decisions": prop}, approved_7d)
    assert checked_7d[0]["status"] == "通过"
    plan = recommendations.make_request(scan, approved_7d, checked_7d, gated_7d, sampled_workflow=True, prepared_graph_service=True)
    rows, _ = recommendations.recommend_plan(plan, prop, mock=True, scan=scan, gated=gated_7d)
    res = selected_processing.run(
        scan,
        [("C1:fusion", dict(gated_7d[("C1", "fusion")], recipes=[rows[0]["steps"]]))],
        tmp_path / "out_7d",
        model_id="data_only",
        mock=True,
    )
    assert res["processing_completed"] is True
    nc_raw = next(raw for name, raw in res["files"] if name.endswith(".nc"))
    with xr.open_dataset(io.BytesIO(nc_raw)) as weekly_ds:
        assert weekly_ds.attrs["time_frequency"] == "7D"
        assert weekly_ds.sizes["time"] == 2
