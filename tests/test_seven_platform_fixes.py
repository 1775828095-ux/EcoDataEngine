import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import SearchInput, parse_inputs
from ecodata.algorithms.spatial_fusion_task import SpatialTask
from ecodata.desktop import catalog_decision, discovery, output_review, selected_processing
from ecodata.desktop.scan import Scanner, assert_current
from ecodata.desktop.service import bundle
from ecodata.io.structures import validate_geotiff
from ecodata.spatial.regridding import target_grid_spec


def _make_temp_grid(path, *, lat, lon, offset=0.0, spatial_semantics="grid_estimate", crs="EPSG:4326"):
    times = pd.date_range("2024-06-01", periods=6, freq="6h")
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    data = np.stack([280.0 + offset + 0.1 * yy + 0.05 * xx + 0.3 * t for t in range(len(times))])
    if crs != "EPSG:4326":
        coords = dict(time=times, y=("y", lat, {"units": "m"}), x=("x", lon, {"units": "m"}))
        dims = ("time", "y", "x")
        attrs = {"crs": crs, "spatial_x": "x", "spatial_y": "y", "source_id": path.name}
    else:
        coords = dict(time=times, lat=("lat", lat, {"units": "degrees_north"}), lon=("lon", lon, {"units": "degrees_east"}))
        dims = ("time", "lat", "lon")
        attrs = {"crs": crs, "spatial_x": "lon", "spatial_y": "lat", "source_id": path.name}
    ds = xr.Dataset(
        {
            "air_temperature": (
                dims,
                data,
                {
                    "units": "K",
                    "standard_name": "air_temperature",
                    "physical_variable": "air_temperature",
                    "physical_definition": "air_temperature",
                    "data_kind": "continuous",
                    "spatial_semantics": spatial_semantics,
                    "temporal_semantics": "instantaneous",
                },
            )
        },
        coords=coords,
        attrs=attrs,
    )
    ds.to_netcdf(path, engine="h5netcdf")


def _discover_all_pairs(folder, model_id="data_only", *, task_requirements=None):
    scan, _ = Scanner().scan(folder)
    summary, _ = discovery.discover(scan, model_id)
    fields, detail = catalog_decision.local_fields(scan, summary)
    var_fields = [item for item in fields.values() if item[2]["name"] == "air_temperature"]
    candidates = {}
    cand_list = []
    decisions = []
    if len(var_fields) >= 2:
        pair, local = discovery.describe_pair(scan, "C1", var_fields[0], var_fields[1], model_id, detail)
        candidates["C1"] = local
        cand_list.append(pair)
        decisions.append(dict(candidate="C1", action="fusion", physical_quantity="air_temperature"))
    summary = dict(summary, candidates=cand_list, **({"task_requirements": task_requirements} if task_requirements else {}))
    return scan, summary, candidates, decisions


def test_issue1_pair_processing_honors_target_grid(tmp_path):
    _make_temp_grid(tmp_path / "src_a.nc", lat=np.arange(30.0, 32.01, 0.25), lon=np.arange(110.0, 112.01, 0.25), offset=0.0)
    _make_temp_grid(tmp_path / "src_b.nc", lat=np.arange(30.0, 32.01, 0.5), lon=np.arange(110.0, 112.01, 0.5), offset=0.2)
    req = {"target_grid": target_grid_spec({"crs": "EPSG:4326", "latitude_step": 0.2, "longitude_step": 0.2, "extent": "intersection"})}
    scan, summary, candidates, decisions = _discover_all_pairs(tmp_path, task_requirements=req)
    results, gated = discovery.check(scan, candidates, {"decisions": decisions}, summary)
    ok_rows = [r for r in results if r.get("status") == "通过" and r.get("action") == "fusion"]
    assert ok_rows, results
    task = dict(gated[("C1", "fusion")], recipes=[["raster_task.spatial.bilinear", "spatial.blend"]])
    res = selected_processing.run(scan, [("C1:fusion", task)], tmp_path / "out_grid", model_id="data_only")
    assert res["processing_completed"] and not res["failed_tasks"], res["failed_tasks"]
    nc_name, nc_bytes = next((n, b) for n, b in res["files"] if n.endswith("product-1.nc"))
    with xr.open_dataset(io.BytesIO(nc_bytes), engine="h5netcdf") as ds:
        assert abs(float(ds.lat[1] - ds.lat[0])) == pytest.approx(0.2)
        assert abs(float(ds.lon[1] - ds.lon[0])) == pytest.approx(0.2)


@pytest.mark.parametrize("target_fmt,ext", [("GeoTIFF", ".tif"), ("CSV", ".csv"), ("Parquet", ".parquet")])
def test_issue2_data_only_honors_user_output_format(tmp_path, target_fmt, ext):
    _make_temp_grid(tmp_path / "a.nc", lat=np.arange(30.0, 31.1, 0.25), lon=np.arange(110.0, 111.1, 0.25), offset=0.0)
    _make_temp_grid(tmp_path / "b.nc", lat=np.arange(30.0, 31.1, 0.25), lon=np.arange(110.0, 111.1, 0.25), offset=0.1)
    scan, summary, candidates, decisions = _discover_all_pairs(tmp_path, task_requirements={"target_format": target_fmt})
    results, gated = discovery.check(scan, candidates, {"decisions": decisions}, summary)
    assert any(r.get("status") == "通过" and r.get("target_format") == target_fmt for r in results), results
    task = dict(gated[("C1", "fusion")], recipes=[["raster_task.spatial.bilinear", "spatial.blend"]])
    res = selected_processing.run(scan, [("C1:fusion", task)], tmp_path / f"out_{target_fmt}", model_id="data_only")
    assert res["processing_completed"] and not res["failed_tasks"]
    assert res["target_format"] == target_fmt
    delivered = [(n, b) for n, b in res["files"] if n.endswith(ext)]
    assert delivered, res["files"]
    if target_fmt == "GeoTIFF":
        info = validate_geotiff(delivered[0][1])
        assert info["bands"] == 6
    elif target_fmt == "Parquet":
        df = pd.read_parquet(io.BytesIO(delivered[0][1]))
        assert "air_temperature" in df.columns and len(df) > 0
    else:
        df = pd.read_csv(io.BytesIO(delivered[0][1]))
        assert "air_temperature" in df.columns and len(df) > 0
    zbytes = bundle(res)
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        conv = json.loads(zf.read("desktop_format_conversion.json"))
        assert target_fmt in conv["target_formats"]


def test_issue3_model_target_allows_resolution_and_format_overrides():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ecodata.desktop.__main__ import Window

    app = QApplication.instance() or QApplication([])
    win = Window()
    win.set_decision_model("swat_plus")
    assert not win.target_grid_row.isHidden()
    assert not win.target_time_row.isHidden()
    assert not win.target_fmt_row.isHidden()
    win.target_grid_input.setText("0.1,0.1")
    win.target_time_input.setCurrentText("1D")
    idx = win.target_fmt_input.findData("GeoTIFF")
    win.target_fmt_input.setCurrentIndex(idx)
    req = win.task_requirements()
    assert req["target_grid"]["latitude_step"] == pytest.approx(0.1)
    assert req["target_frequency"] == "1D"
    assert req["target_format"] == "GeoTIFF"
    assert win.dynamic_regime_check.isChecked() is True
    win.close()


def test_issue4_three_plus_multisource_fusion(tmp_path):
    _make_temp_grid(tmp_path / "src1.nc", lat=np.arange(30.0, 31.51, 0.25), lon=np.arange(110.0, 111.51, 0.25), offset=0.0)
    _make_temp_grid(tmp_path / "src2.nc", lat=np.arange(30.0, 31.51, 0.5), lon=np.arange(110.0, 111.51, 0.5), offset=0.3)
    _make_temp_grid(tmp_path / "src3.nc", lat=np.arange(30.0, 31.51, 0.5), lon=np.arange(110.0, 111.51, 0.5), offset=-0.2)
    scan, summary, candidates, _ = _discover_all_pairs(tmp_path)
    summary = dict(summary, field_group_proposals=[["D1.F1", "D2.F1", "D3.F1"]])
    results, gated = discovery.check(scan, candidates, {"decisions": []}, summary)
    group_rows = [r for r in results if r.get("status") == "通过" and len(r.get("fields", [])) == 3]
    assert group_rows, results
    cid = group_rows[0]["candidate"]
    task = dict(gated[(cid, "fusion")], recipes=[["raster_task.spatial.bilinear", "spatial.blend"]])
    assert len(task["fields"]) == 3
    res = selected_processing.run(scan, [(f"{cid}:fusion", task)], tmp_path / "out_multi", model_id="data_only")
    assert res["processing_completed"] and not res["failed_tasks"], res["failed_tasks"]
    assert any(n.endswith("product-1.nc") for n, _ in res["files"])


def test_issue5_projected_crs_supported_in_fusion_and_pair_processing(tmp_path):
    # UTM zone 50N meters around ~(350000m, 3450000m) ~ (115.4E, 31.18N)
    _make_temp_grid(
        tmp_path / "utm_grid.nc",
        lat=np.arange(3440000.0, 3480001.0, 10000.0),
        lon=np.arange(340000.0, 380001.0, 10000.0),
        offset=0.1,
        spatial_semantics="cell_mean",
        crs="EPSG:32650",
    )
    _make_temp_grid(
        tmp_path / "wgs_grid.nc",
        lat=np.arange(30.9, 31.6, 0.1),
        lon=np.arange(115.1, 115.9, 0.1),
        offset=0.2,
        spatial_semantics="cell_mean",
        crs="EPSG:4326",
    )
    items = [
        SearchInput("utm_grid.nc", "primary", (tmp_path / "utm_grid.nc").read_bytes()),
        SearchInput("wgs_grid.nc", "background", (tmp_path / "wgs_grid.nc").read_bytes()),
    ]
    parsed, audit = parse_inputs(items)
    st = SpatialTask.build(
        parsed,
        {
            "task": "multisource",
            "variable": "air_temperature",
            "unit": "K",
            "physical_variable": "air_temperature",
            "semantic_type": "continuous",
            "temporal_semantics": "instantaneous",
            "processing_goal": "spatial_fusion",
        },
        audit,
    )
    assert len(st.fields) == 2

    scan, summary, candidates, decisions = _discover_all_pairs(tmp_path)
    results, gated = discovery.check(scan, candidates, {"decisions": decisions}, summary)
    ok_rows = [r for r in results if r.get("status") == "通过" and r.get("action") == "fusion"]
    assert ok_rows, results
    task = dict(gated[("C1", "fusion")], recipes=[["spatial.regrid.conservative", "spatial.blend"]])
    res = selected_processing.run(scan, [("C1:fusion", task)], tmp_path / "out_utm", model_id="data_only")
    assert res["processing_completed"] and not res["failed_tasks"], res["failed_tasks"]


def test_issue6_output_subfolder_does_not_invalidate_scan_but_real_tamper_fails(tmp_path):
    _make_temp_grid(tmp_path / "a.nc", lat=np.arange(30.0, 31.0, 0.25), lon=np.arange(110.0, 111.0, 0.25))
    scan, _ = Scanner().scan(tmp_path)
    out_dir = tmp_path / "output_sub"
    out_dir.mkdir()
    (out_dir / "model_recovery.sqlite").write_bytes(b"sqlite")
    assert_current(scan, exclude=out_dir)
    # Real tampering outside out_dir must still raise!
    (tmp_path / "rogue.txt").write_text("tamper", encoding="utf8")
    with pytest.raises(ValueError, match="原文件已变化"):
        assert_current(scan, exclude=out_dir)


def test_issue7_dynamic_regime_gui_controls_and_cards(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ecodata.desktop import service
    from ecodata.desktop.__main__ import Window

    rng = np.random.default_rng(7)
    n_s, n_t = 48, 12
    lats = rng.uniform(30.0, 38.0, n_s)
    lons = rng.uniform(110.0, 118.0, n_s)
    coords = np.column_stack([lons, lats])
    lat_2d = np.broadcast_to(coords[:, 1][None, :], (n_t, n_s))
    event_flag = (np.arange(n_t)[:, None] % 2 == 1) & np.broadcast_to((lons >= 110.0)[None, :], (n_t, n_s))
    ref = np.where(event_flag, 24.0, 6.0) + 0.1 * lat_2d + rng.normal(0, 0.15, (n_t, n_s))
    pred_a = ref + np.where(event_flag, 2.8, rng.normal(0, 0.15, (n_t, n_s)))
    pred_b = ref + np.where(event_flag, rng.normal(0, 0.15, (n_t, n_s)), 2.8)
    test_ids = np.arange(n_s)
    buf1, buf2 = io.BytesIO(), io.BytesIO()
    np.savez_compressed(buf1, prediction=pred_a, reference=ref, selection_ids=test_ids, test_ids=test_ids, reference_coordinates=coords)
    np.savez_compressed(buf2, prediction=pred_b, reference=ref, selection_ids=test_ids, test_ids=test_ids, reference_coordinates=coords)

    app = QApplication.instance() or QApplication([])
    win = Window()
    win.mock.setChecked(False)
    win.connected_api_key = "test-only"
    assert hasattr(win, "dynamic_regime_check")
    assert hasattr(win, "regime_button")
    fake_result = {
        "files": [("candA-evaluation.npz", buf1.getvalue()), ("candB-evaluation.npz", buf2.getvalue())],
        "variable": "precipitation",
    }
    extracted = win._extract_regime_inputs_from_result(fake_result)
    assert extracted is not None
    X_obs, predictions, y_true, block_ids = extracted
    assert {"pred_mean", "pred_spread"} <= set(X_obs.columns)

    def fake_send(approved, digest, mock=False, api_key=None, **kwargs):
        return {
            "groups": [{"feature": "pred_mean", "op": "<", "threshold": 15.0, "candidate": "candA"}],
            "default_candidate": "candB",
            "reason": "Low-mean regime uses candA; convective high-mean regime switches to candB",
        }

    monkeypatch.setattr(service, "send", fake_send)
    report = win.run_dynamic_regime_on_arrays(X_obs, predictions, y_true, block_ids)
    assert report["three_way_confirmation"]["dynamic_regime"]["RMSE"] < report["three_way_confirmation"]["global_best"]["RMSE"]
    assert report["three_way_confirmation"]["dynamic_regime"]["RMSE"] < report["three_way_confirmation"]["fixed_stratum"]["RMSE"]
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    fake_result["dynamic_regime_report"] = report
    summaries = output_review.selection_summaries([], [], [], result=fake_result)
    assert any(s.get("title") == "动态条件分群 · 三方对照结论" for s in summaries)
    win.close()
