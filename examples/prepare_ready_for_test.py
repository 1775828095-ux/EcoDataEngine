"""Reproducible real-file and labelled synthetic diagnostics through the actual UI."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.io import MemoryFile
from streamlit.testing.v1 import AppTest

from ecodata.io.structures import export_structure, read_structure
from ecodata.recognition import recognise_file

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent / "水环境数据复用包_2026-09-30"
DEST = PACKAGE / "明日测试案例"
APP = str(ROOT / "src/ecodata/interface/app.py")


def control(app, collection, label):
    return next(item for item in getattr(app, collection) if item.label == label)


def ui_run(files, output_format, setup=None, archive_path=None):
    uploads = [SimpleNamespace(name=path.name, getvalue=path.read_bytes) for path in files]
    with patch("streamlit.file_uploader", return_value=uploads):
        app = AppTest.from_file(APP, default_timeout=120).run()
        control(app, "selectbox", "输出格式").set_value(output_format).run()
        if setup:
            setup(app)
        control(app, "button", "执行数据转换").click().run()
        assert not app.exception and not app.error, ([str(item.value) for item in app.exception], [item.value for item in app.error])
        result = app.session_state["task_result"]
        content, filename, _ = result.export(output_format)
        if archive_path:
            import zipfile
            import io
            archive = app.session_state["task_zip"]
            with zipfile.ZipFile(io.BytesIO(archive)) as opened:
                assert opened.testzip() is None
                assert len([name for name in opened.namelist() if name.endswith(".nc")]) == len(files)
                assert json.loads(opened.read("failures.json")) == []
            archive_path.write_bytes(archive)
        return result, content, filename


def save_case(folder, result, content, filename, sources):
    output = folder / "已验证结果"
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    path.write_bytes(content)
    (output / (Path(filename).stem + "_报告.json")).write_bytes(result.report_bytes())
    recognition = [recognise_file(source.name, source.read_bytes())[1].as_dict() for source in sources]
    (output / "数据识别报告.json").write_text(json.dumps(recognition, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def fusion_inputs(folder):
    """Declared synthetic COD constant fields, not measured environmental data."""
    folder.mkdir(parents=True, exist_ok=True)
    x, y = np.arange(3)*1000.+500500, np.arange(3)*1000.+2700500
    transform = Transformer.from_crs(32618, 4326, always_xy=True)
    left, bottom = transform.transform(499500, 2699500)
    right, top = transform.transform(504500, 2704500)
    paths = []
    for name, unit, value, sigma, crs, xs, ys, frequency in [
        ("A_投影网格_2小时_mgL", "mg/L", 1., 1., "EPSG:32618", x, y, "2h"),
        ("B_经纬网格_4小时_gL", "g/L", .003, .001, "EPSG:4326", np.linspace(left, right, 8), np.linspace(bottom, top, 8), "4h"),
    ]:
        times = pd.date_range("2021-02-01", "2021-02-01 04:00", freq=frequency)
        dims = (len(times), len(ys), len(xs))
        ds = xr.Dataset({"value": (("time", "y", "x"), np.full(dims, value)),
                         "uncertainty": (("time", "y", "x"), np.full(dims, sigma))},
                        coords={"time": times, "y": ys, "x": xs},
                        attrs={"crs": crs, "structure": "grid", "spatial_x": "x", "spatial_y": "y",
                               "source": "explicit synthetic diagnostic; not real measurements"})
        ds.value.attrs.update(units=unit, physical_variable="COD", data_kind="continuous", temporal_semantics="instantaneous")
        ds.uncertainty.attrs.update(units=unit, long_name="declared synthetic standard deviation")
        if crs == "EPSG:32618":
            ds.attrs["grid_resolution_km"] = 1.
        path = folder / (name + ".nc")
        path.write_bytes(export_structure(ds, "NetCDF")[0])
        paths.append(path)
    return paths


def main():
    results = []
    water = DEST / "01_真实水质表格回转"
    water.mkdir(parents=True, exist_ok=True)
    source = water / "水质真实数据.csv"
    shutil.copy2(PACKAGE / "02_整理数据/manual_2021_2025_multianalyte_source.csv", source)
    result, content, _ = ui_run([source], "NetCDF")
    nc = save_case(water, result, content, "水质标准化.nc", [source])
    result, content, _ = ui_run([nc], "CSV")
    save_case(water, result, content, "水质回转.csv", [nc])
    original, info = recognise_file(source.name, source.read_bytes())
    restored, _ = recognise_file("水质回转.csv", content)
    for name in info.variables:
        if original[name].dtype.kind in "biuf":
            np.testing.assert_allclose(original[name], restored[name], rtol=1e-10, atol=1e-12, equal_nan=True)
        else:
            np.testing.assert_array_equal(original[name].values.astype(str), restored[name].values.astype(str))
    results.append({"case": 1, "passed": True, "rows": dict(original.sizes), "fields": len(info.variables), "units": info.units})
    ui_run([source, nc], "NetCDF", archive_path=water / "已验证结果/批量下载验证_results.zip")
    results[-1]["real_CSV_NetCDF_batch_zip_verified"] = True

    raster = DEST / "02_遥感栅格回转"
    raster.mkdir(parents=True, exist_ok=True)
    tif = raster / "遥感样本.tif"
    shutil.copy2(PACKAGE / "实验文件夹/栅格测试_遥感影像.tif", tif)
    result, content, _ = ui_run([tif], "NetCDF")
    nc = save_case(raster, result, content, "遥感标准化.nc", [tif])
    result, content, _ = ui_run([nc], "GeoTIFF")
    save_case(raster, result, content, "遥感回转.tif", [nc])
    with rasterio.open(tif) as before, MemoryFile(content) as memory, memory.open() as after:
        np.testing.assert_allclose(before.read(1, masked=True).filled(np.nan) if before.dtypes[0] == "float64" else before.read(1, masked=True).astype(float).filled(np.nan), after.read(1, masked=True).filled(np.nan), equal_nan=True)
        assert before.crs == after.crs
        np.testing.assert_allclose(tuple(before.transform), tuple(after.transform), rtol=1e-12)
    results.append({"case": 2, "passed": True, "quality": result.report["自动质量检查"]})

    vector = DEST / "03_湖泊矢量栅格化"
    vector.mkdir(parents=True, exist_ok=True)
    shp = vector / "湖泊Shapefile.zip"
    shutil.copy2(PACKAGE / "实验文件夹/矢量测试_湖泊.zip", shp)
    def vector_setup(app):
        next(item for item in app.number_input if item.label.startswith("目标栅格分辨率")).set_value(.5).run()
        control(app, "selectbox", "栅格化策略").set_value("所有接触像元").run()
        control(app, "selectbox", "重叠要素策略").set_value("last").run()
    result, content, _ = ui_run([shp], "GeoTIFF", vector_setup)
    save_case(vector, result, content, "湖泊属性栅格.tif", [shp])
    assert result.report["自动质量检查"]["raster"]["valid_pixels"] > 0
    results.append({"case": 3, "passed": True, "quality": result.report["自动质量检查"]})

    fusion = DEST / "04_多源标准化融合_合成诊断"
    paths = fusion_inputs(fusion)
    def fusion_setup(app):
        control(app, "checkbox", "进行时间分辨率转换").check().run()
        control(app, "text_input", "目标时间分辨率").set_value("1h").run()
        control(app, "number_input", "目标空间分辨率 km（0 表示不处理）").set_value(.5).run()
        control(app, "checkbox", "对多个兼容网格进行数据融合").check().run()
    result, content, _ = ui_run(paths, "NetCDF", fusion_setup)
    save_case(fusion, result, content, "对齐融合结果.nc", paths)
    np.testing.assert_allclose(result.output.value, 2., rtol=1e-10)
    assert result.output.value.shape == (5, 6, 6)
    results.append({"case": 4, "passed": True, "expected_value_mgL": 2., "shape": list(result.output.value.shape), "alignment": result.report["标准化与融合"]})

    residual = fusion / "补充_背景场与站点残差融合"
    residual.mkdir(parents=True, exist_ok=True)
    bg = xr.Dataset({"value": (("time", "lat", "lon"), np.ones((1, 3, 3)))},
        coords={"time": [pd.Timestamp("2021-02-01")], "lat": [30., 30.01, 30.02], "lon": [110., 110.01, 110.02]},
        attrs={"crs": "EPSG:4326", "structure": "grid", "source": "explicit synthetic residual diagnostic"})
    bg.value.attrs.update(units="mg/L", physical_variable="COD", data_kind="continuous", temporal_semantics="instantaneous")
    background = residual / "背景场.nc"
    background.write_bytes(export_structure(bg, "NetCDF")[0])
    station = residual / "监测站_合成诊断.csv"
    pd.DataFrame({"station_id": ["a", "b", "c", "bad"], "time": ["2021-02-01"]*4,
        "latitude": [30., 30., 30.02, 30.01], "longitude": [110., 110.02, 110., 110.01],
        "variable": ["COD"]*4, "value": [.003, .003, .003, .1], "unit": ["g/L"]*4,
        "qc_flag": ["VALID"]*3+["INVALID"], "crs": ["EPSG:4326"]*4}).to_csv(station, index=False, encoding="utf-8-sig")
    def residual_setup(app):
        control(app, "checkbox", "对多个兼容网格进行数据融合").check().run()
        control(app, "selectbox", "融合方式").set_value("residual").run()
    result, content, _ = ui_run([background, station], "NetCDF", residual_setup)
    save_case(residual, result, content, "残差融合结果.nc", [background, station])
    np.testing.assert_allclose(result.output.value, 3.)
    results.append({"case": "4补充", "passed": True, "expected_value_mgL": 3., "invalid_observation_excluded": True})

    model = DEST / "05_WASP单类输入标准化"
    model.mkdir(parents=True, exist_ok=True)
    def model_setup(app):
        control(app, "radio", "输出目标").set_value("环境模型").run()
        control(app, "selectbox", "目标模型").set_value("WASP").run()
        control(app, "selectbox", "我要把当前数据转换成哪一种模型输入").set_value("water_quality_state").run()
    result, content, _ = ui_run([source], "NetCDF", model_setup)
    save_case(model, result, content, "WASP_water_quality_state_标准化.nc", [source])
    assert result.report["模型需求匹配"]["ready"]
    assert not result.report["模型需求匹配"]["can_generate_native_model_input"]
    results.append({"case": 5, "passed": True, "matching": result.report["模型需求匹配"]})
    (DEST / "实际执行结果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps([{key: value for key, value in item.items() if key in {"case", "passed", "rows", "fields", "shape"}} for item in results], ensure_ascii=False))


if __name__ == "__main__":
    main()
