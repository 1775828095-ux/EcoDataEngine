"""Reproduce the spatial-conversion checks on the user's public GeoTIFF sample."""
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from ecodata.interface.workflow import TrialRequest, recommended_spatial_resolutions
from ecodata.io.structures import StructureRequest, read_structure
from ecodata.recognition import recognise_file
from ecodata.task import ConversionTaskEngine


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "水环境数据复用包_2026-09-30/实验文件夹/栅格测试_遥感影像.tif"
OUTPUT = ROOT / "output/p4/geotiff_spatial_conversion"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    content = SOURCE.read_bytes()
    dataset, descriptor = recognise_file(SOURCE.name, content)
    with rasterio.open(SOURCE) as raster:
        expected_bounds = tuple(raster.bounds)
        source_min, source_max = float(raster.read(1, masked=True).min()), float(raster.read(1, masked=True).max())
    checks = []
    for method in ("nearest", "bilinear", "conservative"):
        for target in (descriptor.spatial_resolution_km / 2, 0.1):
            started = perf_counter()
            result = ConversionTaskEngine().execute(
                [dataset], StructureRequest(variable="value", x="x", y="y", unit="unknown"),
                TrialRequest(variable="value", unit="unknown", output_format="NetCDF", spatial_method=method,
                             target_spatial_resolution_km=target, spatial_semantics="cell_mean"),
            )
            name = f"{method}_{target:.6f}km"
            nc_bytes, _, _ = result.export("NetCDF")
            path = OUTPUT / f"{name}.nc"
            path.write_bytes(nc_bytes)
            reopened = read_structure(path.name, nc_bytes)
            assert np.all(np.diff(reopened.lat) > 0) and np.all(np.diff(reopened.lon) > 0)
            assert reopened.value.attrs["units"] == "unknown"
            assert reopened.lon.attrs["standard_name"] == "projection_x_coordinate"
            assert np.isfinite(reopened.value).any()
            assert float(reopened.value.min()) >= source_min - 1e-6
            assert float(reopened.value.max()) <= source_max + 1e-6
            tif_bytes, _, _ = result.export("GeoTIFF")
            (OUTPUT / f"{name}.tif").write_bytes(tif_bytes)
            with MemoryFile(tif_bytes) as memory, memory.open() as raster:
                assert raster.crs.to_epsg() == 32618
                np.testing.assert_allclose(tuple(raster.bounds), expected_bounds, atol=1e-6, rtol=0)
            checks.append({"算法": method, "请求_km": target, "实际分辨率": result.report["空间分辨率"],
                           "输出维度": dict(reopened.sizes), "单位": "unknown", "CRS": "EPSG:32618",
                           "有效像元数": int(reopened.value.notnull().sum()), "耗时秒": perf_counter() - started,
                           "输出文件": str(path), "验证": "通过"})
    report = {"输入": str(SOURCE), "源分辨率_km": descriptor.spatial_resolution_km,
              "推荐分辨率_km": recommended_spatial_resolutions(dataset, descriptor.spatial_resolution_km),
              "测试": checks, "说明": "单位 unknown 由本测试明确确认；conservative 明确以 cell_mean 解释像元。不声明独立真值精度；插值后的数值允许改变，空间范围和 CRS 保留。"}
    (OUTPUT / "conversion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# GeoTIFF 空间转换验证", "", f"源文件：{SOURCE}", f"源分辨率：{descriptor.spatial_resolution_km:.9f} km。",
             "最近邻、双线性和保守重网格各执行半分辨率及自定义 0.1 km 两种转换，共6次，全部通过。",
             "输出坐标严格递增，单位 unknown 保存为变量属性，CRS 和原始像元边界范围保持一致。",
             "像元数量按保持范围的方式取整，实际 x/y 分辨率另行记录。推荐选项保留自定义输入。",
             "投影坐标使用平面面积保守权重；合成数据的面积积分由自动测试验证。",
             "真实影像含 nodata，测试记录有效像元数量，不将缺失值填成伪造观测。",
             "完整回归结果见同目录上一层的 regression_after_geotiff_spatial_fix.xml。",
             "", "| 算法 | 请求 km | 行 × 列 | 有效像元 | 验证 |", "|---|---|---|---|---|"]
    for item in checks:
        lines.append(f"| {item['算法']} | {item['请求_km']:.9f} | {item['输出维度']['lat']} × {item['输出维度']['lon']} | {item['有效像元数']} | 通过 |")
    (OUTPUT / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"conversions": len(checks), "all_passed": True, "recommendations": report["推荐分辨率_km"]}))


if __name__ == "__main__":
    main()
