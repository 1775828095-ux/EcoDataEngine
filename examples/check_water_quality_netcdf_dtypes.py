"""Exercise the public conversion task on real CSV/Excel and inspect NetCDF storage."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.interface.workflow import TrialRequest
from ecodata.io.structures import StructureRequest, read_structure
from ecodata.recognition import recognise_file
from ecodata.task import ConversionTaskEngine


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "水环境数据复用包_2026-09-30"
SOURCES = (
    DATA / "02_整理数据/manual_2021_2025_multianalyte_source.csv",
    DATA / "01_原始数据/自动站高频_按月份/2021-02.xlsx",
)
OUTPUT = ROOT / "output/real_conversion_test/netcdf_dtype_check"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, summaries = [], []
    for source in SOURCES:
        content = source.read_bytes()
        original = read_structure(source.name, content)
        dataset, descriptor = recognise_file(source.name, content)
        continuous = [name for name in descriptor.variables if descriptor.semantic_types[name] == "continuous"]
        started = perf_counter()
        result = ConversionTaskEngine().execute(
            [dataset], StructureRequest(variable=continuous[0]),
            TrialRequest(variable=continuous[0], output_format="NetCDF"),
        )
        payload, _, _ = result.export("NetCDF")
        output = OUTPUT / f"{source.stem}_typed.nc"
        output.write_bytes(payload)
        elapsed = perf_counter() - started
        with xr.open_dataset(output, engine="h5netcdf", mask_and_scale=False) as stored, xr.open_dataset(output, engine="h5netcdf") as reopened:
            assert dict(reopened.sizes) == dict(dataset.sizes)
            assert reopened.attrs["source_sha256"] == dataset.attrs["source_sha256"]
            for name in descriptor.variables:
                field = dataset[name]
                actual = reopened[name]
                source_name = field.attrs.get("source_field_name", name)
                semantic = descriptor.semantic_types[name]
                if semantic == "continuous":
                    assert stored[name].dtype.kind == actual.dtype.kind == "f", name
                    expected = pd.to_numeric(pd.Series(original[source_name].values.ravel()).replace("", np.nan), errors="raise")
                    np.testing.assert_allclose(actual.values.ravel(), expected.to_numpy(dtype=float), rtol=0, atol=0, equal_nan=True)
                elif field.dtype.kind in "OUS":
                    assert actual.dtype.kind in "OUS", name
                    np.testing.assert_array_equal(actual.values.astype(str), field.values.astype(str))
                else:
                    np.testing.assert_allclose(actual.values, field.values, rtol=0, atol=0, equal_nan=True)
                if "年份" in name or "月份" in name or name.lower() in {"year", "month"}:
                    assert stored[name].dtype.kind in "iu", name
                assert actual.attrs.get("units", "") == field.attrs.get("units", ""), name
                if "source_field_name" in field.attrs:
                    assert actual.attrs["source_field_name"] == source_name
                checks.append({
                    "输入文件": source.name, "原字段": source_name, "变量": name,
                    "语义": semantic, "读取dtype": str(original[source_name].dtype),
                    "识别后dtype": str(field.dtype), "NetCDF存储dtype": str(stored[name].dtype),
                    "回读dtype": str(actual.dtype), "单位属性": actual.attrs.get("units", "未注明"),
                    "缺失值数量": int(actual.isnull().sum()), "验证": "通过",
                })
        summaries.append({"输入": str(source), "输出": str(output), "记录数": int(next(iter(dataset.sizes.values()))),
                          "连续变量数": len(continuous), "转换耗时秒": round(elapsed, 3), "验证": "通过"})
    pd.DataFrame(checks).to_csv(OUTPUT / "variable_dtype_report.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "variable_dtype_report.json").write_text(json.dumps({"文件": summaries, "变量": checks}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# CSV/Excel → NetCDF dtype 检查报告", "", "使用与首页相同的识别模块、ConversionTaskEngine 和 NetCDF 导出路径，并独立重新读取。", ""]
    for item in summaries:
        lines.extend([f"- 输入：`{item['输入']}`", f"- 输出：`{item['输出']}`", f"- 记录：{item['记录数']}；连续变量：{item['连续变量数']}；耗时：{item['转换耗时秒']} 秒；验证：{item['验证']}。", ""])
    lines.extend(["| 输入文件 | 原字段 | 输出变量 | 原dtype | 存储dtype | 回读dtype | units | 验证 |", "|---|---|---|---|---|---|---|---|"])
    for item in checks:
        lines.append(f"| {item['输入文件']} | {item['原字段']} | {item['变量']} | {item['读取dtype']} | {item['NetCDF存储dtype']} | {item['回读dtype']} | {item['单位属性']} | {item['验证']} |")
    lines.extend(["", "连续变量逐值和缺失值位置验证；分类/标识符逐值验证；同时检查记录数、单位、原始字段名和来源哈希。",
                  "源 Excel 中未注明的单位保持未注明，不凭数值猜测。年份/月分有缺失时，磁盘保存 int32 + _FillValue；默认 CF 回读用浮点 NaN 表示缺失，完整年份/月分回读为整数。",
                  "本次保持普通监测表的行维度，不执行插值、聚合或空间处理。原文件和以前实验结果保留。",
                  "", "复现：在项目目录运行 `.venv\\Scripts\\python.exe examples\\check_water_quality_netcdf_dtypes.py`。", ""])
    (OUTPUT / "variable_dtype_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"sources": len(summaries), "variables_checked": len(checks), "all_passed": True, "output": str(OUTPUT)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
