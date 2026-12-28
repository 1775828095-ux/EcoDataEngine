"""Real water-monitoring CSV conversion and independent round-trip checks."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.recognition import recognise_file


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT.parent / "水环境数据复用包_2026-09-30" / "02_整理数据" / "manual_2021_2025_multianalyte_source.csv"
OUTPUT = ROOT / "output" / "real_conversion_test"
REPRESENTATIVE = (
    INPUT,
    ROOT.parent / "水环境数据复用包_2026-09-30" / "02_整理数据" / "manual_2016_2021_source.csv",
    ROOT.parent / "水环境数据复用包_2026-09-30" / "02_整理数据" / "monthly_all_basins_201601_202511.csv",
    ROOT.parent / "水环境数据复用包_2026-09-30" / "02_整理数据" / "section_metadata_observed_versions.csv",
)


TYPE_NAMES = {
    "continuous": "连续变量", "categorical": "分类变量", "datetime": "时间变量",
    "string_identifier": "字符串/标识符", "integer_count": "整数/计数",
    "quality_metadata": "来源/质量元数据", "geometry": "空间几何",
    "multidimensional_array": "多维数组",
}


def methods(kind: str) -> list[str]:
    return {
        "continuous": ["NetCDF 数值变量", "HDF5 数值 dataset", "JSON 数值字段", "时间聚合/插值（需明确语义）"],
        "categorical": ["NetCDF 字符变量/坐标", "HDF5 字符 dataset", "JSON 原值保留"],
        "datetime": ["NetCDF time 坐标", "HDF5 time dataset", "JSON ISO 日期"],
        "string_identifier": ["station 坐标/标识符", "JSON 原值保留"],
        "quality_metadata": ["来源追溯元数据", "JSON 原值保留"],
    }.get(kind, ["原值保留"])


def alias(name: str, used: set[str]) -> str:
    base = re.sub(r"[（(].*?[）)]", "", name).strip()
    known = {"化学需氧量": "COD", "氨氮": "NH3_N", "总磷": "TP", "总氮": "TN"}
    candidate = known.get(base) or re.sub(r"\W+", "_", base, flags=re.UNICODE).strip("_") or "variable"
    original, number = candidate, 2
    while candidate in used:
        candidate = f"{original}_{number}"; number += 1
    used.add(candidate)
    return candidate


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    for name in ("input_analysis", "netcdf", "hdf5", "json", "reports"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    recognition_matrix = []
    for source in REPRESENTATIVE:
        source_content = source.read_bytes()
        _, source_descriptor = recognise_file(source.name, source_content)
        source_frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
        recognition_matrix.append({
            "文件": source.name, "用途": "主转换样本" if source == INPUT else "识别兼容性样本",
            "记录数": len(source_frame), "字段数": len(source_frame.columns),
            "连续变量数": sum(kind == "continuous" for kind in source_descriptor.semantic_types.values()),
            "分类变量数": sum(kind == "categorical" for kind in source_descriptor.semantic_types.values()),
            "时间变量数": sum(kind == "datetime" for kind in source_descriptor.semantic_types.values()),
            "质量与来源字段数": sum(kind == "quality_metadata" for kind in source_descriptor.semantic_types.values()),
            "时间字段": source_descriptor.time_coordinate or "未识别", "空间坐标": bool(source_descriptor.x_coordinate and source_descriptor.y_coordinate),
            "单位字段数": sum(bool(unit) for unit in source_descriptor.units.values()), "识别异常": "",
        })
    (OUTPUT / "input_analysis" / "representative_recognition_matrix.json").write_text(json.dumps(recognition_matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(recognition_matrix).to_csv(OUTPUT / "input_analysis" / "representative_recognition_matrix.csv", index=False, encoding="utf-8-sig")

    content = INPUT.read_bytes()
    _, descriptor = recognise_file(INPUT.name, content)
    frame = pd.read_csv(INPUT, encoding="utf-8-sig", low_memory=False)
    missing = frame.isna().sum()
    field_report = []
    for name in frame.columns:
        kind = descriptor.semantic_types.get(name, "string_identifier")
        field_report.append({
            "字段": name, "类型": TYPE_NAMES.get(kind, kind), "pandas_dtype": str(frame[name].dtype),
            "单位": descriptor.units.get(name) or "原文件未注明", "缺失数量": int(missing[name]),
            "缺失比例": float(missing[name] / len(frame)), "唯一值数量": int(frame[name].nunique(dropna=True)),
            "可执行转换方法": methods(kind),
        })
    continuous = [name for name in frame.columns if descriptor.semantic_types.get(name) == "continuous" and descriptor.units.get(name)]
    if not continuous:
        raise RuntimeError("未识别到带单位的连续环境变量")
    year = next(name for name in frame if "年份" in name or name.lower() == "year")
    month = next(name for name in frame if "月份" in name or name.lower() == "month")
    section = next(name for name in frame if "断面名称" in name or name.lower() in {"station_name", "section_name"})
    region = next(name for name in frame if "地区" in name or name.lower() in {"region", "region_name"})
    quality = next((name for name in frame if "水质类别" in name or name.lower() == "water_quality_class"), None)
    time_values = pd.to_datetime(dict(year=frame[year], month=frame[month], day=1), errors="raise")
    station_values = frame[region].astype(str) + " | " + frame[section].astype(str)
    if pd.DataFrame({"time": time_values, "station": station_values}).duplicated().any():
        raise RuntimeError("同一 station/time 存在重复记录，不能在未指定聚合规则时构建立方体")
    times = pd.DatetimeIndex(sorted(time_values.unique()))
    stations = pd.Index(pd.unique(station_values), dtype=str)
    ti = pd.Categorical(time_values, categories=times).codes
    si = pd.Categorical(station_values, categories=stations).codes
    used: set[str] = set()
    aliases = [alias(name, used) for name in continuous]
    values = np.full((len(times), len(stations), len(continuous)), np.nan, dtype=np.float64)
    for vi, name in enumerate(continuous):
        values[ti, si, vi] = pd.to_numeric(frame[name], errors="coerce").to_numpy()
    station_table = pd.DataFrame({"station": station_values, "station_name": frame[section].astype(str), "region": frame[region].astype(str)}).drop_duplicates("station").set_index("station").reindex(stations)
    classes = np.full((len(times), len(stations)), "", dtype=object)
    if quality:
        classes[ti, si] = frame[quality].fillna("").astype(str).to_numpy()
    source_rows = np.full((len(times), len(stations)), -1, dtype=np.int64)
    if "source_excel_row" in frame:
        source_rows[ti, si] = frame["source_excel_row"].astype(int).to_numpy()
    dataset = xr.Dataset(
        data_vars={
            "value": (("time", "station", "variable"), values),
            "station_name": ("station", station_table["station_name"].to_numpy(dtype=str)),
            "region": ("station", station_table["region"].to_numpy(dtype=str)),
            "unit": ("variable", np.asarray([descriptor.units[name] for name in continuous], dtype=str)),
            "original_variable_name": ("variable", np.asarray(continuous, dtype=str)),
            "water_quality_class": (("time", "station"), classes.astype(str)),
            "source_excel_row": (("time", "station"), source_rows),
        },
        coords={"time": times.to_numpy(), "station": stations.to_numpy(dtype=str), "variable": np.asarray(aliases, dtype=str)},
        attrs={
            "Conventions": "CF-1.10", "title": "Water quality monitoring observations",
            "source_file": INPUT.name, "source_sha256": hashlib.sha256(content).hexdigest(),
            "featureType": "timeSeries", "spatial_status": "No longitude/latitude/CRS in source; no spatial coordinates generated",
            "transform_history": json.dumps(["CSV recognition", "monthly time construction from year/month", "time × station × variable cube"], ensure_ascii=False),
        },
    )
    dataset["value"].attrs.update(long_name="environmental measurement", missing_value="NaN; source missing values preserved")
    dataset["time"].attrs["long_name"] = "monitoring month"
    dataset["source_excel_row"].attrs["missing_value"] = -1
    records = []

    nc_path = OUTPUT / "netcdf" / "water_quality_observations.nc"
    started = time.perf_counter(); dataset.to_netcdf(nc_path, engine="h5netcdf"); elapsed = time.perf_counter() - started
    with xr.open_dataset(nc_path, engine="h5netcdf") as reopened:
        reopened.load()
        if dict(reopened.sizes) != dict(dataset.sizes) or reopened["value"].notnull().sum().item() != dataset["value"].notnull().sum().item():
            raise RuntimeError("NetCDF 独立回读验证失败")
        np.testing.assert_allclose(reopened["value"].values, values, equal_nan=True)
        if list(reopened["unit"].values.astype(str)) != [descriptor.units[name] for name in continuous]:
            raise RuntimeError("NetCDF 单位回读验证失败")
    records.append({"输入文件": str(INPUT), "输出文件": str(nc_path), "输入格式": "CSV", "输出格式": "NetCDF", "变量数量": len(continuous), "记录数量": len(frame), "时间范围": [str(times.min().date()), str(times.max().date())], "空间信息": "无经纬度/CRS，未进行空间转换", "单位": {a: descriptor.units[n] for a, n in zip(aliases, continuous)}, "转换耗时_秒": elapsed, "是否成功": True, "错误原因": "", "SHA256": sha(nc_path)})

    h5_path = OUTPUT / "hdf5" / "water_quality_observations.h5"
    started = time.perf_counter()
    text = h5py.string_dtype("utf-8")
    with h5py.File(h5_path, "w") as handle:
        handle.attrs.update(source_file=INPUT.name, source_sha256=hashlib.sha256(content).hexdigest(), spatial_status="missing coordinates; no spatial conversion")
        coordinates = handle.create_group("coordinates")
        coordinates.create_dataset("time", data=np.asarray([stamp.isoformat() for stamp in times], dtype=object), dtype=text)
        coordinates.create_dataset("station_id", data=stations.to_numpy(dtype=object), dtype=text)
        coordinates.create_dataset("station_name", data=station_table["station_name"].to_numpy(dtype=object), dtype=text)
        coordinates.create_dataset("region", data=station_table["region"].to_numpy(dtype=object), dtype=text)
        group = handle.create_group("water_quality")
        for vi, (name, short) in enumerate(zip(continuous, aliases)):
            item = group.create_dataset(short, data=values[:, :, vi], compression="gzip", shuffle=True)
            item.attrs.update(unit=descriptor.units[name], original_field=name, dimensions="time,station")
        metadata = handle.create_group("metadata")
        metadata.create_dataset("water_quality_class", data=classes.astype(object), dtype=text, compression="gzip")
        metadata.create_dataset("source_excel_row", data=source_rows, compression="gzip")
    elapsed = time.perf_counter() - started
    with h5py.File(h5_path, "r") as reopened:
        if set(reopened["water_quality"]) != set(aliases) or reopened["water_quality"][aliases[0]].shape != (len(times), len(stations)):
            raise RuntimeError("HDF5 独立回读验证失败")
        for vi, (name, short) in enumerate(zip(continuous, aliases)):
            np.testing.assert_allclose(reopened["water_quality"][short][()], values[:, :, vi], equal_nan=True)
            if reopened["water_quality"][short].attrs["unit"] != descriptor.units[name]:
                raise RuntimeError("HDF5 单位回读验证失败")
    records.append({"输入文件": str(INPUT), "输出文件": str(h5_path), "输入格式": "CSV", "输出格式": "HDF5", "变量数量": len(continuous), "记录数量": len(frame), "时间范围": [str(times.min().date()), str(times.max().date())], "空间信息": "无经纬度/CRS，未进行空间转换", "单位": {a: descriptor.units[n] for a, n in zip(aliases, continuous)}, "转换耗时_秒": elapsed, "是否成功": True, "错误原因": "", "SHA256": sha(h5_path)})

    json_path = OUTPUT / "json" / "water_quality_observations.json"
    started = time.perf_counter(); json_path.write_text(frame.to_json(orient="records", force_ascii=False), encoding="utf-8"); elapsed = time.perf_counter() - started
    reopened_json = pd.read_json(json_path, orient="records")
    if len(reopened_json) != len(frame) or list(reopened_json.columns) != list(frame.columns):
        raise RuntimeError("JSON 独立回读验证失败")
    for name in continuous:
        np.testing.assert_allclose(pd.to_numeric(reopened_json[name], errors="coerce"), pd.to_numeric(frame[name], errors="coerce"), equal_nan=True)
    records.append({"输入文件": str(INPUT), "输出文件": str(json_path), "输入格式": "CSV", "输出格式": "JSON", "变量数量": len(continuous), "记录数量": len(frame), "时间范围": [str(times.min().date()), str(times.max().date())], "空间信息": "无经纬度/CRS，未进行空间转换", "单位": {a: descriptor.units[n] for a, n in zip(aliases, continuous)}, "转换耗时_秒": elapsed, "是否成功": True, "错误原因": "", "SHA256": sha(json_path)})

    analysis = {"文件名": INPUT.name, "文件格式": descriptor.format, "记录数量": len(frame), "字段数量": len(frame.columns), "字段分析": field_report,
                "连续环境变量": continuous, "时间构造": f"使用完整的 {year}+{month} 构造月度 time；采样时间字段存在缺失，原值仍在 JSON 中保留",
                "空间识别": "缺少经度、纬度和 CRS，无法进行 GeoJSON/栅格等空间转换；未人为生成坐标", "输入SHA256": hashlib.sha256(content).hexdigest()}
    (OUTPUT / "input_analysis" / "data_recognition_report.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{**item, "可执行转换方法": "；".join(item["可执行转换方法"])} for item in field_report]).to_csv(OUTPUT / "input_analysis" / "field_analysis.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "reports" / "conversion_records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    report = f"""# EcoData Engine 1.0 真实环境数据库转换测试报告

## 1. 数据介绍

- 输入：`{INPUT}`
- CSV 记录数：{len(frame):,}；字段数：{len(frame.columns)}。
- 月度时间：{times.min().date()} 至 {times.max().date()}，共 {len(times)} 个月。
- 站点：{len(stations):,} 个“所在地区 + 断面名称”唯一组合。
- 连续变量：{', '.join(f'{a}（{descriptor.units[n]}）' for a, n in zip(aliases, continuous))}。
- 原数据无经度、纬度和 CRS，因此没有执行空间转换，也没有生成虚假坐标。
- 为避免只针对单表验证，另对 `manual_2016_2021_source.csv`、`monthly_all_basins_201601_202511.csv` 和 `section_metadata_observed_versions.csv` 执行识别兼容性测试，覆盖历史中文宽表、标准化英文月度面板及纯站点元数据表。识别矩阵位于 `input_analysis/representative_recognition_matrix.csv`。

## 2. 成功转换类型

1. CSV → NetCDF：成功，结构为 `time × station × variable`，保留单位、断面、地区、水质类别和来源行号。
2. CSV → HDF5：成功，`/water_quality/{', '.join(aliases)}` 分变量存储，含 time/station 坐标和属性。
3. CSV → JSON：成功，{len(frame):,} 条原始记录和全部 {len(frame.columns)} 个字段保留。
4. CSV → GeoJSON：未执行。原因：缺少空间坐标与 CRS。

## 3. 输出文件位置

- NetCDF：`{nc_path}`
- HDF5：`{h5_path}`
- JSON：`{json_path}`
- 字段识别：`{OUTPUT / 'input_analysis' / 'data_recognition_report.json'}`
- 逐格式质量记录：`{OUTPUT / 'reports' / 'conversion_records.json'}`

## 4. 转换前后结构对比

| 项目 | 原始 CSV | NetCDF | HDF5 | JSON |
|---|---|---|---|---|
| 结构 | 67,728 行宽表 | time({len(times)}) × station({len(stations)}) × variable({len(continuous)}) | 分变量二维 dataset | records 数组 |
| 连续变量 | 中文列名 | value + variable 坐标 | 每变量独立 dataset | 原字段 |
| 单位 | 列名中的 mg/L | unit(variable) | dataset 属性 unit | 列名保留 |
| 缺失值 | 空单元格 | NaN | NaN | null |
| 空间 | 无 | 明确记录无空间坐标 | 明确记录无空间坐标 | 无 |

## 5. 当前支持能力

EcoData Engine 能识别该真实水环境 CSV 的分类、时间、连续变量和来源字段，提取列名单位，构建科学数组结构，并对 NetCDF、HDF5、JSON 结果进行独立重新读取验证。三种转换的记录数、变量数、时间范围、空间状态、单位、耗时和 SHA256 均已记录。

## 6. 存在限制

- 原数据没有经纬度和 CRS，不能进行空间转换。
- `采样时间` 有缺失，因此科学数组采用完整的监测年份和监测月份构造月度 time；原始采样时间仍在 JSON 中保留。
- 不执行单位换算，只保留源列名明确给出的 `mg/L`。
- 不对缺失监测值插补，也不改变水质类别。
"""
    (OUTPUT / "reports" / "real_conversion_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "records": len(frame), "time": len(times), "stations": len(stations), "variables": aliases, "all_success": all(item["是否成功"] for item in records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
