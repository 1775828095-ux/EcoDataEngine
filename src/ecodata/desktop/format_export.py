"""Shared dataset/product export conversion for automated data_only & target_format delivery."""
from __future__ import annotations

import io
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import xarray as xr

SUPPORTED_OUTPUT_FORMATS = ("NetCDF", "HDF5-NetCDF", "GeoTIFF", "CSV", "TSV", "Parquet", "Excel", "JSON")

_EXTENSIONS = {
    "NetCDF": ".nc",
    "HDF5-NetCDF": ".h5",
    "GeoTIFF": ".tif",
    "CSV": ".csv",
    "TSV": ".tsv",
    "Parquet": ".parquet",
    "Excel": ".xlsx",
    "JSON": ".json",
}

_SKIP_CONVERSION_MARKERS = ("trial", "evaluation", "candidate", "station-baseline-scores")


def _primary_variable(dataset: xr.Dataset, variable: str | None = None) -> str:
    if variable and variable in dataset.data_vars:
        return variable
    preferred = [
        name for name in dataset.data_vars
        if name not in {"time_bounds", "time_qc", "source_availability", "uncertainty", "qc_flag"}
    ]
    if preferred:
        return preferred[0]
    if dataset.data_vars:
        return next(iter(dataset.data_vars))
    raise ValueError("输出数据集没有任何数据变量，无法转换格式")


def _clean_netcdf_attrs(dataset: xr.Dataset) -> xr.Dataset:
    from ecodata.io.structures import dumps

    clean = dataset.copy(deep=True)
    for attrs in [clean.attrs, *(v.attrs for v in clean.variables.values())]:
        for key, value in list(attrs.items()):
            if value is None or isinstance(value, (dict, tuple, list, bool, np.bool_)):
                attrs[key] = int(value) if isinstance(value, (bool, np.bool_)) else dumps(value)
    return clean


def _export_geotiff_bytes(dataset: xr.Dataset, variable: str) -> bytes:
    import rasterio
    from rasterio.io import MemoryFile
    from ecodata.io.structures import dumps, metadata, projected_coordinate_names, raster_plane, validate_geotiff

    ds = projected_coordinate_names(dataset.copy(deep=True))
    field = ds[variable]
    saved = metadata(ds)
    saved["export_variable"] = variable
    if "time" not in field.dims:
        ds.attrs["export_variable"] = variable
        raw, _, _ = _export_via_structure(ds, "GeoTIFF")
        return raw
    if ds.sizes["time"] == 1:
        sliced = ds.isel(time=0, drop=True)
        sliced.attrs["export_variable"] = variable
        raw, _, _ = _export_via_structure(sliced, "GeoTIFF")
        return raw

    # Multi-timestep grid: export multi-band GeoTIFF with ISO timestamps in band descriptions.
    _, transform, crs = raster_plane(ds.isel(time=0, drop=True), variable)
    x_name = ds.attrs.get("spatial_x") or ("lon" if "lon" in ds.coords else "x")
    y_name = ds.attrs.get("spatial_y") or ("lat" if "lat" in ds.coords else "y")
    ordered = field.transpose("time", y_name, x_name).sortby(x_name).sortby(y_name, ascending=False)
    cube = np.asarray(ordered.values, dtype="float64")
    bands, height, width = cube.shape
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=height,
            width=width,
            count=bands,
            dtype="float64",
            crs=crs,
            transform=transform,
            nodata=np.nan,
        ) as target:
            for idx in range(bands):
                target.write(cube[idx], idx + 1)
                target.set_band_description(idx + 1, pd.Timestamp(ds.time.values[idx]).isoformat())
            target.update_tags(ecodata_metadata=dumps(saved), export_variable=variable)
        content = memory.read()
    check = validate_geotiff(content)
    if check["valid_pixels"] != int(np.isfinite(cube).sum()):
        raise ValueError("GeoTIFF 多波段回读检查失败：有效像元数量与输入不一致")
    return content


def _export_via_structure(dataset: xr.Dataset, output_format: str) -> tuple[bytes, str, str]:
    from ecodata.io.structures import export_structure

    return export_structure(_clean_netcdf_attrs(dataset), output_format)


def export_dataset_as(dataset: xr.Dataset, stem: str, target_format: str, variable: str | None = None) -> tuple[bytes, str, dict]:
    """Convert an xarray Dataset to target_format with verified readback metadata."""
    if target_format not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"不支持的目标输出格式：{target_format}")
    primary = _primary_variable(dataset, variable)
    ext = _EXTENSIONS[target_format]
    target_name = f"{stem}{ext}"
    if target_format == "GeoTIFF":
        raw = _export_geotiff_bytes(dataset, primary)
    else:
        ds = dataset.copy(deep=True)
        if "spatial_x" not in ds.attrs and "lon" in ds.coords:
            ds.attrs["spatial_x"] = "lon"
        if "spatial_y" not in ds.attrs and "lat" in ds.coords:
            ds.attrs["spatial_y"] = "lat"
        ds.attrs["export_variable"] = primary
        raw, _, _ = _export_via_structure(ds, target_format)
    info = dict(
        name=target_name,
        dimensions=dict(dataset.sizes),
        fields=list(dataset.data_vars),
        format=target_format,
        units={k: v.attrs["units"] for k, v in dataset.data_vars.items() if "units" in v.attrs},
    )
    return raw, target_name, info


def _open_netcdf_bytes(raw: bytes) -> xr.Dataset:
    for engine in ("h5netcdf", "scipy"):
        try:
            with xr.open_dataset(io.BytesIO(raw), engine=engine) as opened:
                return opened.load()
        except Exception:
            continue
    raise ValueError("无法打开产物 NetCDF 进行格式转换")


def convert_result_outputs(result: dict, target_format: str, variable: str | None = None) -> dict:
    """Convert primary deliverable products inside a task result to user-selected target_format."""
    if not target_format or target_format == result.get("target_format"):
        return result
    if target_format not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"不支持的目标输出格式：{target_format}")

    artifact_names = {row["name"] for row in result.get("local", {}).get("artifacts", []) if row.get("name")}
    new_files = []
    converted_artifacts = []
    converted_map = {}

    for name, raw in result.get("files", []):
        p = PurePosixPath(name)
        if p.name == "station-baseline-scores.csv":
            # This table documents station coverage independently of the product format.
            new_files.append((name, raw))
            continue
        suffix = p.suffix.lower()
        is_primary = (name in artifact_names) or (
            suffix in {".nc", ".nc4", ".parquet", ".csv"} and not any(m in name for m in _SKIP_CONVERSION_MARKERS)
        )
        if not is_primary or suffix not in {".nc", ".nc4", ".parquet", ".csv"}:
            new_files.append((name, raw))
            continue
        stem = p.with_suffix("").as_posix()
        if suffix in {".nc", ".nc4"}:
            ds = _open_netcdf_bytes(raw)
        elif suffix == ".parquet":
            if target_format == "GeoTIFF":
                raise ValueError("站点/表格 Parquet 结果缺少规则网格坐标，无法直接转为 GeoTIFF；请选择 CSV/Excel/Parquet")
            frame = pd.read_parquet(io.BytesIO(raw))
            from ecodata.io.structures import table_dataset

            ds = table_dataset(frame)
        else:
            if target_format == "GeoTIFF":
                raise ValueError("表格 CSV 结果无法直接转为 GeoTIFF；请选择 CSV/Excel/Parquet")
            frame = pd.read_csv(io.BytesIO(raw))
            from ecodata.io.structures import table_dataset

            ds = table_dataset(frame)

        out_bytes, out_name, info = export_dataset_as(ds, stem, target_format, variable=variable)
        new_files.append((out_name, out_bytes))
        converted_artifacts.append(info)
        converted_map[name] = out_name

    if not converted_artifacts:
        return result

    existing_artifacts = [
        row for row in result.get("local", {}).get("artifacts", [])
        if row.get("name") not in converted_map
    ]
    result = dict(result)
    result["files"] = new_files
    result["target_format"] = target_format
    if isinstance(result.get("original_report"), list):
        from .gap_comparison import rename_default_file

        result["original_report"] = rename_default_file(
            result["original_report"], lambda name: converted_map.get(name, name))
    if result.get("grid_searches"):
        result["grid_searches"] = dict(result["grid_searches"])
        for key, search in result["grid_searches"].items():
            if delivery := search.get("group_delivery"):
                name = delivery["default_file"]
                result["grid_searches"][key] = dict(search, group_delivery=dict(
                    delivery, default_file=converted_map.get(name, name)))
    local = dict(result.get("local", {}))
    local["artifacts"] = [*converted_artifacts, *existing_artifacts]
    local["reason"] = f"{local.get('reason', '')} 已按用户指定输出为 {target_format}。".strip()
    result["local"] = local
    return result
