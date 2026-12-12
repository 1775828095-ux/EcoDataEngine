"""Prepare selected pairs with the original space, time and fusion engines."""
import hashlib
import io

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.models.alignment_bridge import spatial
from ecodata.models.scientific_schema import compare_units, convert_matched_field
from ecodata.spatial.regridding import (
    GridRegridder,
    RegridConfig,
    common_multi_grid,
    normalize_grid_axes,
    reproject_dataset_to_4326,
    require_target_grid,
    resolve_target_grid,
)
from ecodata.temporal.semantic import (
    SemanticTimeConfig,
    SemanticTimeResampler,
    normalize_frequency,
    recommend_time_frequency,
)

from .scan import AUTOMATIC_DEEP_READ_BYTES, read_selected

SPACE = {
    "raster_task.spatial.nearest": "nearest",
    "raster_task.spatial.bilinear": "bilinear",
    "spatial.regrid.conservative": "conservative",
}
TIME = {"temporal.semantic": "linear", "temporal.semantic.nearest": "nearest"}
REGISTERED_SPACE = "spatial.native_coordinates"
WEIGHTED = {"fusion.uncertainty_weighted.nearest":"nearest","fusion.uncertainty_weighted.bilinear":"bilinear"}
SPATIAL_SEEDS = ("spatial.blend", "spatial.residual_idw", "spatial.idw")


def fields(scan, task):
    from ecodata.recognition import recognise_file

    payloads = [read_selected(scan["rows"][i], limit=AUTOMATIC_DEEP_READ_BYTES) for i, _ in task["fields"]]
    datasets = [recognise_file(scan["rows"][i]["name"], raw, record_read_source=False)[0]
                for (i, _), raw in zip(task["fields"], payloads)]
    from ecodata.core.recovery import scan_dataset,coordinate_conflicts
    datasets=[scan_dataset(scan,index,ds)[0] for (index,_),ds in zip(task['fields'],datasets)]
    for (_,field),ds in zip(task['fields'],datasets):
        conflicts=coordinate_conflicts(ds,field) if field in ds else []
        if conflicts:raise ValueError(f'{field} 的变量级与数据集级定义冲突：'+ '、'.join(conflicts))
    return datasets, [hashlib.sha256(raw).hexdigest() for raw in payloads]


def conversion_task(scan, selections, action, unit_check):
    from ecodata.io.structures import FORMATS

    fields=[]
    for index,field in selections:
        fmt=scan["rows"][index]["format"]
        if fmt not in {*FORMATS,"HDF5","RDB","NOAA ISD","Shapefile"}:
            raise ValueError("原版结构转换器未登记此输入格式")
        fields.append(dict(index=index,name=field["name"],header=field.get("original_header",field["name"]),
                           unit=field["unit"],sheet=field.get("sheet")))
    labels=[scan["rows"][item["index"]]["format"] for item in fields]
    grid_formats={"NetCDF","GeoTIFF","HDF5","HDF5-NetCDF"}
    formats=[["format.netcdf"],["format.hdf5_netcdf"]] if any(fmt in grid_formats for fmt in labels) else [
        ["format.parquet"],["format.excel"]]
    if all(fmt in {"GeoJSON","Shapefile","Shapefile ZIP"} for fmt in labels):
        formats.append(["format.geojson"])
    if action=="convert_units":
        formats=[["units.harmonize",*recipe] for recipe in formats]
    return dict(action=action,route="structure_conversion",fields=fields,recipe_steps=formats,
                target_unit=unit_check.get("target_unit"))


def conversion_source(scan,index):
    from pathlib import PurePosixPath
    import zipfile
    from .scan import local_member

    row=scan["rows"][index]
    name=row["name"]
    if row["format"]!="Shapefile":
        with local_member(row) as path:
            return name,path.read_bytes()
    stem=PurePosixPath(name).with_suffix("").as_posix().casefold()
    members={PurePosixPath(item["name"]).suffix.casefold():item for item in scan["rows"]
             if item["ref"][0]==row["ref"][0] or not row["ref"][1] and not item["ref"][1]
             if PurePosixPath(item["name"]).with_suffix("").as_posix().casefold()==stem}
    required={".shp",".shx",".dbf",".prj"}
    if not required<=members.keys():
        raise ValueError("Shapefile 缺少原版读取器要求的同名配套文件")
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w") as archive:
        for suffix in sorted(required | (members.keys() & {".cpg"})):
            with local_member(members[suffix]) as path:
                archive.write(path,"source"+suffix)
    return "source.zip",buffer.getvalue()


def run_conversion(scan,task_id,task,folder,model_id,progress):
    from ecodata.io.structures import export_structure, read_structure
    from .table_unit_segments import convert
    files,artifacts,reports=[],[],[]
    output_formats=[]
    for index,recipe in enumerate(task["recipes"],1):
        if recipe not in task["recipe_steps"]:
            raise ValueError("转换方案未登记")
        targets={"format.netcdf":"NetCDF","format.hdf5_netcdf":"HDF5-NetCDF",
                 "format.parquet":"Parquet","format.excel":"Excel","format.geojson":"GeoJSON"}
        target=targets[recipe[-1]]
        output_formats.append(target)
        for position,source in enumerate(task["fields"],1):
            row=scan["rows"][source["index"]]
            input_name,content=conversion_source(scan,source["index"])
            with read_structure(input_name,content,record_read_source=False, excel_sheet=source.get("sheet")) as dataset:
                field=source["name"] if source["name"] in dataset else source["header"]
                if field not in dataset:
                    raise ValueError("原版读取器无法绑定扫描字段")
                segments = []
                if "units.harmonize" in recipe:
                    dataset, segments = convert(dataset, field, source, task["target_unit"])
                raw,exported,_=export_structure(dataset,target)
                name=f"conversion-{index}-source-{position}"+exported[exported.rfind("."):]
                with read_structure(name,raw,record_read_source=False) as restored:
                    if field not in restored or restored[field].shape!=dataset[field].shape:
                        raise ValueError("输出回读未保留所选字段和维度")
                    if "units.harmonize" in recipe:
                        np.testing.assert_allclose(dataset[field].values,restored[field].values,equal_nan=True)
                files.append((name,raw))
                artifacts.append(dict(name=name,dimensions=dict(dataset.sizes),fields=list(dataset.data_vars)))
                reports.append(dict(source_format=row["format"],target_format=target,field=field,
                                    target_unit=dataset[field].attrs.get("units"),methods=recipe,unit_segments=segments))
    return dict(files=files,source_formats=[scan["rows"][item["index"]]["format"] for item in task["fields"]],
                target_format=" / ".join(dict.fromkeys(output_formats)),original_report=reports,
                local=dict(artifacts=artifacts,reason="原版单位和格式转换完成，选中字段已回读核对。"))


def prepare(datasets, task):
    out = []
    variable = task["quantity"]
    metadata=task.get("field_metadata",[{} for _ in datasets])
    for dataset,(_,name),field in zip(datasets,task["fields"],metadata):
        header=field.get("original_header")
        if name not in dataset and header in dataset:
            dataset=dataset.rename({header:name})
        data=dataset[name].copy(deep=False)
        if data.dtype.kind not in "iuf":
            raw=data.values.astype(str)
            parsed=np.asarray(pd.to_numeric(raw.reshape(-1),errors="coerce")).reshape(raw.shape)
            if not np.isfinite(parsed).any() or np.any((np.char.strip(raw)!="") & ~np.isfinite(parsed)):
                raise ValueError("所选字段包含不能明确转换的数值")
            data=data.copy(data=parsed)
        if not data.attrs.get("units") and field.get("unit"):
            data.attrs=dict(data.attrs,units=field["unit"])
        if not data.attrs.get("temporal_semantics") and field.get("temporal_semantics"):
            data.attrs=dict(data.attrs,temporal_semantics=field["temporal_semantics"])
        if name != variable and variable in dataset:
            raise ValueError("标准变量名与现有字段冲突")
        input_unit = data.attrs.get("units")
        if input_unit != task["unit"]:
            if task.get("identity_basis")=="deepseek":
                from ecodata.engines.units import UnitEngine
                data=UnitEngine().convert(data,task["unit"])
            else:
                data = convert_matched_field(data, variable, task["unit"], verified_quantity=variable)
        qc = dataset.get("qc_flag")
        if qc is not None and qc.dims == data.dims:
            if not set(np.unique(qc.values.astype(str))) <= {"VALID","INVALID","MISSING"}:
                raise ValueError("质量标记含义未声明，不能自动用于对齐")
            data = data.where(qc == "VALID")
        for key in ("data_kind","spatial_semantics","temporal_semantics"):
            if key in dataset.attrs and key not in data.attrs:
                data.attrs[key] = dataset.attrs[key]
        data.attrs.setdefault("data_kind", "continuous" if data.dtype.kind == "f" else "unknown")
        names = [item for item in ("time_bounds","uncertainty","qc_flag")
                 if item in dataset and item!=name]
        if "station_id" in dataset and data.ndim==1 and "time" not in data.dims:
            names.extend(key for key in dataset.data_vars if key.casefold() in
                         {"station_id","time","time_utc","datetime","timestamp","date","longitude","latitude","lon","lat"}
                         and key!=name)
        bounds = dataset.time.attrs.get("bounds") if "time" in dataset else None
        if bounds and bounds in dataset and bounds != "time_bounds":
            if "time_bounds" in dataset:
                raise ValueError("时间区间边界定义冲突")
            dataset = dataset.rename({bounds:"time_bounds"})
            names.append("time_bounds")
        ds = dataset[[name, *names]].assign({name:data})
        if "uncertainty" in names and task["action"]=="fusion":
            uncertainty = ds.uncertainty
            report = compare_units(variable,task["unit"],variable,uncertainty.attrs.get("units") or input_unit)
            if report["status"] in {"equivalent","convertible"}:
                ds["uncertainty"] = (uncertainty*abs(report["scale"])).assign_attrs(units=task["unit"])
            else:
                ds = ds.drop_vars("uncertainty")
        if name != variable:
            ds = ds.rename({name:variable})
        ds[variable].attrs.update(physical_variable=variable)
        ds[variable].attrs.setdefault("physical_definition", variable)
        out.append(ds)
    return out


def _is_epsg4326(ds):
    from pyproj import CRS
    raw = ds.attrs.get("crs")
    return bool(raw) and CRS.from_user_input(raw).equals(CRS.from_epsg(4326))


def _ensure_4326_rectilinear(datasets, variable, *, method="bilinear"):
    out = []
    for ds in datasets:
        dims = set(ds[variable].dims) if variable in ds else set(ds.dims)
        if not _is_epsg4326(ds) and (
            ({"y", "x"} <= dims and ds.sizes.get("y", 0) >= 2 and ds.sizes.get("x", 0) >= 2)
            or ({"lat", "lon"} <= dims and ds.sizes.get("lat", 0) >= 2 and ds.sizes.get("lon", 0) >= 2)
        ):
            kind = ds[variable].attrs.get("data_kind", "continuous") if variable in ds else "continuous"
            resampling = "nearest" if (method == "nearest" or kind == "categorical") else "bilinear"
            out.append(reproject_dataset_to_4326(ds, variable, method=resampling))
        else:
            out.append(ds)
    return out


def grid_coordinates(datasets, *, target_grid=None, variable=None):
    from pyproj import CRS

    if any(not ds.attrs.get("crs") for ds in datasets):
        raise ValueError("重采样需要明确 CRS")
    if target_grid is not None and variable:
        datasets = _ensure_4326_rectilinear(datasets, variable)
    target_crs = CRS.from_user_input(datasets[0].attrs["crs"])
    grids = []
    for ds in datasets:
        renamed = ds.rename({"x":"lon","y":"lat"}) if {"x","y"} <= set(ds.dims) else ds
        grids.append(renamed.assign_attrs(spatial_x="lon",spatial_y="lat"))
    if not all({"lat","lon"} <= set(ds.dims) for ds in grids):
        raise ValueError("栅格重投影需要可绑定到原版规则轴的坐标")
    restore = {"lon":"x","lat":"y"} if target_crs.is_projected and target_grid is None and same_crs(datasets) else {}
    return grids, restore


def same_crs(datasets):
    from pyproj import CRS
    if not datasets:
        return True
    first = CRS.from_user_input(datasets[0].attrs["crs"])
    return all(first.equals(CRS.from_user_input(ds.attrs["crs"])) for ds in datasets[1:])


def grid_plan(datasets, variable, conservative):
    if len(datasets) > 2:
        base, _, target = common_multi_grid(datasets, variable, conservative)
        return base, None, target
    from ecodata.spatial.regridding import common_pair_grid
    return common_pair_grid(datasets,variable,conservative)


def spatial_methods(datasets, variable, *, target_grid=None):
    supports = {ds[variable].attrs.get("spatial_semantics") for ds in datasets}
    kinds = {ds[variable].attrs.get("data_kind") for ds in datasets}
    if supports <= {"cell_mean", "flux"} and kinds == {"continuous"}:
        methods = ["spatial.regrid.conservative"]
    elif supports <= {"grid_estimate", "point"}:
        methods = ["raster_task.spatial.nearest"]
        if kinds == {"continuous"}:
            methods.append("raster_task.spatial.bilinear")
    elif supports == {"categorical"} or kinds == {"categorical"} and None not in supports:
        methods = ["raster_task.spatial.nearest"]
    else:
        raise ValueError("空间支持未声明，或单元均值/通量与点估计不宜按同一种规则重采样")
    working = datasets
    if target_grid is not None or not same_crs(datasets):
        if methods[0] == "spatial.regrid.conservative" or target_grid is not None or len(datasets) > 2:
            working = _ensure_4326_rectilinear(datasets, variable, method="nearest" if "nearest" in methods[0] else "bilinear")
    if target_grid is not None:
        resolve_target_grid(working, target_grid)
        return methods
    if same_crs(working):
        if len(working) >= 2:
            common_multi_grid(working, variable, methods[0]=="spatial.regrid.conservative")
        else:
            normalize_grid_axes(working[0])
    else:
        if methods[0]=="spatial.regrid.conservative":
            raise ValueError("跨投影单元均值或通量需原版守恒适配及明确目标网格")
        from ecodata.io.structures import raster_plane
        for ds in working:
            if set(ds[variable].dims)-{"time","lat","lon"}:
                raise ValueError("原版跨投影重采样只支持平面或时间序列栅格")
            ds = ds.isel(time=0,drop=True) if "time" in ds[variable].dims else ds
            raster_plane(ds,variable)
    return methods


def clock(ds):
    if "time" not in ds.coords or not np.issubdtype(ds.time.dtype, np.datetime64):
        raise ValueError("缺少可比较的日期时间轴")
    time = pd.DatetimeIndex(ds.time.values).as_unit("ns")
    if time.hasnans or not time.is_monotonic_increasing or time.has_duplicates:
        raise ValueError("时间轴必须递增且不重复")
    return time


def time_plan_info(datasets, variable, *, target_frequency=None, physical_quantity=None):
    times = [clock(ds) for ds in datasets]
    steps = [np.diff(axis.asi8) for axis in times]
    if target_frequency is None and not all(len(step) and (step == step[0]).all() for step in steps):
        raise ValueError("自动选择时间分辨率需要规则采样轴")
    if len(times) >= 2 and max(t[0] for t in times) > min(t[-1] for t in times):
        raise ValueError("没有共同时间覆盖")
    if target_frequency:
        frequency = normalize_frequency(target_frequency)
        origin = "user_specified"
        reason = f"按用户指定的目标时间分辨率 {frequency} 输出"
    else:
        frequency, reason = recommend_time_frequency(datasets, variable, physical_quantity=physical_quantity)
        origin = "data_recommended"
    semantics = {ds[variable].attrs.get("temporal_semantics") for ds in datasets}
    if semantics == {"instantaneous"}:
        methods = list(TIME)
    elif len(semantics) == 1 and semantics <= {"mean", "accumulation"}:
        methods = ["temporal.semantic"]
        if len(datasets) >= 2:
            starts = [pd.Timestamp(ds.time_bounds.values[0,0]) for ds in datasets if "time_bounds" in ds]
            step = max(s[0] for s in steps) if all(len(s) for s in steps) else None
            if len(starts) != len(datasets) or (target_frequency is None and step and any((starts[0]-s).value % step for s in starts[1:])):
                raise ValueError("均值或累计数据须有一致的目标统计区间边界")
        counts = [len(t) for t in times]
        if any(count * count > 4_000_000 for count in counts):
            raise ValueError("原版有界重采样需要较短的时间子集")
    else:
        raise ValueError("两源须有相同且已声明的时间统计语义")
    for ds in datasets:
        SemanticTimeResampler(SemanticTimeConfig(frequency, variable)).validate_input(EcoDataBundle(ds))
    return frequency, methods, origin, reason


def time_plan(datasets, variable, *, target_frequency=None, physical_quantity=None):
    frequency, methods, _, _ = time_plan_info(
        datasets, variable, target_frequency=target_frequency, physical_quantity=physical_quantity
    )
    return frequency, methods


def methods(datasets, task, *, target_frequency=None):
    variable = task["quantity"]
    action = task["action"]
    datasets = prepare(datasets, task)
    req_freq = target_frequency or task.get("target_time_frequency") or task.get("target_frequency")
    if action == "align_time":
        if all(ds[variable].ndim==1 and "time" not in ds[variable].dims for ds in datasets):
            return table_time_plan(datasets,variable)[1]
        freq, options, origin, reason = time_plan_info(
            datasets, variable, target_frequency=req_freq, physical_quantity=task.get("quantity")
        )
        task["target_time_frequency"] = freq
        task["time_frequency_origin"] = origin
        task["time_frequency_reason"] = reason
        return options
    target_grid = task.get("target_grid")
    if action == "align_space":
        grids, _ = grid_coordinates(datasets, target_grid=target_grid, variable=variable)
        return spatial_methods(grids, variable, target_grid=target_grid)
    static_pair = all("time" not in ds[variable].dims for ds in datasets)
    if static_pair:
        task["static_pair"] = True
    if len(datasets) == 2 and all("uncertainty" in ds for ds in datasets):
        from ecodata.fusion.alignment import fusion_compatibility
        weighted_check = fusion_compatibility(datasets,variable)
        if weighted_check["ready"]:
            task["weighted_methods"] = list(WEIGHTED)
            if static_pair and target_grid is None:
                return []
    prepared_grids = _ensure_4326_rectilinear(datasets, variable) if (target_grid is not None or not same_crs(datasets) or any(not _is_epsg4326(d) and {"y", "x"} <= set(d[variable].dims) for d in datasets)) else datasets
    grids = [spatial(ds, variable)[0] for ds in prepared_grids]
    if static_pair and all(set(ds[variable].dims)=={"lat","lon"} and
                           ds[variable].attrs.get("data_kind")=="continuous" for ds in grids):
        return spatial_methods(grids, variable, target_grid=target_grid)
    sem = {ds[variable].attrs.get("temporal_semantics") for ds in grids}
    if sem != {"instantaneous"}:
        raise ValueError("通用空间试跑需要已确认的瞬时口径；日累计降水和合成卫星走各自适配")
    if any(ds[variable].attrs.get("data_kind") != "continuous" for ds in grids):
        raise ValueError("原版多源变异评分需要连续物理量")
    if any("time" not in ds[variable].dims for ds in grids):
        raise ValueError("原版变异评分需要已确认的时间轴，静态场可在提供有效 uncertainty 后使用反方差融合")
    native_freqs = []
    for ds in grids:
        c = clock(ds)
        diffs = np.diff(c.asi8)
        if len(diffs) and (diffs == diffs[0]).all():
            native_freqs.append(normalize_frequency(pd.tseries.frequencies.to_offset(pd.Timedelta(diffs[0], unit="ns")).freqstr))
        else:
            native_freqs.append(None)
    need_time = (not common_times(grids).size) or (
        req_freq is not None and any(nf != normalize_frequency(req_freq) for nf in native_freqs)
    )
    if need_time:
        frequency, time_methods, origin, reason = time_plan_info(
            grids, variable, target_frequency=req_freq, physical_quantity=task.get("quantity")
        )
        if max(clock(ds)[0] for ds in grids).ceil(frequency) > min(clock(ds)[-1] for ds in grids):
            raise ValueError("共同范围内没有目标时间标签")
        task["target_time_frequency"] = frequency
        task["time_frequency_origin"] = origin
        task["time_frequency_reason"] = reason
        task["time_methods"] = time_methods
    rectilinear = all(ds.lat.dims == ("lat",) and ds.lon.dims == ("lon",) for ds in grids)
    if rectilinear:
        return spatial_methods(grids, variable, target_grid=target_grid)
    if any(ds[variable].attrs.get("spatial_semantics") not in {"grid_estimate", "point"} for ds in grids):
        raise ValueError("曲线网格试跑需要确认点估计的空间支持")
    from ecodata.algorithms.spatial_fusion_task import positions
    xy = [positions(ds)[0] for ds in grids]
    if np.any(np.maximum(xy[0].min(axis=0),xy[1].min(axis=0)) >
              np.minimum(xy[0].max(axis=0),xy[1].max(axis=0))):
        raise ValueError("投影转换后两份资料空间范围不重叠")
    return [REGISTERED_SPACE]


def table_clock(values):
    return pd.to_datetime(values.astype(str).str.replace("_","T",n=1),format="mixed",
                          errors="raise",utc=True).dt.tz_localize(None)


def table_time_plan(datasets, variable):
    from ecodata.io.structures import table_frame

    time_fields, intervals = [], []
    for ds in datasets:
        frame = table_frame(ds)
        axes = [name for name in frame if name.casefold() in {"time","time_utc","datetime","timestamp","date"}]
        if len(axes)!=1 or "station_id" not in frame or ds[variable].attrs.get("temporal_semantics")!="instantaneous":
            raise ValueError("站点表需要明确 station_id、唯一时间列及瞬时观测口径")
        frame[axes[0]] = table_clock(frame[axes[0]])
        if frame.duplicated(["station_id",axes[0]]).any():
            raise ValueError("站点表存在重复时刻")
        steps = [np.diff(pd.DatetimeIndex(group[axes[0]]).as_unit("ns").sort_values().asi8)
                 for _, group in frame.groupby("station_id")]
        intervals.extend(step[0] for step in steps if len(step) and (step==step[0]).all())
        if not steps or any(not len(step) or (step!=step[0]).any() for step in steps):
            raise ValueError("站点表未确认规则采样间隔")
        time_fields.append(axes[0])
    frequency = pd.tseries.frequencies.to_offset(pd.Timedelta(max(intervals),unit="ns")).freqstr
    return (frequency,time_fields),["temporal.wide_table_interpolation"]


def common_times(datasets):
    out = clock(datasets[0])
    for ds in datasets[1:]:
        out = out.intersection(clock(ds))
    return out


def apply_space(datasets, variable, method, *, target_grid=None):
    method = SPACE[method]
    if target_grid is not None:
        working = _ensure_4326_rectilinear(datasets, variable, method=method)
        target = resolve_target_grid(working, target_grid)
        cfg = RegridConfig(method, tuple(target.lat.values), tuple(target.lon.values), variable)
        out = []
        transforms = []
        for ds in working:
            converted = GridRegridder(cfg).apply(EcoDataBundle(ds))
            aligned = converted.data.dataset
            if not np.isfinite(aligned[variable]).any():
                raise ValueError("按目标网格对齐后共同范围没有有效像元")
            if "time_bounds" in ds:
                aligned["time_bounds"] = ds.time_bounds
            require_target_grid(aligned, target, variable)
            out.append(aligned)
            transforms.append(converted.record.as_dict())
        return out, dict(target_source=0, target_grid=target_grid, transforms=transforms)
    if not same_crs(datasets):
        if len(datasets) == 2 and method != "conservative":
            from ecodata.fusion.alignment import reproject_fields
            base, source = [normalize_grid_axes(ds)[0] for ds in datasets]
            aligned, report = reproject_fields(source,base,(variable,),method)
            if not np.isfinite(aligned[variable]).any():
                raise ValueError("投影转换后没有共同有效像元")
            if "time_bounds" in source:
                aligned["time_bounds"] = source.time_bounds
            return [base,aligned],dict(target_source=1,transform=report,target_policy="first_source_crs")
        datasets = _ensure_4326_rectilinear(datasets, variable, method=method)
    base, grids, target = common_multi_grid(datasets, variable, method=="conservative")
    cfg = RegridConfig(method, tuple(base.lat.values), tuple(base.lon.values), variable)
    out = []
    transforms = []
    for idx, source in enumerate(grids):
        if idx == target:
            out.append(base)
            continue
        converted = GridRegridder(cfg).apply(EcoDataBundle(source))
        aligned = converted.data.dataset
        if not np.isfinite(aligned[variable]).any():
            raise ValueError("对齐后的共同范围没有有效像元")
        if "time_bounds" in source:
            aligned["time_bounds"] = source.time_bounds
        out.append(aligned)
        transforms.append(converted.record.as_dict())
    return out, dict(target_source=target+1, transform=transforms[0] if len(transforms)==1 else transforms)


def apply_time(datasets, variable, method, *, target_frequency=None, physical_quantity=None):
    frequency, _ = time_plan(
        datasets, variable, target_frequency=target_frequency, physical_quantity=physical_quantity
    )
    transformed = [SemanticTimeResampler(SemanticTimeConfig(frequency, variable, TIME[method])).apply(EcoDataBundle(ds))
                   for ds in datasets]
    out = [item.data.dataset for item in transformed]
    if len(out) >= 2:
        times = common_times(out)
        if not len(times):
            raise ValueError("重采样后没有共同时间标签")
        out = [ds.sel(time=times) for ds in out]
    return out, dict(frequency=frequency,
        interpolation=TIME[method], transforms=[item.record.as_dict() for item in transformed])


def artifact(ds, name, variable):
    from ecodata.algorithms.autonomous_decision import clean

    cleaned = clean(ds)
    if "time_bounds" in ds and np.issubdtype(ds.time.dtype, np.datetime64):
        encoding = "seconds since 1970-01-01"
        cleaned.time.encoding["units"] = encoding
        cleaned.time_bounds.encoding["units"] = encoding
    raw = bytes(cleaned.to_netcdf(engine="h5netcdf"))
    with xr.open_dataset(io.BytesIO(raw)) as opened:
        xr.testing.assert_allclose(ds[variable], opened[variable])
        for key in ("uncertainty", "time_bounds", "time_qc", "ecodata_gap_donor", "ecodata_gap_interpolated"):
            if key in ds:
                xr.testing.assert_allclose(ds[key],opened[key])
    return (name,raw), dict(name=name,dimensions=dict(ds.sizes),fields=list(ds.data_vars),
                            units={key:val.attrs["units"] for key,val in ds.data_vars.items() if "units" in val.attrs})


def alignment_mutations(graphs,registry,components,allow_interpolation=False):
    from copy import deepcopy
    for item in graphs:
        edits=0
        for index,node in enumerate(item['graph']['nodes']):
            if node['algorithm'] not in components:continue
            category=registry.get(node['algorithm']).spec.category
            for op,contract in components.items():
                if op==node['algorithm'] or registry.get(op).spec.category!=category:continue
                child=deepcopy(item['graph']);child['nodes'][index]['algorithm']=op
                yield child;edits+=1
                if edits>=4:break
            if edits>=4:break
            if allow_interpolation and 'temporal_interpolation' in components[node['algorithm']]['parameter_domains']:
                child=deepcopy(item['graph'])
                params=child['nodes'][index].setdefault('parameters',{})
                params['temporal_interpolation']='nearest' if params.get('temporal_interpolation','linear')=='linear' else 'linear'
                yield child;edits+=1
            if edits>=4:break


def graph_trial_error(error):
    """Carry edge diagnostics into the existing desktop trial report."""
    report = getattr(error, "report", None) or getattr(error, "details", None) or {}
    from ecodata.algorithms.registered_graph import failure_feedback
    result = {"reason": str(error), "failure": failure_feedback(error)}
    if report.get("connection_attempts"):
        result["connection_attempts"] = report["connection_attempts"]
    return result


def revise_alignment(task_id, registry, context, folder, failed, evaluate):
    from ecodata.algorithms.registered_graph import apply_prepared_recommendation

    def trial(proposal):
        result = evaluate(proposal["graph"], "deepseek_repair")
        return {key: value for key, value in result.items() if key in {"graph", "status", "reason", "failure"}}

    request = dict(task=task_id, operation="alignment")
    if context.parameters.get("target_time_frequency"):
        request["target_time_frequency"] = context.parameters["target_time_frequency"]
    feedback = {key: value for key, value in failed.items() if key in {"graph", "status", "reason", "failure"}}
    apply_prepared_recommendation(registry, context, request, folder, trial=trial, initial_failure=feedback)


def run_time_graphs(scan,task_id,task,datasets,graphs,pipeline,folder=None):
    from ecodata.core.exceptions import EcoDataError
    from ecodata.algorithms.contracts import AlgorithmContext
    from .recommendations import alignment_graph_components, validate_graph_option

    variable=task['quantity']
    req_freq = task.get('target_time_frequency') or task.get('target_frequency')
    frequency,methods=time_plan(datasets,variable,target_frequency=req_freq,physical_quantity=variable)
    baseline,_=apply_time(datasets,variable,methods[0],target_frequency=frequency,physical_quantity=variable)
    times=clock(baseline[0])
    components=alignment_graph_components(pipeline.registry,per_source_time=True)
    protocol=dict(source_count=1,variable=variable)
    trials=[]; best=None; best_score=-1.
    def evaluate(graph,origin):
        nonlocal best,best_score
        try:
            checked=validate_graph_option(dict(graph=graph),protocol)['graph']
            products=[];traces=[];resolved=[]
            for source,target in zip(datasets,baseline,strict=True):
                ctx=AlgorithmContext((EcoDataBundle(source),),variable,'continuous',
                    model_constraints=dict(unit=task['unit']),parameters=dict(target_time_frequency=frequency))
                result=pipeline.run_graph(ctx,checked,auto_bridge=True)
                ds=result.data.dataset
                if not clock(ds.sel(time=slice(times[0],times[-1]))).equals(times):
                    from ecodata.algorithms.dag import DAGError
                    raise DAGError("Output timestamps differ from required target time axis",
                                   details=dict(kind="output_contract", step=checked["output"],
                                                actual_inputs=dict(time_count=ds.sizes.get("time")),
                                                expected_inputs=dict(time_count=len(times), frequency=frequency)))
                ds=ds.sel(time=times)
                reference=target[variable]
                xr.align(ds[variable],reference,join='exact')
                if (set(ds[variable].dims)!=set(reference.dims) or ds[variable].attrs.get('units')!=task['unit']
                        or ds[variable].attrs.get('temporal_semantics')!=reference.attrs.get('temporal_semantics')):
                    raise ValueError('Output field conflicts with alignment contract')
                if 'time_bounds' in target and ('time_bounds' not in ds or not ds.time_bounds.equals(target.time_bounds)):
                    raise ValueError('Output interval bounds differ from alignment contract')
                products.append(ds);traces.append(result.report['trace']);resolved.append(result.report['graph'])
            score=sum(int(np.isfinite(ds[variable]).sum()) for ds in products)
            trials.append(dict(origin=origin,graph=checked,executed_graphs=resolved,status='PASS',finite_values=score,traces=traces))
            if score>best_score:best_score=score;best=products
        except (EcoDataError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            trials.append(dict(origin=origin,graph=graph,status='REJECTED',**graph_trial_error(exc)))
        return trials[-1]
    for item in graphs:
        evaluate(item.get('requested_graph', item['graph']), 'recommendation')
    if best is None and folder is not None and trials:
        context = AlgorithmContext((EcoDataBundle(datasets[0]),), variable, 'continuous',
                                   parameters=dict(target_time_frequency=frequency),
                                   model_constraints=dict(unit=task['unit']))
        revise_alignment(task_id, pipeline.registry, context, folder, trials[-1], evaluate)
    for child in alignment_mutations(graphs,pipeline.registry,components,len(methods)>1):evaluate(child,'mutation')
    if best is None:raise ValueError('No valid time alignment graph: '+str([row.get('reason') for row in trials]))
    files=[];artifacts=[]
    for index,ds in enumerate(best,1):
        file,info=artifact(ds,f'aligned-source-{index}.nc',variable);files.append(file);artifacts.append(info)
    report=dict(task=task_id,operation='align_time',frequency=frequency,trials=trials,
                selection='maximum finite coverage on fixed target; first recommendation wins ties')
    return dict(files=files,local=dict(artifacts=artifacts,native_ready=False,reason='各来源已按共同时间轴回读'),
                grid_searches={},original_report=[report],search=None,target_format='NetCDF',
                source_formats=[scan['rows'][i]['format'] for i,_ in task['fields']])


def run(scan, task_id, task, folder, model_id, progress):
    from ecodata.algorithms.platform_search import SearchInput, with_frozen_graphs
    from .local_search import pareto_comparison, submit
    from .result_summary import ranked_candidates
    from .service import fusion_evidence

    datasets, hashes = fields(scan, task)
    variable = task["quantity"]
    datasets = prepare(datasets, task)
    if task["action"] == "fusion" and len(set(hashes)) != len(hashes):
        raise ValueError("同一内容不能作为多个独立来源")
    target_grid = task.get("target_grid")
    from .gap_comparison import MODEL_IDS
    if model_id in MODEL_IDS and task["action"] == "fusion" and len(datasets) == 2:
        from .wrf_grid_gaps import run as run_grid_gaps, static_references

        if all(set(ds[variable].dims) == {"lat", "lon"} for ds in datasets):
            task = dict(task, **static_references(scan, task, datasets[0], variable))
        if (task.get("dual_source_gap_recovery") or not np.isfinite(datasets[0][variable]).all()) and all(
                set(ds[variable].dims) in ({"lat", "lon"}, {"lat", "lon", "time"}) for ds in datasets):
            return run_grid_gaps(scan, task_id, task, datasets, folder, progress, model_id=model_id)
    if target_grid is not None or (task["action"] == "fusion" and any(not _is_epsg4326(d) and {"y", "x"} <= set(d[variable].dims) for d in datasets)):
        datasets = _ensure_4326_rectilinear(datasets, variable)
    raw_prepared = datasets
    restore_axes = {}
    static_pair = all("time" not in ds[variable].dims for ds in datasets)
    from ecodata.algorithms.registered_graph import has_recommender
    graphs=task.get('recommended_graphs') or []
    autonomous=(has_recommender() or bool(graphs)) and task['action']=='fusion'
    has_spatial_search = autonomous or any(any(step in SPATIAL_SEEDS for step in recipe) for recipe in task["recipes"])
    if task["action"] == "fusion" and has_spatial_search:
        converted = [spatial(ds, variable) for ds in datasets]
        datasets = [ds for ds, _ in converted]
        coordinate_reports = [ops for _, ops in converted]
    else:
        coordinate_reports = []
        if task["action"] == "align_space":
            datasets, restore_axes = grid_coordinates(datasets, target_grid=target_grid, variable=variable)
    files, artifacts, reports, searches = [], [], [], {}
    seeds_by_method = {}
    recipes=task["recipes"]
    if task['action']=='align_time' and all('time' in ds[variable].dims for ds in datasets):
        from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
        from ecodata.algorithms.platform_search import platform_registry
        if not graphs:
            graphs=[dict(graph=dict(nodes=[dict(id='aligned',algorithm='temporal.semantic_resample',
                parents=['source:0'],parameters=dict(temporal_interpolation=TIME[method]))],output='aligned'))
                for recipe in recipes for method in recipe if method in TIME]
        if graphs:
            return run_time_graphs(scan,task_id,task,datasets,graphs,UnifiedAlgorithmPipeline(platform_registry()),folder=folder)
    if graphs:
        if task['action'] in {'align_space','align_time','convert_units'}:
            from ecodata.algorithms.contracts import AlgorithmContext
            from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.core.schemas import EcoDataBundle
            registry = platform_registry()
            pipeline = UnifiedAlgorithmPipeline(registry)
            bundles = tuple(EcoDataBundle(ds) for ds in raw_prepared)
            tlat = tlon = None
            if target_grid is not None:
                tgt = resolve_target_grid(raw_prepared, target_grid)
                tlat = tuple(float(v) for v in tgt.lat.values)
                tlon = tuple(float(v) for v in tgt.lon.values)
            elif len(raw_prepared) >= 2 and all({'lat','lon'}.issubset(d.coords) for d in raw_prepared) and same_crs(raw_prepared):
                try:
                    base_g, _, _ = grid_plan(raw_prepared, variable, False)
                    tlat = tuple(float(v) for v in base_g.lat.values)
                    tlon = tuple(float(v) for v in base_g.lon.values)
                except Exception:
                    if task['action']=='align_space':raise
            elif len(raw_prepared) == 1 and {'lat', 'lon'}.issubset(raw_prepared[0].coords):
                norm_g, _ = normalize_grid_axes(raw_prepared[0])
                tlat = tuple(float(v) for v in norm_g.lat.values)
                tlon = tuple(float(v) for v in norm_g.lon.values)
            unit = task.get('unit') or (raw_prepared[0][variable].attrs.get('units') if variable in raw_prepared[0] else None)
            ctx_params = {'target_time_frequency': task['target_time_frequency']} if task.get('target_time_frequency') else {}
            ctx = AlgorithmContext(bundles, variable, 'continuous', target_lat=tlat, target_lon=tlon,
                                   parameters=ctx_params,
                                   model_constraints={k: v for k, v in (('unit', unit), ('nonnegative', False)) if v is not None})
            for index, item in enumerate(graphs, 1):
                from ecodata.core.exceptions import EcoDataError
                from .recommendations import alignment_graph_components,validate_graph_option
                components=alignment_graph_components(registry)
                protocol=dict(source_count=len(bundles),variable=variable)
                candidates=[('recommendation', item.get('requested_graph', item['graph']))]
                candidates.extend(('mutation',child) for child in alignment_mutations([item],registry,components))
                trials=[]; best_score=-1; res=None
                def evaluate(graph, origin):
                    nonlocal res, best_score
                    try:
                        checked=validate_graph_option(dict(graph=graph),protocol)['graph']
                        harmonized_targets = [n.get('parameters', {}).get('target_unit') for n in checked.get('nodes', ())
                                              if n.get('algorithm') == 'units.harmonize' and n.get('parameters', {}).get('target_unit')]
                        effective_unit = harmonized_targets[-1] if (harmonized_targets and (task.get('single_source') or task['action'] == 'convert_units')) else unit
                        run_ctx = ctx if effective_unit == unit else AlgorithmContext(
                            ctx.sources, ctx.variable, ctx.semantic_type, target_lat=ctx.target_lat, target_lon=ctx.target_lon,
                            parameters=ctx.parameters,
                            model_constraints={**ctx.model_constraints, 'unit': effective_unit},
                        )
                        candidate=pipeline.run_graph(run_ctx,checked,auto_bridge=True)
                        out=candidate.data.dataset
                        if task['action']=='align_space' and tlat is not None and (
                            not np.array_equal(out.lat,tlat) or not np.array_equal(out.lon,tlon)):
                            from ecodata.algorithms.dag import DAGError
                            raise DAGError("Output differs from target spatial grid",
                                           details=dict(kind="output_contract", step=checked["output"],
                                               actual_inputs=dict(dimensions=dict(out[variable].sizes), crs=out.attrs.get("crs")),
                                               expected_inputs=dict(grid_shape=[len(tlat), len(tlon)])))
                        if effective_unit and out[variable].attrs.get('units')!=effective_unit:
                            from ecodata.algorithms.dag import DAGError
                            raise DAGError("Output unit differs from target unit",
                                           details=dict(kind="output_contract", step=checked["output"],
                                               actual_inputs=dict(unit=out[variable].attrs.get("units")),
                                               expected_inputs=dict(unit=effective_unit)))
                        score=float(np.isfinite(out[variable]).mean())
                        trials.append(dict(origin=origin,graph=checked,executed_graph=candidate.report['graph'],
                                           status='PASS',coverage=score,connection=candidate.report["connection"]))
                        if score>best_score:res=candidate;best_score=score
                    except (EcoDataError,ValueError,TypeError,KeyError,RuntimeError) as exc:
                        trials.append(dict(origin=origin,graph=graph,status='REJECTED',**graph_trial_error(exc)))
                    return trials[-1]
                for origin, graph in candidates:
                    evaluate(graph, origin)
                if res is None:
                    revise_alignment(task_id, registry, ctx, folder/f"alignment-{index}", trials[0], evaluate)
                if res is None:raise ValueError('No valid alignment graph: '+str(trials))
                ds = res.data.dataset.copy()
                ds.attrs = {k: int(v) if isinstance(v, (bool, np.bool_)) else v for k, v in ds.attrs.items()}
                for var in ds.data_vars:
                    ds[var].attrs = {k: int(v) if isinstance(v, (bool, np.bool_)) else v for k, v in ds[var].attrs.items()}
                if restore_axes:
                    ds = ds.rename(restore_axes).assign_attrs(spatial_x="x",spatial_y="y")
                file, info = artifact(ds, f"method-{index}-product-1.nc", variable)
                files.append(file)
                artifacts.append(info)
                reports.append(dict(task=task_id, operation=task["action"], graph=res.report.get("graph"), trials=trials,quality=res.report.get("quality")))
            return dict(files=files, local=dict(artifacts=artifacts, native_ready=False,
                reason="按 DeepSeek 提交的跨库算子图（含自动形态桥接与质量门控）生成对齐/预处理产物。"),
                grid_searches=searches, original_report=reports, search=None, target_format="NetCDF",
                source_formats=[scan["rows"][i]["format"] for i,_ in task["fields"]])
        if task['action']!='fusion':
            raise ValueError('必须先核验两源的时空准备条件，才能执行已选图')
        conservative='spatial.regrid.conservative'
        base_space = conservative if task.get('methods')==[conservative] else REGISTERED_SPACE
        recipes=[[task['time_methods'][0], base_space]] if task.get('time_methods') else [[base_space]]
    for recipe in recipes:
        alignments = tuple(step for step in recipe if step not in (*SPATIAL_SEEDS,"units.harmonize","format.normalize"))
        seeds_by_method.setdefault(alignments, [])
        for seed in recipe:
            if seed in SPATIAL_SEEDS and seed not in seeds_by_method[alignments]:
                seeds_by_method[alignments].append(seed)
    for index,(alignments,seeds) in enumerate(seeds_by_method.items(),1):
        method = alignments[-1]
        process = dict(method=method, name=alignments, coordinate_adaptation=coordinate_reports)
        trial_path=None
        estimation_target = None
        working = datasets
        if len(alignments)>1:
            working,time_report = apply_time(
                working,variable,alignments[0],
                target_frequency=task.get("target_time_frequency") or task.get("target_frequency"),
                physical_quantity=variable,
            )
            process["time_alignment"] = time_report
        if method in WEIGHTED and autonomous:
            # Preserve both actual sources. The public prepared-data service,
            # not a legacy complete weighted recipe, selects and runs the graph.
            output=working
            if static_pair:
                from ecodata.fusion.alignment import reproject_fields
                other, step=reproject_fields(working[1],working[0],(variable,"uncertainty"),WEIGHTED[method])
                output=[working[0],other]
                process["transform"]=step
            process['deferred_graph_selection']=True
        elif method in WEIGHTED:
            from ecodata.fusion.alignment import align_and_fuse
            aligned_working = working if len(alignments)>1 else raw_prepared
            if target_grid is not None:
                w_method = "raster_task.spatial.nearest" if WEIGHTED[method] == "nearest" else "raster_task.spatial.bilinear"
                aligned_working, space_report = apply_space(aligned_working, variable, w_method, target_grid=target_grid)
                process.update(space_report)
            fused,report = align_and_fuse(aligned_working,variable,method=WEIGHTED[method])
            output = [fused.dataset]
            process["transform"] = report
            from ecodata.evaluation.blocked_confirmation import engineering_review
            process['recommendation_review']=engineering_review(output[0],variable)
        elif method in SPACE:
            if len(working) == 1:
                if target_grid is not None:
                    output, report = apply_space(working, variable, method, target_grid=target_grid)
                else:
                    norm_one, _ = normalize_grid_axes(working[0])
                    output, report = [norm_one], dict(target_source=1, single_source=True)
            else:
                output, report = apply_space(working, variable, method, target_grid=target_grid)
            process.update(report)
        elif method == "units.harmonize" and len(working) == 1:
            output, report = working, dict(target_source=1, single_source=True, unit=task["unit"])
            process.update(report)
        elif method in TIME:
            output, report = apply_time(
                datasets, variable, method,
                target_frequency=task.get("target_time_frequency") or task.get("target_frequency"),
                physical_quantity=variable,
            )
            process.update(report)
        elif method == "temporal.wide_table_interpolation":
            from ecodata.interface.workflow import TrialRequest,run_wide_table_time_trial
            (frequency,time_fields),_ = table_time_plan(datasets,variable)
            trials = []
            for ds,time in zip(datasets,time_fields):
                values = table_clock(pd.Series(ds[time].values)).to_numpy()
                ds = ds.assign({time:(ds[time].dims,values)})
                trial = run_wide_table_time_trial(ds,TrialRequest(variable=variable,target_time_frequency=frequency),
                                                 station_field="station_id",time_field=time)
                trials.append(trial)
            output = [trial.output for trial in trials]
            report = dict(frequency=frequency,transforms=[trial.history for trial in trials])
            process.update(report)
        elif method == REGISTERED_SPACE and task["action"] == "fusion":
            output = working
            if target_grid is not None and not static_pair:
                # Preserve native source geometry for graph evaluation. The
                # estimator takes output axes; its target_grid contract instead
                # requires conservative reconstruction of cell-mean inputs.
                estimation_target = resolve_target_grid(working, target_grid)
        else:
            from ecodata.algorithms.contracts import AlgorithmContext
            from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
            from ecodata.algorithms.platform_search import platform_registry
            from ecodata.core.schemas import EcoDataBundle

            reg = platform_registry()
            if method not in {s.id for s in reg.specs()}:
                raise ValueError(f"未登记的对齐算法: {method}")
            bundles = tuple(EcoDataBundle(ds) for ds in working)
            unit = task.get("unit") or (working[0][variable].attrs.get("units") if working and variable in working[0] else None)
            tlat = tlon = None
            if working and {"lat", "lon"}.issubset(working[0].coords):
                tlat = tuple(float(v) for v in working[0].lat.values)
                tlon = tuple(float(v) for v in working[0].lon.values)
            ctx_p = AlgorithmContext(
                bundles, variable, "continuous", target_lat=tlat, target_lon=tlon,
                parameters=dict(target_unit=unit) if unit else {},
                model_constraints={k: v for k, v in (("unit", unit), ("nonnegative", False)) if v is not None},
            )
            res = UnifiedAlgorithmPipeline(reg).compose(ctx_p, list(alignments) or [method], auto_bridge=True)
            output = [res.data.dataset]
            process.update(graph=res.report.get("graph"), quality=res.report.get("quality"))
        if task["action"] == "fusion" and (method not in WEIGHTED or autonomous):
            times = None if static_pair else common_times(output)
            if times is not None and not len(times):
                raise ValueError("多源没有可比较的共同时间")
            inputs = []
            from ecodata.algorithms.spatial_fusion_task import positions
            # Use the coarser/target grid as primary when sources were aligned to it.
            primary = 0 if graphs else max(0, process.get("target_source", 1) - 1)
            order = [primary, *(idx for idx in range(len(output)) if idx != primary)]
            for k in order:
                role = "primary" if k == primary else "background"
                data = output[k] if times is None else output[k].sel(time=times)
                data = data.assign_attrs(source_id=str(data.attrs.get("source_id") or hashes[k]))
                dimensions = positions(data)[1]
                axes = dimensions if times is None else ("time",*dimensions)
                data[variable] = data[variable].transpose(*axes)
                file,_ = artifact(data,f"source-{k+1}.nc",variable)
                inputs.append(SearchInput(file[0],role,file[1]))
            request = dict(task="multisource",variable=variable,physical_variable=variable,
                unit=task["unit"],semantic_type="continuous",
                processing_goal="spatial_fusion",initial_algorithms=seeds,
                observation_crs="EPSG:4326",mutation_control="random")
            if times is not None:
                request["temporal_semantics"]="instantaneous"
            else:
                request.pop("initial_algorithms")
            if estimation_target is not None:
                request.update(target_lat=estimation_target.lat.values.tolist(),
                               target_lon=estimation_target.lon.values.tolist())
            request=with_frozen_graphs(request,graphs)
            search_folder = folder/f"method-{index}"
            static_selection = task.get("static_selection_reference") if static_pair else None
            static_confirmation = task.get("static_independent_reference") if static_pair else None
            references = dict(validation=static_selection, evaluation=static_confirmation) if (
                static_selection is not None or static_confirmation is not None) else {}
            search = submit(inputs,request,search_folder,model_id=model_id,progress=progress,**references)
            if search.get("status") != "PASS" or not search.get("product"):
                raise ValueError("原版变异寻优未生成合格产物")
            rankings = ranked_candidates(search_folder,search)
            searches[f"{task_id} · {index}"] = dict(best=search.get("delivered_best") or search["best"],
                search_folder=str(search_folder),
                recommendation_validation=search.get('recommendation_validation',[]),
                selected_graph=search.get("delivered_graph") or search["selected_graph"],evidence=fusion_evidence(search),
                confirmed_initial=search["confirmed_initial"],rankings=rankings,
                pareto_comparison=pareto_comparison(rankings),alignment_method=method,alignment_steps=alignments,
                portrait_strategy=search.get("portrait_strategy"),soft_guidance=search.get("soft_guidance",False))
            # Static transfer sets an explicit flag; timed spatial search keeps
            # its decision in the numerical review. Never export merely because
            # an exploratory file exists after a failed quality/accuracy gate.
            trial_allowed = search.get("candidate_trial_available",
                                       search.get("recommendation_review", {}).get("candidate_trial_available", False))
            if trial_allowed and search.get("candidate_product"):
                trial_path=search["candidate_product"]
                searches[f"{task_id} · {index}"].update(candidate_file=f"method-{index}-candidate-trial.nc",
                    transfer_graph=search.get("transfer_graph"),delivery_status=search.get("delivery_status"))
            with xr.open_dataset(search["product"]) as product:
                if estimation_target is not None:
                    process["target_grid_readback"] = require_target_grid(product, estimation_target, variable)
                output = [product.load()]
        for n,ds in enumerate(output,1):
            if restore_axes:
                ds = ds.rename(restore_axes).assign_attrs(spatial_x="x",spatial_y="y")
            file, info = artifact(ds,f"method-{index}-product-{n}.nc",variable)
            files.append(file)
            artifacts.append(info)
        if trial_path:
            with xr.open_dataset(trial_path) as trial:
                if estimation_target is not None:
                    process["trial_grid_readback"] = require_target_grid(trial, estimation_target, variable)
                trial_file,info=artifact(trial,f"method-{index}-candidate-trial.nc",variable)
            files.append(trial_file)
            artifacts.append(dict(info,role="candidate_trial"))
        reports.append(dict(task=task_id, operation=task["action"], **process))
    return dict(files=files, local=dict(artifacts=artifacts, native_ready=False,
        reason="按每种确认的对齐算法生成结果；融合试跑使用原版变异评分。无验证参考的纯重采样保留各方案。"),
        grid_searches=searches, original_report=reports, search=None, target_format="NetCDF",
        source_formats=[scan["rows"][i]["format"] for i,_ in task["fields"]])


def run_cross_variable(scan,task_id,task,folder,model_id,progress):
    from pathlib import Path
    from ecodata.algorithms.platform_search import SearchInput,process_cross_variable
    if task.get('recipes') != [['scale.semantic_stack']]:
        raise ValueError('Cross-variable alignment requires the verified semantic adapter')
    items=[SearchInput(scan['rows'][i]['name'],'primary' if n==0 else 'auxiliary',read_selected(scan['rows'][i]))
           for n,(i,_) in enumerate(task['fields'])]
    report=process_cross_variable(items,dict(task='cross_variable_alignment',variables=[v for _,v in task['fields']],
        target_grid=task.get('target_grid'),target_frequency=task.get('target_frequency')),folder)
    files=[];artifacts=[]
    for product in report['products']:
        path=Path(product['path']);raw=path.read_bytes()
        with xr.open_dataset(io.BytesIO(raw)) as ds:
            artifacts.append(dict(name=path.name,fields=list(ds.data_vars),dimensions=dict(ds.sizes)))
        files.append((path.name,raw))
    return dict(files=files,source_formats=[scan['rows'][i]['format'] for i,_ in task['fields']],
        target_format='NetCDF',original_report=report,
        local=dict(artifacts=artifacts,reason='不同物理变量分别对齐，保留单位；没有直接平均或声称精度提升。'))
