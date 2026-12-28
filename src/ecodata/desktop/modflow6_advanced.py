"""Desktop preparation and export for structured and vertex-based coupled domains."""
from datetime import datetime
from hashlib import sha256
import json

import numpy as np
import xarray as xr
from pyproj import CRS

from ecodata.models.adapters.modflow6_domain import Domain, SCHEMA, require
from .scan import local_member, assert_current


def _read(row):
    with local_member(row) as path, xr.open_dataset(path, decode_times=False, decode_timedelta=False) as ds:
        if "modflow_schema" not in ds.attrs:
            require(not ({"layer","period","cell","lake","node"} & set(ds.dims)
                         or {"well_rate","river_stage","initial_concentration","initial_temperature"} & set(ds)),
                    f"检测到扩展模型字段，请按 {SCHEMA} 声明 modflow_schema 并核对输入")
            return None
        require(ds.attrs["modflow_schema"]==SCHEMA, "未知 modflow_schema")
        require(ds.nbytes<=256*1024**2, "扩展网格解码后超过 256 MiB，请分区准备")
        with path.open("rb") as stream:
            digest = sha256()
            for block in iter(lambda: stream.read(1024*1024),b""):
                digest.update(block)
        return ds.load(),row["name"],digest.hexdigest()


def _check_initial_state(target, ds, field):
    origin = target.attrs.get("period_origin")
    require(isinstance(origin, str) and origin == ds.attrs.get("period_origin"),
            field+" 需要相同的 period_origin 起始时刻")
    try:
        datetime.fromisoformat(origin)
    except ValueError:
        raise ValueError(field+" 需要 ISO 8601 格式的 period_origin") from None
    if field.startswith("initial_concentration"):
        name = target[field].attrs.get("solute_name")
        require(isinstance(name, str) and name.strip() and ds[field].attrs.get("solute_name")==name,
                field+" 需要明确且一致的 solute_name")


def _aligned(domain, ds, field):
    target = domain.ds
    a = ds[field]
    if field.startswith("initial_"):
        _check_initial_state(target, ds, field)
    require(not ds.attrs.get("split") and not ds.attrs.get("ecodata_resource_role")
            and not a.attrs.get("split") and not a.attrs.get("recovery_mask")
            and a.attrs.get("physical_variable",field)==field and a.dtype.kind in "iuf",
            field+" 物理量或数据用途不符")
    require(CRS(ds.attrs["crs"])==CRS(target.attrs["crs"])
            and ds.attrs.get("vertical_datum")==target.attrs["vertical_datum"],
            "来源投影或高程基准不匹配")
    require(a.dims==target[field].dims,field+" 维度不匹配")
    for dim in a.dims:
        require(dim in a.coords and a[dim].to_index().is_unique
                and np.isin(a[dim],target[dim]).all(),dim+" 坐标不匹配")
        if dim in ("x","y"):
            require(a[dim].attrs.get("units")=="m",dim+" 需要米制坐标")
    for key in ("top","bottom","cell_vertices","vertex_x","vertex_y","node_layer","period_length"):
        if key not in target or (key=="period_length" and field!="recharge"):
            continue
        require(key in ds and ds[key].dims==target[key].dims
                and ds[key].attrs.get("units")==target[key].attrs.get("units"), key+" 定义缺失或冲突")
        aligned = ds[key].reindex_like(target[key])
        require(np.array_equal(aligned.values,target[key].values),key+" 模型层面、时段或网格不匹配")
    if field=="recharge":
        require(ds.attrs.get("period_origin") and ds.attrs.get("period_origin")==target.attrs.get("period_origin"),
                "多源补给需要相同的 period_origin 时间基准")
        if domain.disu:
            require(not np.isfinite(a.reindex_like(target[field]).values[:,target.node_layer.values>0]).any(),
                    "DISU 辅助补给仅可绑定顶层")
    unit = target[field].attrs["units"]
    if a.attrs.get("units")!=unit:
        from ecodata.engines.units import UnitEngine
        require(a.attrs.get("units"),field+" 缺少单位")
        a = UnitEngine().convert(a,unit)
    return a.reindex_like(target[field]).astype(float)


def _fuse(domain, records, provider, progress, replay=None, *, enable_dynamic_regime=True):
    from .modflow6_fusion import _check, fuse
    from .modflow6_sources import Field
    from .service import ProviderAccountError, RequestCapacityError
    ds = domain.ds.copy(deep=True)
    centers = None
    if domain.disv or domain.disu:
        mesh = domain.geometry
        centers = tuple(np.array([c[i] for c in mesh["cell2d"]])+mesh[axis]
                        for i,axis in [(1,"xorigin"),(2,"yorigin")])
    error = None
    def guarded(message):
        nonlocal error
        try:
            return provider(message)
        except (ProviderAccountError,RequestCapacityError) as exc:
            error = str(exc)
            progress(error+" 转入本地对照")
            raise OSError(error) from exc

    rows = []
    keys = ["hydraulic_conductivity", "recharge", "initial_head", "initial_temperature"]
    keys.extend("initial_concentration"+spec["suffix"] for spec in domain.species.values())
    # Validate every source before asking the provider about the first layer.
    jobs = {}
    for key in keys:
        group = [(source,path,digest) for source,path,digest in records if key in source]
        if len(group)<2:
            continue
        inputs = {}
        for source,path,digest in group:
            role = source.attrs.get("modflow_role","primary")
            identity = str(source.attrs.get("source_id","")).strip()
            require(identity, path+" 需要 source_id")
            values = ds[key].astype(float) if role=="primary" else _aligned(domain,source,key)
            _check(values,key)
            inputs.setdefault(role,[]).append((identity,values,path,digest,source.attrs))
        require(len(inputs.get("support",()))==1 and len(inputs.get("reference",()))<=1,
                key+" 需要一个辅助源和至多一个参考场")
        owners = [inputs[r][0][0] for r in ("primary","support","reference") if r in inputs]
        require(len(set(owners))==len(owners),key+" 不能重复使用相同来源")
        jobs[key] = inputs
    for key,inputs in jobs.items():
        axis = "period" if key=="recharge" else "layer"
        ds[key] = ds[key].astype(float)
        for i in range(domain.layers if axis=="layer" else domain.periods):
            indices = {axis:i}
            locations = centers
            if domain.disu:
                layer = i if axis=="layer" else 0
                subset = np.flatnonzero(ds.node_layer.values==layer)
                indices = {"node":subset}
                if axis=="period":
                    indices["period"] = i
                locations = tuple(v[subset] for v in centers)
            def view(v):
                selected = v.isel(indices,drop=True)
                return selected.rename(node="cell") if domain.disu else selected
            def fields(role):
                return [Field(key,identity,role,view(v),path,key,digest,meta)
                        for identity,v,path,digest,meta in inputs.get(role,())]
            base, = fields("primary")
            peer, = fields("support")
            ref = next(iter(fields("reference")),None)
            extra = fields("supplement")
            bindings = [f.record() for f in (base,peer,ref,*extra) if f is not None]
            scope = {axis:i}
            if key.startswith("initial_"):
                scope["period_origin"] = ds.attrs["period_origin"]
                if key.startswith("initial_concentration"):
                    scope["solute_name"] = ds[key].attrs["solute_name"]
            if key=="recharge":
                scope["elapsed_days"] = float(ds.period_length[:i+1].sum())
            grid = base.values.to_dataset(name=key).assign_attrs(crs=ds.attrs["crs"])
            output, row = fuse(grid,(base,peer,ref,extra),
                               guarded if provider and not error else None,progress,centers=locations,scope=scope,
                               replay=replay.for_scope(key, scope) if replay else None,
                               enable_dynamic_regime=enable_dynamic_regime)
            row["scope"] = scope
            row["inputs"] = bindings
            if error:
                row["provider_error"] = error
            require(replay is not None or not row["original_gaps"] or row.get("confirmation"),
                    f"{key} {scope} 缺少空间复核证据，无法交付补缺结果")
            ds[key][indices] = output.values
            rows.append(row)
    return Domain(ds),rows


def _field_summary(row):
    from .modflow6 import _summary
    scope = row["scope"]
    label = f"第 {scope['layer']+1} 层" if "layer" in scope else f"第 {scope['period']+1} 个应力期"
    name = row["field"]
    titles = {"hydraulic_conductivity":"水力传导系数", "recharge":"补给强度",
              "initial_head":"初始水头", "initial_temperature":"初始温度"}
    title = titles.get(name, "初始浓度 · "+scope.get("solute_name",name))
    return label+" · "+_summary(row).replace(name,title,1)


def prepare_if_advanced(grids, progress, provider, *, replay=None, enable_dynamic_regime=True):
    records = [r for row in grids if (r:=_read(row)) is not None]
    if not records:
        return None
    require(len(records)==len(grids),"不能混用未声明扩展结构的网格")
    main = [r for r in records if r[0].attrs.get("modflow_role","primary")=="primary"]
    require(len(main)==1,"扩展工程需要唯一主网格")
    primary = main[0][0]
    allowed = set()
    for source,path,_ in records:
        if source is primary:
            continue
        role = source.attrs.get("modflow_role")
        require(role in ("support","supplement","reference"),path+" 缺少来源角色")
        if role=="reference":
            require(source.attrs.get("provenance") in ("measured","synthetic_benchmark"),
                    "参考场需标记 provenance")
        fields = set(source.data_vars)-{"top","bottom","cell_vertices","vertex_x","vertex_y","period_length","node_layer"}
        require(fields and fields <= set(primary.data_vars) and all(
            key in {"hydraulic_conductivity","recharge","initial_head","initial_temperature"}
            or key.startswith("initial_concentration") for key in fields),
            path+" 辅助场未正确绑定")
        allowed.update(fields)
    d = Domain(primary,allow_missing=allowed)
    rows = []
    sources = [dict(file=path,sha256=digest,source_id=source.attrs.get("source_id",""),
                    role=source.attrs.get("modflow_role","primary")) for source,path,digest in records]
    if replay and replay.bindings != sources:
        raise ValueError("MODFLOW 6 输入文件已变化")
    if allowed:
        d,rows = _fuse(d,records,provider,progress,replay,enable_dynamic_regime=enable_dynamic_regime)
    packages = [key.upper() for key in d.boundaries]
    if "lake_id" in d.arrays:
        packages.append("LAK")
    lines = ["MODFLOW 6 · "+d.title,
             f"{d.ds.bottom.size} 个三维单元，{d.periods} 个应力期，{d.steps} 步，共 {d.arrays['period_length'].sum():g} 天。",
             "边界与补给 · "+"、".join(packages)+"。井流量负值代表抽水。"]
    if "lake_id" in d.arrays:
        lines.append("动态湖泊 · 由初始水位和逐期水量收支计算湖面变化。" if d.active_lake
                     else "湖面水位由各应力期输入指定。")
    for key,spec in d.species.items():
        processes = ["对流、弥散和扩散"]
        if spec["linear_sorption"]:
            processes.append("线性吸附")
        if spec["first_order_decay"]:
            processes.append("一级衰减")
        lines.append(f"{key.upper()} · {spec['name']} · " + "、".join(processes)+"，浓度单位 kg/m³。")
    if "gwe" in d.models:
        lines.append("GWE · 地下水热量输运，温度单位 °C。水的密度和比热使用模型默认值。")
    lines.extend(_field_summary(row) for row in rows)
    lines.append("默认生成原生工程并回读。勾选本机求解后，逐步检查各模型结果与收支。")
    return d, sources, rows, lines


def execute(scan,prepared,progress,solve):
    from ecodata.models.adapters.modflow6_coupled import build
    from .modflow6_results import solve as run
    d, sources, rows, _ = prepared
    progress("生成并回读 "+d.title)
    files = build(d)
    assert_current(scan)
    manifest = dict(schema=SCHEMA,title=d.title,models=d.models,files=sorted(files),
                    grid=dict(kind="DISU" if d.disu else ("DISV" if d.disv else "DIS"),
                              nlay=d.layers,shape=list(d.ds.bottom.shape)),
                    periods=d.perioddata,transient=d.arrays["transient"].tolist(),inputs=sources,species=d.species,
                    validation=dict(flopy_readback=True,official_model_run=False))
    reason = f"已生成并回读 {len(files)} 个原生输入文件。"
    formats = ["MODFLOW 6 原生文本","NetCDF","JSON"]
    if solve:
        progress("正在本机求解，逐时间步核对边界、场值与收支")
        report,outputs = run(files,d)
        files.update(outputs)
        manifest["solver"] = report
        manifest["validation"]["official_model_run"] = True
        formats.extend(["HDS","CBC","CSV","LST"])
        if "gwt" in d.models:
            formats.append("UCN")
        if "gwe" in d.models or "lake_id" in d.arrays:
            formats.append("BIN")
        reason += f"本地求解完成，已复核 {d.steps} 步。"
        for key,m in report["models"].items():
            label = (key.upper()+" "+m.get("solute_name","")).strip()
            reason += (f" {label} 范围 {m['minimum']:.5g} 至 {m['maximum']:.5g} {m['unit']}，"
                       f"最大收支相对差 {m['max_abs_discrepancy_percent']:.4g}%。")
        if d.active_lake:
            lake = report["lake"]
            reason += f" 动态湖面高程 {lake['min_stage_m']:.6g} 至 {lake['max_stage_m']:.6g} m。"
        elif "prescribed_temperature" in report.get("lake",{}):
            delta = report["lake"]["max_abs_discrepancy_percent"]["gwe"]
            reason += (f" 指定湖温边界已核对，湖泊热收支表最大相对差 {delta:.5g}%。"
                       "湖床导热差额见清单，未验证湖泊自身热量闭合。")
    else:
        reason += "未启动数值求解。"
    ds = d.ds.copy(deep=False)
    if rows:
        manifest["fusion_fields"] = sorted({r["field"] for r in rows if r["default"]=="fusion"})
        files["modflow6_fusion.json"] = json.dumps(dict(bindings=sources,fields=rows),
                                                   ensure_ascii=False,indent=2,allow_nan=False).encode()
        reason += "\n"+"\n".join(_field_summary(r) for r in rows)
        ds.attrs = dict(ds.attrs,provenance="assembled; see modflow6_fusion.json")
        ds.attrs.pop("source_id",None)
    files["prepared_groundwater_grid.nc"] = bytes(ds.to_netcdf(engine="scipy"))
    files["modflow6_manifest.json"] = json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False).encode()
    assert_current(scan)
    return dict(mode="modflow6",files=list(files.items()),search=None,source_formats=["NetCDF"],
                target_format="、".join(formats),original_report=[manifest],processing_completed=True,
                failed_tasks=[],local=dict(native_ready=solve,reason=reason,formats=formats,
                    artifacts=[dict(name="prepared_groundwater_grid.nc",dimensions=dict(ds.sizes),
                                    fields=list(ds.data_vars))]))
