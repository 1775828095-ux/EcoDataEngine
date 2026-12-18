"""Bind only physically identified MODFLOW inputs. No ordering by filenames."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np
from rasterio.crs import CRS
import xarray as xr

from ecodata.algorithms.platform_search import _original_observations
from ecodata.engines.units import UnitEngine
from ecodata.models.adapters.modflow6_flopy import REQUIRED_ATTRS
from ecodata.models.scenario import recognise_inputs
from .scan import read_selected


@dataclass
class Field:
    name: str
    source: str
    role: str
    values: xr.DataArray
    path: str
    raw: str
    digest: str
    metadata: dict

    def record(self):
        return dict(field=self.name, file=self.path, source_id=self.source,
                    role=self.role, original_field=self.raw, sha256=self.digest,
                    unit=self.values.attrs["units"], conversion=self.values.attrs.get("unit_conversion"))


def _read(row, specs):
    item, = recognise_inputs([("input.nc", read_selected(row))])
    ds = item.dataset
    role = ds.attrs.get("modflow_role", "auto")
    source = str(ds.attrs.get("source_id", "")).strip()
    if role not in {"auto", "primary", "support", "reference", "supplement"}:
        raise ValueError("未知 modflow_role，请核对 " + row["name"])
    if ds.attrs.get("split") or ds.attrs.get("ecodata_resource_role"):
        raise ValueError("已划分用途的数据不能作为普通输入重新分配：" + row["name"])
    if role == "reference" and ds.attrs.get("provenance") not in {"measured", "synthetic_benchmark"}:
        raise ValueError("参考需要明确 provenance 为 measured 或 synthetic_benchmark")
    for spec in specs:
        key = spec["name"]
        names = {key, spec["standard_name"], *spec["aliases"]}
        matches = [k for k in ds.data_vars if k in names or ds[k].attrs.get("standard_name") in names]
        if len(matches) > 1:
            raise ValueError(f"{row['name']} 需要唯一的 {key} 字段，匹配到 {matches}")
        if not matches:
            continue
        raw, = matches
        a = ds[raw]
        if any(a.attrs.get(k) and a.attrs[k] not in names for k in ("physical_variable", "standard_name")):
            raise ValueError(f"{raw} 物理含义与 {key} 冲突")
        if a.attrs.get("split") or "time" in a.coords or "time" in ds.dims:
            raise ValueError(f"{raw} 仅接受未划分的单应力期静态字段")
        if set(a.dims) != {"y", "x"} or not ds.attrs.get("crs") or not {"x", "y"} <= set(ds.coords):
            raise ValueError(f"{raw} 需要投影 crs 和 x、y 单元中心坐标")
        if not a.attrs.get("units") or a.dtype.kind not in "iuf" or np.isinf(a).any():
            raise ValueError(f"{raw} 需要数值及明确单位 {spec['unit']}，不允许无穷值")
        if role in {"reference","supplement"}:
            a, _ = _original_observations(ds, raw)
        elif a.attrs.get("recovery_mask") or raw+"__recovered" in ds:
            raise ValueError(f"{raw} 包含已恢复值，需提供原始场及独立来源")
        if a.attrs["units"] != spec["unit"]:
            a = UnitEngine().convert(a, spec["unit"])
        a = a.transpose("y", "x").rename(key).astype(float)
        yield Field(key, source, role, a, row["name"], raw, item.sha256, ds.attrs)


def bind(rows, profile):
    specs = profile["preparation_scenario"]["inputs"][0]["fields"]
    fields = defaultdict(list)
    for row in rows:
        for f in _read(row, specs):
            fields[f.name].append(f)
    missing = [s["name"] for s in specs if not fields[s["name"]]]
    if missing:
        raise ValueError("缺少地下水字段 " + "、".join(missing))
    sources = [f for group in fields.values() for f in group]
    anchors = [f for f in sources if f.role in ("auto", "primary")
               and all(k in f.metadata for k in REQUIRED_ATTRS)]
    if not anchors:
        raise ValueError("至少一份主输入须声明格距、单位及应力期参数 " + ", ".join(REQUIRED_ATTRS))
    complete = {f.path for f in anchors if all(any(v.path==f.path for v in g) for g in fields.values())}
    anchor = next((f for f in anchors if f.role == "primary"),
                  next((f for f in anchors if f.path in complete),anchors[0]))
    if any(len({f.metadata[k] for f in sources if k in f.metadata})>1
           for k in ("period_id","layer_id","vertical_datum")):
        raise ValueError("不同文件的 period_id、layer_id 或 vertical_datum 冲突")
    target = anchor.values
    attrs = anchor.metadata
    crs = CRS.from_user_input(attrs["crs"])
    if not crs.is_projected or not np.isclose(crs.linear_units_factor[1],1):
        raise ValueError("地下水多源输入要求米制投影")
    for axis, spacing in (("x","delr"),("y","delc")):
        delta=np.diff(target[axis])
        if (not np.isfinite(target[axis]).all() or not (np.all(delta>0) or np.all(delta<0))
                or not np.allclose(abs(delta),float(attrs[spacing]),rtol=1e-7,atol=1e-7)):
            raise ValueError(f"目标网格 {axis} 与 {spacing} 不一致")
    for f in sources:
        if CRS.from_user_input(f.metadata["crs"]) != CRS.from_user_input(attrs["crs"]):
            raise ValueError(f"{f.path} 与模型 crs 不一致，需先重投影")
        for key in (*REQUIRED_ATTRS, "period_id", "vertical_datum", "layer_id"):
            if key in f.metadata and key in attrs and f.metadata[key] != attrs[key]:
                raise ValueError(f"{f.path} 的 {key} 与模型冲突")
        for axis in ("x","y"):
            coord = f.values[axis]
            if coord.attrs.get("units","m") not in {"m","meter","meters","metre","metres"}:
                raise ValueError(f"{f.path} 的 {axis} 必须为米")
            subset = f.role in ("supplement","reference","support")
            if (not coord.to_index().is_unique or not np.isin(coord,target[axis]).all()
                    or not subset and coord.size!=target[axis].size):
                raise ValueError(f"{f.path} 的 {axis} 单元中心不匹配，需先对齐目标网格")
        f.values = f.values.reindex(x=target.x, y=target.y)
    grid = xr.Dataset(coords={"x":target.x, "y":target.y}, attrs=dict(attrs))
    jobs = {}
    for name, group in fields.items():
        explicit = [f for f in group if f.role=="primary"]
        ordinary = [f for f in group if f.role=="auto"]
        candidates = explicit or ordinary
        if len(candidates)>1 and not explicit:
            candidates = [f for f in candidates if f.path==anchor.path and (
                len({a.path for a in anchors})==1 or complete=={anchor.path})]
        if len(candidates) != 1:
            raise ValueError(f"{name} 主源有歧义，请用 modflow_role=primary 指定。可选文件 " +
                             "、".join(f.path for f in group))
        base, = candidates
        base.role = "primary"
        grid[name] = base.values
        if len(group)==1:
            continue
        if name=="constant_head":
            raise ValueError("定水头边界只能有一份明确输入，禁止填充边界空白")
        peers = [f for f in group if f.role in ("auto","support")]
        refs = [f for f in group if f.role=="reference"]
        extra = [f for f in group if f.role=="supplement"]
        if len(peers)!=1 or len(refs)>1:
            raise ValueError(f"{name} 需要唯一辅助源和至多一份参考，当前匹配 " + "、".join(f.path for f in group))
        peer, = peers
        peer.role = "support"
        required = [base, peer, *refs]
        if any(not f.source for f in required) or len({f.source for f in required})!=len(required):
            raise ValueError(f"{name} 的主源、辅助源和参考必须声明不同 source_id")
        for key in ("period_id", "layer_id", "vertical_datum"):
            if len({f.metadata.get(key) for f in group})>1:
                raise ValueError(f"{name} 来源之间 {key} 缺失或冲突")
        for key in ("spatial_semantics", "temporal_semantics"):
            if len({f.values.attrs.get(key) for f in group})>1:
                raise ValueError(f"{name} 来源之间 {key} 不一致")
        if name=="recharge" and not base.metadata.get("period_id"):
            raise ValueError("双源补给强度需要相同的 period_id")
        if name in {"top","bottom","initial_head"} and not base.metadata.get("vertical_datum"):
            raise ValueError(f"{name} 需要明确相同的垂直高程基准 vertical_datum")
        jobs[name] = (base, peer, refs[0] if refs else None, extra)
    return grid, jobs, [f.record() for f in sources]
