"""Explicit, SI-based MODFLOW 6 layered domain. All indices in the input are zero based."""
import numpy as np
from pyproj import CRS

SCHEMA = "ecodata.mf6.v2"


def require(condition, reason):
    if not condition:
        raise ValueError("MODFLOW 6 · " + reason)


def _mesh(ds):
    from shapely.geometry import Polygon
    from shapely import coverage_is_valid, union_all
    from collections import Counter
    vx, vy = (ds.get("vertex_"+k) for k in "xy")
    for v in (vx, vy):
        require(v is not None and v.dims == ("vertex",) and v.attrs.get("units") == "m"
                and np.isfinite(v.values).all(), "DISV 需要以米为单位的 vertex_x 和 vertex_y")
    vertices = list(zip(vx.values, vy.values))
    require(len(set(vertices)) == len(vertices), "DISV 重复顶点坐标，请共用顶点编号")
    faces = ds.get("cell_vertices")
    axis = "node" if "node" in ds.dims else "cell"
    require(faces is not None and faces.dims == (axis, "corner")
            and faces.dtype.kind in "iu", "DISV 需要整型 cell_vertices(cell,corner)，空位用 -1")
    cells, polygons, edges = [], [], Counter()
    for i, face in enumerate(faces.values):
        ids = [int(j) for j in face if j != -1]
        require(3 <= len(ids) == len(set(ids)) and min(ids)>=0 and max(ids)<len(vertices)
                and list(face[:len(ids)])==ids, f"DISV 单元 {i} 顶点索引错误")
        poly = Polygon([vertices[j] for j in ids])
        require(poly.is_valid and poly.area > 0 and poly.contains(poly.centroid),
                f"DISV 单元 {i} 面积、拓扑或中心位置错误")
        if poly.exterior.is_ccw:
            ids.reverse()
        edges.update(tuple(sorted(pair)) for pair in zip(ids, ids[1:]+ids[:1]))
        cells.append((i, poly.centroid.x, poly.centroid.y, len(ids), *ids))
        polygons.append(poly)
    x0, y0 = float(vx.min()), float(vy.min())
    geometry = dict(nvert=len(vertices), xorigin=x0, yorigin=y0,
                vertices=[(i, x-x0, y-y0) for i,(x,y) in enumerate(vertices)],
                cell2d=[(i,x-x0,y-y0,*rest) for i,x,y,*rest in cells])
    if axis=="node":
        from .modflow6_disu import topology
        return topology(ds,polygons,geometry)
    require(max(edges.values())<=2 and coverage_is_valid(polygons)
            and union_all(polygons).geom_type=="Polygon", "DISV 网格重叠、孤立或共享边不匹配")
    return dict(ncpl=len(cells),**geometry)


def _geometry(ds):
    crs = CRS.from_user_input(ds.attrs.get("crs",""))
    require(crs.is_projected and all(a.unit_conversion_factor == 1.0 for a in crs.axis_info[:2]),
            "需要米制投影")
    if "node" in ds.dims:
        require(not ({"x","y","cell","layer"} & set(ds.dims)), "不能混用 DISU 与其他网格")
        return ds, ("node",), _mesh(ds)
    if "cell" in ds.dims:
        require(not ({"x","y"} & set(ds.dims)), "不能混用 DIS 与 DISV")
        return ds, ("cell",), _mesh(ds)
    for axis, spacing in (("x","delr"),("y","delc")):
        coord = ds.coords.get(axis)
        require(coord is not None and coord.dims==(axis,) and coord.attrs.get("units")=="m",
                f"缺少米制 {axis} 网格中心")
        delta = np.diff(coord.values)
        step = float(ds.attrs.get(spacing,0))
        require(np.isfinite(coord.values).all() and np.isfinite(step) and step>0
                and np.allclose(abs(delta), step, rtol=1e-8)
                and (np.all(delta>0) or np.all(delta<0)), f"{axis} 与 {spacing} 不一致")
    ds = ds.sortby("x").sortby("y", ascending=False)
    dx,dy = float(ds.attrs["delr"]),float(ds.attrs["delc"])
    return ds, ("y","x"), dict(nrow=ds.sizes["y"], ncol=ds.sizes["x"], delr=dx, delc=dy,
                              xorigin=float(ds.x.min())-dx/2, yorigin=float(ds.y.min())-dy/2)


class Domain:
    def __init__(self, ds, *, allow_missing=()):
        require(ds.attrs.get("modflow_schema")==SCHEMA, f"请声明 modflow_schema={SCHEMA}")
        require(str(ds.attrs.get("vertical_datum","")).strip(), "缺少高程基准 vertical_datum")
        require(not ds.attrs.get("split") and not ds.attrs.get("ecodata_resource_role"),
                "禁止重新使用已划分的验收数据")
        self.disu = "node" in ds.dims
        for axis in ("layer","period","cell","lake","vertex","node"):
            if axis in ds.dims or axis=="period" or (axis=="layer" and not self.disu):
                require(axis in ds.coords and ds.sizes[axis]>0 and
                        np.array_equal(ds[axis].values,np.arange(ds.sizes[axis])),
                        f"{axis} 坐标须从 0 连续编号，层从上到下，时段按时间顺序")
        self.ds, flat, self.geometry = _geometry(ds)
        self.disv = flat == ("cell",)
        self.layers = int(ds.node_layer.max())+1 if self.disu else ds.sizes["layer"]
        self.periods = ds.sizes["period"]
        self.models = ["gwf"]
        self.arrays = {}
        self.used = set(("vertex_x","vertex_y","cell_vertices") if self.disv or self.disu else ())
        if self.disu:
            self.used.add("node_layer")
        full = flat if self.disu else ("layer",*flat)
        series = ("period",*full)
        surface = ("period",*flat)
        def field(name, dims, unit, *, sparse=False, positive=False, nonnegative=False, integer=False):
            a = self.ds.get(name)
            require(a is not None and a.dims==dims, f"需要 {name}{dims}")
            require(not a.attrs.get("split") and not a.attrs.get("recovery_mask")
                    and a.attrs.get("physical_variable",name)==name, f"{name} 定义或数据用途不符")
            require(a.attrs.get("units")==unit and a.dtype.kind in "iuf", f"{name} 需要数值和单位 {unit}")
            data = a.values.astype(float)
            require(not np.isinf(data).any() and (sparse or name in allow_missing or np.isfinite(data).all()),
                    f"{name} 数据缺失或无效")
            if positive or nonnegative:
                require(not (data<=0 if positive else data<0).any(), f"{name} 数值范围不合法")
            if integer:
                require(np.equal(data,np.floor(data)).all(), f"{name} 需要整数")
                data = data.astype(int)
            self.used.add(name)
            self.arrays[name] = data
            return data
        pd = ("period",)
        lengths = field("period_length",pd,"d",positive=True)
        steps = field("nstp",pd,"1",positive=True,integer=True)
        flags = field("transient",pd,"1",integer=True)
        require(np.isin(flags,[0,1]).all() and (steps>0).all(), "transient 只能为 0 或 1，步数须大于零")
        self.perioddata = [(float(t),int(n),1.) for t,n in zip(lengths,steps)]
        self.steps = sum(n for _,n,_ in self.perioddata)
        top = field("top",flat,"m")
        bottom = field("bottom",full,"m")
        if not self.disu:
            require((np.diff(np.concatenate([top[None],bottom]),axis=0)<0).all(), "层面交叉或层厚非正")
        field("initial_head",full,"m")
        field("hydraulic_conductivity",full,"m/day",positive=True)
        field("vertical_conductivity",full,"m/day",positive=True)
        convertible = field("convertible",full,"1",integer=True)
        require(np.isin(convertible,[0,1]).all(), "convertible 只能为 0 或 1")
        if flags.any():
            field("specific_storage",full,"1/m",nonnegative=True)
            if convertible.any() or "specific_yield" in ds:
                sy = field("specific_yield",full,"1",nonnegative=True)
                require((sy<=1).all(), "给水度超过 1")
        recharge = field("recharge",surface,"m/day",nonnegative=True,sparse=self.disu)
        if self.disu:
            require(not np.isfinite(recharge[:,ds.node_layer.values>0]).any(),
                    "DISU 补给仅绑定顶层，深层留空")
            require("recharge" in allow_missing or np.isfinite(recharge[:,ds.node_layer.values==0]).all(),
                    "DISU 顶层补给缺失，零补给应明确为 0")
        chd = field("constant_head",series,"m",sparse=True)
        require(all(np.isfinite(h).any() for h in chd), "每期至少需要一个定水头边界")
        self.boundaries = {"chd":["constant_head"], "rch":["recharge"]}
        if "well_rate" in ds:
            field("well_rate",series,"m3/day",sparse=True)
            self.boundaries["wel"] = ["well_rate"]
        if "river_stage" in ds:
            stage = field("river_stage",series,"m",sparse=True)
            field("river_conductance",series,"m2/day",sparse=True,positive=True)
            bed = field("river_bottom",series,"m",sparse=True)
            require(not (stage<bed).any(),"河流水位低于河床")
            self.boundaries["riv"] = ["river_stage","river_conductance","river_bottom"]
        self.active_lake = "lake_initial_stage" in ds
        if "lake" in ds.dims:
            ids = field("lake_id",flat,"1",integer=True)
            require((ids>=-1).all() and set(ids[ids>=0])==set(range(ds.sizes["lake"])), "湖泊编号或连接缺失")
            leak = field("lake_leakance",flat,"1/day",sparse=True,positive=True)
            require(np.array_equal(np.isfinite(leak),ids>=0), "湖床渗漏系数位置不符")
            if self.active_lake:
                require(flags.all(),"动态湖泊需要全瞬变时段，不能将稳态期作为蓄水过程")
                stages = field("lake_initial_stage",("lake",),"m")[None,:]
                for term in ("rainfall","evaporation","runoff","inflow","withdrawal"):
                    field("lake_"+term,("period","lake"),
                          "m/day" if term in ("rainfall","evaporation") else "m3/day",nonnegative=True)
            else:
                stages = field("lake_stage",("period","lake"),"m")
            for i in range(ds.sizes["lake"]):
                require((stages[:,i].min() > top[ids==i].max()), "垂向湖泊连接要求湖面高于湖底")
            if self.disu:
                require((ids[ds.node_layer.values>0]==-1).all(),"DISU 湖泊仅连接顶层")
            surface_chd = chd if self.disu else chd[:,0]
            require(not np.isfinite(surface_chd[:,ids>=0]).any() and not recharge[:,ids>=0].any(),
                    "湖泊位置不能重复设置定水头或补给")
        self.aux = []
        self.species = {}
        solute, heat = "initial_concentration" in ds, "initial_temperature" in ds
        if solute or heat:
            porosity = field("porosity",full,"1",positive=True)
            require((porosity<=1).all(), "孔隙度超过 1")
        i = 1
        while True:
            suffix = "" if i==1 else f"_{i}"
            initial = "initial_concentration"+suffix
            if initial not in ds:
                break
            key = "gwt" if i==1 else f"gwt{i}"
            label = str(ds[initial].attrs.get("solute_name","")).strip()
            if i>1 or "initial_concentration_2" in ds:
                require(label and label.casefold() not in {v["name"].casefold() for v in self.species.values()},
                        "多溶质需要明确且不重复的 solute_name")
            self.models.append(key)
            self.aux.append("concentration"+suffix)
            field(initial,full,"kg/m3",nonnegative=True)
            field("diffusion"+suffix,full,"m2/day",nonnegative=True)
            field("longitudinal_dispersivity"+suffix,full,"m",nonnegative=True)
            field("transverse_dispersivity"+suffix,full,"m",nonnegative=True)
            sorption = "distribution_coefficient"+suffix in ds
            decay = "decay_rate"+suffix in ds
            if sorption:
                field("bulk_density",full,"kg/m3",positive=True)
                field("distribution_coefficient"+suffix,full,"m3/kg",nonnegative=True)
            if decay:
                field("decay_rate"+suffix,full,"1/day",nonnegative=True)
                if sorption:
                    field("sorbed_decay_rate"+suffix,full,"1/day",nonnegative=True)
            self.species[key] = dict(name=label or key,suffix=suffix,linear_sorption=sorption,
                                     first_order_decay=decay)
            i += 1
        if heat:
            self.models.append("gwe")
            self.aux.append("temperature")
            field("initial_temperature",full,"degC")
            field("solid_density",full,"kg/m3",positive=True)
            field("solid_heat_capacity",full,"J/kg/K",positive=True)
            for medium in ("water","solid"):
                field(medium+"_thermal_conductivity",full,"W/m/K",positive=True)
            if "lake" in ds.dims:
                field("lakebed_thermal_conductivity",("lake",),"W/m/K",positive=True)
                field("lakebed_thickness",("lake",),"m",positive=True)
        for key, columns in self.boundaries.items():
            mask = np.isfinite(self.arrays[columns[0]])
            require(mask.any(), f"{key} 没有有效边界")
            for aux in self.aux:
                col = key+"_"+aux
                field(col,surface if key=="rch" else series,
                      "degC" if aux=="temperature" else "kg/m3", sparse=True,
                      nonnegative=aux.startswith("concentration"))
                columns.append(col)
            for col in columns[1:]:
                require(np.array_equal(mask,np.isfinite(self.arrays[col])),f"{col} 与边界位置不一致")
        if "lake" in ds.dims:
            for aux in self.aux:
                unit = "degC" if aux=="temperature" else "kg/m3"
                if self.active_lake:
                    field("lake_initial_"+aux,("lake",),unit,nonnegative=aux.startswith("concentration"))
                    for term in ("rainfall","runoff","inflow"):
                        field("lake_"+term+"_"+aux,("period","lake"),unit,
                              nonnegative=aux.startswith("concentration"))
                else:
                    field("lake_"+aux,("period","lake"),unit,nonnegative=aux.startswith("concentration"))
        for key,spec in self.species.items():
            for name in self.arrays:
                if name.endswith("_concentration"+spec["suffix"]):
                    require(ds[name].attrs.get("solute_name",spec["name"])==spec["name"],
                            name+" 溶质名称不一致")
        unknown = set(ds.data_vars)-self.used
        require(not unknown, "未绑定字段，避免静默丢弃 " + ", ".join(sorted(unknown)))
        for name,values in self.arrays.items():
            if name.endswith("_temperature"):
                require(not (values < -273.15).any(), name+" 低于绝对零度")

    @property
    def title(self):
        mode = "含瞬变" if self.arrays["transient"].any() else "稳态"
        mesh = "DISU 非结构" if self.disu else ("DISV 多边形" if self.disv else "DIS 矩形")
        return f"{self.layers} 层{mode} · {mesh} · " + " + ".join(s.upper() for s in self.models)
