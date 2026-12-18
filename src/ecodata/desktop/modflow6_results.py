"""Verify every saved time step, not just successful termination."""
import csv
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from flopy.utils import HeadFile, CellBudgetFile
import numpy as np
import xarray as xr

from ecodata.models.adapters.modflow6_domain import require
from .modflow6_solver import installed_solver, invoke

OUTPUTS = {"gwf":("gwf.hds","head","m"),"gwt":("gwt.ucn","concentration","kg/m3"),
           "gwe":("gwe.bin","temperature","degC")}
ROUND_OFF = 1.e-12


def _budget(root, key, times, *, prescribed_temperature=False):
    with (root/(key+"_budget.csv")).open(encoding="ascii") as stream:
        rows = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    require(len(rows)==len(times),key+" 收支记录不完整")
    for time,row in zip(times,rows):
        require(np.isclose(row["time"],time,rtol=1.e-9,atol=0) and np.isfinite(list(row.values())).all(),
                key+" 收支时间不符或含无效值")
        inc,out = row["TOTAL_IN"],row["TOTAL_OUT"]
        require(inc>=0 and out>=0, key+" 负收支合计")
        if prescribed_temperature:
            # LKE CONSTANT prescribes the lake temperature. Audit the raw residual
            # separately; 6.8.2 can omit bed conduction from the CONSTANT term.
            residual = inc-out
            conduction = row["LAKEBED-COND_IN"]-row["LAKEBED-COND_OUT"]
            require(min(abs(residual),abs(residual-conduction))<=.001*(inc+out)/2,
                    f"指定湖温第 {time:g} 天存在湖床导热以外的未解释收支差")
        else:
            require(abs(row["PERCENT_DIFFERENCE"])<=.1 and abs(inc-out)<=.001*(inc+out)/2,
                    f"{key} 在第 {time:g} 天的收支偏差超过 0.1%")
    with CellBudgetFile(root/(key+".cbc"),precision="double") as binary:
        stamps = binary.get_times()
        require(len(stamps)==len(times) and np.allclose(stamps,times,rtol=1.e-9,atol=0),
                key+" 二进制收支不完整")
    return rows


def _read(root, name, text, times):
    with HeadFile(root/name,text=text,precision="double") as f:
        stamps = f.get_times()
        require(len(stamps)==len(times) and np.allclose(stamps,times,rtol=1.e-9,atol=0),
                name+" 输出时间不一致")
        values = f.get_alldata(nodata=-1.e30)
    require(np.isfinite(values).all() and (np.abs(values)<1.e20).all(),name+" 存在干涸或无效单元")
    return values


def verify(root,d):
    times,periods = [],[]
    start = 0.
    for p,(length,n,_) in enumerate(d.perioddata):
        times.extend(start+np.arange(1,n+1)*length/n)
        periods.extend([p]*n)
        start += length
    ds = d.ds
    result = xr.Dataset(coords={"elapsed_days":("elapsed_days",times,{"units":"d"}),
                                "stress_period":("elapsed_days",periods)},
                        attrs=dict(crs=ds.attrs["crs"],vertical_datum=ds.attrs["vertical_datum"]))
    for dim in ds.bottom.dims:
        result.coords[dim] = ds.coords[dim]
    if d.disu:
        result["node_layer"] = ds.node_layer
    if d.disv or d.disu:
        for field in ("vertex_x","vertex_y","cell_vertices"):
            result[field] = ds[field]
    info = dict(times_days=[float(t) for t in times],models={},limit_percent=.1)
    for key in d.models:
        name,text,unit = (key+".ucn","concentration","kg/m3") if key in d.species else OUTPUTS[key]
        values = _read(root,name,text,times)
        if d.disu:
            require(values.shape[1:3]==(1,1), "DISU 输出维度异常")
            values = values[:,0,0,:]
        if d.disv:
            require(values.shape[2]==1, "DISV 输出维度异常")
            values = values[:,:,0,:]
        require(values.shape==(len(times),*ds.bottom.shape), name+" 形状不符")
        data = dict(unit=unit, minimum=float(values.min()),maximum=float(values.max()))
        if key=="gwf":
            for i,p in enumerate(periods):
                chd = d.arrays["constant_head"][p]
                mask = np.isfinite(chd)
                require(np.allclose(values[i][mask],chd[mask],rtol=1.e-7,atol=1.e-8),
                        f"第 {i+1} 步定水头边界不一致")
        elif key in d.species:
            require(values.min()>=-ROUND_OFF, "出现超出数值容差的负浓度")
            data.update(negative_count=int((values<0).sum()),roundoff_tolerance=ROUND_OFF)
        else:
            require(values.min()>=-273.15,"温度低于绝对零度")
        rows = _budget(root,key,times)
        data["max_abs_discrepancy_percent"] = max(abs(r["PERCENT_DIFFERENCE"]) for r in rows)
        if key=="gwf":
            for package in [*d.boundaries, *(["lak"] if "lake_id" in d.arrays else [])]:
                cols = [k for k in rows[0] if k.startswith(package.upper()+"(")]
                require(cols, f"缺少 {package} 收支")
                data[package+"_peak_m3_day"] = max(abs(r[k]) for r in rows for k in cols)
        info["models"][key] = data
        spec = d.species.get(key)
        variable = text+spec["suffix"] if spec else text
        result[variable] = ("elapsed_days",*ds.bottom.dims),values,{"units":unit}
        if spec:
            result[variable].attrs["solute_name"] = spec["name"]
            data["solute_name"] = spec["name"]
    if "lake_id" in d.arrays:
        lake = _read(root,"lake.bin","stage",times)[:,0,0,:]
        require(lake.shape==(len(times),ds.sizes["lake"]), "湖泊水位输出维度不一致")
        result.coords["lake"] = ds.lake
        if d.active_lake:
            for i in range(ds.sizes["lake"]):
                require((lake[:,i] > d.arrays["top"][d.arrays["lake_id"]==i].min()).all(),
                        "湖泊干涸，需复核湖床或水量边界")
        else:
            require(np.allclose(lake,d.arrays["lake_stage"][periods],rtol=1.e-7,atol=1.e-8),
                    "湖面水位与给定值不一致")
        result["lake_stage"] = ("elapsed_days","lake"),lake,{"units":"m"}
        info["lake"] = dict(mode="active" if d.active_lake else "constant",
                            min_stage_m=float(lake.min()),max_stage_m=float(lake.max()),
                            max_abs_discrepancy_percent={})
        for key in d.models:
            label = "lake" if key=="gwf" else key+"_lake"
            fixed_temperature = key=="gwe" and not d.active_lake
            rows = _budget(root,label,times,prescribed_temperature=fixed_temperature)
            if fixed_temperature:
                info["lake"]["prescribed_temperature"] = dict(
                    closed_system_verified=False,
                    external_energy_residual_j_day=[r["TOTAL_OUT"]-r["TOTAL_IN"] for r in rows])
            info["lake"]["max_abs_discrepancy_percent"][key] = max(abs(r["PERCENT_DIFFERENCE"]) for r in rows)
            if key=="gwf":
                continue
            what,unit = ("temperature","degC") if key=="gwe" else ("concentration","kg/m3")
            values = _read(root,label+".bin",what,times)[:,0,0,:]
            variable = "lake_"+what+d.species.get(key,{}).get("suffix","")
            require(values.shape==lake.shape and values.min()>=(-273.15 if key=="gwe" else -ROUND_OFF),
                    variable+" 湖泊输运输出异常")
            if not d.active_lake:
                require(np.allclose(values,d.arrays[variable][periods],rtol=1.e-7,atol=1.e-12),
                        variable+" 与指定湖泊条件不一致")
            result[variable] = ("elapsed_days","lake"),values,{"units":unit}
            if key in d.species:
                result[variable].attrs["solute_name"]=d.species[key]["name"]
    return info,result


def solve(files,domain):
    exe = installed_solver()
    require(exe,"未找到本机求解器，可仅导出输入")
    require(domain.steps*(domain.ds.bottom.size+100)*len(domain.models)<=2_000_000,
            "超过桌面求解规模上限，可仅导出输入")
    with TemporaryDirectory(prefix="ecodata-coupled-") as folder:
        root = Path(folder)
        for name,content in files.items():
            require(re.fullmatch(r"[a-z0-9_]+\.[a-z0-9]+",name),"生成的输入文件名不安全")
            (root/name).write_bytes(content)
        version = invoke(exe,root)
        report,ds = verify(root,domain)
        report.update(version=version.group(1) if version else None,normal_termination=True,
                      boundary_match=True,abs_budget_discrepancy_percent=report["models"]["gwf"]["max_abs_discrepancy_percent"])
        outputs = {p.name:p.read_bytes() for p in root.iterdir() if p.name not in files and p.is_file()}
        outputs["simulation_results.nc"] = bytes(ds.to_netcdf(engine="scipy"))
        return report,outputs
