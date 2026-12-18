"""Small, explicit MODFLOW 6 structured-grid package writer backed by FloPy."""
from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.models.adapters.standardized import ModelAdapter
from ecodata.models.contracts import ScenarioResult


REQUIRED_FIELDS = (
    "top", "bottom", "hydraulic_conductivity", "initial_head",
    "recharge", "constant_head",
)
REQUIRED_ATTRS = ("delr", "delc", "length_units", "time_units", "period_length", "nstp")


class MODFLOW6FloPyAdapter(ModelAdapter):
    """Append a FloPy-authored MODFLOW 6 text package after standardisation."""

    supports_partial = False

    def execute(self, schema, inputs, assignments, analysis, plan, **options):
        prepared = super().execute(schema, inputs, assignments, analysis, plan, **options)
        if not prepared.quality["passed"] or not prepared.output.data_vars:
            return prepared
        try:
            native_files, native_check = build_modflow6_package(prepared.output)
        except (SchemaError, ValueError, TypeError) as exc:
            quality = dict(prepared.quality)
            quality.update(passed=False, native_format={"verified": False, "reason": str(exc)})
            updated_plan = dict(prepared.plan)
            updated_plan.setdefault("failed_inputs", []).append({"role": "modflow6_native_package", "reason": str(exc)})
            return ScenarioResult(prepared.output, prepared.fused, prepared.files, prepared.analysis, updated_plan, quality)

        files = {**prepared.files, **native_files}
        quality = dict(prepared.quality)
        quality["native_format"] = native_check
        quality["completion"] = {
            "standardized_preprocessing": True,
            "native_format_output": True,
            "official_software_read": False,
            "official_model_run": False,
        }
        updated_plan = dict(prepared.plan)
        updated_plan["native_output_files"] = sorted(native_files)
        return ScenarioResult(prepared.output, prepared.fused, files, prepared.analysis, updated_plan, quality)

    def native_validation(self, result, schema):
        check = result.quality.get("native_format", {})
        return {
            "verified": False,
            "reason": "FloPy已回读原生文本结构，但尚未由官方mf6可执行程序读取和运行",
            "native_format_output": bool(check.get("verified")),
            "flopy_reload": bool(check.get("verified")),
        }


def validate_grid(dataset):
    """Return arrays ordered as DIS rows (north to south) and columns (west to east)."""
    from rasterio.crs import CRS
    missing_fields = [name for name in REQUIRED_FIELDS if name not in dataset]
    missing_attrs = [name for name in REQUIRED_ATTRS if dataset.attrs.get(name) in (None, "")]
    if missing_fields or missing_attrs:
        details = []
        if missing_fields:
            details.append("缺少字段：" + ", ".join(missing_fields))
        if missing_attrs:
            details.append("缺少网格/时间参数：" + ", ".join(missing_attrs))
        raise SchemaError("；".join(details))

    try:
        crs = CRS.from_user_input(dataset.attrs.get("crs"))
        metric = crs.is_projected and np.isclose(crs.linear_units_factor[1], 1.)
    except (ValueError, TypeError) as exc:
        raise SchemaError("MODFLOW 6 需要明确的投影坐标系 crs") from exc
    if not metric or str(dataset.attrs["length_units"]).upper() != "METERS" or str(dataset.attrs["time_units"]).upper() != "DAYS":
        raise SchemaError("当前场景要求米制投影、length_units=METERS、time_units=DAYS")
    for name in REQUIRED_FIELDS:
        if dataset[name].dims != ("y", "x"):
            raise SchemaError(f"{name} 必须使用 (y, x) 二维网格")
    for axis, spacing in (("x", "delr"), ("y", "delc")):
        if axis not in dataset.coords or dataset[axis].dims != (axis,):
            raise SchemaError(f"缺少网格中心坐标 {axis}")
        values = np.asarray(dataset[axis], dtype=float)
        delta = np.diff(values)
        if (not values.size or not np.isfinite(values).all()
                or not (np.all(delta > 0) or np.all(delta < 0))
                or not np.allclose(abs(delta), float(dataset.attrs[spacing]), rtol=1e-7, atol=1e-7)):
            raise SchemaError(f"{axis} 坐标必须单调且与 {spacing} 一致")
    ordered = dataset.sortby("x").sortby("y", ascending=False)
    arrays = {name: _grid(ordered[name].values, name) for name in REQUIRED_FIELDS}
    shape = arrays["top"].shape
    if any(value.shape != shape for value in arrays.values()):
        raise SchemaError("MODFLOW 6字段必须位于相同的二维结构网格")
    if np.any(arrays["bottom"] >= arrays["top"]):
        raise SchemaError("bottom 必须严格低于 top")
    if np.any(arrays["hydraulic_conductivity"] <= 0):
        raise SchemaError("hydraulic_conductivity 必须为正值")
    if np.any(arrays["recharge"] < 0):
        raise SchemaError("recharge 不能为负值")
    boundary = np.argwhere(np.isfinite(arrays["constant_head"]))
    if not len(boundary):
        raise SchemaError("constant_head 没有任何有效边界单元；平台不会编造边界条件")

    delr, delc = float(dataset.attrs["delr"]), float(dataset.attrs["delc"])
    period_length, steps = float(dataset.attrs["period_length"]), float(dataset.attrs["nstp"])
    if not np.isfinite([delr, delc, period_length, steps]).all() or min(delr, delc, period_length, steps) <= 0 or not steps.is_integer():
        raise SchemaError("网格间距和时段长度必须有限且为正，nstp 必须是正整数")
    return arrays, boundary, delr, delc, period_length, int(steps)


def build_modflow6_package(dataset):
    """Write and reload one-layer GWF input; all physical values must be supplied."""
    arrays, boundary, delr, delc, period_length, nstp = validate_grid(dataset)
    nrow, ncol = arrays["top"].shape

    try:
        import flopy
    except ImportError as exc:
        raise SchemaError("缺少 FloPy；请安装项目固定依赖后重试") from exc

    with TemporaryDirectory(prefix="ecodata-mf6-") as temp:
        workspace = Path(temp)
        sim = flopy.mf6.MFSimulation(sim_name="ecodata", sim_ws=workspace)
        flopy.mf6.ModflowTdis(sim, time_units=str(dataset.attrs["time_units"]),
                             nper=1, perioddata=[(period_length, nstp, 1.0)])
        flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
        gwf = flopy.mf6.ModflowGwf(sim, modelname="groundwater", save_flows=True)
        flopy.mf6.ModflowGwfdis(
            gwf, length_units=str(dataset.attrs["length_units"]), nlay=1,
            xorigin=float(dataset.x.min()) - delr / 2, yorigin=float(dataset.y.min()) - delc / 2,
            nrow=nrow, ncol=ncol, delr=delr, delc=delc,
            top=arrays["top"], botm=arrays["bottom"][None, :, :],
        )
        flopy.mf6.ModflowGwfic(gwf, strt=arrays["initial_head"][None, :, :])
        flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=arrays["hydraulic_conductivity"][None, :, :])
        flopy.mf6.ModflowGwfrcha(gwf, recharge=arrays["recharge"])
        stress = [((0, int(row), int(col)), float(arrays["constant_head"][row, col])) for row, col in boundary]
        flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: stress})
        flopy.mf6.ModflowGwfoc(
            gwf, head_filerecord="groundwater.hds", budget_filerecord="groundwater.cbc",
            saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        )
        sim.write_simulation(silent=True)

        # FloPy's independent read path checks the complete name/package reference graph.
        loaded = flopy.mf6.MFSimulation.load(sim_name="ecodata", sim_ws=workspace, verbosity_level=0)
        model = loaded.get_model("groundwater")
        if model is None or tuple(model.modelgrid.shape) != (1, nrow, ncol):
            raise SchemaError("FloPy回读后的MODFLOW 6网格与输入不一致")
        chd = np.full((nrow, ncol), np.nan)
        for cell in model.chd.stress_period_data.get_data(0):
            layer, row, col = cell["cellid"]
            chd[row, col] = cell["head"]
        restored = dict(top=model.dis.top.array, bottom=model.dis.botm.array[0],
                        hydraulic_conductivity=model.npf.k.array[0], initial_head=model.ic.strt.array[0],
                        recharge=model.rcha.recharge.array[0], constant_head=chd)
        for key, expected in arrays.items():
            if not np.allclose(restored[key], expected, equal_nan=True, rtol=1e-7, atol=0):
                raise SchemaError(f"FloPy 回读 {key} 数值或边界位置不一致")
        if not (np.allclose(model.modelgrid.xcellcenters[0], np.sort(dataset.x), rtol=0, atol=1e-6)
                and np.allclose(model.modelgrid.ycellcenters[:, 0], np.sort(dataset.y)[::-1], rtol=0, atol=1e-6)):
            raise SchemaError("FloPy 回读的网格中心位置不一致")

        files = {path.name: path.read_bytes() for path in workspace.iterdir() if path.is_file()}
        if not files or any(not payload for payload in files.values()):
            raise SchemaError("FloPy生成了空文件，禁止输出")
        manifest = {
            "generator": "FloPy", "flopy_version": flopy.__version__,
            "target": "MODFLOW 6 block-structured text input",
            "grid": {"nlay": 1, "nrow": nrow, "ncol": ncol, "delr": delr, "delc": delc},
            "boundary_cells": len(stress), "files": sorted(files),
            "crs": str(dataset.attrs["crs"]), "row_order": "north_to_south",
            "field_checks": list(restored),
            "validation": {
                "standardized_preprocessing": True,
                "native_format_output": True,
                "flopy_reload": True,
                "official_software_read": False,
                "official_model_run": False,
            },
        }
        files["modflow6_manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        return files, {
            "verified": True, "reader": f"FloPy {flopy.__version__}",
            "scope": "MODFLOW 6 input files reload and array comparison",
            "official_software_read": False, "official_model_run": False,
        }


def _grid(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise SchemaError(f"{name} 必须是二维规则网格")
    if name == "constant_head":
        if np.isinf(array).any():
            raise SchemaError("constant_head 不能包含无穷值")
    elif not np.isfinite(array).all():
        raise SchemaError(f"{name} 含缺失或无穷值")
    return array
