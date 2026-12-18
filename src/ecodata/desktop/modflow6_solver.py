"""Optional local MF6 execution. No executable or simulation file comes from the import archive."""
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def installed_solver():
    configured = os.environ.get("ECODATA_MF6_EXE")
    target = Path(configured) if configured else (
        Path(sys.prefix) / "opt" / "modflow6" / "bin" / ("mf6.exe" if os.name == "nt" else "mf6"))
    if target.is_absolute() and target.name.lower() in {"mf6", "mf6.exe"} and target.is_file():
        return target.resolve()
    return None


def invoke(exe, root):
    try:
        proc = subprocess.run([str(exe)], cwd=root, timeout=120, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError("本地求解超过 120 秒，可取消勾选后仅导出输入") from exc
    log = proc.stdout.decode("utf8", errors="replace")
    if proc.returncode or "Normal termination of simulation" not in log:
        raise ValueError("MODFLOW 6 求解未正常结束，未确认结果。可取消勾选后导出输入。\n" + log[-700:])
    return re.search(r"VERSION\s+([0-9.]+)", log)


def run_solver(files, manifest, dataset):
    from flopy.utils import CellBudgetFile, HeadFile

    exe = installed_solver()
    if not exe:
        raise ValueError("本机未配置 mf6 求解器，可取消勾选并仅导出输入")
    grid = manifest["grid"]
    shape = (1, grid["nrow"], grid["ncol"])
    steps = int(dataset.attrs["nstp"])
    if steps * (int(np.prod(shape)) + 100) > 2_000_000:
        raise ValueError("超过桌面试算规模上限，请取消勾选，导出后在专用求解环境运行")
    with TemporaryDirectory(prefix="ecodata-solve-") as folder:
        root = Path(folder)
        for name in manifest["files"]:
            if not re.fullmatch(r"[a-z0-9_]+\.[a-z0-9]+", name):
                raise ValueError("原生输入名不符合当前 GWF 场景")
            (root / name).write_bytes(files[name])
        version = invoke(exe, root)
        with HeadFile(root / "groundwater.hds") as heads:
            times = heads.get_times()
            if len(times) != steps or not np.isclose(times[-1], float(dataset.attrs["period_length"])):
                raise ValueError("求解输出时间与应力期不一致")
            head = heads.get_data(totim=times[-1])
        if head.shape != shape or not np.isfinite(head).all() or (abs(head) >= 1.e20).any():
            raise ValueError("水头输出包含干涸、无效值或形状不匹配")
        chd = dataset.constant_head.sortby("x").sortby("y", ascending=False).values
        mask = np.isfinite(chd)
        if not np.allclose(head[0][mask], chd[mask], rtol=1e-7, atol=1e-8):
            raise ValueError("水头结果与给定边界不一致")
        with CellBudgetFile(root / "groundwater.cbc") as budget:
            rates = np.concatenate([budget.get_data(text=name, totim=times[-1])[0]["q"]
                                    for name in ("CHD", "RCHA")])
        if not np.isfinite(rates).all():
            raise ValueError("水量收支存在无效值")
        incoming, outgoing = float(rates[rates > 0].sum()), float(-rates[rates < 0].sum())
        mean = (incoming + outgoing) / 2
        discrepancy = abs(incoming - outgoing) * 100 / mean if mean else 0.
        if discrepancy > 0.1:
            raise ValueError(f"末步水量收支相对差 {discrepancy:.6g}% 超出桌面试算阈值 0.1%")
        check = dict(version=version.group(1) if version else None, normal_termination=True,
                     final_time_days=float(times[-1]), boundary_match=True,
                     head_min_m=float(head.min()), head_max_m=float(head.max()),
                     inflow_m3_day=incoming, outflow_m3_day=outgoing,
                     abs_budget_discrepancy_percent=discrepancy, limit_percent=0.1)
        outputs = {name: (root / name).read_bytes() for name in
                   ("groundwater.hds", "groundwater.cbc", "groundwater.lst", "mfsim.lst")}
        return check, outputs
