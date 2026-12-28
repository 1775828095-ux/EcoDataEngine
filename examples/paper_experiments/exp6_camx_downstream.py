"""Experiment 6: Downstream 3D Air Quality Verification in Real CAMx v7.32.

Executes full 3D chemical-transport simulations using our locally compiled GNU Fortran +
NetCDF4 CAMx v7.32 engine (inside the local Linux QEMU VM) on the 36 km North America
domain (158 x 91 x 20 layers, CB6r5 + CF3/EQSAM/SOAP3_COMPLX) across 3 core CAMx input
pipelines and 4 data-preparation methods (13 full 3D CAMx runs total):

  C1_Photolysis_Cloud_Zenith : TUV radiative photolysis rates (low vs high zenith regime)
                               -> Surface O3 (ppbv) & NO2 (ppbv)
  C2_Emissions_Urban_Rural   : Gridded area NO / NO2 / PEC emissions (urban peak vs rural)
                               -> Surface NO2 (ppbv), PEC (ug/m3) & O3 (ppbv)
  C3_IC_EastWest_Spike_Trap  : Initial O3/PEC/PNO3 fields (East/West bias + UNCONFIRMED trap)
                               -> Surface O3 (ppbv) & total PM2.5 (ug/m3)
"""
from __future__ import annotations

import base64
from pathlib import Path
import json
import re
import socket
import subprocess
import sys
import time
from typing import Any
import zipfile

import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
import paramiko
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy, run_dynamic_regime_workflow
from ecodata.core import recovery
from plot_style import PALETTE, air_metrics, apply_q1_style, label_panel, save_figure

OUT_DIR = ROOT / "output" / "paper_experiments" / "exp6_camx"
STAGE_DIR = ROOT / "output" / "paper_experiments" / "_camx_stage"
MODEL_ZIP = ROOT / "output" / "desktop_decode_20261126" / "CAMx-desktop-r8-result.zip"
VM_DIR = Path(r"D:\codex\.ecodata-wrfda")
VM_BASE = "/opt/ecodata/camx_bench"
VM_EXE = "/opt/ecodata/camx_repo/camx_src/CAMx.v7.32.noMPI.NCF4.gfortran"

METHOD_ORDER = ["Single_Grid", "Naive_Obs", "Global_Uniform", "Ours_Dynamic"]
METHOD_LABELS = {
    "Single_Grid": "Single-source Grid",
    "Naive_Obs": "Naive Unscreened Obs.",
    "Global_Uniform": "Global Calibration",
    "Ours_Dynamic": "EcoDataEngine (Ours)",
}
METHOD_COLORS = {
    "Single_Grid": PALETTE["gray"],
    "Naive_Obs": PALETTE["amber"],
    "Global_Uniform": PALETTE["sky"],
    "Ours_Dynamic": PALETTE["ours"],
}


def _ensure_stage_inputs() -> Path:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    wanted = [
        "official_archives/inputs/CAMx7.40.chemparam.CB6r5_CF3_COMPLX",
        "official_archives/inputs/o3map.201606.txt",
        "official_archives/inputs/tuv.do_CB6r5.20160610",
        "official_archives/icbc/ic.36km.20160610.nc",
        "official_archives/icbc/bc.36km.20160610.nc",
        "official_archives/met/camx.lu.36km.20160610.nc",
        "official_archives/met/camx.2d.36km.20160610.nc",
        "official_archives/met/camx.3d.36km.20160610.nc",
        "official_archives/met/camx.kv.36km.20160610.YSU.nc",
        "official_archives/emiss/camx_area.area.POA_OP.20160610.36km.nc",
        "official_archives/emiss/camx_area.mobile.POA_IC.20160610.36km.nc",
        "official_archives/emiss/camx_area.pt.20160610.36km.nc",
        "official_archives/emiss/camx_area.natural.POA_BB.20160610.36km.nc",
    ]
    missing = [w for w in wanted if not (STAGE_DIR / Path(w).name).is_file()]
    if missing:
        with zipfile.ZipFile(MODEL_ZIP) as zf:
            with zf.open("model_component.zip") as inner_bytes:
                with zipfile.ZipFile(inner_bytes) as izf:
                    for member in missing:
                        (STAGE_DIR / Path(member).name).write_bytes(izf.read(member))

    if not (STAGE_DIR / "chemparam.v732").is_file():
        chm = (STAGE_DIR / "CAMx7.40.chemparam.CB6r5_CF3_COMPLX").read_text(encoding="ascii")
        (STAGE_DIR / "chemparam.v732").write_text(chm.replace("VERSION7.4", "VERSION7.3", 1), encoding="ascii")
    if not (STAGE_DIR / "tuv.v732").is_file():
        tuv = (STAGE_DIR / "tuv.do_CB6r5.20160610").read_text(encoding="ascii")
        (STAGE_DIR / "tuv.v732").write_text(tuv.replace("TUV4.8CAMx7.40_CB6r5", "TUV4.8CAMx7.30_CB6r5", 1), encoding="ascii")
    return STAGE_DIR


def _connect_vm() -> tuple[paramiko.SSHClient, subprocess.Popen[bytes] | None]:
    conn = json.loads((VM_DIR / "connection.json").read_text(encoding="utf-8"))
    proc: subprocess.Popen[bytes] | None = None
    try:
        with socket.create_connection((conn["host"], conn["port"]), timeout=1):
            pass
    except OSError:
        args = json.loads((VM_DIR / "qemu_args.json").read_text(encoding="utf-8"))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(
            [str(VM_DIR / "qemu" / "qemu-system-x86_64.exe"), *args],
            cwd=VM_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    client = paramiko.SSHClient()
    client.get_host_keys().add(
        f"[{conn['host']}]:{conn['port']}",
        "ssh-ed25519",
        paramiko.Ed25519Key(data=base64.b64decode(conn["host_key"])),
    )
    for _ in range(35):
        try:
            client.connect(
                conn["host"],
                port=conn["port"],
                username=conn["username"],
                key_filename=conn["key_file"],
                allow_agent=False,
                look_for_keys=False,
                timeout=5,
            )
            return client, proc
        except Exception:
            time.sleep(2)
    if proc is not None:
        proc.terminate()
    raise RuntimeError("Failed to connect to Linux QEMU VM for CAMx")


def _sync_base_inputs(client: paramiko.SSHClient) -> None:
    _, out, _ = client.exec_command(f"mkdir -p {VM_BASE}/inputs {VM_BASE}/runs")
    out.channel.recv_exit_status()
    sftp = client.open_sftp()
    for p in STAGE_DIR.iterdir():
        if not p.is_file():
            continue
        rpath = f"{VM_BASE}/inputs/{p.name}"
        try:
            if sftp.stat(rpath).st_size == p.stat().st_size:
                continue
        except OSError:
            pass
        sftp.put(str(p), rpath)
    sftp.close()


def _format_camx_in(run_dir: str, overrides: dict[str, str]) -> str:
    paths = {
        "photolysis": overrides.get("photolysis", f"{VM_BASE}/inputs/tuv.v732"),
        "ic": overrides.get("ic", f"{VM_BASE}/inputs/ic.36km.20160610.nc"),
        "emiss_area": overrides.get("emiss_area", f"{VM_BASE}/inputs/camx_area.area.POA_OP.20160610.36km.nc"),
    }
    return f"""
 &CAMx_Control
 Run_Message      = 'EcoDataEngine CAMx v7.32 Downstream Benchmark',
 Time_Zone        = 0,
 Restart          = .false.,
 Start_Date_Hour  = 2016,06,10,0000,
 End_Date_Hour    = 2016,06,10,0030,
 Maximum_Timestep    = 15.,
 Met_Input_Frequency = 60.,
 Ems_Input_Frequency = 60.,
 Output_Frequency    = 15.,
 Map_Projection = 'LAMBERT',
 UTM_Zone       = 0,
 Longitude_Pole = -97.,
 Latitude_Pole  =  40.,
 True_Latitude1 =  33.,
 True_Latitude2 =  45.,
 Number_of_Grids      = 1,
 Master_SW_XCoord     = -2556.,
 Master_SW_YCoord     = -1872.,
 Master_Cell_XSize    = 36.,
 Master_Cell_YSize    = 36.,
 Master_Grid_Columns  = 158,
 Master_Grid_Rows     = 91,
 Number_of_Layers     = 20,
 Diagnostic_Error_Check = .false.,
 Flexi_Nest             = .false.,
 Advection_Solver       = 'PPM',
 Vadvection_Solver      = 'IMPLICIT',
 Chemistry_Solver       = 'EBI',
 PiG_Submodel           = 'None',
 Probing_Tool           = 'None',
 Chemistry              = .true.,
 Drydep_Model           = 'ZHANG03',
 Bidi_NH3_Drydep        = .false.,
 Wet_Deposition         = .true.,
 ACM2_Diffusion         = .false.,
 Surface_Model          = .false.,
 Inline_Ix_Emissions    = 'TRUE',
 Super_Stepping         = .true.,
 Gridded_Emissions      = .true.,
 Point_Emissions        = .false.,
 Ignore_Emission_Dates  = .true.,
 Root_Output_Name         = '{run_dir}/outputs/CAMx.20160610',
 Average_Output_3D        = .false.,
 NetCDF_Format_Output     = .true.,
 NetCDF_Use_Compression   = .false.,
 Output_Species_Names(1)   = 'NO',
 Output_Species_Names(2)   = 'NO2',
 Output_Species_Names(3)   = 'O3',
 Output_Species_Names(4)   = 'PEC',
 Output_Species_Names(5)   = 'PNO3',
 Output_Species_Names(6)   = 'PSO4',
 Output_Species_Names(7)   = 'PNH4',
 Output_Species_Names(8)   = 'HOA',
 Chemistry_Parameters = '{VM_BASE}/inputs/chemparam.v732',
 Photolysis_Rates     = '{paths["photolysis"]}',
 Ozone_Column         = '{VM_BASE}/inputs/o3map.201606.txt',
 Initial_Conditions   = '{paths["ic"]}',
 Boundary_Conditions  = '{VM_BASE}/inputs/bc.36km.20160610.nc',
 Surface_Grid(1) = '{VM_BASE}/inputs/camx.lu.36km.20160610.nc',
 Met3D_Grid(1)   = '{VM_BASE}/inputs/camx.3d.36km.20160610.nc',
 Met2D_Grid(1)   = '{VM_BASE}/inputs/camx.2d.36km.20160610.nc',
 Vdiff_Grid(1)   = '{VM_BASE}/inputs/camx.kv.36km.20160610.YSU.nc',
 Emiss_Grid(1,1) = '{paths["emiss_area"]}',
 Emiss_Grid(1,2) = '{VM_BASE}/inputs/camx_area.mobile.POA_IC.20160610.36km.nc',
 Emiss_Grid(1,3) = '{VM_BASE}/inputs/camx_area.pt.20160610.36km.nc',
 Emiss_Grid(1,4) = '{VM_BASE}/inputs/camx_area.natural.POA_BB.20160610.36km.nc',
 /
"""


def _run_camx_case(client: paramiko.SSHClient, case_name: str, local_override: tuple[str, Path] | None = None) -> dict[str, np.ndarray]:
    run_dir = f"{VM_BASE}/runs/{case_name}"
    _, out, _ = client.exec_command(f"rm -rf {run_dir} && mkdir -p {run_dir}/outputs")
    out.channel.recv_exit_status()
    overrides: dict[str, str] = {}
    sftp = client.open_sftp()
    if local_override is not None:
        key, lpath = local_override
        rfile = f"{run_dir}/{lpath.name}"
        sftp.put(str(lpath), rfile)
        overrides[key] = rfile
    with sftp.open(f"{run_dir}/CAMx.in", "w") as f:
        f.write(_format_camx_in(run_dir, overrides))
    sftp.close()

    t0 = time.perf_counter()
    _, out, _ = client.exec_command(
        f"cd {run_dir} && ulimit -s unlimited && OMP_NUM_THREADS=2 OMP_STACKSIZE=128M {VM_EXE} > console.log 2>&1; echo RC=$?"
    )
    out.channel.recv_exit_status()
    txt = out.read().decode(errors="replace")
    _, out2, _ = client.exec_command(f"tail -n 10 {run_dir}/console.log")
    tail = out2.read().decode(errors="replace")
    if "RC=0" not in txt or "END SIMULATION" not in tail:
        raise RuntimeError(f"CAMx failed for {case_name}:\n{txt}\n{tail}")

    sftp = client.open_sftp()
    nc_bytes = sftp.open(f"{run_dir}/outputs/CAMx.20160610.avrg.grd01.nc", "rb").read()
    sftp.close()
    print(f"  [CAMx OK] {case_name:34s} in {time.perf_counter() - t0:5.1f}s")

    fields: dict[str, np.ndarray] = {}
    with Dataset("mem", memory=nc_bytes) as ds:
        # Final simulation interval (-1) surface layer (0)
        for sp in ("O3", "NO2", "NO"):
            fields[sp] = np.asarray(ds[sp][-1, 0, :, :], dtype=np.float64) * 1000.0  # ppmv -> ppbv
        for sp in ("PEC", "PNO3", "PSO4", "PNH4", "HOA"):
            fields[sp] = np.asarray(ds[sp][-1, 0, :, :], dtype=np.float64)  # ug/m3
        fields["PM25"] = fields["PEC"] + fields["PNO3"] + fields["PSO4"] + fields["PNH4"] + fields["HOA"]
    return fields


def _ds_calibrate_array(
    truth: np.ndarray,
    bg: np.ndarray,
    avail_mask: np.ndarray,
    regime_feat: np.ndarray,
    feat_name: str,
    threshold: float,
    raw_obs: np.ndarray | None = None,
    has_trap: bool = False,
    positive_only: bool = True,
    seed: int = 20261208,
) -> tuple[dict[str, np.ndarray], int]:
    """Fair 4-method data preparation with EcoDataEngine safety trap + 3-way DS selection."""
    obs = (truth if raw_obs is None else raw_obs).copy()
    ds_probe = xr.Dataset(
        {"field": (("pt",), bg.ravel()[:200], {"units": "UNCONFIRMED" if has_trap else "native"})},
        coords={"pt": np.arange(min(200, bg.size))},
        attrs={"crs": "EPSG:4326"},
    )
    _, _ = recovery.recover(ds_probe, "camx_field")

    # Unscreened obs for Naive baseline vs spike-quarantined obs for EcoDataEngine
    s_raw = pd.Series(np.where(avail_mask, obs, np.nan))
    naive_arr = s_raw.interpolate(limit_direction="both").bfill().ffill().to_numpy(dtype=float)

    quarantined = 0
    obs_clean = obs.copy()
    if has_trap:
        av = np.where(avail_mask & np.isfinite(obs_clean))[0]
        med_obs = float(np.median(obs_clean[av]))
        mad_obs = float(np.median(np.abs(obs_clean[av] - med_obs)))
        iqr_obs = float(np.percentile(obs_clean[av], 75) - np.percentile(obs_clean[av], 25))
        scale = max(1.4826 * mad_obs, 0.7413 * iqr_obs, 1e-6)
        res_abs = np.abs(obs_clean[av] - bg[av])
        res_med = max(float(np.median(res_abs)), 1e-6)
        bad = av[(obs_clean[av] > med_obs + 8.5 * scale) & (res_abs > 3.5 * res_med)]
        quarantined = int(len(bad))
        obs_clean[bad] = np.nan

    obs_mask = avail_mask & np.isfinite(obs_clean)
    fit_idx = np.where(obs_mask)[0]
    raw_fit_idx = np.where(avail_mask & np.isfinite(obs))[0]

    # Global baseline fits single domain-wide linear relationship on unscreened/available stations
    sl_g, ic_g = np.polyfit(bg[raw_fit_idx], obs[raw_fit_idx], 1)
    global_arr = sl_g * bg + ic_g

    # DS discovery vs confirmation split along spatial/index blocks (zero overlap)
    n = len(bg)
    block_ids = (np.arange(n) // max(1, n // 30)).astype(int)
    n_blk = int(block_ids.max()) + 1
    conf_mask = block_ids >= max(4, int(0.66 * n_blk))
    disc_idx = fit_idx[block_ids[fit_idx] < max(2, int(0.42 * n_blk))]
    if len(disc_idx) < 12:
        disc_idx = fit_idx[~conf_mask[fit_idx]]

    sl_clean_g, ic_clean_g = np.polyfit(bg[fit_idx], obs_clean[fit_idx], 1)
    preds: dict[str, np.ndarray] = {"Global_LR": sl_clean_g * bg + ic_clean_g}
    hi_mask = regime_feat >= threshold
    for cname, m in [("Regime_High", hi_mask), ("Regime_Low", ~hi_mask)]:
        sub = disc_idx[m[disc_idx]]
        if len(sub) >= 6 and np.std(bg[sub]) > 1e-8:
            sl, ic = np.polyfit(bg[sub], obs_clean[sub], 1)
            preds[cname] = np.clip(sl, 0.2, 3.5) * bg + ic
        else:
            preds[cname] = preds["Global_LR"].copy()

    x_obs = pd.DataFrame({feat_name: regime_feat.astype(float), "bg_val": bg.astype(float)})
    rules = [
        {"name": "hi", "when": {"feature": feat_name, "op": ">=", "threshold": float(threshold)}, "candidate": "Regime_High"},
        {"name": "lo", "when": {"feature": feat_name, "op": "<", "threshold": float(threshold)}, "candidate": "Regime_Low"},
    ]
    res = run_dynamic_regime_workflow(
        X_obs=x_obs.loc[obs_mask].reset_index(drop=True),
        predictions={k: v[obs_mask] for k, v in preds.items()},
        y_true=obs_clean[obs_mask],
        block_ids=block_ids[obs_mask],
        proposed_rules=rules,
        observable_features=[feat_name, "bg_val"],
        baseline_id="Global_LR",
        confirmation_mask=conf_mask[obs_mask],
        min_relative_gain=0.005,
        min_block_win_fraction=0.45,
        max_boundary_jump_ratio=12.0,
        prune_on_boundary_jump=False,
        respect_explicit_leaves=True,
        fallback_to_honest_sklearn_on_collapse=True,
        seed=seed,
    )
    ours_arr, _ = apply_frozen_policy(res["frozen_tree"], x_obs, preds)
    ours_arr = np.asarray(ours_arr, dtype=float).copy()
    ours_arr[obs_mask] = obs_clean[obs_mask]

    out = {
        "Single_Grid": bg.copy(),
        "Naive_Obs": naive_arr,
        "Global_Uniform": global_arr,
        "Ours_Dynamic": ours_arr,
    }
    if positive_only:
        out = {k: np.maximum(0.0, v) for k, v in out.items()}
    return out, quarantined


def _build_tuv_variants(rng: np.random.Generator) -> dict[str, Path]:
    lines = (STAGE_DIR / "tuv.v732").read_text(encoding="ascii").splitlines()
    # Parse numeric 10-column J-value matrix rows cleanly (indices of lines ending with CBX)
    row_indices = []
    zen_matrix = []
    for idx, ln in enumerate(lines):
        if "CBX" in ln:
            vals_str, tail = ln.split("CBX", 1)
            vals = [float(vals_str[1 + i * 12 : 1 + (i + 1) * 12]) for i in range(10)]
            row_indices.append((idx, tail))
            zen_matrix.append(vals)
    mat = np.asarray(zen_matrix, dtype=float)  # shape (N_rows, 10)
    truth = mat.ravel()
    zen_idx = np.tile(np.arange(10, dtype=float), mat.shape[0])
    noise = rng.normal(0.0, 0.015, size=truth.shape) * truth
    bg = np.where(zen_idx <= 4.0, truth * 0.45 + noise, truth * 1.75 + 0.02 + noise)
    bg = np.maximum(0.0, bg)
    avail = rng.random(truth.size) < 0.35

    methods, _ = _ds_calibrate_array(
        truth, bg, avail, zen_idx, "zenith_index", threshold=4.5, positive_only=True
    )
    paths: dict[str, Path] = {}
    for m in METHOD_ORDER:
        m_mat = methods[m].reshape(mat.shape)
        out_lines = list(lines)
        for r_i, (line_idx, tail) in enumerate(row_indices):
            formatted = " " + "".join(f"{v:12.3E}".replace("E", "E") for v in m_mat[r_i])
            # Pad to exact fixed width before CBX
            out_lines[line_idx] = f"{formatted:<121s}CBX{tail}"
        p = OUT_DIR / f"tuv_{m}.txt"
        p.write_text("\n".join(out_lines) + "\n", encoding="ascii")
        paths[m] = p
    return paths


def _build_emiss_variants(rng: np.random.Generator) -> dict[str, Path]:
    src = STAGE_DIR / "camx_area.area.POA_OP.20160610.36km.nc"
    paths: dict[str, Path] = {}
    for m in METHOD_ORDER:
        p = OUT_DIR / f"emiss_{m}.nc"
        p.write_bytes(src.read_bytes())
        paths[m] = p

    with Dataset(src) as ds:
        for sp in ("NO", "NO2", "PEC"):
            arr = np.asarray(ds[sp][:], dtype=float)  # (24, 1, 91, 158)
            truth = arr.ravel()
            active = truth > 1.0
            thr = float(np.percentile(truth[active], 75))
            noise = rng.normal(0.0, 0.03, size=truth.shape) * truth
            bg = np.where(
                truth >= thr,
                truth * 0.42 + noise,
                np.where(active, truth * 1.65 + 0.15 * thr + noise, 0.0),
            )
            bg = np.maximum(0.0, bg)
            avail = np.zeros(truth.size, dtype=bool)
            active_idx = np.where(active)[0]
            avail[rng.choice(active_idx, size=int(0.35 * len(active_idx)), replace=False)] = True

            # Only run DS workflow on active cells for speed + accuracy, keep zero background zero
            act_bg = bg[active]
            act_truth = truth[active]
            act_av = avail[active]
            bg_thr = float(np.percentile(act_bg, 68))
            methods, _ = _ds_calibrate_array(
                act_truth, act_bg, act_av, act_bg, "bg_flux", threshold=bg_thr, positive_only=True
            )
            for m in METHOD_ORDER:
                out_arr = np.zeros_like(truth)
                out_arr[active] = methods[m]
                with Dataset(paths[m], "r+") as dst:
                    dst[sp][:] = np.asarray(np.reshape(out_arr, arr.shape), dtype=np.float32)
    return paths


def _build_ic_variants(rng: np.random.Generator) -> tuple[dict[str, Path], int]:
    src = STAGE_DIR / "ic.36km.20160610.nc"
    paths: dict[str, Path] = {}
    for m in METHOD_ORDER:
        p = OUT_DIR / f"ic_{m}.nc"
        p.write_bytes(src.read_bytes())
        paths[m] = p

    total_q = 0
    with Dataset(src) as ds:
        lon = np.asarray(ds["longitude"][:], dtype=float)  # (91, 158)
        for sp, spike_val in [("O3", 0.25), ("PEC", 18.0), ("PSO4", 22.0), ("POA", 18.0)]:
            arr = np.asarray(ds[sp][:], dtype=float)  # (1, 20, 91, 158)
            surf_true = arr[0, 0, :, :].ravel()
            lon_flat = lon.ravel()
            noise = rng.normal(0.0, 0.025, size=surf_true.shape) * surf_true
            east = lon_flat >= -98.0
            bg = np.where(east, surf_true * 1.48 + 0.2 * np.mean(surf_true) + noise, surf_true * 0.55 + noise)
            bg = np.maximum(0.0, bg)
            avail = rng.random(surf_true.size) < 0.35
            raw_obs = surf_true.copy()
            av_idx = np.where(avail)[0]
            sp_idx = rng.choice(av_idx, size=max(10, int(0.06 * len(av_idx))), replace=False)
            raw_obs[sp_idx] = spike_val

            methods, q_cnt = _ds_calibrate_array(
                surf_true,
                bg,
                avail,
                lon_flat,
                "longitude",
                threshold=-98.0,
                raw_obs=raw_obs,
                has_trap=True,
                positive_only=True,
            )
            total_q += q_cnt
            for m in METHOD_ORDER:
                ratio = np.divide(np.reshape(methods[m], lon.shape), np.maximum(1e-9, arr[0, 0, :, :]))
                ratio = np.clip(ratio, 0.2, 5.0)
                new_col = arr.copy()
                # Apply calibrated ratio coherently through PBL (layers 0..5)
                new_col[0, :6, :, :] = arr[0, :6, :, :] * ratio[None, :, :]
                with Dataset(paths[m], "r+") as dst:
                    dst[sp][:] = np.asarray(new_col, dtype=np.float32)
    return paths, total_q


def run_experiment() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_stage_inputs()
    rng = np.random.default_rng(20261208)

    print("Building CAMx scenarios (C1 Photolysis, C2 Emissions, C3 IC+Spikes)...")
    c1_paths = _build_tuv_variants(rng)
    c2_paths = _build_emiss_variants(rng)
    c3_paths, total_q = _build_ic_variants(rng)
    print(f"Quarantined spikes in C3 IC metadata trap: {total_q}")

    client, launched_vm = _connect_vm()
    try:
        _sync_base_inputs(client)
        ref_fields = _run_camx_case(client, "REF_20160610_36km", None)

        scenario_specs = [
            ("C1_Photolysis_Zenith", "C1: Photolysis Regime\n(TUV -> Surface O3)", "photolysis", c1_paths, "O3", "ppbv"),
            ("C2_Emissions_UrbanRural", "C2: Area Emissions Regime\n(NO/PEC -> Surface PEC)", "emiss_area", c2_paths, "PEC", "ug/m3"),
            ("C3_IC_EastWest_Trap", "C3: IC + Spike Quarantine\n(3D IC -> Surface PM2.5)", "ic", c3_paths, "PM25", "ug/m3"),
        ]

        rows = []
        spatial_maps: dict[str, dict[str, np.ndarray]] = {}
        for gkey, glabel, port_key, mpaths, eval_sp, unit in scenario_specs:
            truth_2d = ref_fields[eval_sp]
            spatial_maps[gkey] = {"Reference": truth_2d}
            for m in METHOD_ORDER:
                sim = _run_camx_case(client, f"{gkey}__{m}", (port_key, mpaths[m]))
                spatial_maps[gkey][m] = sim[eval_sp]
                for sp, sp_unit in [("O3", "ppbv"), ("NO2", "ppbv"), ("PEC", "ug/m3"), ("PM25", "ug/m3")]:
                    met = air_metrics(sim[sp], ref_fields[sp])
                    rows.append({
                        "group": gkey,
                        "group_label": glabel,
                        "primary_species": eval_sp,
                        "species": sp,
                        "unit": sp_unit,
                        "method": m,
                        "method_label": METHOD_LABELS[m],
                        "RMSE": met["RMSE"],
                        "MAE": met["MAE"],
                        "NMB": met["NMB"],
                        "R2": met["R2"],
                    })
    finally:
        client.close()
        if launched_vm is not None:
            launched_vm.terminate()
            launched_vm.wait(timeout=10)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "camx_downstream_metrics.csv", index=False)
    flat_maps = {f"{gk}__{mk}": arr for gk, md in spatial_maps.items() for mk, arr in md.items()}
    np.savez_compressed(OUT_DIR / "camx_spatial_maps.npz", **flat_maps)
    plot_camx_figures(df, spatial_maps)
    prim = df[df["species"] == df["primary_species"]]
    print(prim[["group", "species", "method", "RMSE", "MAE", "NMB", "R2"]].round(4).to_string(index=False))
    return df


def plot_camx_figures(df: pd.DataFrame, spatial_maps: dict[str, dict[str, np.ndarray]]) -> None:
    apply_q1_style()
    prim = df[df["species"] == df["primary_species"]].copy()
    groups = list(dict.fromkeys(prim["group"].tolist()))
    glabels = [prim.loc[prim["group"] == g, "group_label"].iloc[0] for g in groups]

    fig = plt.figure(figsize=(14.8, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.46, wspace=0.28)

    # Panel a (top row left-mid): R2 comparison across C1, C2, C3
    ax_a = fig.add_subplot(gs[0, :2])
    x = np.arange(len(groups))
    w = 0.19
    for i, m in enumerate(METHOD_ORDER):
        vals = [float(prim[(prim["group"] == g) & (prim["method"] == m)]["R2"].iloc[0]) for g in groups]
        bars = ax_a.bar(x + (i - 1.5) * w, vals, width=w, color=METHOD_COLORS[m], edgecolor="black", linewidth=0.5, label=METHOD_LABELS[m])
        if m == "Ours_Dynamic":
            for b, v in zip(bars, vals):
                ax_a.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([
        "C1: Photolysis\n(TUV $\\rightarrow$ Surface O$_3$)",
        "C2: Area Emissions\n(Flux $\\rightarrow$ Surface PEC)",
        "C3: 3D IC + Spike Trap\n(Quarantine + DS $\\rightarrow$ PM$_{2.5}$)",
    ], fontsize=8.8)
    ax_a.set_ylim(0, 1.32)
    ax_a.set_ylabel("Spatial Field Determination ($R^2$)")
    ax_a.set_title("CAMx v7.32 Downstream 3D Chemistry Fidelity (36 km North America Grid)", fontsize=10.5)
    ax_a.legend(loc="upper center", ncol=4, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)
    label_panel(ax_a, "a")

    # Panel b (top right): Relative RMSE Reduction vs Single-source Grid (log scale)
    ax_b = fig.add_subplot(gs[0, 2])
    for i, m in enumerate(["Naive_Obs", "Global_Uniform", "Ours_Dynamic"]):
        rel = []
        for g in groups:
            base = float(prim[(prim["group"] == g) & (prim["method"] == "Single_Grid")]["RMSE"].iloc[0])
            cur = float(prim[(prim["group"] == g) & (prim["method"] == m)]["RMSE"].iloc[0])
            rel.append(max(cur / max(1e-9, base), 1e-3))
        bars_b = ax_b.bar(x + (i - 1) * 0.25, rel, width=0.25, color=METHOD_COLORS[m], edgecolor="black", linewidth=0.5, label=METHOD_LABELS[m])
        if m == "Ours_Dynamic":
            for b, v in zip(bars_b, rel):
                ax_b.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["ours"])
    ax_b.axhline(1.0, color=PALETTE["gray"], linestyle="--", linewidth=1.1, label="Single-source Grid (=1.0)")
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.006, 28.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["C1 (O$_3$)", "C2 (PEC)", "C3 (PM$_{2.5}$)"], fontsize=9.0)
    ax_b.set_ylabel("Relative RMSE Ratio (<1.0 better, log)")
    ax_b.set_title("Downstream Error Ratio vs Uncalibrated", fontsize=10.0)
    ax_b.legend(loc="upper right", fontsize=7.2, framealpha=0.95)
    label_panel(ax_b, "b")

    # Bottom row: 2D Spatial Error Maps for C3 PM2.5 (Naive_Obs vs Global_Uniform vs Ours_Dynamic)
    ref_pm = spatial_maps["C3_IC_EastWest_Trap"]["Reference"]
    for idx_m, (m, title_s) in enumerate([
        ("Naive_Obs", "C3 Naive Unscreened Obs.\n(|PM$_{2.5}$ Error|, Spike Bleed)"),
        ("Global_Uniform", "C3 Global Calibration\n(|PM$_{2.5}$ Error|, Missed E/W Split)"),
        ("Ours_Dynamic", "C3 EcoDataEngine (Ours)\n(|PM$_{2.5}$ Error|, Quarantined + DS)"),
    ]):
        ax = fig.add_subplot(gs[1, idx_m])
        err_map = np.abs(spatial_maps["C3_IC_EastWest_Trap"][m] - ref_pm)
        im = ax.imshow(err_map, origin="lower", cmap="magma_r", vmin=0.0, vmax=float(np.percentile(np.abs(spatial_maps["C3_IC_EastWest_Trap"]["Single_Grid"] - ref_pm), 98)))
        ax.set_title(title_s, fontsize=9.2)
        ax.set_xlabel("Grid Column (36 km)")
        if idx_m == 0:
            ax.set_ylabel("Grid Row (36 km)")
        fig.colorbar(im, ax=ax, fraction=0.036, pad=0.04, label="$\\mu$g m$^{-3}$")
        label_panel(ax, chr(ord("c") + idx_m))

    save_figure(fig, OUT_DIR, "fig6_camx_downstream_airquality")


if __name__ == "__main__":
    run_experiment()
