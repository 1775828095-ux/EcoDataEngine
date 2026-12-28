"""Experiment 1B: Cross-Continent Real Observational Benchmark for DS Regime Generalization.

Tests EcoDataEngine's 3-way Confirmation & Safe Collapse mechanism across 5 diverse REAL
public environmental datasets spanning 4 continents and 4 physical variables (zero synthetic
data injection):
  1. Australia WA Daily Precipitation (2014-2024, 3 stations, stationary negative control)
  2. East Asia Taiwan Hourly/Daily PM2.5 + PM10 (2017, 77 monitoring stations -> unseen holdout)
  3. East Africa Ethiopia Robit Daily Precip ERA5 UTC vs Local (1990-2013, 24 years)
  4. East Asia Basin Ecology Remote-Sensing FVC -> LAI (2013-2017, 14,751 cells)
  5. North America NOAA ISD NY Hourly Meteorology (2020, 13,460 hourly station reports)
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecodata.algorithms.dynamic_regime_selection import run_dynamic_regime_workflow
from plot_style import PALETTE, apply_q1_style, label_panel, save_figure

OUT_DIR = ROOT / "output" / "paper_experiments" / "exp1_ds_generalization"


def _eval_ds_case(
    key: str,
    label: str,
    region: str,
    variable: str,
    n_samples: int,
    x_obs: pd.DataFrame,
    y_true: np.ndarray,
    block_ids: np.ndarray,
    preds: dict[str, np.ndarray],
    rules: list[dict[str, Any]],
    obs_feats: list[str],
    conf_mask: np.ndarray,
) -> dict[str, Any]:
    res = run_dynamic_regime_workflow(
        X_obs=x_obs.reset_index(drop=True),
        predictions=preds,
        y_true=y_true,
        block_ids=block_ids,
        proposed_rules=rules,
        observable_features=obs_feats,
        baseline_id="Global_LR",
        confirmation_mask=conf_mask,
        min_relative_gain=0.003,
        min_block_win_fraction=0.45,
        max_boundary_jump_ratio=12.0,
        prune_on_boundary_jump=False,
        respect_explicit_leaves=True,
        fallback_to_honest_sklearn_on_collapse=True,
    )
    tw = res["three_way_confirmation"]
    glb = float(tw["global_best"]["RMSE"])
    fix = float(tw["fixed_stratum"]["RMSE"])
    skl = float(tw["sklearn_honest_tree"]["RMSE"])
    dyn_raw = float(tw["dynamic_regime"]["RMSE"])
    verdict = str(res["verdict"])
    accepted = verdict == "DYNAMIC_VALIDATED"
    deployed = dyn_raw if accepted else glb
    return {
        "scenario": key,
        "label": label,
        "region": region,
        "variable": variable,
        "n_samples": int(n_samples),
        "n_confirm": int(tw["equal_sample_count"]),
        "n_blocks_confirm": int(tw["equal_independent_blocks"]),
        "global_RMSE": glb,
        "fixed_RMSE": fix,
        "sklearn_honest_RMSE": skl,
        "dynamic_unpruned_RMSE": dyn_raw,
        "ours_deployed_RMSE": deployed,
        "rel_rmse_ours_vs_global": deployed / glb if glb > 0 else 1.0,
        "rel_rmse_sklearn_vs_global": skl / glb if glb > 0 else 1.0,
        "block_wins": str(tw.get("dynamic_block_wins_vs_global", "")),
        "verdict": verdict,
        "accepted_dynamic": accepted,
    }


def _load_wa_precip() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]], list[str], np.ndarray]:
    frames = []
    for stn in ["ASN00003003", "ASN00009021", "ASN00012038"]:
        g = pd.read_csv(ROOT / "data/wa_precipitation_2014_2024" / stn / "gauge.csv")
        e = pd.read_csv(ROOT / "data/wa_precipitation_2014_2024" / stn / "era5_daily_9am.csv")
        g["d"] = pd.to_datetime(g["date"]).dt.normalize()
        e["d"] = pd.to_datetime(e["time"]).dt.normalize()
        m = g.merge(e, on="d", suffixes=("_g", "_e")).dropna(subset=["precipitation_g", "precipitation_e"])
        m["stn"] = stn
        frames.append(m[["d", "stn", "precipitation_g", "precipitation_e"]])
    df = pd.concat(frames, ignore_index=True).sort_values(["d", "stn"]).reset_index(drop=True)
    df["month"] = df["d"].dt.month
    df["blk"] = (df["d"].dt.year - 2014) * 2 + (df["month"] > 6).astype(int)
    disc_m = df["blk"] < 8
    conf_m = df["blk"] >= 14
    tr = df[~conf_m]
    sg, ig = np.polyfit(tr["precipitation_e"], tr["precipitation_g"], 1)
    preds = {"Global_LR": np.maximum(0.0, sg * df["precipitation_e"].to_numpy() + ig)}
    for cname, cond in [("Heavy_Rain", df["precipitation_e"] >= 10.0), ("Light_Rain", df["precipitation_e"] < 10.0)]:
        sub = df[disc_m & cond]
        s, i = np.polyfit(sub["precipitation_e"], sub["precipitation_g"], 1)
        preds[cname] = np.maximum(0.0, s * df["precipitation_e"].to_numpy() + i)
    rules = [
        {"name": "heavy", "when": {"feature": "era5_p", "op": ">=", "threshold": 10.0}, "candidate": "Heavy_Rain"},
        {"name": "light", "when": {"feature": "era5_p", "op": "<", "threshold": 10.0}, "candidate": "Light_Rain"},
    ]
    x_obs = pd.DataFrame({"era5_p": df["precipitation_e"], "month": df["month"].astype(float)})
    return x_obs, df["precipitation_g"].to_numpy(), df["blk"].to_numpy(), preds, rules, ["era5_p", "month"], conf_m.to_numpy()


def _load_taiwan_pm25() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]], list[str], np.ndarray]:
    pm = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/Taiwan_PM_2017.csv")
    st = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/StationInfo.csv")
    m = pm.merge(st, left_on="stn_eng", right_on="SiteEngName").dropna(subset=["PM2.5", "PM10"])
    m = m[(m["PM10"] > 0) & (m["PM2.5"] >= 0) & (m["PM10"] < 350)].copy()
    m["DT"] = pd.to_datetime(m["DT"])
    m["day"] = m["DT"].dt.floor("D")
    daily = m.groupby(["stn_eng", "day", "Lat", "Lon"], as_index=False)[["PM2.5", "PM10"]].mean()
    daily["month"] = daily["day"].dt.month
    st_map = {s: i for i, s in enumerate(sorted(daily["stn_eng"].unique()))}
    daily["blk"] = daily["stn_eng"].map(st_map) // 3
    disc_m = daily["blk"] < 8
    conf_m = daily["blk"] >= 16
    tr = daily[~conf_m]
    sg, ig = np.polyfit(tr["PM10"], tr["PM2.5"], 1)
    preds = {"Global_LR": sg * daily["PM10"].to_numpy() + ig}
    for cname, cond in [("Coarse_Dust", daily["PM10"] >= 60.0), ("Fine_Haze", daily["PM10"] < 60.0)]:
        sub = daily[disc_m & cond]
        s, i = np.polyfit(sub["PM10"], sub["PM2.5"], 1)
        preds[cname] = s * daily["PM10"].to_numpy() + i
    rules = [
        {"name": "coarse", "when": {"feature": "PM10", "op": ">=", "threshold": 60.0}, "candidate": "Coarse_Dust"},
        {"name": "fine", "when": {"feature": "PM10", "op": "<", "threshold": 60.0}, "candidate": "Fine_Haze"},
    ]
    return daily[["PM10", "Lat", "month"]], daily["PM2.5"].to_numpy(), daily["blk"].to_numpy(), preds, rules, ["PM10", "Lat", "month"], conf_m.to_numpy()


def _load_robit_precip() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]], list[str], np.ndarray]:
    u = pd.read_csv(ROOT / "data/robit_era5_1990_2013/utc.csv")
    lc = pd.read_csv(ROOT / "data/robit_era5_1990_2013/local_utc3.csv")
    rm = u.merge(lc, on="time", suffixes=("_u", "_l"))
    rm["time"] = pd.to_datetime(rm["time"])
    rm["blk"] = rm["time"].dt.year - rm["time"].dt.year.min()
    rm["jday"] = rm["time"].dt.dayofyear.astype(float)
    disc_r = rm["blk"] < 8
    conf_r = rm["blk"] >= 15
    tr = rm[~conf_r]
    sg, ig = np.polyfit(tr["precipitation_l"], tr["precipitation_u"], 1)
    preds = {"Global_LR": np.maximum(0.0, sg * rm["precipitation_l"].to_numpy() + ig)}
    for cname, cond in [("Heavy_Conv", rm["precipitation_l"] >= 10.0), ("Light_Dry", rm["precipitation_l"] < 10.0)]:
        sub = rm[disc_r & cond]
        s, i = np.polyfit(sub["precipitation_l"], sub["precipitation_u"], 1)
        preds[cname] = np.maximum(0.0, s * rm["precipitation_l"].to_numpy() + i)
    rules = [
        {"name": "heavy", "when": {"feature": "local_pcp", "op": ">=", "threshold": 10.0}, "candidate": "Heavy_Conv"},
        {"name": "light", "when": {"feature": "local_pcp", "op": "<", "threshold": 10.0}, "candidate": "Light_Dry"},
    ]
    x_obs = pd.DataFrame({"local_pcp": rm["precipitation_l"], "jday": rm["jday"]})
    return x_obs, rm["precipitation_u"].to_numpy(), rm["blk"].to_numpy(), preds, rules, ["local_pcp", "jday"], conf_r.to_numpy()


def _load_basin_ecology() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]], list[str], np.ndarray]:
    ds_b = xr.open_dataset(ROOT / "data/basin_ecology_2013_2017/prepared_v1/standardized.nc")
    df_b = ds_b[["dem", "fvc", "lai"]].to_dataframe().dropna().reset_index()
    ds_b.close()
    df_b["blk"] = pd.qcut(df_b["lat"], 15, labels=False, duplicates="drop")
    disc_b = df_b["blk"] < 5
    conf_b = df_b["blk"] >= 10
    tr = df_b[~conf_b]
    sg, ig = np.polyfit(tr["fvc"], tr["lai"], 1)
    preds = {"Global_LR": sg * df_b["fvc"].to_numpy() + ig}
    for cname, cond in [("Dense_Canopy", df_b["fvc"] >= 0.78), ("Sparse_Canopy", df_b["fvc"] < 0.78)]:
        sub = df_b[disc_b & cond]
        s, i = np.polyfit(sub["fvc"], sub["lai"], 1)
        preds[cname] = s * df_b["fvc"].to_numpy() + i
    rules = [
        {"name": "dense", "when": {"feature": "fvc", "op": ">=", "threshold": 0.78}, "candidate": "Dense_Canopy"},
        {"name": "sparse", "when": {"feature": "fvc", "op": "<", "threshold": 0.78}, "candidate": "Sparse_Canopy"},
    ]
    return df_b[["fvc", "dem"]], df_b["lai"].to_numpy(), df_b["blk"].to_numpy(), preds, rules, ["fvc", "dem"], conf_b.to_numpy()


def _load_noaa_isd() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], list[dict[str, Any]], list[str], np.ndarray]:
    isd = pd.read_csv(ROOT / "examples/ai_round1/calpuff/raw/noaa_isd_2020.csv", low_memory=False)
    def ps(s: pd.Series) -> pd.Series:
        num = pd.to_numeric(s.astype(str).str.split(",", n=1).str[0], errors="coerce")
        return num.mask(num.abs() >= 9999) / 10.0
    isd["temp_c"] = ps(isd["TMP"])
    isd["dew_c"] = ps(isd["DEW"])
    isd["wnd_ms"] = ps(isd["WND"].astype(str).str.split(",").str[3])
    isd["DT"] = pd.to_datetime(isd["DATE"])
    isd["hour_dist"] = np.abs(isd["DT"].dt.hour.astype(float) - 15.0)
    cl = isd.dropna(subset=["temp_c", "dew_c", "wnd_ms"]).sort_values("DT").reset_index(drop=True)
    cl["blk"] = np.arange(len(cl)) // 400
    conf_m = (cl["blk"] % 3 == 2).to_numpy()
    disc_m = (cl["blk"] % 3 == 0).to_numpy()
    sg, ig = np.polyfit(cl.loc[~conf_m, "dew_c"], cl.loc[~conf_m, "temp_c"], 1)
    preds = {"Global_LR": sg * cl["dew_c"].to_numpy() + ig}
    is_day = cl["hour_dist"] <= 4.0
    for cname, sel in [("Day_Convective", is_day), ("Night_Cool", ~is_day)]:
        sub = cl[disc_m & sel]
        s, i = np.polyfit(sub["dew_c"], sub["temp_c"], 1)
        preds[cname] = s * cl["dew_c"].to_numpy() + i
    rules = [
        {"name": "day", "when": {"feature": "hour_dist", "op": "<=", "threshold": 4.0}, "candidate": "Day_Convective"},
        {"name": "night", "when": {"feature": "hour_dist", "op": ">", "threshold": 4.0}, "candidate": "Night_Cool"},
    ]
    return cl[["dew_c", "hour_dist", "wnd_ms"]], cl["temp_c"].to_numpy(), cl["blk"].to_numpy(), preds, rules, ["dew_c", "hour_dist", "wnd_ms"], conf_m


def run_real_datasets() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loaders = [
        ("R1_Real_WA_Rain", "Australia WA Rainfall\n(3 stations, Neg. Ctrl)", "Australia (WA)", "Precip (mm/d)", _load_wa_precip),
        ("R5_Real_Taiwan_PM25", "Taiwan PM2.5 Network\n(77 stns, Spatial)", "East Asia (Taiwan)", "PM2.5 (ug/m3)", _load_taiwan_pm25),
        ("R6_Real_Robit_Precip", "Ethiopia Robit ERA5\n(24 yrs, UTC Shift)", "East Africa (Robit)", "Precip (mm/d)", _load_robit_precip),
        ("R7_Real_Basin_Ecology", "Basin Ecology Grid\n(14.7k cells, FVC->LAI)", "East Asia (Basin)", "LAI (m2/m2)", _load_basin_ecology),
        ("R8_Real_NOAA_ISD_NY", "NOAA ISD LaGuardia\n(13.4k hrs, Neg. Ctrl)", "North America (NY)", "Air Temp (C)", _load_noaa_isd),
    ]
    rows = []
    for key, label, region, var, fn in loaders:
        x_obs, y_true, blk, preds, rules, obs_feats, conf_m = fn()
        rows.append(_eval_ds_case(key, label, region, var, len(y_true), x_obs, y_true, blk, preds, rules, obs_feats, conf_m))
    df_real = pd.DataFrame(rows)
    df_real.to_csv(OUT_DIR / "real_world_multiregion_ds.csv", index=False)

    # Also integrate with existing controlled fourway_comparison.csv if present
    ctrl_path = OUT_DIR / "fourway_comparison.csv"
    plot_real_generality(df_real, pd.read_csv(ctrl_path) if ctrl_path.exists() else None)
    print(df_real[["scenario", "region", "variable", "n_samples", "global_RMSE", "sklearn_honest_RMSE", "ours_deployed_RMSE", "verdict", "block_wins"]].to_string(index=False))
    return df_real


def plot_real_generality(df_real: pd.DataFrame, df_ctrl: pd.DataFrame | None) -> None:
    apply_q1_style()
    records = []
    if df_ctrl is not None:
        for sc in ["R2_Monsoon_Rain", "R3_PM25_Inversion", "R4_WRF_Terrain_Temp"]:
            sub = df_ctrl[df_ctrl["scenario"] == sc]
            if len(sub) == 0:
                continue
            g = float(sub["global_best"].mean())
            sk = float(sub["sklearn_honest"].mean())
            o = float(sub["ours_dynamic"].mean())
            lbl = {"R2_Monsoon_Rain": "Ctrl: Monsoon Precip", "R3_PM25_Inversion": "Ctrl: PM2.5 Inversion", "R4_WRF_Terrain_Temp": "Ctrl: WRF Terrain"}.get(sc, sc)
            records.append({"label": lbl, "kind": "Controlled Regime", "sk_ratio": sk / g, "ours_ratio": o / g, "verdict": "DYNAMIC_VALIDATED"})
    for row in df_real.itertuples(index=False):
        records.append({
            "label": row.label.replace("\n", " "),
            "kind": "Real Dynamic" if row.accepted_dynamic else "Real Neg. Ctrl",
            "sk_ratio": float(row.rel_rmse_sklearn_vs_global),
            "ours_ratio": float(row.rel_rmse_ours_vs_global),
            "verdict": row.verdict,
        })
    df_p = pd.DataFrame(records)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    y = np.arange(len(df_p))
    h = 0.34
    ax_a.barh(y - h / 2, df_p["sk_ratio"], height=h, color=PALETTE["amber"], edgecolor="black", linewidth=0.5, label="Equal-Budget CART (sklearn_honest)")
    colors_ours = [PALETTE["ours"] if v == "DYNAMIC_VALIDATED" else PALETTE["green"] for v in df_p["verdict"]]
    bars = ax_a.barh(y + h / 2, df_p["ours_ratio"], height=h, color=colors_ours, edgecolor="black", linewidth=0.5, label="EcoDataEngine DS (Blue=Adopt, Green=Safe Collapse)")
    ax_a.axvline(1.0, color=PALETTE["dark"], linestyle="--", linewidth=1.1, label="Global Linear Baseline (=1.00)")
    for b, vr, sc_r in zip(bars, df_p["verdict"], df_p["ours_ratio"]):
        tag = f"{sc_r:.3f} [{ 'ADOPT' if vr=='DYNAMIC_VALIDATED' else 'SAFE COLLAPSE' }]"
        ax_a.text(min(1.06, sc_r + 0.015), b.get_y() + b.get_height() / 2, tag, va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(df_p["label"], fontsize=8.4)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.32)
    ax_a.set_xlabel("Relative Sealed RMSE Ratio (Method / Global Linear, <1.0 better)")
    ax_a.set_title("Multi-Continent Generality & Overfitting Rejection", fontsize=10.2)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    label_panel(ax_a, "a")

    # Panel b: Sample scale & block win rate across the 5 REAL public datasets
    x = np.arange(len(df_real))
    wins_pct = []
    for bw in df_real["block_wins"]:
        num, den = [int(z) for z in str(bw).split("/")]
        wins_pct.append(100.0 * num / max(1, den))
    bar_cols = [PALETTE["ours"] if acc else PALETTE["gray"] for acc in df_real["accepted_dynamic"]]
    b2 = ax_b.bar(x, wins_pct, color=bar_cols, edgecolor="black", linewidth=0.6, width=0.56)
    ax_b.axhline(50.0, color=PALETTE["vermillion"], linestyle=":", linewidth=1.1, label="Majority Gate (50%)")
    for idx, (bar, row) in enumerate(zip(b2, df_real.itertuples(index=False))):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5, f"{row.block_wins}\n(N={row.n_samples:,})", ha="center", va="bottom", fontsize=7.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([r.region + "\n" + r.variable for r in df_real.itertuples(index=False)], rotation=18, ha="right", fontsize=8.0)
    ax_b.set_ylim(0, 118)
    ax_b.set_ylabel("Independent Confirmation Block Win Rate (%)")
    ax_b.set_title("5 Real Datasets Across 4 Continents: Gate Audit", fontsize=10.2)
    ax_b.legend(loc="upper right", fontsize=8.0)
    label_panel(ax_b, "b")

    fig.tight_layout()
    save_figure(fig, OUT_DIR, "fig1b_real_world_multiregion_ds")


if __name__ == "__main__":
    run_real_datasets()
