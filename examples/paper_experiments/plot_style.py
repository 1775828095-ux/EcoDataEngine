"""Q1 journal publication figure styling (SciencePlots Nature/Science + Okabe-Ito)."""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette + muted scientific neutrals
PALETTE = {
    "ours": "#0072B2",        # Deep science blue
    "green": "#009E73",       # Bluish green
    "vermillion": "#D55E00",  # Accent orange-red
    "amber": "#E69F00",       # Warm amber
    "purple": "#CC79A7",      # Muted purple
    "sky": "#56B4E9",         # Sky blue
    "gray": "#6C757D",        # Neutral baseline gray
    "dark": "#212529",        # Charcoal / reference truth
    "light_gray": "#CED4DA",
}

METHOD_COLORS = [
    PALETTE["gray"],
    PALETTE["amber"],
    PALETTE["sky"],
    PALETTE["ours"],
    PALETTE["vermillion"],
    PALETTE["green"],
    PALETTE["purple"],
]


def apply_q1_style(font_size: float = 8.0) -> None:
    """Configure Matplotlib rcParams following SciencePlots Nature guidelines."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei"],
        "axes.unicode_minus": False,
        "font.size": font_size,
        "axes.titlesize": font_size + 0.5,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1.0,
        "ytick.labelsize": font_size - 1.0,
        "legend.fontsize": font_size - 1.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#DEE2E6",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
    })


def label_panel(ax: plt.Axes, letter: str, title: str = "", pad: float = 8.0) -> None:
    """Place a clean bold panel title '(a) Title' flush-left above the axis without overlaps."""
    full = f"({letter})  {title}" if title else f"({letter})"
    ax.set_title(full, loc="left", pad=pad, fontsize=8.5, fontweight="bold", color=PALETTE["dark"])


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("png", "pdf", "svg"):
        target = out_dir / f"{stem}.{ext}"
        kwargs = {"dpi": 350} if ext == "png" else {}
        fig.savefig(target, bbox_inches="tight", **kwargs)
        paths[ext] = str(target)
    plt.close(fig)
    return paths


def hydro_metrics(sim: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Compute Q1 standard hydrological metrics: NSE, KGE, PBIAS (%), RMSE, R2."""
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    mask = np.isfinite(sim) & np.isfinite(obs)
    sim, obs = sim[mask], obs[mask]
    if len(sim) < 2:
        return {"NSE": float("nan"), "KGE": float("nan"), "PBIAS": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "PeakErrPct": float("nan")}
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = 1.0 - float(np.sum((sim - obs) ** 2)) / denom if denom > 0 else float("nan")
    r = float(np.corrcoef(sim, obs)[0, 1]) if np.std(sim) > 0 and np.std(obs) > 0 else 0.0
    alpha = float(np.std(sim) / np.std(obs)) if np.std(obs) > 0 else 1.0
    beta = float(np.mean(sim) / np.mean(obs)) if abs(np.mean(obs)) > 1e-12 else 1.0
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    pbias = 100.0 * float(np.sum(sim - obs) / np.sum(obs)) if abs(np.sum(obs)) > 1e-12 else float("nan")
    rmse = float(np.sqrt(np.mean((sim - obs) ** 2)))
    peak_obs = float(np.max(obs))
    peak_sim = float(np.max(sim))
    peak_err_pct = 100.0 * (peak_sim - peak_obs) / peak_obs if peak_obs > 1e-12 else float("nan")
    return {
        "NSE": nse,
        "KGE": kge,
        "PBIAS": pbias,
        "RMSE": rmse,
        "R2": r * r,
        "PeakErrPct": peak_err_pct,
    }


def air_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Compute standard atmospheric/environmental metrics: RMSE, MAE, Bias, NMB (%), R2."""
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[mask], obs[mask]
    diff = pred - obs
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    nmb = 100.0 * float(np.sum(diff) / np.sum(obs)) if abs(np.sum(obs)) > 1e-12 else float("nan")
    r = float(np.corrcoef(pred, obs)[0, 1]) if np.std(pred) > 0 and np.std(obs) > 0 else 0.0
    return {"RMSE": rmse, "MAE": mae, "Bias": bias, "NMB": nmb, "R2": r * r}
