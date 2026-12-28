"""Master runner for the Q1 paper validation suite (Experiments 1-6)."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    ("Experiment 1A: DS Small-Sample Generalization & 4-Way Comparison", HERE / "exp1_ds_generalization.py"),
    ("Experiment 1B: 5 Real Multi-Continent Observational Datasets (DS Audit)", HERE / "exp1b_real_datasets.py"),
    ("Experiment 2: Scientific Safety Gates & Fault Isolation", HERE / "exp2_safety_and_isolation.py"),
    ("Experiment 3: Multi-Watershed SWAT+ (US Ames + KR Osu, Real WA & Robit)", HERE / "exp3_swatplus_downstream.py"),
    ("Experiment 4A: Multi-Scenario Spatial Fusion & Peak Fidelity (P3/EDK)", HERE / "exp4_multiscenario_fusion.py"),
    ("Experiment 4B: Real-Data Spatial Fusion (Basin DEM, Taiwan 77-Stn, LGHAP AOD)", HERE / "exp4b_real_spatial_fusion.py"),
    ("Experiment 5: Cross-Model & Multi-Modal Native Breadth (6 Model Families)", HERE / "exp5_cross_model_breadth.py"),
    ("Experiment 6: Downstream 3D Air Quality in Real CAMx v7.32", HERE / "exp6_camx_downstream.py"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EcoDataEngine paper validation experiments.")
    parser.add_argument("--skip-camx", action="store_true", help="Skip Experiment 6 (CAMx QEMU VM runs).")
    args = parser.parse_args()

    total_t0 = time.perf_counter()
    selected = [s for s in SCRIPTS if not (args.skip_camx and s[1].name == "exp6_camx_downstream.py")]
    for title, path in selected:
        print("=" * 72)
        print(f"RUNNING: {title}")
        print("=" * 72)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(path)], check=True)
        print(f"--> Finished in {time.perf_counter() - t0:.2f}s\n")
    print(f"ALL {len(selected)} EXPERIMENT SCRIPTS COMPLETED IN {time.perf_counter() - total_t0:.2f}s")


if __name__ == "__main__":
    main()
