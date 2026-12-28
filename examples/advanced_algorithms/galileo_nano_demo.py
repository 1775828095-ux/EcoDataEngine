"""Small reproducible Galileo integration demo; no scientific accuracy claim."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.registry import create_default_registry
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.schemas import EcoDataBundle


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    output_dir = project / "output" / "algorithm_integration_galileo"
    output_dir.mkdir(parents=True, exist_ok=True)

    y = np.arange(8, dtype=np.float32) * 30
    x = np.arange(8, dtype=np.float32) * 30
    yy, xx = np.meshgrid(y, x, indexing="ij")
    elevation = 40 + 0.15 * xx + 0.08 * yy + 4 * np.sin(xx / 75)
    slope = np.hypot(*np.gradient(elevation, 30, 30)).astype(np.float32)
    source = xr.Dataset(
        {
            "elevation": (("y", "x"), elevation.astype(np.float32), {"units": "m"}),
            "slope": (("y", "x"), slope, {"units": "degree"}),
        },
        coords={"y": y, "x": x},
        attrs={"crs": "EPSG:32650", "purpose": "synthetic interface smoke test only"},
    )
    source_path = output_dir / "galileo_demo_input.nc"
    source.to_netcdf(source_path, engine="h5netcdf")

    context = AlgorithmContext(
        sources=(EcoDataBundle(source),),
        variable="galileo_embedding",
        semantic_type="continuous",
        parameters={"patch_size": 2, "input_resolution_m": 30, "month": 8},
    )
    plan = AlgorithmPlan(
        "galileo_nano_feature_demo",
        ("features.galileo_nano",),
        1.0,
        ("验证官方 Galileo nano 特征编码器与 EcoData Engine 注册器、质量门的连接",),
    )
    result = UnifiedAlgorithmPipeline(create_default_registry()).run(context, plan)
    result_path = output_dir / "galileo_demo_features.nc"
    result.data.dataset.to_netcdf(result_path, engine="h5netcdf")
    report = {
        **result.report,
        "input_file": str(source_path),
        "output_file": str(result_path),
        "scientific_accuracy_claim": False,
        "note": "This smoke test verifies execution and structure, not environmental prediction accuracy.",
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
