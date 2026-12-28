"""Reproducible synthetic end-to-end test for the multi-source framework."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.registry import create_default_registry
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.schemas import EcoDataBundle


def _run(context, algorithm_id):
    return UnifiedAlgorithmPipeline(create_default_registry()).run(
        context, AlgorithmPlan(algorithm_id, (algorithm_id,), 1.0, ("reproducible synthetic integration test",))
    )


def _grid(name, values, lat, lon, *, unit, source_id, kind="continuous", semantics="cell_mean"):
    dataset = xr.Dataset({name: (("lat", "lon"), np.asarray(values, dtype=np.float32))}, coords={"lat": lat, "lon": lon}, attrs={"crs": "EPSG:4326", "source_id": source_id})
    dataset[name].attrs.update(units=unit, data_kind=kind, spatial_semantics=semantics)
    return EcoDataBundle(dataset)


def main():
    project = Path(__file__).resolve().parents[2]
    output_dir = project / "output" / "multisource_framework_demo"
    output_dir.mkdir(parents=True, exist_ok=True)
    registry = create_default_registry()

    # 1. Official Galileo multi-group feature extraction.
    fine = np.linspace(0, 210, 8, dtype=np.float32)
    medium = np.linspace(0, 210, 4, dtype=np.float32)
    yy, xx = np.meshgrid(fine, fine, indexing="ij")
    terrain = xr.Dataset(
        {"elevation": (("y", "x"), 50 + 0.2 * xx + 0.1 * yy), "slope": (("y", "x"), np.full((8, 8), 8.0))},
        coords={"y": fine, "x": fine}, attrs={"crs": "EPSG:32650"},
    )
    s2_base = np.linspace(800, 2400, 16, dtype=np.float32).reshape(4, 4)
    s2 = xr.Dataset(
        {"B2": (("y", "x"), s2_base), "B3": (("y", "x"), s2_base + 100), "B4": (("y", "x"), s2_base + 200)},
        coords={"y": medium, "x": medium}, attrs={"crs": "EPSG:32650"},
    )
    era5 = xr.Dataset(
        {"temperature_2m": xr.DataArray(289.0), "total_precipitation_sum": xr.DataArray(0.004)},
        attrs={"crs": "EPSG:32650"},
    )
    galileo_context = AlgorithmContext(
        sources=(EcoDataBundle(terrain),), auxiliaries=(s2, era5), variable="galileo_embedding",
        semantic_type="continuous", parameters={"patch_size": 2, "input_resolution_m": 30, "month": 8},
    )
    galileo = _run(galileo_context, "features.galileo_nano")
    galileo.data.dataset.to_netcdf(output_dir / "01_galileo_multigroup_features.nc", engine="h5netcdf")

    # 2. Semantics-aware cross-scale preparation: land-cover fractions + LAI + temperature.
    geo_fine = np.linspace(0.0625, 0.9375, 8)
    geo_medium = np.linspace(0.125, 0.875, 4)
    geo_coarse = np.linspace(0, 1, 2)
    landuse = np.tile(np.array([1, 1, 2, 2, 1, 1, 2, 2]), (8, 1))
    lai = 1 + geo_medium[:, None] + geo_medium[None, :]
    temperature = 280 + 4 * geo_coarse[:, None] + 2 * geo_coarse[None, :]
    cross_context = AlgorithmContext(
        sources=(_grid("landuse", landuse, geo_fine, geo_fine, unit="1", source_id="landuse", kind="categorical"),),
        auxiliaries=(
            _grid("LAI", lai, geo_medium, geo_medium, unit="m2 m-2", source_id="lai").dataset,
            _grid("temperature", temperature, geo_coarse, geo_coarse, unit="K", source_id="temperature").dataset,
        ),
        variable="feature_stack", semantic_type="multidimensional_array",
        target_lat=tuple(geo_medium), target_lon=tuple(geo_medium),
    )
    cross_scale = _run(cross_context, "scale.semantic_stack")
    cross_scale.data.dataset.to_netcdf(output_dir / "02_cross_scale_features.nc", engine="h5netcdf")

    # 3. Target-value fusion: two biased backgrounds + separated train/validation/test observations.
    lat = np.linspace(39, 40, 8)
    lon = np.linspace(115, 116, 8)
    truth = 35 + 12 * (lat[:, None] - 39) + 8 * (lon[None, :] - 115) + 3 * np.sin((lat[:, None] - 39) * np.pi)
    background_a = 1.18 * truth + 18 + 1.5 * np.sin((lon[None, :] - 115) * 2 * np.pi) + np.cos((lat[:, None] - 39) * np.pi)
    background_b = 0.82 * truth - 5 + 2 * np.cos((lon[None, :] - 115) * np.pi)
    observations = []
    for number, (i, j) in enumerate([(i, j) for i in range(8) for j in range(8)][:30]):
        split = "train" if number < 16 else "validation" if number < 24 else "test"
        observations.append({"latitude": lat[i], "longitude": lon[j], "value": truth[i, j], "split": split})
    fusion_context = AlgorithmContext(
        sources=(
            _grid("pm25", background_a, lat, lon, unit="ug m-3", source_id="background_a"),
            _grid("pm25", background_b, lat, lon, unit="ug m-3", source_id="background_b"),
        ),
        observations=pd.DataFrame(observations), variable="pm25", semantic_type="continuous",
        model_constraints={"nonnegative": True},
    )
    fused = _run(fusion_context, "fusion.quality_aware")
    fused.data.dataset.to_netcdf(output_dir / "03_quality_aware_fused_pm25.nc", engine="h5netcdf")

    fractions = cross_scale.data.dataset.landuse__fraction_1 + cross_scale.data.dataset.landuse__fraction_2
    summary = {
        "data_status": "synthetic_interface_validation_not_real_scientific_evidence",
        "registry_algorithms": [item.id for item in registry.specs() if item.id in {"features.galileo_nano", "scale.semantic_stack", "fusion.quality_aware"}],
        "galileo": galileo.report,
        "cross_scale": {**cross_scale.report, "category_fraction_max_error": float(abs(fractions - 1).max())},
        "quality_aware_fusion": fused.report,
        "files": ["01_galileo_multigroup_features.nc", "02_cross_scale_features.nc", "03_quality_aware_fused_pm25.nc"],
    }
    (output_dir / "validation_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
