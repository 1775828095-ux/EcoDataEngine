from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.metrics import fidelity_metrics, relative_conservation_error
from ecodata.fusion.residual import ResidualFieldFusion
from ecodata.fusion.weighted import UncertaintyWeightedFusion
from ecodata.io.readers import _frame_to_dataset
from ecodata.spatial.regridding import GridRegridder, RegridConfig
from ecodata.temporal.semantic import SemanticTimeConfig, SemanticTimeResampler


ROOT = Path(__file__).resolve().parents[1]


def grid_bundle(lat, lon, values) -> EcoDataBundle:
    dataset = xr.Dataset(
        {"value": (("lat", "lon"), np.asarray(values, dtype=float))},
        coords={"lat": lat, "lon": lon},
        attrs={
            "dataset_id": "p2-known-truth",
            "crs": "EPSG:4326",
            "temporal_semantics": "instantaneous",
            "spatial_semantics": "cell_mean",
            "data_kind": "continuous",
        },
    )
    dataset["value"].attrs.update(
        {
            "units": "ug m-3",
            "physical_variable": "PM2.5",
            "data_kind": "continuous",
            "temporal_semantics": "instantaneous",
            "spatial_semantics": "cell_mean",
        }
    )
    return EcoDataBundle(dataset)


def interval_bundle(values, semantics: str) -> EcoDataBundle:
    edges = pd.date_range("2026-01-01", periods=5, freq="1h").to_numpy(dtype="datetime64[ns]")
    bounds = np.column_stack([edges[:-1], edges[1:]])
    dataset = xr.Dataset(
        {
            "value": ("time", np.asarray(values, dtype=float)),
            "time_bounds": (("time", "bounds"), bounds),
        },
        coords={"time": bounds[:, 1], "bounds": [0, 1]},
        attrs={"temporal_semantics": semantics, "data_kind": "continuous"},
    )
    dataset["value"].attrs.update(
        {"units": "ug m-3", "temporal_semantics": semantics, "data_kind": "continuous"}
    )
    return EcoDataBundle(dataset)


def main() -> None:
    results: dict[str, object] = {}

    mean_output = SemanticTimeResampler(SemanticTimeConfig("2h")).apply(
        interval_bundle([2, 4, 6, 8], "mean")
    ).data.dataset["value"]
    results["temporal_mean_max_error"] = float(np.max(np.abs(mean_output.values - [3, 7])))

    accumulation = interval_bundle([1, 2, 3, 4], "accumulation")
    accumulation_output = SemanticTimeResampler(SemanticTimeConfig("30min")).apply(accumulation).data
    results["temporal_accumulation_relative_error"] = abs(
        float(accumulation_output.dataset["value"].sum() / accumulation.dataset["value"].sum()) - 1
    )

    coarse_lat = np.array([0.0, 2.0])
    coarse_lon = np.array([0.0, 2.0])
    coarse = grid_bundle(coarse_lat, coarse_lon, 10 + 2 * coarse_lat[:, None] + 3 * coarse_lon[None, :])
    bilinear = GridRegridder(RegridConfig("bilinear", (0, 1, 2), (0, 1, 2))).apply(coarse).data
    truth = xr.DataArray(
        10 + 2 * bilinear.dataset.lat.values[:, None] + 3 * bilinear.dataset.lon.values[None, :],
        dims=("lat", "lon"),
        coords={"lat": bilinear.dataset.lat, "lon": bilinear.dataset.lon},
    )
    results["bilinear_rmse"] = fidelity_metrics(bilinear.dataset["value"], truth).rmse

    fine_coordinates = [-1.5, -0.5, 0.5, 1.5]
    fine = grid_bundle(fine_coordinates, fine_coordinates, np.arange(1.0, 17.0).reshape(4, 4))
    conservative = GridRegridder(RegridConfig("conservative", (-1, 1), (-1, 1))).apply(fine).data
    results["conservative_relative_error"] = relative_conservation_error(
        fine.dataset["value"], conservative.dataset["value"]
    )

    weighted_sources = []
    for value, sigma in ((10.0, 1.0), (14.0, 2.0)):
        source = grid_bundle([0, 1], [0, 1], np.full((2, 2), value))
        source.dataset["uncertainty"] = (("lat", "lon"), np.full((2, 2), sigma))
        source.dataset["uncertainty"].attrs["units"] = "ug m-3"
        weighted_sources.append(source)
    weighted = UncertaintyWeightedFusion().apply(weighted_sources).data.dataset
    results["weighted_fusion_value"] = float(weighted["value"].mean())
    results["weighted_fusion_uncertainty"] = float(weighted["uncertainty"].mean())

    lat = np.array([0.0, 1.0, 2.0])
    lon = np.array([0.0, 1.0, 2.0])
    residual_truth = lat[:, None] + lon[None, :]
    background = grid_bundle(lat, lon, residual_truth - 2.0)
    points = [(0, 0), (0, 2), (2, 0), (2, 2), (1, 1)]
    observations = pd.DataFrame(
        [
            [f"S{i}", pd.Timestamp("2026-01-01"), la, lo, "PM2.5", la + lo, "ug m-3", "VALID"]
            for i, (la, lo) in enumerate(points)
        ],
        columns=["station_id", "time", "latitude", "longitude", "variable", "value", "unit", "qc_flag"],
    )
    fused = ResidualFieldFusion().apply(background, EcoDataBundle(_frame_to_dataset(observations))).data
    residual_expected = xr.DataArray(residual_truth, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    results["background_rmse"] = fidelity_metrics(background.dataset["value"], residual_expected).rmse
    results["residual_fusion_rmse"] = fidelity_metrics(fused.dataset["value"], residual_expected).rmse

    results["elapsed_seconds"] = {
        "bilinear": bilinear.history[-1].elapsed_seconds,
        "conservative": conservative.history[-1].elapsed_seconds,
        "residual_fusion": fused.history[-1].elapsed_seconds,
    }
    results["passed"] = all(
        [
            results["temporal_mean_max_error"] < 1e-12,
            results["temporal_accumulation_relative_error"] < 1e-12,
            results["bilinear_rmse"] < 1e-12,
            results["conservative_relative_error"] < 1e-12,
            results["residual_fusion_rmse"] < 1e-12,
        ]
    )
    target = ROOT / "output" / "p2_synthetic_results.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

