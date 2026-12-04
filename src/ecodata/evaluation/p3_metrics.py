from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.evaluation.metrics import align_score_fields, fidelity_metrics


def evaluate_downscaling(
    predicted: xr.DataArray,
    truth: xr.DataArray,
    coarse: xr.DataArray,
    validation_stations: pd.DataFrame,
    factor: int,
    resolution_km: float,
) -> dict[str, float]:
    truth = truth.transpose("time", "lat", "lon")
    predicted, truth = align_score_fields(predicted, truth)
    coarse = coarse.transpose("time", "lat", "lon")
    if not isinstance(factor,(int,np.integer)) or factor<1 or any(truth.sizes[dim]!=coarse.sizes[dim]*factor for dim in ("lat","lon")):
        raise ValueError("Fine and coarse grids do not match the stated integer aggregation factor")
    align_score_fields(coarse.time, truth.time)
    coarse = coarse.sel(time=truth.time)
    for dim in ("lat","lon"):
        centers = truth[dim].values.reshape(-1,factor).mean(axis=1)
        if np.allclose(coarse[dim].values[::-1], centers, rtol=0, atol=1e-8):
            coarse = coarse.isel({dim:slice(None,None,-1)})
        if not np.allclose(coarse[dim].values, centers, rtol=0, atol=1e-8):
            raise ValueError("Coarse cells do not cover the evaluated fine cells on " + dim)
    global_metrics = fidelity_metrics(predicted, truth)
    pred_values = np.asarray(predicted, dtype=float)
    truth_values = np.asarray(truth, dtype=float)
    validation = validation_stations.copy()
    validation["time"] = pd.to_datetime(validation["time"])
    validation_errors = []
    for row in validation.itertuples():
        if not np.isfinite(row.value):
            continue
        indices = (row.grid_y_index,row.grid_x_index)
        if any(not isinstance(i,(int,np.integer)) or not 0 <= i < n for i,n in zip(indices,pred_values.shape[1:])):
            raise ValueError("Station reference outside the declared fine grid")
        time_index = predicted.indexes["time"].get_indexer([pd.Timestamp(row.time)])[0]
        if time_index < 0:
            raise ValueError("Station reference time missing in the fixed prediction queue")
        value = pred_values[time_index, row.grid_y_index, row.grid_x_index]
        if not np.isfinite(value):
            raise ValueError("Incomplete prediction at fixed station reference")
        validation_errors.append(value - row.value)
    validation_errors = np.asarray(validation_errors)

    pred_flat = pred_values.reshape(pred_values.shape[0], -1)
    truth_flat = truth_values.reshape(truth_values.shape[0], -1)
    observed = np.isfinite(truth_flat)
    with_reference = observed.any(axis=1)
    pred_flat = np.where(observed, pred_flat, -np.inf)[with_reference]
    truth_flat = np.where(observed, truth_flat, -np.inf)[with_reference]
    pred_peak = pred_flat.max(axis=1)
    truth_peak = truth_flat.max(axis=1)
    pred_location = np.column_stack(np.unravel_index(pred_flat.argmax(axis=1), pred_values.shape[1:]))
    truth_location = np.column_stack(np.unravel_index(truth_flat.argmax(axis=1), truth_values.shape[1:]))
    location_error = np.sqrt(((pred_location - truth_location) ** 2).sum(axis=1)) * resolution_km

    reaggregated = pred_values.reshape(
        pred_values.shape[0], coarse.sizes["lat"], factor, coarse.sizes["lon"], factor
    ).mean(axis=(2, 4))
    observed_coarse = np.isfinite(coarse.values)
    consistency = (reaggregated - coarse.values)[observed_coarse]
    if not np.isfinite(consistency).all():
        raise ValueError("Incomplete prediction on fixed coarse consistency queue")
    return {
        "mae": global_metrics.mae,
        "rmse": global_metrics.rmse,
        "validation_sample_count": int(validation_errors.size),
        "validation_mae": float(np.mean(np.abs(validation_errors))) if validation_errors.size else float("nan"),
        "validation_rmse": float(np.sqrt(np.mean(validation_errors**2))) if validation_errors.size else float("nan"),
        "peak_amplitude_mae": float(np.mean(np.abs(pred_peak - truth_peak))),
        "peak_location_error_km": float(np.mean(location_error)),
        "coarse_consistency_mae": float(np.mean(np.abs(consistency))) if consistency.size else float("nan"),
        "coarse_consistency_max": float(np.max(np.abs(consistency))) if consistency.size else float("nan"),
        "negative_count": int(np.count_nonzero(pred_values < -1e-8)),
    }

