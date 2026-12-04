from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class FidelityMetrics:
    mae: float
    rmse: float
    max_abs_error: float


def align_score_fields(prediction: xr.DataArray, reference: xr.DataArray, *, allow_extra=False):
    """Pair the fixed reference queue before any positional operation on its values."""
    if set(prediction.dims) != set(reference.dims):
        raise ValueError("Reference/prediction coordinate queue mismatch: dimensions")
    prediction = prediction.transpose(*reference.dims)
    for dim in reference.dims:
        source = prediction.indexes.get(dim)
        target = reference.indexes.get(dim)
        if target is None:
            # Already-paired unlabelled samples must have the same length.
            if source is not None or prediction.sizes[dim] != reference.sizes[dim]:
                raise ValueError("Reference/prediction coordinate queue mismatch: " + dim)
            continue
        if source is None:
            raise ValueError("Reference/prediction coordinate queue mismatch: missing or duplicate labels on " + dim)
        for index in (source,target):
            missing = any((codes < 0).any() for codes in index.codes) if index.nlevels > 1 else index.hasnans
            if missing or not index.is_unique:
                raise ValueError("Reference/prediction coordinate queue mismatch: missing or duplicate labels on " + dim)
        if source.equals(target):
            continue
        positions = source.get_indexer(target)
        if (not allow_extra and len(source) != len(target)) or (positions < 0).any():
            raise ValueError("Reference/prediction coordinate queue mismatch: " + dim)
        prediction = prediction.isel({dim: positions})
    for name, coord in reference.coords.items():
        if name in reference.indexes:
            continue
        actual = prediction.coords.get(name)
        if actual is None or set(actual.dims) != set(coord.dims) or not actual.transpose(*coord.dims).variable.equals(coord.variable):
            raise ValueError("Reference/prediction coordinate queue mismatch: " + name)
    return prediction, reference


def paired_score_arrays(prediction, reference):
    """Consume matched labelled fields, or an equal-shaped pair from a pre-bound queue."""
    import pandas as pd
    if isinstance(prediction, (pd.Series, pd.DataFrame)):
        prediction = xr.DataArray(prediction)
    if isinstance(reference, (pd.Series, pd.DataFrame)):
        reference = xr.DataArray(reference)
    if isinstance(prediction, xr.DataArray) or isinstance(reference, xr.DataArray):
        if not isinstance(prediction, xr.DataArray) or not isinstance(reference, xr.DataArray):
            raise ValueError("Reference/prediction coordinate queue mismatch: mixed labelled and positional samples")
        prediction, reference = align_score_fields(prediction, reference)
    p, y = np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float)
    if p.shape != y.shape:
        raise ValueError("Reference/prediction coordinate queue mismatch: sample shape")
    return p, y


def fidelity_metrics(actual: xr.DataArray, expected: xr.DataArray) -> FidelityMetrics:
    actual, expected = paired_score_arrays(actual, expected)
    valid = np.isfinite(expected)
    if not valid.any():
        raise ValueError("No finite reference on fixed assessment support")
    error = actual[valid] - expected[valid]
    if not np.isfinite(error).all():
        raise ValueError("Incomplete fixed reference cohort")
    return FidelityMetrics(
        mae=float(np.nanmean(np.abs(error))),
        rmse=float(np.sqrt(np.nanmean(error**2))),
        max_abs_error=float(np.nanmax(np.abs(error))),
    )


def spherical_cell_areas(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    lat_edges = _coordinate_edges(lat.values, clip=(-90.0, 90.0))
    lon_edges = _coordinate_edges(lon.values)
    lat_factor = np.sin(np.deg2rad(lat_edges[1:])) - np.sin(np.deg2rad(lat_edges[:-1]))
    lon_factor = np.deg2rad(lon_edges[1:] - lon_edges[:-1])
    area = (6_371_000.0**2) * lat_factor[:, None] * lon_factor[None, :]
    return xr.DataArray(area, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


def area_integral(field: xr.DataArray) -> float:
    return float((field * spherical_cell_areas(field["lat"], field["lon"])).sum(skipna=True))


def relative_conservation_error(before: xr.DataArray, after: xr.DataArray) -> float:
    reference = area_integral(before)
    if reference == 0:
        return abs(area_integral(after))
    return abs(area_integral(after) - reference) / abs(reference)


def metadata_completeness(dataset: xr.Dataset, variable: str = "value") -> tuple[bool, tuple[str, ...]]:
    required_dataset = ("dataset_id", "crs", "temporal_semantics", "spatial_semantics")
    required_variable = ("units", "data_kind", "temporal_semantics", "spatial_semantics")
    missing = [f"dataset:{key}" for key in required_dataset if key not in dataset.attrs]
    if variable not in dataset:
        missing.append(f"variable:{variable}")
    else:
        missing.extend(f"{variable}:{key}" for key in required_variable if key not in dataset[variable].attrs)
    return not missing, tuple(missing)


def _coordinate_edges(values, clip=None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.diff(values) > 0):
        raise ValueError("Coordinates must be one-dimensional and strictly increasing")
    mid = (values[:-1] + values[1:]) / 2
    edges = np.concatenate([[values[0] - (mid[0] - values[0])], mid, [values[-1] + (values[-1] - mid[-1])]])
    if clip is not None:
        edges = np.clip(edges, clip[0], clip[1])
    return edges

