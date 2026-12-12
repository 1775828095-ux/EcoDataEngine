from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError, SemanticError
from ecodata.core.schemas import EcoDataBundle, TransformRecord, TransformResult

SUPPORT_VARIABLES = (
    "time_bounds", "lat_bounds", "lon_bounds", "lat_bnds", "lon_bnds",
    "latitude_bounds", "longitude_bounds", "x_bnds", "y_bnds",
)


@dataclass(frozen=True)
class WeightedFusionConfig:
    variable: str = "value"
    uncertainty_variable: str = "uncertainty"


def support_names(field):
    """Dataset variables carrying support claimed by the field coordinates."""
    return set(SUPPORT_VARIABLES) | {coord.attrs["bounds"] for coord in field.coords.values()
                                     if coord.attrs.get("bounds")}


def _verify_scalar_time(first, other, variable):
    """xarray exact alignment ignores non-indexed, scalar time coordinates."""
    left, right = first[variable].coords.get("time"), other[variable].coords.get("time")
    if not any(t is not None and t.ndim == 0 for t in (left, right)):
        return
    if (left is None or right is None or left.ndim != 0 or right.ndim != 0
            or bool(left.isnull()) or bool(right.isnull()) or not left.equals(right)):
        raise SemanticError("Fusion sources need the same actual scalar time, not different or unlabelled snapshots")

    def declared_clock(dataset, coord):
        return {str(v).strip().casefold() for k in ("timezone", "time_basis")
                for attrs in (dataset.attrs, dataset[variable].attrs, coord.attrs)
                if (v := attrs.get(k)) is not None and str(v).strip()}

    clocks = declared_clock(first, left), declared_clock(other, right)
    if clocks[0] != clocks[1] or len(clocks[0]) > 1:
        raise SemanticError("Fusion scalar-time clock declarations are absent on one source or differ")

    def bounds(dataset, coord):
        name = coord.attrs.get("bounds") or ("time_bounds" if "time_bounds" in dataset else None)
        if name is None:
            return None
        if name not in dataset or dataset[name].shape != (2,) or bool(dataset[name].isnull().any()):
            raise SemanticError("Fusion scalar time interval requires two actual valid boundaries")
        return np.asarray(dataset[name])

    a, b = bounds(first, left), bounds(other, right)
    if (a is None) != (b is None) or (a is not None and (not np.array_equal(a, b) or not a[0] < a[1])):
        raise SemanticError("Fusion sources must share the same actual scalar time interval")


def aligned_fields(sources, variable):
    if len(sources) < 2:
        raise SchemaError("Weighted fusion requires at least two sources")
    first = sources[0].dataset
    if variable not in first:
        raise SchemaError("Fusion source is missing value")
    reference = first[variable]
    unit = reference.attrs.get("units")
    physical_variable = reference.attrs.get("physical_variable")
    if not physical_variable:
        raise SchemaError("Fusion variable requires a physical_variable attribute")
    values = []
    for source in sources:
        dataset = source.dataset
        if variable not in dataset:
            raise SchemaError("Fusion source is missing value")
        value = dataset[variable]
        if value.attrs.get("units") != unit:
            raise SemanticError("Fusion sources have incompatible units")
        if value.attrs.get("physical_variable") != physical_variable:
            raise SemanticError("Fusion sources represent different physical variables")
        if set(value.dims) != set(reference.dims):
            raise SchemaError("Fusion sources have incompatible named axes; align to the same named dimensions before fusion")
        if first.attrs.get("crs") != dataset.attrs.get("crs"):
            from rasterio.crs import CRS
            if not first.attrs.get("crs") or not dataset.attrs.get("crs") or CRS.from_user_input(first.attrs["crs"]) != CRS.from_user_input(dataset.attrs["crs"]):
                raise SemanticError("Fusion sources have incompatible CRS; align before fusion")
        _verify_scalar_time(first, dataset, variable)
        try:
            xr.align(reference, value, join="exact", copy=False)
        except ValueError as exc:
            raise SchemaError("Fusion sources must have exactly matching coordinates") from exc
        values.append(value)
    return values


class UncertaintyWeightedFusion:
    name = "fusion.uncertainty_weighted"

    def __init__(self, config: WeightedFusionConfig = WeightedFusionConfig()):
        self.config = config

    def apply(self, sources: tuple[EcoDataBundle, ...] | list[EcoDataBundle]) -> TransformResult:
        started = perf_counter()
        variable = self.config.variable
        uncertainty = self.config.uncertainty_variable
        aligned_values = aligned_fields(sources, variable)
        first = sources[0].dataset
        aligned_uncertainties = []
        for source in sources:
            dataset = source.dataset
            if uncertainty not in dataset:
                raise SchemaError("Fusion source is missing uncertainty")
            if not set(dataset[uncertainty].dims) <= set(first[variable].dims):
                raise SchemaError("Fusion sources have incompatible named axes; align before fusion")
            if np.any(dataset[uncertainty].values <= 0):
                raise SchemaError("Fusion uncertainty must be positive")
            aligned_uncertainties.append(dataset[uncertainty])

        values = xr.concat(aligned_values, dim="source")
        sigma = xr.concat(aligned_uncertainties, dim="source")
        eligible = np.isfinite(values) & np.isfinite(sigma) & (sigma > 0)
        sigma = sigma.where(eligible)
        # Scale by the smallest valid sigma before squaring. This has the same
        # relative weights but avoids overflowing sigma**2 and 1/sigma**2.
        scale = sigma.min("source", skipna=True)
        weights = ((scale / sigma)**2).fillna(0)
        weight_sum = weights.sum("source")
        total = weight_sum.where(weight_sum > 0)
        fused = (values.where(eligible, 0) * (weights / total)).sum("source").where(total.notnull())
        fused_uncertainty = scale / np.sqrt(total)
        output = xr.Dataset({variable: fused, uncertainty: fused_uncertainty})
        bounds = support_names(first[variable])
        output = output.assign({name: first[name] for name in sorted(bounds) if name in first})
        output.attrs.update(first.attrs)
        output.attrs.update(
            {"processing_stage": "fused", "fusion_method": "inverse_variance", "source_count": len(sources),
             "uncertainty_covariance_assumption": "independent_source_errors"}
        )
        output[variable].attrs.update(first[variable].attrs)
        output[uncertainty].attrs.update(first[uncertainty].attrs)
        histories = tuple(record for source in sources for record in source.history)
        record = TransformRecord(
            method=self.name,
            parameters={"source_count": len(sources), "variable": variable},
            input_rows=sum(int(source.dataset[variable].size) for source in sources),
            output_rows=int(output[variable].size),
            elapsed_seconds=perf_counter() - started,
        )
        bundle = EcoDataBundle(output, histories + (record,))
        return TransformResult(bundle, record)
