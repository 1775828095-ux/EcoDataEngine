from __future__ import annotations

import re
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError, SemanticError
from ecodata.core.schemas import EcoDataBundle, TransformRecord, TransformResult


SUPPORTED_SEMANTICS = {"instantaneous", "mean", "accumulation"}
_ISO_FREQ_ALIASES = {
    "PT1M": "1min",
    "PT5M": "5min",
    "PT10M": "10min",
    "PT15M": "15min",
    "PT30M": "30min",
    "PT1H": "1h",
    "PT3H": "3h",
    "PT6H": "6h",
    "PT12H": "12h",
    "P1D": "1D",
    "P7D": "7D",
    "P1W": "1W",
    "P1M": "1ME",
    "P1Y": "1YE",
}
_PANDAS_ALIAS_RE = re.compile(r"^(\d*)(H|T|MIN|D|W|M|Y)$", re.IGNORECASE)


def normalize_frequency(frequency: str) -> str:
    """Validate and canonicalize user/ISO/Pandas temporal frequency strings."""
    if not isinstance(frequency, str) or not frequency.strip():
        raise SchemaError("Target temporal frequency must be a non-empty string")
    raw = frequency.strip()
    upper = raw.upper()
    if upper in _ISO_FREQ_ALIASES:
        raw = _ISO_FREQ_ALIASES[upper]
    else:
        m = _PANDAS_ALIAS_RE.match(raw)
        if m:
            count = m.group(1) or "1"
            unit = m.group(2).upper()
            mapped = {"H": "h", "T": "min", "MIN": "min", "D": "D", "W": "W", "M": "ME", "Y": "YE"}[unit]
            raw = f"{count}{mapped}"
    try:
        offset = pd.tseries.frequencies.to_offset(raw)
    except ValueError as exc:
        raise SchemaError(f"Invalid target frequency: {frequency}") from exc
    freqstr = offset.freqstr
    if offset.n == 1 and freqstr and freqstr[0].isalpha():
        return f"1{freqstr}"
    return freqstr


def _snap_standard_frequency(seconds: float) -> str:
    candidates = [
        (900.0, "15min"),
        (1800.0, "30min"),
        (3600.0, "1h"),
        (10800.0, "3h"),
        (21600.0, "6h"),
        (43200.0, "12h"),
        (86400.0, "1D"),
        (604800.0, "7D"),
        (2592000.0, "1ME"),
    ]
    best = min(candidates, key=lambda item: abs(item[0] - float(seconds)))
    return best[1]


def recommend_time_frequency(
    datasets: list[xr.Dataset] | tuple[xr.Dataset, ...],
    variable: str,
    *,
    physical_quantity: str | None = None,
) -> tuple[str, str]:
    """Recommend an output temporal frequency from physical variable type & source cadence."""
    if not datasets:
        raise ValueError("Cannot recommend temporal frequency without datasets")
    step_medians_ns: list[int] = []
    regular_all = True
    semantics_set: set[str | None] = set()
    for ds in datasets:
        semantics_set.add(_semantics(ds, variable) if variable in ds else ds.attrs.get("temporal_semantics"))
        if "time" not in ds.coords:
            continue
        t = pd.DatetimeIndex(ds["time"].values).as_unit("ns")
        if len(t) < 2:
            continue
        diffs = np.diff(t.asi8)
        if not np.all(diffs == diffs[0]):
            regular_all = False
        step_medians_ns.append(int(np.median(diffs)))

    qty = str(
        physical_quantity
        or (datasets[0][variable].attrs.get("physical_variable") if variable in datasets[0] else None)
        or (datasets[0][variable].attrs.get("standard_name") if variable in datasets[0] else None)
        or variable
    ).casefold()

    if any(tok in qty for tok in ("precip", "rain", "prcp", "runoff", "prectot")):
        kind_label = "降水/径流"
    elif any(tok in qty for tok in ("temp", "t2m", "wind", "ozone", "o3", "pm25", "pm10", "humid", "rh", "solar", "rad")):
        kind_label = "日变化气象/大气要素"
    elif any(tok in qty for tok in ("soil", "ndvi", "lai", "veget", "albedo", "swe", "snow")):
        kind_label = "缓变陆面生态要素"
    else:
        kind_label = "通用连续物理量"

    if not step_medians_ns:
        return "1D", f"未检测到多时刻时间轴，按 {kind_label} 默认推荐 1D"

    target_ns = max(step_medians_ns)
    if regular_all:
        freq = normalize_frequency(pd.tseries.frequencies.to_offset(pd.Timedelta(target_ns, unit="ns")).freqstr)
        if len(datasets) == 1:
            reason = f"用户未指定时间分辨率；{kind_label}（单源规则采样）推荐保持原生 {freq}，避免无依据插值。"
        else:
            reason = f"用户未指定时间分辨率；{kind_label}在多源共同覆盖内推荐采用较粗一致步长 {freq}（{sorted(s or 'unknown' for s in semantics_set)[0]}）。"
        return freq, reason

    freq = _snap_standard_frequency(target_ns / 1e9)
    reason = f"用户未指定时间分辨率；输入含不规则采样间隔，按 {kind_label} 中位间隔规整推荐 {freq}。"
    return freq, reason


@dataclass(frozen=True)
class SemanticTimeConfig:
    frequency: str
    variable: str = "value"
    interpolation: str = "linear"


class SemanticTimeResampler:
    name = "temporal.semantic_resample"

    def __init__(self, config: SemanticTimeConfig):
        self.config = config

    def validate_input(self, data: EcoDataBundle) -> None:
        if self.config.interpolation not in {"linear","nearest"}:
            raise SemanticError("Instantaneous interpolation must be linear or nearest")
        dataset = data.dataset
        if self.config.variable not in dataset:
            raise SchemaError(f"Variable '{self.config.variable}' is missing")
        if "time" not in dataset[self.config.variable].dims:
            raise SchemaError("Temporal resampling requires a time dimension")
        time_index = pd.DatetimeIndex(dataset["time"].values)
        if not time_index.is_monotonic_increasing or time_index.has_duplicates:
            raise SchemaError("Time must be unique and strictly increasing; out-of-order input is rejected")
        semantics = _semantics(dataset, self.config.variable)
        if semantics not in SUPPORTED_SEMANTICS:
            raise SemanticError(f"Unsupported temporal semantics: {semantics!r}")
        if dataset[self.config.variable].attrs.get("data_kind", dataset.attrs.get("data_kind")) != "continuous":
            raise SemanticError("Temporal resampling requires continuous data")
        try:
            self.config = SemanticTimeConfig(
                normalize_frequency(self.config.frequency),
                self.config.variable,
                self.config.interpolation,
            )
        except SchemaError:
            raise
        if semantics != "instantaneous":
            _validated_bounds(dataset)

    def apply(self, data: EcoDataBundle) -> TransformResult:
        self.validate_input(data)
        started = perf_counter()
        semantics = _semantics(data.dataset, self.config.variable)
        if semantics == "instantaneous":
            output = self._instantaneous(data.dataset)
            action = "interpolated"
        else:
            output = self._interval_resample(data.dataset, semantics)
            action = "overlap_weighted"
            # The kernel has emitted actual interval endpoints. CF readers
            # need the explicit link, not merely a sibling array with a name
            # resembling bounds. Preserve only clock declarations, not source
            # encodings or a pointer to different source bounds.
            bounds = _validated_bounds(output)
            if (np.isnat(bounds).any()
                    or not np.array_equal(output["time"].values.astype("datetime64[ns]"), bounds[:, 1])):
                raise SchemaError("Resampled time labels do not match the actual output interval ends")
            clock_attrs = data.dataset["time"].attrs
            output["time"].attrs.update({key: clock_attrs[key] for key in
                ("axis", "standard_name", "time_basis", "timezone") if key in clock_attrs})
            output["time"].attrs["bounds"] = "time_bounds"

        output.attrs.update(data.dataset.attrs)
        output.attrs.update(
            {
                "processing_stage": "time_resampled",
                "time_frequency": self.config.frequency,
                "time_resampling_action": action,
            }
        )
        output[self.config.variable].attrs.update(data.dataset[self.config.variable].attrs)
        if semantics == "instantaneous":
            self._preserve_forest_recovery(data, output)
        if (semantics == "mean" and data.history
                and data.history[-1].method in {"baseline.temporal_hour_median","baseline.temporal_calendar_knn"}):
            from .hour_median_daily_provenance import carry_daily_mean

            carry_daily_mean(data, output, self.config.variable, _validated_bounds(data.dataset), _validated_bounds(output))
        if (semantics == "mean" and data.history and data.history[-1].method == "reconstruction.grid_gap_nearest"
                and data.history[-1].parameters.get("areal_recovery_mask")
                and 0 < data.dataset[self.config.variable].size <= 2_000_000
                and output[self.config.variable].size <= 2_000_000):
            from .spatial_recovery_intervals import retain_nearest_recovered_areas

            retain_nearest_recovered_areas(data, output, self.config.variable,
                                           _validated_bounds(data.dataset), _validated_bounds(output))
        record = TransformRecord(
            method=self.name,
            parameters={
                "frequency": self.config.frequency,
                "variable": self.config.variable,
                "temporal_semantics": semantics,
                "extrapolation": False,
            },
            input_rows=int(data.dataset[self.config.variable].size),
            output_rows=int(output[self.config.variable].size),
            elapsed_seconds=perf_counter() - started,
        )
        bundle = EcoDataBundle(output, data.history + (record,))
        return TransformResult(bundle, record)

    def _preserve_forest_recovery(self, data: EcoDataBundle, output: xr.Dataset) -> None:
        """A synthetic time sample cannot be passed off as an original observed cell."""
        var = self.config.variable
        name = output[var].attrs.pop("prior_grid_forest_recovery_mask", None)
        if not data.history or data.history[-1].method != "reconstruction.prior_grid_forest":
            return
        source = data.dataset
        mask = source.get(name) if name else None
        if (name != "prior_grid_forest_recovered" or mask is None
                or mask.dims != ("time", "lat", "lon") or mask.dtype.kind not in "biu"
                or not np.isin(mask.values, [0, 1]).all()
                or "forest_input_time" in output or name in output):
            raise SchemaError("Live prior grid forest requires its original binary recovery provenance")
        real = source.time.values.astype("datetime64[ns]")
        wanted = output.time.values.astype("datetime64[ns]")
        if np.isnat(real).any() or np.isnat(wanted).any() or wanted.min() < real[0] or wanted.max() > real[-1]:
            raise SchemaError("Forest recovery support does not cover the requested times")
        left = np.searchsorted(real, wanted, side="right") - 1
        right = np.searchsorted(real, wanted, side="left")
        before, after = mask.values[left].astype(bool), mask.values[right].astype(bool)
        if self.config.interpolation == "nearest":
            use_left = wanted - real[left] <= real[right] - wanted
            used = np.where(use_left[:, None, None], before, after)
        else:
            used = before | after
        sampled = "temporal_uses_prior_grid_forest_estimate"
        output[name] = mask.rename({"time": "forest_input_time"})
        output[name].attrs.update(provenance_axis="forest_input_time only; not the resampled time axis")
        output[sampled] = (("time", "lat", "lon"), (used & np.isfinite(output[var].values)).astype("uint8"))
        output[sampled].attrs["long_name"] = "A prior-grid forest estimate feeds this actual resampled value"
        output[var].attrs.update(prior_grid_forest_input_recovery_mask=name, forest_estimate_contribution_mask=sampled)

    def _instantaneous(self, dataset: xr.Dataset) -> xr.Dataset:
        source_time = pd.DatetimeIndex(dataset["time"].values)
        target = pd.date_range(
            source_time.min().ceil(self.config.frequency),
            source_time.max().floor(self.config.frequency),
            freq=self.config.frequency,
        )
        if target.empty:
            raise SchemaError("Source range contains no target timestamps")
        output = dataset[[self.config.variable]].interp(time=target,method=self.config.interpolation)
        output["time_qc"] = ("time", np.full(target.size, "INTERPOLATED", dtype=str))
        output["time_qc"].attrs["long_name"] = "temporal processing quality flag"
        return output

    def _interval_resample(self, dataset: xr.Dataset, semantics: str) -> xr.Dataset:
        source_bounds = _validated_bounds(dataset)
        start = pd.Timestamp(source_bounds[0, 0])
        end = pd.Timestamp(source_bounds[-1, 1])
        freq = normalize_frequency(self.config.frequency)
        edges = pd.date_range(start, end, freq=freq)
        if len(edges) < 2 or edges[-1] != end:
            # Build maximal fully-covered calendar/tick intervals inside [start, end].
            offset = pd.tseries.frequencies.to_offset(freq)
            prefix = freq.upper()
            if prefix.endswith(("ME", "MS")):
                anchor = start.normalize().replace(day=1)
                count = int(getattr(offset, "n", 1))
                cand = pd.date_range(anchor, end + pd.Timedelta(days=32 * count), freq=f"{count}MS")
                cand = cand[(cand >= start) & (cand <= end)]
                edges = cand
            elif prefix.endswith(("YE", "YS")):
                anchor = start.normalize().replace(month=1, day=1)
                count = int(getattr(offset, "n", 1))
                cand = pd.date_range(anchor, end + pd.Timedelta(days=370 * count), freq=f"{count}YS")
                cand = cand[(cand >= start) & (cand <= end)]
                edges = cand
            else:
                try:
                    aligned_start = start.ceil(freq)
                    edges = pd.date_range(aligned_start, end, freq=freq)
                except ValueError:
                    edges = pd.date_range(start, end, freq=freq)
            if len(edges) < 2:
                raise SchemaError(
                    f"Source interval [{start.isoformat()}, {end.isoformat()}] does not cover any complete '{freq}' interval"
                )
        target_bounds = np.column_stack(
            [edges[:-1].to_numpy(dtype="datetime64[ns]"), edges[1:].to_numpy(dtype="datetime64[ns]")]
        )
        if np.array_equal(source_bounds,target_bounds):
            # Identity intervals preserve missing values locally and need no
            # quadratic overlap matrix. Native labels remain interval-end.
            output=dataset[[self.config.variable,'time_bounds']].copy(deep=True)
            output=output.assign_coords(time=target_bounds[:,1])
            output['time_qc']=('time',np.full(len(target_bounds),'AGGREGATED'))
            output['time_qc'].attrs['long_name']='temporal processing quality flag'
            return output
        overlap = _overlap_seconds(source_bounds, target_bounds)
        source_seconds = _duration_seconds(source_bounds)
        target_seconds = _duration_seconds(target_bounds)
        coverage = overlap.sum(axis=0)
        if not np.allclose(coverage, target_seconds):
            raise SchemaError("Source intervals do not completely cover every target interval")

        if semantics == "mean":
            weights = overlap / target_seconds[None, :]
            time_qc = "AGGREGATED" if len(source_bounds) >= len(target_bounds) else "DISAGGREGATED"
        else:
            weights = overlap / source_seconds[:, None]
            time_qc = "AGGREGATED" if len(source_bounds) >= len(target_bounds) else "REDISTRIBUTED"

        source = dataset[self.config.variable].transpose("time", ...)
        finite=np.isfinite(source.values)
        values = np.tensordot(weights.T, np.where(finite,source.values,0), axes=(1, 0))
        unknown=np.tensordot((weights.T>0).astype(np.int64),(~finite).astype(np.int64),axes=(1,0))>0
        values=np.where(unknown,np.nan,values)
        dims = ("time",) + source.dims[1:]
        coords = {name: source.coords[name] for name in source.dims[1:]}
        coords["time"] = target_bounds[:, 1]
        output = xr.Dataset(
            {
                self.config.variable: (dims, values),
                "time_bounds": (("time", "bounds"), target_bounds),
                "time_qc": ("time", np.full(len(target_bounds), time_qc)),
            },
            coords={**coords, "bounds": [0, 1]},
        )
        output["time_bounds"].attrs["long_name"] = "time interval bounds"
        output["time_qc"].attrs["long_name"] = "temporal processing quality flag"
        return output


def _semantics(dataset: xr.Dataset, variable: str) -> str | None:
    return dataset[variable].attrs.get("temporal_semantics", dataset.attrs.get("temporal_semantics"))


def _validated_bounds(dataset: xr.Dataset) -> np.ndarray:
    if "time_bounds" not in dataset:
        raise SchemaError("Mean and accumulation data require time_bounds")
    bounds = dataset["time_bounds"].values.astype("datetime64[ns]")
    if bounds.ndim != 2 or bounds.shape != (dataset.sizes["time"], 2):
        raise SchemaError("time_bounds must have shape (time, 2)")
    start = bounds[:, 0].astype("int64")
    end = bounds[:, 1].astype("int64")
    if np.any(end <= start) or np.any(start[1:] != end[:-1]):
        raise SchemaError("time_bounds must be positive, ordered and contiguous")
    return bounds


def _duration_seconds(bounds: np.ndarray) -> np.ndarray:
    return (bounds[:, 1] - bounds[:, 0]) / np.timedelta64(1, "s")


def _overlap_seconds(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_start = source[:, 0].astype("datetime64[ns]").astype("int64")[:, None]
    source_end = source[:, 1].astype("datetime64[ns]").astype("int64")[:, None]
    target_start = target[:, 0].astype("datetime64[ns]").astype("int64")[None, :]
    target_end = target[:, 1].astype("datetime64[ns]").astype("int64")[None, :]
    overlap_ns = np.maximum(0, np.minimum(source_end, target_end) - np.maximum(source_start, target_start))
    return overlap_ns / 1_000_000_000.0

