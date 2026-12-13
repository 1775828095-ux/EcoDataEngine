from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cvxpy as cp
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError, SemanticError
from ecodata.core.schemas import EcoDataBundle, TransformRecord, TransformResult
from ecodata.optimization.operators import aggregation_operator, difference_operator, station_operator
from ecodata.spatial.regridding import GridRegridder, RegridConfig, normalize_grid_axes


SUPPORTED_QP_SOLVERS = ("OSQP", "CLARABEL", "SCS")


@dataclass(frozen=True)
class QPOptions:
    """User controls shared by the upload workflow and P3 pipeline."""

    initial_method: str = "bilinear"
    solver: str = "OSQP"
    alpha: float = 1.0
    beta: float = 20.0
    gamma: float = 0.8
    peak_threshold: float = 45.0
    observation_tolerance: float = 0.35
    soft_constraint_penalty: float = 80.0
    max_iter: int = 20_000
    eps_abs: float = 1e-5
    eps_rel: float = 1e-5


@dataclass(frozen=True)
class DownscalingConfig:
    target_lat: tuple[float, ...]
    target_lon: tuple[float, ...]
    initial_method: str = "bilinear"
    solver: str = "OSQP"
    alpha: float = 1.0
    beta: float = 20.0
    gamma: float = 0.8
    peak_threshold: float = 45.0
    peak_observation_multiplier: float = 3.0
    peak_smoothing_factor: float = 0.12
    adaptive: bool = True
    adaptive_smoothing: bool = False
    trusted_peak_constraints: bool = False
    observation_tolerance: float = 0.35
    soft_constraint_penalty: float = 80.0
    adaptive_smoothing_strength: float = 0.10
    minimum_smoothing_weight: float = 0.08
    variable: str = "value"
    max_iter: int = 20_000
    eps_abs: float = 1e-5
    eps_rel: float = 1e-5


def _refinement(ds, config):
    factors = []
    for axis in ("lat", "lon"):
        coord = ds.coords.get(axis)
        if coord is None or coord.dims != (axis,):
            raise SchemaError(f"QP requires an explicit one-dimensional {axis} coordinate")
        source = np.sort(np.asarray(coord, dtype=float))
        target = np.asarray(getattr(config, f"target_{axis}"), dtype=float)
        if (len(source) < 2 or target.ndim != 1 or len(target) < 2
                or not np.isfinite(source).all() or not np.isfinite(target).all()
                or not np.all(np.diff(source) > 0) or not np.all(np.diff(target) > 0)):
            raise SchemaError(f"QP requires finite unique coarse {axis} and strictly increasing target {axis}")
        factor, extra = divmod(len(target), len(source))
        if not factor or extra:
            raise SchemaError("Target grid must be an integer uniform refinement of the coarse grid")
        source_step, target_step = np.diff(source), np.diff(target)
        if (not np.allclose(source_step, source_step[0], atol=1e-8, rtol=1e-6)
                or not np.allclose(target_step * factor, source_step[0], atol=1e-8, rtol=1e-6)
                or not np.allclose(target.reshape(-1, factor).mean(axis=1), source, atol=1e-7, rtol=0)):
            raise SchemaError(f"QP target {axis} cells do not evenly partition the actual coarse grid footprint")
        factors.append(factor)
    if factors[0] != factors[1]:
        raise SchemaError("Target grid must be an integer uniform refinement of the coarse grid")
    return factors[0]


def _verified_times(ds, field, observations):
    if observations.time.isna().any() or observations.station_id.isna().any():
        raise SchemaError("QP requires complete station identifiers and time labels")
    if pd.api.types.is_numeric_dtype(observations.time):
        raise SchemaError("QP requires labelled station timestamps, not numeric time offsets")
    normalized = pd.to_datetime(observations.time, errors="raise", utc=True).dt.tz_localize(None)
    if normalized.isna().any() or observations.assign(time=normalized).duplicated(["time", "station_id"]).any():
        raise SchemaError("QP requires unique valid station rows per station ID and actual time")
    observed_times = pd.DatetimeIndex(normalized.unique()).sort_values()
    if "time" in ds.coords:
        coord = ds.time
        expected = ("time",) if "time" in field.dims else ()
        if coord.dims != expected or coord.dtype.kind != "M":
            raise SchemaError("QP needs actual labelled 2D grid epochs; time axis is not verified")
        times = pd.DatetimeIndex(np.atleast_1d(coord.values))
    elif "time" in field.dims or ds.attrs.get("station_interpolation_origin"):
        raise SchemaError("QP needs an explicit matching epoch on the upstream grid; do not infer it from station rows")
    else:
        # Preserve native static-grid compatibility when all rows label one single batch.
        times = observed_times
        if len(times) != 1:
            raise SchemaError("Undated static QP grid only supports a single observation batch")
    if not len(times) or times.hasnans or not times.is_unique or not times.equals(observed_times):
        raise SchemaError("QP coarse grid and train observations require the same actual time labels")
    by_id = observations.groupby("station_id")[["latitude", "longitude"]].nunique()
    if (by_id > 1).any().any() or len(observations) != len(by_id) * len(times):
        raise SchemaError("QP requires one fixed, complete cohort of stations at every grid epoch")
    return times, normalized


def _verified_observation_intervals(ds, field, observations, times, normalized):
    """Explicit station intervals must match actual model support, not just labels."""
    from datetime import datetime
    import re

    names = ("interval_start", "interval_end")
    if not any(name in observations for name in names):
        return  # Preserve the existing contract for unannotated observations.
    if not all(name in observations for name in names):
        raise SchemaError("QP measured time support requires both interval_start and interval_end")

    def bases(*groups):
        return {str(attrs[key]).strip().casefold() for attrs in groups
                for key in ("time_basis", "timezone") if attrs.get(key)}

    utc = {"utc", "etc/utc", "z", "+00:00"}
    clock = ds.coords.get("time")
    if clock is None or not ((model_clock := bases(ds.attrs, field.attrs, clock.attrs)) and model_clock <= utc):
        raise SchemaError("QP explicit measured intervals need an actual UTC model clock")
    key = clock.attrs.get("bounds") or clock.encoding.get("bounds")
    if not key or key not in ds:
        raise SchemaError("QP explicit measured intervals need actual declared model CF time bounds")
    boundaries = ds[key]
    if (boundaries.dims[:clock.ndim] != clock.dims or boundaries.ndim != clock.ndim + 1
            or boundaries.shape != (*clock.shape, 2) or boundaries.dtype.kind != "M"):
        raise SchemaError("QP explicit measured intervals need valid model CF time bounds")
    support = np.asarray(boundaries.values).reshape(-1, 2).astype("datetime64[ns]")
    labels = times.to_numpy(dtype="datetime64[ns]")
    if (np.isnat(support).any() or not np.all(support[:, 0] < support[:, 1])
            or not np.all((support[:, 0] <= labels) & (labels <= support[:, 1]))):
        raise SchemaError("QP model CF bounds must be ordered and contain each actual label")
    declared = bases(observations.attrs)
    if declared - utc:
        raise SchemaError("QP observed interval clock disagrees with the UTC model")

    def parse_column(name):
        column = observations[name]
        message = "QP measured interval endpoints and labels need actual verified UTC datetimes"
        if column.isna().any():
            raise SchemaError(message)
        if not pd.api.types.is_datetime64_any_dtype(column.dtype):
            if not all(isinstance(v, (datetime, np.datetime64))
                       or isinstance(v, str) and re.search(r"[T ]\d{2}:\d{2}", v) for v in column):
                raise SchemaError(message)
        try:
            if not declared and not isinstance(column.dtype, pd.DatetimeTZDtype):
                if not all(pd.Timestamp(v).tzinfo is not None for v in column):
                    raise SchemaError(message)
            return pd.to_datetime(column, errors="raise", utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
        except (ValueError, TypeError, OverflowError) as exc:
            raise SchemaError(message) from exc

    station_labels = parse_column("time")
    if not np.array_equal(station_labels, normalized.to_numpy(dtype="datetime64[ns]")):
        raise SchemaError("QP measured interval labels conflict with the UTC station clock")
    positions = times.get_indexer(station_labels)
    measured = np.column_stack([parse_column(name) for name in names])
    if (np.any(positions < 0) or not np.array_equal(measured, support[positions])):
        raise SchemaError("QP measured interval endpoints differ from actual model CF time bounds")


def _vertical_support(ds, observations):
    origin = str(ds.attrs.get("station_interpolation_origin", ""))
    axes = {"z", "level", "height", "pressure", "lev"}
    scalar = [name for name in axes if name in ds.coords]
    if not scalar and not (origin.startswith("station.pykrige_") and origin.endswith("3d")):
        return
    if len(scalar) != 1:
        raise SchemaError("QP requires an explicit single physical layer and matching observation level")
    name = scalar[0]
    coord = ds[name]
    unit = coord.attrs.get("units")
    if (coord.ndim or coord.dtype.kind not in "iuf" or not np.isfinite(coord.values)
            or not unit or observations.attrs.get("vertical_unit") != unit or name not in observations
            or not np.allclose(observations[name].to_numpy(dtype=float), float(coord.values), atol=1e-8, rtol=0)):
        raise SchemaError("QP selected grid layer and training observations must match the same explicit physical level and units")


class ConstrainedDownscaler:
    name = "downscale.peak_aware"

    def __init__(self, config: DownscalingConfig, *, verified_area=None):
        self.config = config
        self._verified_area = verified_area

    def validate_input(self, coarse: EcoDataBundle, observations: pd.DataFrame) -> None:
        config = self.config
        if isinstance(config.max_iter, bool) or not isinstance(config.max_iter, int) or config.max_iter <= 0:
            raise SchemaError("QP 最大迭代次数必须是正整数")
        positive = (config.alpha, config.soft_constraint_penalty, config.eps_abs, config.eps_rel)
        nonnegative = (config.beta, config.gamma, config.observation_tolerance, config.peak_threshold)
        if not all(np.isfinite(v) and v > 0 for v in positive) or not all(
            np.isfinite(v) and v >= 0 for v in nonnegative
        ):
            raise SchemaError("QP 权重、容差必须有限且非负；alpha、惩罚系数和求解精度必须大于 0")
        if config.initial_method not in {"nearest", "bilinear", "conservative"}:
            raise SchemaError("QP 初始场仅支持 nearest、bilinear、conservative")
        if config.solver not in SUPPORTED_QP_SOLVERS:
            raise SchemaError("QP 求解器仅支持 OSQP、CLARABEL、SCS")
        ds = coarse.dataset
        var = self.config.variable
        if var not in ds or not {"lat", "lon"}.issubset(ds[var].dims):
            raise SchemaError("Downscaling requires a value field on lat/lon dimensions")
        if set(ds[var].dims) not in ({"lat", "lon"}, {"time", "lat", "lon"}):
            raise SchemaError("QP requires actual 2D lat/lon slices; vertical layers need an explicitly selected physical level and matching observations")
        for axis in ("lat", "lon"):
            positions = np.asarray(ds[axis], dtype=float)
            steps = np.diff(positions)
            if not (np.all(steps > 0) or np.all(steps < 0)):
                raise SchemaError(f"QP coarse {axis} coordinate must be monotonic")
        _refinement(ds, config)
        if not np.isfinite(ds[var].values).all():
            raise SchemaError("QP coarse constraints need finite values; restore missing input cells before solving")
        if ds[var].attrs.get("data_kind", ds.attrs.get("data_kind")) != "continuous":
            raise SemanticError("Constrained downscaling requires continuous data")
        required = {"time", "station_id", "latitude", "longitude", "variable", "value", "unit", "split"}
        missing = sorted(required - set(observations.columns))
        if missing:
            raise SchemaError(f"Observation table missing: {', '.join(missing)}")
        if set(observations["split"]) != {"train"}:
            raise SchemaError("Optimizer accepts training observations only")
        physical = ds[var].attrs.get("physical_variable")
        if set(observations["variable"]) != {physical}:
            raise SemanticError("Coarse field and observations represent different variables")
        if set(observations["unit"]) != {ds[var].attrs.get("units")}:
            raise SemanticError("Coarse field and observations use different units")
        if (self.config.adaptive_smoothing or self.config.trusted_peak_constraints) and "qc_flag" not in observations:
            raise SchemaError("Adaptive P3.2 methods require qc_flag on training observations")
        if not np.isfinite(observations[["latitude", "longitude", "value"]].to_numpy(dtype=float)).all():
            raise SchemaError("QP requires finite training coordinates and measured values")
        times, normalized = _verified_times(ds, ds[var], observations)
        _verified_observation_intervals(ds, ds[var], observations, times, normalized)
        _vertical_support(ds, observations)
        from ecodata.spatial.regridding import uses_unverified_centre_support

        # Fixing the vertical level does not turn a station point prediction
        # into the coarse-cell statistic imposed by the equality constraints.
        support = ds[var].attrs.get("spatial_semantics", ds.attrs.get("spatial_semantics"))
        # IDW's independently located station values are interpolated to cell
        # centres; its older result format describes that as grid_estimate.
        # Keep that same guard even when the product has been saved and read back.
        actual_idw_centres = (support == "grid_estimate"
                              and str(ds.attrs.get("fusion_method", "")).casefold() == "idw")
        actual_quality_centres = (support == "grid_estimate"
                                  and ds.attrs.get("fusion_method") == "fusion.quality_aware")
        if (support in {"point", "point_sample", "point_estimate"} or actual_idw_centres or actual_quality_centres
                or uses_unverified_centre_support(ds, var)):
            raise SemanticError("QP needs actual areal coarse values, not point estimates or centre reconstructions")

    def apply(self, coarse: EcoDataBundle, observations: pd.DataFrame, *, model_prior=None) -> TransformResult:
        self.validate_input(coarse, observations)
        started = perf_counter()
        ds, _ = normalize_grid_axes(coarse.dataset)
        var = self.config.variable
        coarse_data = ds[var].transpose(..., "lat", "lon")
        times, normalized = _verified_times(ds, coarse_data, observations)
        has_time = "time" in coarse_data.dims
        has_scalar_time = "time" in coarse_data.coords and not has_time
        if not has_time:
            coarse_data = coarse_data.expand_dims(time=times)
        observations = observations.assign(time=normalized)

        factor = _refinement(ds, self.config)
        fine_shape = (len(self.config.target_lat), len(self.config.target_lon))
        if model_prior is not None:
            if (self._verified_area is None or len(times)!=1 or model_prior.dims!=("lat","lon")
                    or model_prior.shape!=fine_shape or "time" not in model_prior.coords
                    or model_prior.time.ndim or model_prior.time.values!=times.values[0]
                    or any(not np.array_equal(model_prior[axis],target) for axis,target in
                           (("lat",self.config.target_lat),("lon",self.config.target_lon)))
                    or not np.isfinite(model_prior).all() or (model_prior<0).any()):
                raise SchemaError("A QP model prior needs exact verified independent coarse areas and actual fine UTC geometry")
        if self._verified_area is not None:
            a_matrix, area_target, area_bounds = self._verified_area
            if a_matrix.shape != (coarse_data.sizes["lat"]*coarse_data.sizes["lon"], int(np.prod(fine_shape))):
                raise SchemaError("QP approved cell-area operator does not fit the actual grid")
        else:
            a_matrix = aggregation_operator((coarse_data.sizes["lat"], coarse_data.sizes["lon"]), factor)
        e_matrix, edge_cells = difference_operator(fine_shape)

        station_meta = observations.drop_duplicates("station_id").sort_values("station_id")
        h_matrix, station_cells = station_operator(
            np.asarray(self.config.target_lat),
            np.asarray(self.config.target_lon),
            station_meta["latitude"].to_numpy(),
            station_meta["longitude"].to_numpy(),
        )
        station_ids = station_meta["station_id"].tolist()
        station_order = {station: index for index, station in enumerate(station_ids)}

        x = cp.Variable(fine_shape[0] * fine_shape[1])
        x0_p = cp.Parameter(x.size)
        y_p = cp.Parameter(a_matrix.shape[0])
        z_p = cp.Parameter(h_matrix.shape[0])
        obs_w_p = cp.Parameter(h_matrix.shape[0], nonneg=True)
        edge_w_p = cp.Parameter(e_matrix.shape[0], nonneg=True)
        tolerance_p = cp.Parameter(h_matrix.shape[0], nonneg=True)
        slack_w_p = cp.Parameter(h_matrix.shape[0], nonneg=True)
        peak_slack = cp.Variable(h_matrix.shape[0], nonneg=True)
        objective = cp.Minimize(
            self.config.alpha * cp.sum_squares(x - x0_p)
            + self.config.beta * cp.sum_squares(cp.multiply(obs_w_p, h_matrix @ x - z_p))
            + self.config.gamma * cp.sum_squares(cp.multiply(edge_w_p, e_matrix @ x))
            + self.config.soft_constraint_penalty * cp.sum(cp.multiply(slack_w_p, peak_slack))
        )
        problem = cp.Problem(
            objective,
            [
                a_matrix @ x == y_p,
                x >= 0,
                h_matrix @ x - z_p <= tolerance_p + peak_slack,
                z_p - h_matrix @ x <= tolerance_p + peak_slack,
            ],
        )

        outputs: list[np.ndarray] = []
        statuses: list[str] = []
        peak_counts: list[int] = []
        trusted_peak_counts: list[int] = []
        slack_maxima: list[float] = []
        smooth_weight_ranges: list[tuple[float, float]] = []
        solver_iterations: list[int] = []
        consistency_errors: list[float] = []
        nonnegative_violations: list[float] = []
        for time in times:
            coarse_slice = coarse_data.sel(time=time)
            initial = (np.asarray(model_prior.values,dtype=float) if model_prior is not None else supported_regrid(
                EcoDataBundle(coarse_slice.to_dataset(name=var).assign_attrs(ds.attrs)),
                self.config.initial_method,
                self.config.target_lat,
                self.config.target_lon,
                var,
            ).dataset[var].values)
            time_obs = observations.loc[observations["time"].eq(time)].copy()
            if set(time_obs["station_id"]) != set(station_ids):
                raise SchemaError(f"Training observations are incomplete at {time}")
            time_obs["_order"] = time_obs["station_id"].map(station_order)
            time_obs = time_obs.sort_values("_order")
            z = time_obs["value"].to_numpy(dtype=float)
            if initial.shape != fine_shape or coarse_slice.shape != (coarse_data.sizes["lat"], coarse_data.sizes["lon"]) or z.shape != (h_matrix.shape[0],):
                raise SchemaError("QP input shapes do not match the declared fine grid, coarse cell and station operators")
            if not np.isfinite(initial).all():
                raise SchemaError("QP initialization produced incomplete target cells")
            peak_mask = z >= self.config.peak_threshold if self.config.adaptive else np.zeros_like(z, dtype=bool)
            obs_weights = np.ones_like(z)
            obs_weights[peak_mask] = self.config.peak_observation_multiplier
            edge_weights = np.ones(e_matrix.shape[0])
            if peak_mask.any():
                peak_cells = set(station_cells[peak_mask].tolist())
                affected = np.array([left in peak_cells or right in peak_cells for left, right in edge_cells])
                edge_weights[affected] = self.config.peak_smoothing_factor
            trusted_mask = np.zeros_like(z, dtype=bool)
            if self.config.adaptive_smoothing or self.config.trusted_peak_constraints:
                trusted = time_obs["qc_flag"].astype(str).str.upper().eq("VALID").to_numpy()
                station_initial = np.asarray(h_matrix @ initial.ravel()).ravel()
                residual = z - station_initial
                edge_weights = adaptive_edge_weights(
                    initial,
                    edge_cells,
                    station_cells,
                    residual,
                    trusted.astype(float),
                    strength=self.config.adaptive_smoothing_strength,
                    minimum=self.config.minimum_smoothing_weight,
                )
                trusted_mask = trusted & (z >= self.config.peak_threshold) & (residual > 0)
            trusted_peak_counts.append(int(trusted_mask.sum()))

            x0_p.value = initial.ravel()
            y_p.value = coarse_slice.values.ravel()
            z_p.value = z
            obs_w_p.value = obs_weights
            edge_w_p.value = edge_weights
            tolerance_p.value = np.where(
                trusted_mask & self.config.trusted_peak_constraints,
                self.config.observation_tolerance,
                1.0e6,
            )
            slack_w_p.value = (trusted_mask & self.config.trusted_peak_constraints).astype(float)
            solver_settings = {
                "OSQP": {"eps_abs": self.config.eps_abs, "eps_rel": self.config.eps_rel, "max_iter": self.config.max_iter},
                "SCS": {"eps_abs": self.config.eps_abs, "eps_rel": self.config.eps_rel, "max_iters": self.config.max_iter},
                "CLARABEL": {
                    "tol_gap_abs": self.config.eps_abs, "tol_gap_rel": self.config.eps_rel,
                    "tol_feas": self.config.eps_abs, "max_iter": self.config.max_iter,
                },
            }[self.config.solver]
            try:
                problem.solve(
                    solver=self.config.solver,
                    warm_start=True,
                    verbose=False,
                    ignore_dpp=True,
                    **solver_settings,
                )
            except cp.error.SolverError as exc:
                raise SchemaError(f"{self.config.solver} 求解失败（时间 {time}）；请检查数据或增加最大迭代次数") from exc
            statuses.append(str(problem.status))
            peak_counts.append(int(peak_mask.sum()))
            if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or x.value is None:
                raise SchemaError(f"{self.config.solver} 未收敛（时间 {time}，状态 {problem.status}）；请检查数据或增加最大迭代次数")
            solver_iterations.append(int(problem.solver_stats.num_iters or 0))
            consistency_errors.append(float(np.max(np.abs(a_matrix @ x.value - y_p.value))))
            nonnegative_violations.append(float(max(0.0, -np.min(x.value))))
            outputs.append(np.asarray(x.value).reshape(fine_shape))
            active_slack = np.asarray(peak_slack.value)[trusted_mask] if trusted_mask.any() else np.asarray([])
            slack_maxima.append(float(active_slack.max()) if active_slack.size else 0.0)
            smooth_weight_ranges.append((float(edge_weights.min()), float(edge_weights.max())))

        result_values = np.stack(outputs)
        output = xr.Dataset(
            {var: (("time", "lat", "lon"), result_values)},
            coords={
                "time": times,
                "lat": np.asarray(self.config.target_lat),
                "lon": np.asarray(self.config.target_lon),
            },
        )
        if not has_time:
            output = output.isel(time=0, drop=not has_scalar_time)
        for layer in ("z", "level", "height", "pressure", "lev"):
            if layer in ds.coords and ds[layer].ndim == 0:
                output = output.assign_coords({layer: ds[layer]})
        if "time" in output.coords and "time" in ds.coords:
            time_bounds = ds.time.attrs.get("bounds")
            if time_bounds and time_bounds in ds:
                output[time_bounds] = ds[time_bounds]
        for coordinate in output.coords:
            if coordinate in ds.coords:
                output[coordinate].attrs.update(ds[coordinate].attrs)
        output.attrs.update(ds.attrs)
        if self.config.trusted_peak_constraints:
            method = "adaptive_peak_constraint"
        elif self.config.adaptive_smoothing:
            method = "adaptive_smoothing"
        else:
            method = "peak_aware" if self.config.adaptive else "constrained_baseline"
        output.attrs.update(
            {
                "processing_stage": "constrained_downscaled",
                "downscaling_method": method,
                "solver": self.config.solver,
                "solver_statuses": ",".join(sorted(set(statuses))),
                "training_station_count": len(station_ids),
                "validation_data_used": "false",
                "weights_determined_before_optimization": "true",
                "peak_constraint_type": "explicit_soft" if self.config.trusted_peak_constraints else "none",
                "peak_constraint_max_slack": max(slack_maxima, default=0.0),
                "coarse_consistency_max_abs_error": max(consistency_errors),
                "nonnegativity_max_violation": max(nonnegative_violations),
            }
        )
        output[var].attrs.update(ds[var].attrs)
        if self._verified_area is not None:
            if max(consistency_errors) > max(1e-7, 2*self.config.eps_abs):
                raise SchemaError("QP output does not satisfy the verified spherical-area constraint")
            for axis, name in area_bounds.items():
                output[name] = area_target[name].variable
                output[axis].attrs.clear()
                output[axis].attrs.update(area_target[axis].attrs, bounds=name)
                output[axis].encoding.pop("bounds", None)
            attrs = dict(coarse_consistency_operator="verified_spherical_cell_area",
                         source_role="model_estimate", spatial_semantics="cell_mean")
            output.attrs.update(attrs)
            output[var].attrs.update(attrs)
        else:
            # These newly solved fine coordinates are not the native coarse
            # cells whose CF attrs were copied above. The legacy equal-weight
            # solver has not established an explicit spherical fine footprint.
            for axis in ("lat","lon"):
                for metadata in (output[axis].attrs,output[axis].encoding):
                    if (name:=metadata.get("bounds")) and name not in output:
                        metadata.pop("bounds")
        record = TransformRecord(
            method=f"downscale.{method}",
            parameters={
                "initial_method": self.config.initial_method,
                "solver": self.config.solver,
                "max_iter": self.config.max_iter,
                "eps_abs": self.config.eps_abs,
                "eps_rel": self.config.eps_rel,
                "solver_iterations": solver_iterations,
                "solver_statuses": statuses,
                "coarse_consistency_max_abs_error": max(consistency_errors),
                "nonnegativity_max_violation": max(nonnegative_violations),
                "alpha": self.config.alpha,
                "beta": self.config.beta,
                "gamma": self.config.gamma,
                "peak_threshold": self.config.peak_threshold,
                "adaptive": self.config.adaptive,
                "peak_observation_counts": peak_counts,
                "trusted_peak_counts": trusted_peak_counts,
                "adaptive_smoothing": self.config.adaptive_smoothing,
                "trusted_peak_constraints": self.config.trusted_peak_constraints,
                "observation_tolerance": self.config.observation_tolerance,
                "soft_constraint_penalty": self.config.soft_constraint_penalty,
                "peak_constraint_max_slack": max(slack_maxima, default=0.0),
                "smoothing_weight_min": min((item[0] for item in smooth_weight_ranges), default=1.0),
                "smoothing_weight_max": max((item[1] for item in smooth_weight_ranges), default=1.0),
            },
            input_rows=int(ds[var].size + len(observations)),
            output_rows=int(output[var].size),
            elapsed_seconds=perf_counter() - started,
            warnings=(f"{self.config.solver} 返回 optimal_inaccurate，请检查约束误差或提高求解精度。",)
            if cp.OPTIMAL_INACCURATE in statuses else (),
        )
        bundle = EcoDataBundle(output, coarse.history + (record,))
        return TransformResult(bundle, record)


def supported_regrid(
    coarse: EcoDataBundle,
    method: str,
    target_lat: tuple[float, ...],
    target_lon: tuple[float, ...],
    variable: str = "value",
) -> EcoDataBundle:
    """Pad one edge cell so target centers spanning full coarse cells are supported."""
    dataset, _ = normalize_grid_axes(coarse.dataset)
    source = dataset[variable].transpose(..., "lat", "lon")
    lat = dataset["lat"].values
    lon = dataset["lon"].values
    if len(lat) < 2 or len(lon) < 2:
        raise SchemaError("P3 regridding requires at least two coarse cells per axis")
    padded_values = np.pad(
        source.values,
        [(0, 0)] * (source.ndim - 2) + [(1, 1), (1, 1)],
        mode="edge",
    )
    padded_lat = np.concatenate([[lat[0] - (lat[1] - lat[0])], lat, [lat[-1] + (lat[-1] - lat[-2])]])
    padded_lon = np.concatenate([[lon[0] - (lon[1] - lon[0])], lon, [lon[-1] + (lon[-1] - lon[-2])]])
    coordinates = {dim: source.coords[dim] for dim in source.dims[:-2]}
    coordinates.update({"lat": padded_lat, "lon": padded_lon})
    padded = xr.Dataset(
        {variable: (source.dims, padded_values)},
        coords=coordinates,
        attrs=dataset.attrs,
    )
    padded[variable].attrs.update(source.attrs)
    for axis in ("lat", "lon"):
        padded[axis].attrs.update(dataset[axis].attrs)
    result = GridRegridder(RegridConfig(method, target_lat, target_lon, variable=variable)).apply(
        EcoDataBundle(padded, coarse.history)
    ).data
    result.dataset.attrs["boundary_support"] = "one nearest-value ghost cell; original coarse data unchanged"
    return result


def adaptive_edge_weights(
    initial: np.ndarray,
    edge_cells: np.ndarray,
    station_cells: np.ndarray,
    station_residuals: np.ndarray,
    confidence: np.ndarray,
    *,
    strength: float,
    minimum: float,
) -> np.ndarray:
    """Compute fixed convex smoothing weights from training-side information only."""
    flat = np.asarray(initial, dtype=float).ravel()
    edge_gradient = np.abs(flat[edge_cells[:, 0]] - flat[edge_cells[:, 1]])
    gradient_scale = max(float(np.quantile(edge_gradient, 0.9)), 1.0e-12)
    gradient_score = np.clip(edge_gradient / gradient_scale, 0.0, 1.0)
    positive = np.maximum(np.asarray(station_residuals, dtype=float), 0.0)
    residual_scale = max(float(np.quantile(positive, 0.9)), 1.0)
    station_score = np.clip(positive / residual_scale, 0.0, 1.0) * np.clip(confidence, 0.0, 1.0)
    cell_score = np.zeros(flat.size, dtype=float)
    np.maximum.at(cell_score, np.asarray(station_cells, dtype=int), station_score)
    peak_score = np.maximum(cell_score[edge_cells[:, 0]], cell_score[edge_cells[:, 1]])
    weights = (1.0 - 0.45 * gradient_score) * (1.0 - strength * peak_score)
    return np.clip(weights, minimum, 1.0)
