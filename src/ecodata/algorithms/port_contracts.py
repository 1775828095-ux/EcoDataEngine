"""Pydantic v2 port contracts, parameter JSON schemas, and DAG state propagation."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, create_model

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmSpec

KIND_RECTILINEAR = "rectilinear_grid"
KIND_TIMED_GRID = "timed_grid"
KIND_GRID = "grid"
KIND_TIME_SERIES = "time_series"
KIND_STATION_TABLE = "station_table"
KIND_POINT_TABLE = "point_table"
KIND_PAIRED_ESTIMATE = "spatial_estimate_pair"
KIND_FEATURE_STACK = "feature_stack"
KIND_EMBEDDING = "embedding"
KIND_VERTICAL = "vertical_profile"
KIND_VALIDATION = "validation_report"
KIND_ANY = "any"

GRID_KINDS = (KIND_GRID, KIND_RECTILINEAR, KIND_TIMED_GRID)
SERIES_KINDS = (KIND_TIME_SERIES, KIND_STATION_TABLE, KIND_POINT_TABLE)
FIELD_KINDS = (*GRID_KINDS, KIND_TIME_SERIES, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE)


def field_geometry(dims: tuple[str, ...]) -> tuple[str, tuple[str, str] | None]:
    """Classify the same named dimensions at preview and numerical execution."""
    for axes in (("lat", "lon"), ("y", "x")):
        if all(axis in dims for axis in axes):
            return (KIND_TIMED_GRID if "time" in dims else KIND_RECTILINEAR), axes
    if {"station", "station_id", "point"}.intersection(dims):
        return KIND_POINT_TABLE, None
    if "time" in dims:
        return KIND_TIME_SERIES, None
    return KIND_GRID, None


class PortState(BaseModel):
    """Runtime or statically propagated data morphology flowing along a DAG edge."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: str = KIND_GRID
    dims: tuple[str, ...] = ()
    grid_shape: tuple[int, ...] = ()
    resolution: tuple[float, float] | None = None
    semantic_type: str = "continuous"
    spatial_semantics: str | None = None
    temporal_semantics: str | None = None
    unit: str | None = None
    crs: str | None = None
    has_time: bool | None = None
    grid_identity: str | None = None
    time_frequency: str | None = None
    variable_present: bool | None = None
    has_uncertainty: bool = False
    source_id: str | None = None
    uses_future: bool = False
    outside_hull: str | None = None

    @classmethod
    def from_dataset(cls, dataset: Any, variable: str, *, semantic_type: str = "continuous") -> "PortState":
        if dataset is None or variable not in dataset:
            return cls(semantic_type=semantic_type, variable_present=False)
        import numpy as np

        from ecodata.spatial.regridding import requires_total_conservation

        field = dataset[variable]
        spatial_support = field.attrs.get("spatial_semantics", dataset.attrs.get("spatial_semantics"))
        if requires_total_conservation(dataset, variable, semantic_type):
            spatial_support = "cell_total"
        dims = tuple(str(d) for d in field.dims)
        has_time = "time" in dims and "time" in field.coords and field.time.dims == ("time",)
        grid_shape: tuple[int, ...] = ()
        resolution: tuple[float, float] | None = None
        kind, axes = field_geometry(dims)
        y_ax, x_ax = axes or (None, None)
        if y_ax and x_ax and y_ax in dataset.coords and x_ax in dataset.coords:
            ny, nx = int(dataset.coords[y_ax].size), int(dataset.coords[x_ax].size)
            grid_shape = (ny, nx)
            if ny >= 2 and nx >= 2:
                dy = float(abs(np.median(np.diff(np.asarray(dataset.coords[y_ax].values, dtype=float)))))
                dx = float(abs(np.median(np.diff(np.asarray(dataset.coords[x_ax].values, dtype=float)))))
                resolution = (round(dy, 8), round(dx, 8))
        from hashlib import sha256
        grid_identity = None
        if y_ax and x_ax and y_ax in dataset.coords and x_ax in dataset.coords:
            digest = sha256()
            for axis in (y_ax, x_ax):
                values = np.asarray(dataset.coords[axis].values, dtype="<f8")
                digest.update(repr(values.shape).encode())
                digest.update(values.tobytes())
            grid_identity = digest.hexdigest()
        frequency = None
        if has_time and "time" in field.coords:
            time = np.asarray(field.time.values)
            if time.size >= 2 and time.ndim == 1 and np.issubdtype(time.dtype, np.datetime64):
                steps = np.diff(time.astype("datetime64[ns]").astype("int64"))
                if not np.isnat(time).any() and (steps > 0).all():
                    frequency = str(int(steps[0])) + "ns" if (steps == steps[0]).all() else "irregular"
        return cls(
            kind=kind, grid_identity=grid_identity, time_frequency=frequency, variable_present=True,
            dims=dims,
            grid_shape=grid_shape,
            resolution=resolution,
            semantic_type=str(field.attrs.get("data_kind", semantic_type)),
            spatial_semantics=spatial_support,
            temporal_semantics=field.attrs.get("temporal_semantics", dataset.attrs.get("temporal_semantics")),
            unit=field.attrs.get("units"),
            crs=dataset.attrs.get("crs"),
            has_time=has_time,
            has_uncertainty="uncertainty" in dataset,
            source_id=dataset.attrs.get("source_id"),
        )

    @classmethod
    def from_context(cls, context: AlgorithmContext) -> list["PortState"]:
        return [cls.from_dataset(src.dataset, context.variable, semantic_type=context.semantic_type) for src in context.sources]


class PortSpec(BaseModel):
    """Typed port acceptance specification for a DAG input or output."""

    model_config = ConfigDict(frozen=True)

    name: str
    accepted_kinds: tuple[str, ...] = FIELD_KINDS
    required_dims: tuple[str, ...] = ()
    semantic_types: tuple[str, ...] = ("continuous",)
    requires_crs: bool = False
    requires_unit: bool = False
    requires_uncertainty: bool = False
    time_frequencies: tuple[str, ...] = ()
    role: str = "input"


class NodeContractSchema(BaseModel):
    """Exportable contract and Pydantic parameter schema for an algorithm or task op."""

    model_config = ConfigDict(frozen=True)

    algorithm_id: str
    executable: bool
    category: str
    source_arity: int | None = None
    min_sources: int = 1
    max_sources: int | None = None
    input_ports: dict[str, PortSpec]
    output_port: PortSpec
    parameter_domains: dict[str, Any] = Field(default_factory=dict)
    requires_parameters: tuple[str, ...] = ()
    requires_resources: tuple[str, ...] = ()
    parameter_json_schema: dict[str, Any] = Field(default_factory=dict)
    output_transform: dict[str, Any] = Field(default_factory=dict)


def is_executable_plugin(spec: AlgorithmSpec, plugin: Any = None) -> bool:
    """True only when the plugin is runtime-available and backed by real execution code."""
    if spec.status != "available":
        return False
    if plugin is not None and not getattr(plugin, "implements_execution", True):
        return False
    return True


def _param_entry(annotation: Any, default: Any, domain: Any, description: str) -> tuple[Any, Any, Any, str]:
    return (annotation, default, domain, description)


# Declarative parameter specs shared across families so no plugin duplicates Pydantic definitions.
_EXACT_PARAMETER_SPECS: dict[str, dict[str, tuple[Any, Any, Any, str]]] = {
    "fusion.idw": {
        "power": _param_entry(Literal[1.0, 2.0, 3.0], 2.0, [1.0, 2.0, 3.0], "IDW distance exponent"),
        "observation_crs": _param_entry(str | None, None, {"type": "crs"}, "CRS of point observations"),
        "unit": _param_entry(str | None, None, {"type": "unit"}, "Optional target physical unit"),
    },
    "spatial.idw": {
        "power": _param_entry(Literal[1.0, 2.0, 3.0], 2.0, [1.0, 2.0, 3.0], "IDW distance exponent"),
    },
    "spatial.residual_idw": {
        "power": _param_entry(Literal[1.0, 2.0, 3.0], 2.0, [1.0, 2.0, 3.0], "Residual IDW distance exponent"),
    },
    "spatial.blend": {
        "weight": _param_entry(Literal[0.25, 0.5, 0.75], 0.5, [0.25, 0.5, 0.75], "Left parent blend weight"),
    },
    "fusion.primary_weighted_mean": {
        "primary_index": _param_entry(Literal[0, 1], 0, [0, 1], "Index of primary parent stream"),
        "primary_share": _param_entry(float, 0.75, {"type": "number", "exclusiveMinimum": 0.5, "exclusiveMaximum": 1.0}, "Weight assigned to primary stream in (0.5, 1.0)"),
    },
    "fusion.series_missing_fallback": {
        "primary_index": _param_entry(Literal[0, 1], 0, [0, 1], "Index of primary parent stream"),
    },
    "fusion.uncertainty_weighted": {
        "uncertainty_variable": _param_entry(str, "uncertainty", {"type": "string", "default": "uncertainty"}, "Variable holding positive 1-sigma uncertainty"),
    },
    "fusion.quality_aware": {
        "rmse_floor": _param_entry(float, 1e-6, {"type": "number", "exclusiveMinimum": 0.0}, "Minimum RMSE floor for inverse-error weights"),
    },
    "fusion.residual": {
        "interpolation": _param_entry(Literal["linear", "nearest", "idw"], "linear", ["linear", "nearest", "idw"], "Residual spatial interpolation kernel"),
        "outside_hull": _param_entry(Literal["nan", "nearest"], "nan", ["nan", "nearest"], "Handling outside station convex hull"),
    },
    "fusion.guided_filter": {
        "guide_index": _param_entry(Literal[0, 1], 0, [0, 1], "Guide raster parent index"),
        "radius_pixels": _param_entry(int, 2, {"type": "integer", "minimum": 1}, "Filter window radius in pixels"),
        "relative_eps": _param_entry(float, 1e-3, {"type": "number", "exclusiveMinimum": 0.0}, "Regularization scaled to variance"),
    },
    "fusion.spatiotemporal_detail": {
        "fine_index": _param_entry(Literal[0, 1], 0, [0, 1], "Fine-resolution parent index"),
        "detail_strength": _param_entry(float, 0.5, {"type": "number", "minimum": 0.0, "maximum": 1.0}, "Injected high-frequency detail strength in [0, 1]"),
    },
    "fusion.visible_anchor_residual": {
        "fine_index": _param_entry(Literal[0, 1], 0, [0, 1], "Fine anchor parent index"),
        "residual_strength": _param_entry(float, 0.5, {"type": "number", "minimum": 0.0, "maximum": 1.0}, "Anchor residual injection strength in [0, 1]"),
    },
    "fusion.wavelet_detail_transfer": {
        "wavelet_level": _param_entry(int, 1, [1, 2, 3], "Stationary wavelet decomposition level"),
        "detail_index": _param_entry(Literal[0, 1], 0, [0, 1], "Detail-donor parent index"),
        "detail_strength": _param_entry(float, 0.5, {"type": "number", "minimum": 0.0, "maximum": 1.0}, "Wavelet detail blend strength in [0, 1]"),
    },
    "spatial.wavelet_lowpass": {
        "wavelet_level": _param_entry(int, 1, [1, 2, 3], "Stationary wavelet decomposition level"),
    },
    "spatial.denoise_bilateral": {
        "noise_multiplier": _param_entry(float, 1.0, {"type": "number", "exclusiveMinimum": 0.0}, "Wavelet sigma multiplier (> 0)"),
        "sigma_spatial_pixels": _param_entry(float, 2.0, {"type": "number", "exclusiveMinimum": 0.0}, "Spatial kernel width in pixels (> 0)"),
    },
    "spatial.denoise_tv": {
        "noise_multiplier": _param_entry(float, 1.0, {"type": "number", "exclusiveMinimum": 0.0}, "Wavelet sigma multiplier (> 0)"),
    },
    "raster_task.fusion.idw": {
        "raster_interval_start_utc": _param_entry(str | None, None, {"type": "string", "minLength": 16},
            "Explicit UTC start of one actual bounded temporal-semantic interval (ISO Y-M-DThh:mm), never inferred"),
    },
    "temporal.semantic_resample": {
        "target_time_frequency": _param_entry(str, "1D", {"type": "string", "minLength": 1}, "Target Pandas/ISO frequency string (e.g. 1h, 3h, 6h, 12h, 1D, 7D, 1ME)"),
        "temporal_interpolation": _param_entry(Literal["linear", "nearest"], "linear", ["linear", "nearest"], "Instantaneous interpolation method"),
    },
    "temporal.semantic": {
        "target_time_frequency": _param_entry(str, "1D", {"type": "string", "minLength": 1}, "Target Pandas/ISO frequency string (e.g. 1h, 3h, 6h, 12h, 1D, 7D, 1ME)"),
        "temporal_interpolation": _param_entry(Literal["linear", "nearest"], "linear", ["linear", "nearest"], "Instantaneous interpolation method"),
    },
    "bias.station_affine": {
        "uncertainty_variable": _param_entry(str | None, None, {"type": "string"}, "Optional uncertainty variable name"),
    },
    "constraint.declared_range_projection": {
        "target_valid_range": _param_entry(list[float] | None, None, {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "Explicit task [min, max]; no universal physical default"),
    },
    "scale.semantic_stack": {
        "alignment_only": _param_entry(bool, True, [True], "Restrict output to aligned feature stack without fusion"),
    },
    "vertical.metpy": {
        "target_levels": _param_entry(list[float], [850.0, 500.0], {"type": "array", "items": {"type": "number"}}, "Target vertical levels"),
        "log_vertical": _param_entry(bool, True, [False, True], "Interpolate in log-pressure space"),
        "vertical_coordinate": _param_entry(str | None, None, {"type": "string"}, "Vertical coordinate name"),
        "target_vertical_unit": _param_entry(str | None, None, {"type": "string"}, "Explicit target pressure unit"),
    },
    "units.harmonize": {
        "target_unit": _param_entry(str | None, None, {"type": "unit"}, "Target physical unit (or inferred from target/sibling stream)"),
    },
    "bridge.reproject_crs": {
        "target_crs": _param_entry(str, "EPSG:4326", ["EPSG:4326", "EPSG:3857"], "Target CRS identifier"),
        "resampling": _param_entry(Literal["nearest", "bilinear"], "bilinear", ["nearest", "bilinear"], "Warping resampling kernel for intensive fields"),
    },
    "bridge.grid_to_points": {
        "method": _param_entry(Literal["linear", "nearest"], "linear", ["linear", "nearest"], "Grid sampling kernel at target coordinates"),
    },
    "bridge.points_to_grid": {
        "method": _param_entry(Literal["idw", "linear", "nearest"], "idw", ["idw", "linear", "nearest"], "Point-to-grid gridding kernel"),
        "power": _param_entry(Literal[1.0, 2.0, 3.0], 2.0, [1.0, 2.0, 3.0], "IDW exponent when method == 'idw'"),
    },
    "quality.robust_spike_mask": {
        "k_sigma": _param_entry(float, 8.5, [6.0, 8.5, 10.0, 12.0], "Scale-free MAD outlier threshold multiplier"),
        "clip_mode": _param_entry(Literal["nan", "median"], "nan", ["nan", "median"], "Quarantine replacement mode"),
    },
    "fusion.kriging_edk": {
        "bounded_variogram_fit": _param_entry(bool, True, [True, False], "Enable training-distance bounded variogram optimization"),
        "minimum_drift_cv_r2": _param_entry(float, 0.05, [0.05, 0.1, 0.25], "Minimum training LOO drift CV R2 threshold"),
        "observation_crs": _param_entry(str | None, None, {"type": "crs"}, "CRS of point observations"),
    },
    "bias.dynamic_regime": {
        "min_relative_gain": _param_entry(float, 0.01, [0.005, 0.01, 0.03], "Minimum relative confirmation RMSE improvement over global baseline"),
        "min_block_win_fraction": _param_entry(float, 0.5, [0.45, 0.5, 0.6], "Minimum block win fraction for dynamic regime retention"),
    },
}


def _family_parameter_specs(algorithm_id: str, input_contract: dict[str, Any]) -> dict[str, tuple[Any, Any, Any, str]]:
    if algorithm_id in _EXACT_PARAMETER_SPECS:
        return dict(_EXACT_PARAMETER_SPECS[algorithm_id])
    if algorithm_id.startswith("station.pykrige_"):
        specs = {
            "variogram_model": _param_entry(
                Literal["linear", "power", "gaussian", "spherical", "exponential"],
                "spherical",
                ["linear", "power", "gaussian", "spherical", "exponential"],
                "PyKrige theoretical variogram family",
            ),
            "observation_crs": _param_entry(str | None, None, {"type": "crs"}, "CRS of station coordinates"),
        }
        if algorithm_id.endswith("3d"):
            specs["vertical_unit"] = _param_entry(str, "m", ["m", "hPa"], "Vertical coordinate unit")
        return specs
    if algorithm_id.startswith("v5.pyresample_"):
        return {"radius_m": _param_entry(float, None, {"type": "number", "exclusiveMinimum": 0},
                                         "Maximum search radius in metres on the declared geographic grid")}
    if algorithm_id.startswith("station.metpy_"):
        return {
            "minimum_neighbors": _param_entry(int, 3, [1, 3, 5], "Minimum neighbors for Barnes/Cressman"),
            "gamma": _param_entry(float, 0.5, [0.25, 0.5, 0.75], "Barnes smoothing parameter"),
            "search_radius": _param_entry(float | None, None, {"type": "number", "exclusiveMinimum": 0}, "Optional search radius"),
        }
    if algorithm_id.startswith("bias.prior_series_"):
        return {"replay_training_prefix": _param_entry(
            bool, False, [True, False],
            "Refit the requested prior calibration on exact earlier pairs through the resolved upstream steps",
        )}
    if algorithm_id.startswith("bias.xsdba_"):
        replay = {"replay_training_prefix": _param_entry(
            bool, False, [True, False],
            "Replay the resolved upstream simulation steps on separately bound earlier training data",
        )} if algorithm_id in {"bias.xsdba_scaling", "bias.xsdba_dqm", "bias.xsdba_eqm", "bias.xsdba_qdm", "bias.xsdba_extreme"} else {}
        extreme = {
            "cluster_thresh": _param_entry(str | None, None, {"type": "string", "minLength": 1},
                  "Explicit unit-bearing threshold on the actual source, not inferred from held data"),
            "q_thresh": _param_entry(float, .95, {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                   "Conditional quantile among large values"),
            "frac": _param_entry(float, .25, {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                   "Fraction used by the official extreme transition"),
            "power": _param_entry(float, 1., {"type": "number", "exclusiveMinimum": 0},
                   "Power used by the official extreme transition"),
        } if algorithm_id == "bias.xsdba_extreme" else {}
        return {
            **replay,
            **extreme,
            "nquantiles": _param_entry(int, 20, [10, 20, 50], "Number of quantile bins"),
            "adjustment_kind": _param_entry(Literal["+", "*"], "+", ["+", "*"], "Additive or multiplicative scaling"),
        }
    if algorithm_id.startswith(("spatial.xarray_", "spatial.nearest", "spatial.bilinear", "spatial.conservative", "spatial.regrid.", "raster_task.spatial.")):
        return {
            "spatial_semantics": _param_entry(Literal["cell_mean", "flux", "point_sample"], "cell_mean", ["cell_mean", "flux", "point_sample"], "Explicit spatial cell semantics"),
        }
    if algorithm_id.startswith("fusion.station_grid_"):
        return {
            "sampling": _param_entry(Literal["nearest", "bilinear", "linear", "extracted"], "nearest",
                                     ["nearest", "bilinear", "linear", "extracted"],
                                     "Use nearest/linear on rectilinear grids; extracted on documented sampled cells"),
        }
    existing = dict(input_contract.get("parameter_domains") or {})
    out: dict[str, tuple[Any, Any, Any, str]] = {}
    for pname, dom in existing.items():
        if isinstance(dom, list):
            out[pname] = _param_entry(Any, dom[0] if dom else None, dom, f"Parameter {pname}")
        else:
            out[pname] = _param_entry(Any, None, dom, f"Parameter {pname}")
    return out


def _build_parameter_model_and_domains(algorithm_id: str, input_contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_specs = _family_parameter_specs(algorithm_id, input_contract)
    required = set(input_contract.get("requires_parameters") or ())
    fields: dict[str, tuple[Any, Any]] = {}
    domains: dict[str, Any] = dict(input_contract.get("parameter_domains") or {})
    for pname, (annotation, default, domain, desc) in raw_specs.items():
        domains.setdefault(pname, domain)
        if pname in required:
            fields[pname] = (annotation, Field(..., description=desc))
        else:
            fields[pname] = (annotation, Field(default=default, description=desc))
    for req in required:
        if req not in fields:
            fields[req] = (Any, Field(..., description=f"Required parameter {req}"))
            domains.setdefault(req, {"type": "any"})
    safe_name = "ParamSchema_" + "".join(ch if ch.isalnum() else "_" for ch in algorithm_id)
    model_cls = create_model(safe_name, __config__=ConfigDict(extra="forbid"), **fields)
    return domains, model_cls.model_json_schema()


def _infer_ports_and_transform(spec: AlgorithmSpec, input_contract: dict[str, Any]) -> tuple[dict[str, PortSpec], PortSpec, dict[str, Any]]:
    aid = spec.id
    cat = spec.category
    sem = tuple(spec.semantic_types or ("continuous",))
    arity = input_contract.get("source_arity")
    roles = list(input_contract.get("source_roles") or [])
    requires_obs = bool(spec.requires_observations or input_contract.get("requires_observations") or "observations" in (input_contract.get("requires_resources") or ()))

    # Default morphology rules grouped cleanly by operator role.
    if aid == "units.harmonize":
        in_ports = {"input": PortSpec(name="input", accepted_kinds=FIELD_KINDS, semantic_types=sem, requires_unit=True)}
        out_port = PortSpec(name="output", accepted_kinds=FIELD_KINDS, semantic_types=sem)
        xform = {"preserve_kind": True, "preserve_dims": True, "preserve_crs": True, "updates": ["unit"]}
        return in_ports, out_port, xform

    if aid == "bridge.reproject_crs":
        in_ports = {"input": PortSpec(name="input", accepted_kinds=GRID_KINDS, required_dims=("lat", "lon"), semantic_types=sem, requires_crs=True)}
        out_port = PortSpec(name="output", accepted_kinds=(KIND_RECTILINEAR, KIND_TIMED_GRID), semantic_types=sem)
        xform = {"preserve_kind": True, "preserve_dims": True, "preserve_unit": True, "updates": ["crs"]}
        return in_ports, out_port, xform

    if aid == "bridge.grid_to_points":
        in_ports = {
            "field": PortSpec(name="field", accepted_kinds=GRID_KINDS, semantic_types=sem, role="field"),
            "target_points": PortSpec(name="target_points", accepted_kinds=(KIND_POINT_TABLE, KIND_STATION_TABLE, KIND_PAIRED_ESTIMATE), semantic_types=sem, role="target_geometry"),
        }
        out_port = PortSpec(name="output", accepted_kinds=(KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE), semantic_types=sem)
        xform = {"kind": KIND_POINT_TABLE, "preserve_unit": True, "preserve_crs": True}
        return in_ports, out_port, xform

    if aid == "bridge.points_to_grid":
        in_ports = {
            "points": PortSpec(name="points", accepted_kinds=(KIND_POINT_TABLE, KIND_STATION_TABLE), semantic_types=sem, role="observations"),
            "target_geometry": PortSpec(name="target_geometry", accepted_kinds=GRID_KINDS, semantic_types=sem, role="target_geometry"),
        }
        out_port = PortSpec(name="output", accepted_kinds=(KIND_RECTILINEAR,), semantic_types=sem)
        xform = {"kind": KIND_RECTILINEAR, "preserve_unit": True, "preserve_crs": True}
        return in_ports, out_port, xform

    if cat == "observation_interpolation" or aid.startswith(("station.", "raster_task.station.", "fusion.idw", "raster_task.fusion.")):
        role = roles[0] if roles else "target_geometry"
        in_ports = {role: PortSpec(name=role, accepted_kinds=(*GRID_KINDS, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE), semantic_types=sem, requires_crs=True, role=role)}
        out_port = PortSpec(name="output", accepted_kinds=(KIND_GRID, KIND_RECTILINEAR, KIND_PAIRED_ESTIMATE), semantic_types=sem, outside_hull=spec.output_contract.get("outside_hull"))
        xform = {"kind": KIND_RECTILINEAR, "preserve_unit": True, "preserve_crs": True}
        return in_ports, out_port, xform

    if cat in {"temporal_scale", "temporal_reconstruction"} or aid.startswith(("temporal.", "baseline.temporal_", "reconstruction.daily_")):
        accepted = (*GRID_KINDS, KIND_TIME_SERIES, KIND_POINT_TABLE) if "semantic" in aid or "raster" in aid else (KIND_TIME_SERIES, KIND_POINT_TABLE, KIND_TIMED_GRID)
        in_ports = {"input": PortSpec(name="input", accepted_kinds=accepted, required_dims=("time",), semantic_types=sem)}
        out_kind = KIND_TIMED_GRID if aid.startswith(("temporal.raster_", "temporal.whittaker")) else KIND_TIME_SERIES
        out_port = PortSpec(name="output", accepted_kinds=(out_kind, KIND_TIMED_GRID, KIND_TIME_SERIES), semantic_types=sem)
        xform = {"preserve_kind": True, "preserve_unit": True, "preserve_crs": True, "updates": ["time_frequency"]}
        return in_ports, out_port, xform

    if cat == "single_source_scale" or aid.startswith(("spatial.nearest", "spatial.bilinear", "spatial.conservative", "spatial.regrid.", "spatial.xarray_", "raster_task.spatial.")):
        in_ports = {"input": PortSpec(name="input", accepted_kinds=GRID_KINDS, semantic_types=sem, requires_crs=True)}
        out_port = PortSpec(name="output", accepted_kinds=(KIND_RECTILINEAR, KIND_TIMED_GRID), semantic_types=sem)
        xform = {"preserve_kind": True, "preserve_unit": True, "preserve_crs": True, "updates": ["grid"]}
        return in_ports, out_port, xform

    if cat == "multi_source_fusion" or aid.startswith("fusion."):
        if aid == "fusion.spatiotemporal_detail":
            in_ports = {name: PortSpec(name=name, accepted_kinds=(KIND_TIMED_GRID,),
                        required_dims=("time","lat","lon"), semantic_types=sem, role=name)
                        for name in ("first_field","second_field")}
        elif aid == "fusion.residual":
            in_ports = {
                "background_field": PortSpec(name="background_field", accepted_kinds=GRID_KINDS, semantic_types=sem, role="background_field"),
                "observation_bundle": PortSpec(name="observation_bundle", accepted_kinds=(*GRID_KINDS, KIND_POINT_TABLE, KIND_STATION_TABLE), semantic_types=sem, role="observation_bundle"),
            }
        elif aid in {"fusion.station_grid_affine", "fusion.station_grid_ratio", "fusion.station_grid_monthly_ratio"}:
            in_ports = {
                "grid": PortSpec(name="grid", accepted_kinds=(KIND_GRID, KIND_TIMED_GRID, KIND_RECTILINEAR), semantic_types=sem, role="primary"),
                "observations": PortSpec(name="observations", accepted_kinds=(KIND_TIME_SERIES, KIND_POINT_TABLE, KIND_STATION_TABLE), semantic_types=sem, role="observations"),
            }
        elif aid == "fusion.uncertainty_weighted":
            # Sigma can be present on the input or bound to the actual output
            # support from separately approved evidence at execution.
            in_ports = {
                "source_0": PortSpec(name="source_0", accepted_kinds=(*GRID_KINDS, KIND_TIME_SERIES), semantic_types=sem, requires_unit=True, role="primary"),
                "source_1": PortSpec(name="source_1", accepted_kinds=(*GRID_KINDS, KIND_TIME_SERIES), semantic_types=sem, requires_unit=True, role="background"),
            }
        elif aid == "fusion.quality_aware":
            in_ports = {
                "source_0": PortSpec(name="source_0", accepted_kinds=GRID_KINDS, semantic_types=sem, requires_crs=True, requires_unit=True, role="primary"),
                "source_1": PortSpec(name="source_1", accepted_kinds=GRID_KINDS, semantic_types=sem, requires_crs=True, requires_unit=True, role="background"),
            }
        elif aid == "fusion.kriging_edk":
            in_ports = {"background": PortSpec(name="background", accepted_kinds=FIELD_KINDS, semantic_types=sem, role="background")}
            out_port = PortSpec(name="output", accepted_kinds=(KIND_RECTILINEAR, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE), semantic_types=sem)
            xform = {"preserve_kind": True, "preserve_unit": True, "preserve_crs": True}
            return in_ports, out_port, xform
        elif arity == 1 and requires_obs:
            in_ports = {"background": PortSpec(name="background", accepted_kinds=GRID_KINDS, semantic_types=sem, role="background")}
        else:
            count = arity if isinstance(arity, int) and arity >= 1 else int(input_contract.get("min_sources") or 2)
            in_ports = {f"source_{i}": PortSpec(name=f"source_{i}", accepted_kinds=FIELD_KINDS, semantic_types=sem) for i in range(count)}
        out_port = PortSpec(name="output", accepted_kinds=(KIND_RECTILINEAR, KIND_TIMED_GRID, KIND_TIME_SERIES), semantic_types=sem)
        xform = {"preserve_kind": True, "preserve_unit": True, "preserve_crs": True}
        return in_ports, out_port, xform

    if cat == "validation":
        in_ports = {"candidate": PortSpec(name="candidate", accepted_kinds=FIELD_KINDS, semantic_types=sem)}
        out_port = PortSpec(name="output", accepted_kinds=(KIND_VALIDATION,), semantic_types=sem)
        xform = {"kind": KIND_VALIDATION}
        return in_ports, out_port, xform

    count = arity if isinstance(arity, int) and arity >= 1 else int(input_contract.get("min_sources") or 1)
    accepted = FIELD_KINDS if count == 1 else GRID_KINDS
    in_ports = ({f"source_{i}": PortSpec(name=f"source_{i}", accepted_kinds=accepted, semantic_types=sem) for i in range(count)}
                if count > 1 else {"input": PortSpec(name="input", accepted_kinds=accepted, semantic_types=sem)})
    out_kind = spec.output_contract.get("kind") or KIND_GRID
    out_port = PortSpec(name="output", accepted_kinds=(out_kind,), semantic_types=sem)
    xform = {"kind": out_kind if out_kind != KIND_GRID else None, "preserve_kind": out_kind == KIND_GRID, "preserve_unit": True, "preserve_crs": True}
    return in_ports, out_port, xform


def contract_for_spec(spec: AlgorithmSpec, plugin: Any = None) -> NodeContractSchema:
    """Build or enrich the full Pydantic NodeContractSchema for a registry spec."""
    ic = dict(spec.input_contract or {})
    domains, json_schema = _build_parameter_model_and_domains(spec.id, ic)
    in_ports, out_port, xform = _infer_ports_and_transform(spec, ic)
    if "ports" in ic:
        in_ports = {name: PortSpec(name=name, **declaration) for name, declaration in ic["ports"].items()}
    if "port" in spec.output_contract:
        out_port = PortSpec(name="output", **spec.output_contract["port"])
        xform = dict(spec.output_contract.get("transform", {}))
    min_sources = int(ic.get("min_sources") or ic.get("source_arity") or len(in_ports) or 1)
    arity = ic.get("source_arity")
    return NodeContractSchema(
        algorithm_id=spec.id,
        executable=is_executable_plugin(spec, plugin),
        category=spec.category,
        source_arity=int(arity) if isinstance(arity, int) else None,
        min_sources=min_sources,
        max_sources=int(arity) if isinstance(arity, int) else ic.get("max_sources"),
        input_ports=in_ports,
        output_port=out_port,
        parameter_domains=domains,
        requires_parameters=tuple(ic.get("requires_parameters") or ()),
        requires_resources=tuple(ic.get("requires_resources") or ()),
        parameter_json_schema=json_schema,
        output_transform=xform,
    )


def validate_parameter_values(spec, parameters):
    import math
    for name, (annotation, _, domain, _) in _family_parameter_specs(spec.id, spec.input_contract).items():
        if name not in parameters:
            continue
        try:
            value = TypeAdapter(annotation).validate_python(parameters[name], strict=True)
        except ValidationError as exc:
            raise ValueError(f"Invalid parameter value for {spec.id}.{name}: {exc.errors()[0]['msg']}") from exc
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
            raise ValueError(f"Non-finite parameter for {spec.id}.{name}")
        if not isinstance(domain, dict) or value is None:
            continue
        for keyword, compare in (('minimum', lambda a,b:a>=b), ('maximum', lambda a,b:a<=b),
                                 ('exclusiveMinimum', lambda a,b:a>b), ('exclusiveMaximum', lambda a,b:a<b)):
            if keyword in domain and not compare(value, domain[keyword]):
                raise ValueError(f"Invalid parameter range for {spec.id}.{name}: {keyword} {domain[keyword]}")
        if isinstance(value, (list, str)):
            for keyword, compare in (('minItems', lambda a,b:a>=b), ('maxItems', lambda a,b:a<=b),
                                     ('minLength', lambda a,b:a>=b), ('maxLength', lambda a,b:a<=b)):
                if keyword in domain and not compare(len(value), domain[keyword]):
                    raise ValueError(f"Invalid parameter length for {spec.id}.{name}: {keyword} {domain[keyword]}")


def executable_catalog(registry) -> dict[str, NodeContractSchema]:
    """Return contracts for every spec in registry, flagging real executable plugins vs CatalogOnly."""
    return {spec.id: contract_for_spec(spec, registry.get(spec.id)) for spec in registry.specs()}


def port_compatible(upstream: PortState, port: PortSpec) -> tuple[bool, tuple[str, ...]]:
    """Check whether an upstream PortState satisfies a target PortSpec."""
    reasons: list[str] = []
    if KIND_ANY not in port.accepted_kinds and upstream.kind not in port.accepted_kinds:
        reasons.append(f"port {port.name} expects {port.accepted_kinds}, got {upstream.kind}")
    if upstream.variable_present is False:
        reasons.append(f"port {port.name} requires the requested field")
    if port.requires_unit and not upstream.unit:
        reasons.append(f"port {port.name} requires a declared unit")
    if port.requires_crs and not upstream.crs:
        reasons.append(f"port {port.name} requires a declared CRS")
    if port.time_frequencies and upstream.time_frequency not in port.time_frequencies:
        reasons.append(f"port {port.name} requires frequency {port.time_frequencies}, got {upstream.time_frequency}")
    if port.required_dims and not set(port.required_dims).issubset(upstream.dims):
        reasons.append(f"port {port.name} missing required dims {port.required_dims} in {upstream.dims}")
    if port.semantic_types and upstream.semantic_type not in port.semantic_types:
        reasons.append(f"port {port.name} expects semantic_type in {port.semantic_types}, got {upstream.semantic_type}")
    if port.requires_uncertainty and not upstream.has_uncertainty:
        reasons.append(f"port {port.name} requires positive uncertainty variable")
    return not reasons, tuple(reasons)


def _units_convertible(left: str, right: str) -> bool:
    """True only when Pint/UnitEngine confirms exact dimensional convertibility."""
    from ecodata.engines.units import UnitEngine

    try:
        UnitEngine().affine(left, right)
        return True
    except Exception:
        return False


def _grids_misaligned(left: PortState, right: PortState) -> bool:
    """True when two grid streams differ in CRS, shape, or spatial resolution."""
    if left.crs and right.crs and left.crs != right.crs:
        from pyproj import CRS
        from pyproj.exceptions import CRSError
        try:
            if not CRS.from_user_input(left.crs).equals(CRS.from_user_input(right.crs)):
                return True
        except CRSError:
            return True
    if left.grid_shape and right.grid_shape and left.grid_shape != right.grid_shape:
        return True
    if left.resolution and right.resolution and left.resolution != right.resolution:
        return True
    return bool(left.grid_identity and right.grid_identity and left.grid_identity != right.grid_identity)


def suggest_bridge_sequence(
    upstream: PortState,
    port: PortSpec,
    *,
    target_unit: str | None = None,
    target_crs: str | None = None,
    ref_state: PortState | None = None,
    ref_parent: str | None = None,
    obs_unit: str | None = None,
) -> list[dict[str, Any]]:
    """Propose ordered bridge operations that adapt upstream morphology, unit, CRS, and grid resolution."""
    bridges: list[dict[str, Any]] = []
    want_unit = target_unit or obs_unit
    if want_unit and upstream.unit and upstream.unit != want_unit and _units_convertible(upstream.unit, want_unit):
        bridges.append({"algorithm": "units.harmonize", "parameters": {"target_unit": want_unit}, "reason": f"unit {upstream.unit} -> {want_unit}"})
    permits_warp = upstream.spatial_semantics != "cell_total" and upstream.semantic_type not in {"integer_count", "cell_total"}
    if permits_warp and upstream.kind in GRID_KINDS and set(GRID_KINDS) & set(port.accepted_kinds):
        if ref_state is not None and ref_state.kind in GRID_KINDS and _grids_misaligned(upstream, ref_state):
            bridges.append({
                "algorithm": "bridge.reproject_crs",
                "parameters": {},
                **({"parents_extra": [ref_parent]} if ref_parent else {}),
                "reason": "align CRS and spatial grid coordinates onto reference parent",
            })
        elif target_crs and upstream.crs and upstream.crs != target_crs:
            bridges.append({"algorithm": "bridge.reproject_crs", "parameters": {"target_crs": target_crs}, "reason": f"crs {upstream.crs} -> {target_crs}"})
    if upstream.kind in GRID_KINDS and KIND_GRID not in port.accepted_kinds and set(port.accepted_kinds) <= {KIND_POINT_TABLE, KIND_STATION_TABLE, KIND_PAIRED_ESTIMATE}:
        bridges.append({"algorithm": "bridge.grid_to_points", "parameters": {}, "reason": f"{upstream.kind} -> point_table"})
    elif upstream.kind in {KIND_POINT_TABLE, KIND_STATION_TABLE} and set(port.accepted_kinds).issubset(set(GRID_KINDS)):
        bridges.append({"algorithm": "bridge.points_to_grid", "parameters": {}, "reason": f"{upstream.kind} -> rectilinear_grid"})
    return bridges


def apply_output_transform(
    parent_states: list[PortState],
    contract: NodeContractSchema,
    parameters: dict[str, Any] | None = None,
) -> PortState:
    """Compute downstream PortState from ordered parent PortStates and node contract."""
    if not parent_states:
        return PortState(kind=contract.output_port.accepted_kinds[0])
    primary = parent_states[0]
    params = parameters or {}
    xform = contract.output_transform
    kind = xform.get("kind") or (primary.kind if xform.get("preserve_kind") else contract.output_port.accepted_kinds[0])
    unit = params.get("target_unit") if "unit" in xform.get("updates", ()) and params.get("target_unit") else primary.unit
    crs = params.get("target_crs") if "crs" in xform.get("updates", ()) and params.get("target_crs") else primary.crs
    dims = primary.dims
    if kind == KIND_POINT_TABLE:
        dims = ("time", "point") if primary.has_time else ("point",)
    elif kind in GRID_KINDS and not ({"lat", "lon"}.issubset(dims) or {"y", "x"}.issubset(dims)):
        dims = ("time", "lat", "lon") if primary.has_time else ("lat", "lon")
    has_uncertainty = primary.has_uncertainty or any(s.has_uncertainty for s in parent_states)
    return PortState(
        kind=kind,
        dims=dims,
        semantic_type=primary.semantic_type,
        spatial_semantics=params.get("spatial_semantics", primary.spatial_semantics),
        temporal_semantics=primary.temporal_semantics,
        unit=unit,
        crs=crs,
        has_time="time" in dims if dims else primary.has_time,
        has_uncertainty=has_uncertainty,
        uses_future=primary.uses_future,
        outside_hull=contract.output_port.model_dump().get("outside_hull") if hasattr(contract.output_port, "outside_hull") else None,
    )


def _component_contract(algorithm_id: str, comp: dict[str, Any]) -> NodeContractSchema:
    in_ports = {
        name: (
            PortSpec(**kind)
            if isinstance(kind, dict)
            else PortSpec(
                name=name,
                accepted_kinds=(KIND_STATION_TABLE, KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE, *GRID_KINDS)
                if kind in {"spatial_conditioning_matrix", "spatial_covariate_matrix"}
                else (KIND_PAIRED_ESTIMATE, *GRID_KINDS, KIND_POINT_TABLE),
                role=name,
            )
        )
        for name, kind in (comp.get("input_ports") or {"input": KIND_PAIRED_ESTIMATE}).items()
    }
    raw_out = comp.get("output_port")
    out_port = (
        PortSpec(**raw_out)
        if isinstance(raw_out, dict)
        else PortSpec(name="output", accepted_kinds=(raw_out or KIND_PAIRED_ESTIMATE, *GRID_KINDS))
    )
    out_kind = out_port.accepted_kinds[0] if isinstance(raw_out, dict) else (raw_out or KIND_PAIRED_ESTIMATE)
    return NodeContractSchema(
        algorithm_id=algorithm_id,
        executable=True,
        category="task_component",
        source_arity=comp.get("source_arity"),
        min_sources=int(comp.get("min_sources") or comp.get("source_arity") or 1),
        max_sources=comp.get("source_arity"),
        input_ports=in_ports,
        output_port=out_port,
        parameter_domains=dict(comp.get("parameter_domains") or {}),
        requires_parameters=tuple(comp.get("requires_parameters") or ()),
        requires_resources=tuple(comp.get("requires_resources") or ()),
        parameter_json_schema={},
        output_transform={"kind": out_kind, "preserve_unit": True, "updates": ["unit"] if algorithm_id == "units.harmonize" else []},
    )


def propagate_graph_states(
    graph: dict[str, Any],
    registry,
    *,
    source_states: list[PortState] | None = None,
    resources: tuple[str, ...] = (),
    components: dict[str, Any] | None = None,
    target_unit: str | None = None,
    obs_unit: str | None = None,
) -> tuple[dict[str, PortState], list[dict[str, Any]]]:
    """Propagate PortStates through a validated DAG; return states and any bridge diagnostics."""
    states: dict[str, PortState] = {}
    for idx, state in enumerate(source_states or ()):
        states[f"source:{idx}"] = state
    for res in resources:
        states[res] = PortState(kind=KIND_STATION_TABLE if res == "observations" else KIND_GRID, dims=("station",), semantic_type="continuous")
    diagnostics: list[dict[str, Any]] = []
    skip_grid_align = {"bridge.reproject_crs", "scale.semantic_stack", "spatial.regrid.nearest", "spatial.regrid.bilinear", "spatial.regrid.conservative"}
    nodes_seq = list(graph.get("nodes", ()))

    for node_idx, node in enumerate(nodes_seq):
        nid = node["id"]
        alg = node["algorithm"]
        if components and alg in components:
            contract = _component_contract(alg, components[alg])
        else:
            plugin = registry.get(alg)
            contract = contract_for_spec(plugin.spec, plugin)
        parents = [states.get(pid, PortState(kind=KIND_PAIRED_ESTIMATE if components else KIND_GRID)) for pid in node.get("parents", ())]
        port_list = list(contract.input_ports.values())
        has_later_harmonize = any(n.get("algorithm") == "units.harmonize" for n in nodes_seq[node_idx + 1:])
        for idx, pstate in enumerate(parents):
            target_port = port_list[min(idx, len(port_list) - 1)] if port_list else PortSpec(name=f"source_{idx}")
            ok, reasons = port_compatible(pstate, target_port)
            want_unit = None
            ref_state = parents[0] if len(parents) >= 2 and idx > 0 else None
            ref_parent = node["parents"][0] if ref_state is not None else None
            unit_sensitive = bool(
                target_port.requires_unit
                or "observations" in getattr(contract, "requires_resources", ())
                or contract.category in {"multi_source_fusion", "observation_interpolation", "bias_correction", "constrained_downscaling"}
            )
            if len(parents) >= 2 and idx > 0:
                if ref_state.unit and pstate.unit and ref_state.unit != pstate.unit and alg not in {"units.harmonize", "scale.semantic_stack"}:
                    ok = False
                    want_unit = ref_state.unit
                    reasons = (*reasons, f"unit mismatch between {ref_parent} ({ref_state.unit}) and {node['parents'][idx]} ({pstate.unit})")
                if pstate.kind in GRID_KINDS and ref_state.kind in GRID_KINDS and _grids_misaligned(pstate, ref_state) and alg not in skip_grid_align:
                    ok = False
                    reasons = (*reasons, f"grid/CRS mismatch between {ref_parent} and {node['parents'][idx]}")
            elif idx == 0 and alg not in {"units.harmonize", "scale.semantic_stack"} and (unit_sensitive or not has_later_harmonize):
                want_unit = target_unit or obs_unit
                if want_unit and pstate.unit and pstate.unit != want_unit and _units_convertible(pstate.unit, want_unit):
                    ok = False
                    reasons = (*reasons, f"convertible unit difference between {node['parents'][idx]} ({pstate.unit}) and target ({want_unit})")
            if not ok:
                bridges = suggest_bridge_sequence(
                    pstate,
                    target_port,
                    target_unit=want_unit or (ref_state.unit if ref_state else None),
                    target_crs=ref_state.crs if ref_state else None,
                    ref_state=ref_state,
                    ref_parent=ref_parent,
                    obs_unit=obs_unit,
                )
                diagnostics.append({"node": nid, "port": target_port.name, "parent": node["parents"][idx],
                                    "reasons": list(reasons), "suggested_bridges": bridges})
        states[nid] = apply_output_transform(parents, contract, node.get("parameters"))
    return states, diagnostics
