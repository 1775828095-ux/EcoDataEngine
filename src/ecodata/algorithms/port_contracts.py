"""Pydantic v2 port contracts, parameter JSON schemas, and DAG state propagation."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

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


class PortState(BaseModel):
    """Runtime or statically propagated data morphology flowing along a DAG edge."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    kind: str = KIND_GRID
    dims: tuple[str, ...] = ()
    semantic_type: str = "continuous"
    spatial_semantics: str | None = None
    temporal_semantics: str | None = None
    unit: str | None = None
    crs: str | None = None
    has_time: bool | None = None
    has_uncertainty: bool = False
    source_id: str | None = None
    uses_future: bool = False
    outside_hull: str | None = None

    @classmethod
    def from_dataset(cls, dataset: Any, variable: str, *, semantic_type: str = "continuous") -> "PortState":
        if dataset is None or variable not in dataset:
            return cls(semantic_type=semantic_type)
        field = dataset[variable]
        dims = tuple(str(d) for d in field.dims)
        has_time = "time" in dims
        if {"lat", "lon"}.issubset(dims) or {"y", "x"}.issubset(dims):
            kind = KIND_TIMED_GRID if has_time else KIND_RECTILINEAR
        elif "station" in dims or "station_id" in dims or "point" in dims:
            kind = KIND_POINT_TABLE
        elif has_time:
            kind = KIND_TIME_SERIES
        else:
            kind = KIND_GRID
        return cls(
            kind=kind,
            dims=dims,
            semantic_type=str(field.attrs.get("data_kind", semantic_type)),
            spatial_semantics=field.attrs.get("spatial_semantics", dataset.attrs.get("spatial_semantics")),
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
    if plugin is not None and type(plugin).__name__ == "CatalogOnlyPlugin":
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
        "target_valid_range": _param_entry(list[float], [0.0, 1000.0], {"type": "array", "minItems": 2, "maxItems": 2}, "Physical [min, max] projection bounds"),
    },
    "scale.semantic_stack": {
        "alignment_only": _param_entry(bool, True, [True], "Restrict output to aligned feature stack without fusion"),
    },
    "vertical.metpy": {
        "target_levels": _param_entry(list[float], [850.0, 500.0], {"type": "array", "items": {"type": "number"}}, "Target vertical levels"),
        "log_vertical": _param_entry(bool, True, [False, True], "Interpolate in log-pressure space"),
        "vertical_coordinate": _param_entry(str | None, None, {"type": "string"}, "Vertical coordinate name"),
    },
    "units.harmonize": {
        "target_unit": _param_entry(str | None, None, {"type": "unit"}, "Target physical unit (or inferred from target/sibling stream)"),
    },
    "bridge.reproject_crs": {
        "target_crs": _param_entry(str, "EPSG:4326", ["EPSG:4326", "EPSG:3857"], "Target CRS identifier"),
        "resampling": _param_entry(Literal["nearest", "bilinear", "conservative"], "bilinear", ["nearest", "bilinear", "conservative"], "Warping resampling kernel"),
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
    if algorithm_id.startswith("station.metpy_"):
        return {
            "minimum_neighbors": _param_entry(int, 3, [1, 3, 5], "Minimum neighbors for Barnes/Cressman"),
            "gamma": _param_entry(float, 0.5, [0.25, 0.5, 0.75], "Barnes smoothing parameter"),
            "search_radius": _param_entry(float | None, None, {"type": "number", "exclusiveMinimum": 0}, "Optional search radius"),
        }
    if algorithm_id.startswith("bias.xsdba_"):
        return {
            "nquantiles": _param_entry(int, 20, [10, 20, 50], "Number of quantile bins"),
            "adjustment_kind": _param_entry(Literal["+", "*"], "+", ["+", "*"], "Additive or multiplicative scaling"),
        }
    if algorithm_id.startswith(("spatial.xarray_", "spatial.nearest", "spatial.bilinear", "spatial.conservative", "spatial.regrid.", "raster_task.spatial.")):
        return {
            "spatial_semantics": _param_entry(Literal["cell_mean", "flux", "point_sample"], "cell_mean", ["cell_mean", "flux", "point_sample"], "Explicit spatial cell semantics"),
        }
    if algorithm_id.startswith("fusion.station_grid_"):
        return {
            "sampling": _param_entry(Literal["nearest", "bilinear"], "nearest", ["nearest", "bilinear"], "Grid-to-station sampling mode"),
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
        if aid == "fusion.residual":
            in_ports = {
                "background_field": PortSpec(name="background_field", accepted_kinds=GRID_KINDS, semantic_types=sem, role="background_field"),
                "observation_bundle": PortSpec(name="observation_bundle", accepted_kinds=(*GRID_KINDS, KIND_POINT_TABLE, KIND_STATION_TABLE), semantic_types=sem, role="observation_bundle"),
            }
        elif aid in {"fusion.station_grid_affine", "fusion.station_grid_ratio", "fusion.station_grid_monthly_ratio"}:
            in_ports = {
                "grid": PortSpec(name="grid", accepted_kinds=(KIND_GRID, KIND_TIMED_GRID, KIND_RECTILINEAR), semantic_types=sem, role="primary"),
                "observations": PortSpec(name="observations", accepted_kinds=(KIND_TIME_SERIES, KIND_POINT_TABLE, KIND_STATION_TABLE), semantic_types=sem, role="observations"),
            }
        elif aid in {"fusion.uncertainty_weighted", "fusion.quality_aware"}:
            in_ports = {
                "source_0": PortSpec(name="source_0", accepted_kinds=GRID_KINDS, semantic_types=sem, requires_crs=True, requires_unit=True, requires_uncertainty=(aid == "fusion.uncertainty_weighted"), role="primary"),
                "source_1": PortSpec(name="source_1", accepted_kinds=GRID_KINDS, semantic_types=sem, requires_crs=True, requires_unit=True, requires_uncertainty=(aid == "fusion.uncertainty_weighted"), role="background"),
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
    min_sources = int(ic.get("min_sources") or ic.get("source_arity") or len(in_ports) or 1)
    arity = ic.get("source_arity")
    return NodeContractSchema(
        algorithm_id=spec.id,
        executable=is_executable_plugin(spec, plugin),
        category=spec.category,
        source_arity=int(arity) if isinstance(arity, int) else None,
        min_sources=min_sources,
        max_sources=int(arity) if isinstance(arity, int) else None,
        input_ports=in_ports,
        output_port=out_port,
        parameter_domains=domains,
        requires_parameters=tuple(ic.get("requires_parameters") or ()),
        requires_resources=tuple(ic.get("requires_resources") or ()),
        parameter_json_schema=json_schema,
        output_transform=xform,
    )


def executable_catalog(registry) -> dict[str, NodeContractSchema]:
    """Return contracts for every spec in registry, flagging real executable plugins vs CatalogOnly."""
    return {spec.id: contract_for_spec(spec, registry.get(spec.id)) for spec in registry.specs()}


def port_compatible(upstream: PortState, port: PortSpec) -> tuple[bool, tuple[str, ...]]:
    """Check whether an upstream PortState satisfies a target PortSpec."""
    reasons: list[str] = []
    if KIND_ANY not in port.accepted_kinds and upstream.kind not in port.accepted_kinds:
        reasons.append(f"port {port.name} expects {port.accepted_kinds}, got {upstream.kind}")
    if port.required_dims and upstream.dims and not set(port.required_dims).issubset(upstream.dims):
        reasons.append(f"port {port.name} missing required dims {port.required_dims} in {upstream.dims}")
    if port.semantic_types and upstream.semantic_type not in port.semantic_types:
        reasons.append(f"port {port.name} expects semantic_type in {port.semantic_types}, got {upstream.semantic_type}")
    if port.requires_uncertainty and not upstream.has_uncertainty:
        reasons.append(f"port {port.name} requires positive uncertainty variable")
    return not reasons, tuple(reasons)


def suggest_bridge_sequence(
    upstream: PortState,
    port: PortSpec,
    *,
    target_unit: str | None = None,
    target_crs: str | None = None,
) -> list[dict[str, Any]]:
    """Propose ordered bridge operations that adapt upstream morphology to satisfy port."""
    bridges: list[dict[str, Any]] = []
    if target_unit and upstream.unit and upstream.unit != target_unit:
        bridges.append({"algorithm": "units.harmonize", "parameters": {"target_unit": target_unit}, "reason": f"unit {upstream.unit} -> {target_unit}"})
    if target_crs and upstream.crs and upstream.crs != target_crs and set(GRID_KINDS) & set(port.accepted_kinds):
        bridges.append({"algorithm": "bridge.reproject_crs", "parameters": {"target_crs": target_crs}, "reason": f"crs {upstream.crs} -> {target_crs}"})
    if upstream.kind in GRID_KINDS and KIND_GRID not in port.accepted_kinds and set(port.accepted_kinds) <= {KIND_POINT_TABLE, KIND_STATION_TABLE, KIND_PAIRED_ESTIMATE}:
        bridges.append({"algorithm": "bridge.grid_to_points", "parameters": {}, "reason": f"{upstream.kind} -> point_table"})
    elif upstream.kind in {KIND_POINT_TABLE, KIND_STATION_TABLE} and set(port.accepted_kinds).issubset(set(GRID_KINDS)):
        bridges.append({"algorithm": "bridge.points_to_grid", "parameters": {}, "reason": f"{upstream.kind} -> rectilinear_grid"})
    elif (
        upstream.kind in GRID_KINDS
        and port.name in {"source_0", "source_1", "background_field"}
        and port.requires_crs
    ):
        # Cross-source fusion nodes often require identical grid coordinates as well as CRS.
        pass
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
) -> tuple[dict[str, PortState], list[dict[str, Any]]]:
    """Propagate PortStates through a validated DAG; return states and any bridge diagnostics."""
    states: dict[str, PortState] = {}
    for idx, state in enumerate(source_states or ()):
        states[f"source:{idx}"] = state
    for res in resources:
        states[res] = PortState(kind=KIND_STATION_TABLE if res == "observations" else KIND_GRID, dims=("station",), semantic_type="continuous")
    diagnostics: list[dict[str, Any]] = []

    for node in graph.get("nodes", ()):
        nid = node["id"]
        alg = node["algorithm"]
        if components and alg in components:
            contract = _component_contract(alg, components[alg])
        else:
            plugin = registry.get(alg)
            contract = contract_for_spec(plugin.spec, plugin)
        parents = [states.get(pid, PortState(kind=KIND_PAIRED_ESTIMATE if components else KIND_GRID)) for pid in node.get("parents", ())]
        port_list = list(contract.input_ports.values())
        for idx, pstate in enumerate(parents):
            target_port = port_list[min(idx, len(port_list) - 1)] if port_list else PortSpec(name=f"source_{idx}")
            ok, reasons = port_compatible(pstate, target_port)
            # Check multi-parent unit/CRS alignment when binary+ node joins homogeneous streams.
            if len(parents) >= 2 and idx > 0:
                ref_state = parents[0]
                if ref_state.unit and pstate.unit and ref_state.unit != pstate.unit and alg not in {"units.harmonize", "scale.semantic_stack"}:
                    ok = False
                    reasons = (*reasons, f"unit mismatch between {node['parents'][0]} ({ref_state.unit}) and {node['parents'][idx]} ({pstate.unit})")
                if ref_state.crs and pstate.crs and ref_state.crs != pstate.crs and alg not in {"bridge.reproject_crs", "scale.semantic_stack"}:
                    ok = False
                    reasons = (*reasons, f"crs mismatch between {node['parents'][0]} ({ref_state.crs}) and {node['parents'][idx]} ({pstate.crs})")
            if not ok:
                ref_state = parents[0] if len(parents) >= 2 and idx > 0 else None
                bridges = suggest_bridge_sequence(
                    pstate,
                    target_port,
                    target_unit=ref_state.unit if ref_state else None,
                    target_crs=ref_state.crs if ref_state else None,
                )
                diagnostics.append({"node": nid, "parent": node["parents"][idx], "reasons": list(reasons), "suggested_bridges": bridges})
        states[nid] = apply_output_transform(parents, contract, node.get("parameters"))
    return states, diagnostics
