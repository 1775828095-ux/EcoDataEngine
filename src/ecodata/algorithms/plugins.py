from __future__ import annotations

from dataclasses import fields
from importlib.util import find_spec
from time import perf_counter

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError, SemanticError
from ecodata.core.schemas import EcoDataBundle, TransformRecord


def _basic_compatibility(spec: AlgorithmSpec, context: AlgorithmContext) -> Compatibility:
    reasons = []
    if spec.status != "available":
        reasons.append(f"状态为 {spec.status}，尚未通过本项目执行验证")
    if context.semantic_type not in spec.semantic_types:
        reasons.append(f"不适用于 {context.semantic_type} 语义")
    if not context.sources:
        reasons.append("缺少输入数据")
    if spec.requires_observations and (context.observations is None or context.observations.empty):
        reasons.append("缺少训练观测")
    if spec.requires_auxiliary and not context.auxiliaries:
        reasons.append("缺少辅助变量")
    return Compatibility(not reasons, tuple(reasons))


class CatalogOnlyPlugin:
    implements_execution = False
    def __init__(self, spec: AlgorithmSpec):
        self.spec = spec

    def compatibility(self, context):
        return _basic_compatibility(self.spec, context)

    def run(self, context):
        raise SchemaError(f"{self.spec.name} 尚未接入可执行后端，不能伪装为可用算法")


class RegridPlugin:
    def __init__(self, method: str, semantic_types: tuple[str, ...]):
        from importlib.metadata import version
        self.method = method
        self.spec = AlgorithmSpec(
            id=f"spatial.{method}", name=f"{method} regridding", version="1",
            category="single_source_scale", status="available", input_kinds=("rectilinear_grid",),
            semantic_types=semantic_types, physical_constraints=("coordinate_monotonicity",),
            compute="low", license="BSD-3-Clause", backend=f"xarray-regrid {version('xarray-regrid')}",
            source_url="https://github.com/xarray-contrib/xarray-regrid",
            input_contract=dict(source_arity=1, **({"optional_resources":["conservative_area_target_grid"]}
                                                   if method=="conservative" else {})),
        )

    def compatibility(self, context):
        from .qp_conservative_area import geometry as qp_area, reject_unverified_qp
        from .galileo_projected_feature_lattice import scope as galileo_features

        try:
            if galileo_features(context,self.spec.id) is not None:
                return Compatibility(True,())
        except (ValueError,TypeError,SchemaError) as exc:
            return Compatibility(False,(str(exc),))
        from .detail_native_conservative import geometry as detail_area

        try:
            if self.spec.id=="spatial.conservative":
                from .legacy_daily_conservative_station import geometry as native_station_area
                from .monthly_area_conservative import scope as monthly_area

                from .native_hourly_conservative import plan as native_hourly_area

                if (native_station_area(context) is not None or monthly_area(context) is not None
                        or native_hourly_area(context) is not None):
                    return Compatibility(True,())
            if self.spec.id=="spatial.regrid.conservative":
                from .legacy_daily_conservative_station import geometry as native_station_area

                if native_station_area(context) is not None or detail_area(context) is not None:
                    return Compatibility(True,())
            if self.spec.id in {"spatial.conservative","spatial.regrid.conservative"} and qp_area(context) is not None:
                return Compatibility(True,())
            if self.method=="conservative":
                reject_unverified_qp(context)
        except (ValueError,TypeError,SchemaError) as exc:
            return Compatibility(False,(str(exc),))
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        from .s2_conservative_area_target import geometry as optical_area

        try:
            optical_area(context,self.spec.id)
        except (ValueError,TypeError,SchemaError) as exc:
            reasons.append(str(exc))
        if context.target_lat is None or context.target_lon is None:
            reasons.append("缺少目标网格")
        elif context.sources and context.variable not in context.sources[0].dataset:
            reasons.append("目标变量不存在")
        elif context.sources:
            from ecodata.spatial.regridding import GridRegridder, RegridConfig, normalize_grid_axes
            try:
                normalized, _ = normalize_grid_axes(context.sources[0].dataset)
                GridRegridder(RegridConfig(self.method, context.target_lat, context.target_lon, context.variable)).validate_input(EcoDataBundle(normalized))
                if self.method == "conservative":
                    from .calibrated_area_support import affine_conservative_geometry

                    affine_conservative_geometry(context)
            except (SchemaError, SemanticError) as exc:
                reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons), result.warnings)

    def run(self, context):
        from time import perf_counter
        from .galileo_projected_feature_lattice import scope as galileo_features,result as derive_galileo

        if verified := galileo_features(context,self.spec.id):
            return derive_galileo(context,self.spec,verified,perf_counter())
        if self.spec.id=="spatial.conservative":
            from .legacy_daily_conservative_station import geometry as native_station_area, remap
            from .monthly_area_conservative import scope as monthly_area, finish as finish_monthly_area

            from .native_hourly_conservative import plan as native_hourly_area,run as hourly_area_remap

            if hourly_grid:=native_hourly_area(context):
                return hourly_area_remap(context,hourly_grid,perf_counter())
            if verified_monthly:=monthly_area(context):
                return finish_monthly_area(context,verified_monthly,perf_counter())
            if area:=native_station_area(context):
                return remap(context,area,perf_counter())
        if self.spec.id=="spatial.regrid.conservative":
            from .legacy_daily_conservative_station import geometry as native_station_area, remap

            if area:=native_station_area(context):
                return remap(context,area,perf_counter(),identifier=self.spec.id)
        from .detail_native_conservative import geometry as detail_area, finish as finish_detail_area

        if self.spec.id=="spatial.regrid.conservative" and (area:=detail_area(context)):
            return finish_detail_area(context,self.spec,area,perf_counter())
        from .qp_conservative_area import geometry as qp_area, finish as finish_qp_area, reject_unverified_qp

        if self.spec.id in {"spatial.conservative","spatial.regrid.conservative"} and (area:=qp_area(context)):
            return finish_qp_area(context,self.spec,area,perf_counter())
        if self.method=="conservative":
            reject_unverified_qp(context)
        from ecodata.spatial.regridding import GridRegridder, RegridConfig
        from ecodata.algorithms.temporal_native_grid import retain_native_recovery_provenance

        from .s2_conservative_area_target import geometry as optical_area, finish as finish_optical_area

        exact_optical=optical_area(context,self.spec.id)
        support = None
        if self.method == "conservative":
            from .calibrated_area_support import (affine_conservative_geometry, preserve_verified_affine_area,
                live_station_model_area, remap_verified_legacy_station_area)

            support = affine_conservative_geometry(context, verify_values=True)
            if support is not None and self.spec.id=="spatial.conservative" and live_station_model_area(context.sources[0]):
                return remap_verified_legacy_station_area(context,support,self.spec.id,perf_counter())
        transform = GridRegridder(RegridConfig(self.method, context.target_lat, context.target_lon, context.variable))
        result = transform.apply(context.sources[0])
        report = {"backend": self.spec.backend, "status": "PASS"}
        bundle = result.data
        if support is not None:
            output = preserve_verified_affine_area(bundle.dataset, support)
            report["verified_calibrated_area_footprint"] = True
            bundle = EcoDataBundle(output, bundle.history)
        if exact_optical is not None:
            bundle=finish_optical_area(bundle,exact_optical)
            report.update(verified_optical_same_band_native_area_2x2=True,original_target_footprint_preserved=True)
        bundle, provenance = retain_native_recovery_provenance(context, bundle)
        report.update(provenance)
        if self.spec.id=="spatial.bilinear":
            native=context.sources[0].dataset
            f=native[context.variable]
            final=bundle.dataset[context.variable]
            if (f.dims==("lat","lon") and final.dims==f.dims
                    and f.attrs.get("spatial_semantics")=="cell_mean"
                    and final.attrs.get("spatial_semantics")=="grid_estimate"
                    and f.attrs.get("spatial_statistic","mean")=="mean"
                    and final.attrs.get("spatial_statistic","interpolated_mean")=="interpolated_mean"
                    and any(not np.array_equal(final[ax],f[ax]) for ax in ("lat","lon"))
                    and all(float(final[ax].min())>=float(f[ax].min()) and float(final[ax].max())<=float(f[ax].max())
                            for ax in ("lat","lon"))
                    and bool(np.isfinite(final).all())):
                final.attrs.setdefault("spatial_statistic","interpolated_mean")
                report.update(boundary_extended_pixels=0,destination_area_statistic_verified=False,
                              source_spatial_support="cell_mean")
        if self.spec.id in {"spatial.regrid.nearest","spatial.nearest"}:
            from .station_rf_pchip_background import attest_nearest_grid

            report.update(attest_nearest_grid(context,bundle.dataset))
        if self.spec.id=="spatial.nearest":
            from dataclasses import replace
            from .calendar_modeled_points import RASTER, attest_daily_raster

            if proof:=attest_daily_raster(context,bundle.dataset,self.spec.id):
                last=bundle.history[-1]
                bundle=replace(bundle,history=bundle.history[:-1]+(replace(last,parameters={**last.parameters,RASTER:proof}),))
                report[RASTER]=proof
        return AlgorithmResult(bundle, self.spec.id, report)


class ResidualFusionPlugin:
    spec = AlgorithmSpec(
        id="fusion.residual", name="Background plus observation residual fusion", version="1",
        category="multi_source_fusion", status="available", input_kinds=("grid", "station_table"),
        semantic_types=("continuous",), requires_observations=True,
        physical_constraints=("same_variable", "same_unit", "same_crs"), compute="low",
        input_contract=dict(source_arity=2, source_roles=["background_field", "observation_bundle"]),
        license="project", backend="SciPy griddata", source_url="https://scipy.org/",
    )

    def compatibility(self, context):
        from ecodata.algorithms.workflow_station_ports import (
            residual_has_kriging_height, residual_has_pressure_plane, residual_uses_scoped_ports,
            workflow_residual_compatible)

        if residual_uses_scoped_ports(context):
            if context.semantic_type not in self.spec.semantic_types:
                return Compatibility(False, ("Residual workflow requires an intensive continuous field",))
            try:
                workflow_residual_compatible(context)
            except (SchemaError, ValueError, TypeError, KeyError) as error:
                return Compatibility(False, (str(error),))
            return Compatibility(True, ())
        if residual_has_kriging_height(context):
            return Compatibility(False, ("Selected-height residual requires the scoped independent measured station port",))
        if residual_has_pressure_plane(context):
            return Compatibility(False, ("Selected-pressure residual requires the scoped independent measured station port",))
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        if len(context.sources) < 2:
            reasons.append("需要背景场和观测 EcoDataBundle")
        elif "variable" not in context.sources[1].dataset:
            reasons.append("第二来源必须为标准化观测表，不能把另一网格误当站点观测")
        else:
            background = context.sources[0].dataset.get(context.variable)
            if background is None or set(background.dims) != {"lat", "lon"}:
                reasons.append("背景场需要二维 lat/lon，点或多层数据需要明确适配")
            else:
                expected = background.attrs.get("physical_variable")
                observed = context.sources[1].dataset["variable"].values
                if expected is not None and set(observed.ravel()) != {expected}:
                    reasons.append("背景场与观测的物理变量不一致")
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from ecodata.algorithms.workflow_station_ports import (
            residual_has_kriging_height, residual_has_pressure_plane, residual_uses_scoped_ports,
            run_workflow_residual)
        from ecodata.fusion.residual import ResidualFieldFusion, ResidualFusionConfig

        if residual_uses_scoped_ports(context):
            return run_workflow_residual(context, self.spec)
        if residual_has_kriging_height(context):
            raise SchemaError("Selected-height residual requires the scoped independent measured station port")
        if residual_has_pressure_plane(context):
            raise SchemaError("Selected-pressure residual requires the scoped independent measured station port")
        result = ResidualFieldFusion(ResidualFusionConfig(context.variable, context.parameters.get("interpolation", "linear"),
            context.parameters.get("outside_hull", "nearest"))).apply(context.sources[0], context.sources[1])
        return AlgorithmResult(result.data, self.spec.id, {"status": "PASS", "backend": self.spec.backend})


class WeightedFusionPlugin:
    spec = AlgorithmSpec(
        id="fusion.uncertainty_weighted", name="Inverse-variance weighted fusion", version="1",
        category="multi_source_fusion", status="available", input_kinds=("aligned_grids", "aligned_single_station_series"),
        semantic_types=("continuous",), physical_constraints=("same_variable", "positive_uncertainty"),
        input_contract=dict(min_sources=2, optional_resources=["output_uncertainty"]),
        compute="low", license="project", backend="xarray",
    )

    def compatibility(self, context):
        from ecodata.fusion.weighted import aligned_fields
        from ecodata.fusion.workflow_uncertainty import prepared_workflow_sources

        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        try:
            prepared = prepared_workflow_sources(context)
            if prepared is None:
                aligned_fields(context.sources, context.variable)
                if any(context.parameters.get("uncertainty_variable", "uncertainty") not in source.dataset
                       for source in context.sources):
                    reasons.append("缺少明确的不确定性变量，无法进行逆方差加权")
        except (SchemaError, SemanticError, ValueError, TypeError, KeyError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from ecodata.fusion.weighted import UncertaintyWeightedFusion, WeightedFusionConfig
        from ecodata.fusion.workflow_uncertainty import prepared_workflow_sources

        prepared = prepared_workflow_sources(context)
        sources, receipts = prepared if prepared is not None else (context.sources, ())
        result = UncertaintyWeightedFusion(WeightedFusionConfig(
            context.variable, context.parameters.get("uncertainty_variable", "uncertainty"))).apply(sources)
        from dataclasses import replace

        identities=[source.dataset.attrs.get("source_id") for source in sources]
        data=result.data
        from .calibrated_native_fusion import MARKER as CALIBRATED_MARKER

        if CALIBRATED_MARKER in data.dataset.attrs:
            # "Fixed primary blend" or "calendar mean" authenticates an
            # input, not this new variance-weighted estimate.
            data.dataset.attrs.pop(CALIBRATED_MARKER)
        from .qp_total_error import QP
        qp_input=any(rec.get("algorithm")==QP for rec in receipts)
        if qp_input:
            # A genuine constraint on A is not an assertion about the later blend.
            ds=data.dataset
            for attrs in (ds.attrs,ds[context.variable].attrs,ds[context.parameters.get("uncertainty_variable","uncertainty")].attrs):
                for name in tuple(attrs):
                    if (name.startswith(("coarse_consistency_","peak_constraint_","nonnegativity_max_"))
                            or name in {"downscaling_method","training_station_count","solver","solver_statuses",
                                        "weights_determined_before_optimization"}):
                        attrs.pop(name)
            ds.attrs.update(source_role="model_estimate",original_QP_coarse_constraint_preserved=False)
        if (all(isinstance(v,str) and v.strip() for v in identities)
                and len({v.strip().casefold() for v in identities})==len(identities)):
            from .weighted_native_interior import receipt as native_grid_receipt

            last=data.history[-1]
            data=replace(data,history=(*data.history[:-1],replace(last,
                parameters={**last.parameters,**native_grid_receipt(sources,data.dataset,context.variable,
                    context.parameters.get("uncertainty_variable", "uncertainty"),receipts),
                            "direct_weighted_source_identities":tuple(identities),
                            "direct_weighted_uncertainty_variable":context.parameters.get("uncertainty_variable", "uncertainty")})))
        return AlgorithmResult(data, self.spec.id, {"status": "PASS", "backend": self.spec.backend,
            "uncertainty_bindings": receipts, "uncertainty_covariance_assumption": "independent_source_errors",
            **({"actual_spherical_QP_weighted_with_earlier_total_error":True,
                "original_QP_coarse_constraint_preserved":False} if qp_input else {})})


LIVE_DETAIL_IDW_GEOMETRY = object()


class IDWPlugin:
    spec = AlgorithmSpec(
        id="fusion.idw", name="Inverse-distance weighting", version="1", category="observation_interpolation",
        status="available", input_kinds=("station_table", "target_grid"), semantic_types=("continuous",),
        requires_observations=True, compute="low", license="project", backend="SciPy cdist",
        input_contract=dict(source_arity=1, source_roles=["target_geometry"], requires_resources=["observations"],
                            optional_resources=["station_interpolation_target_grid"]),
    )

    @staticmethod
    def _training(context):
        return context.observations[context.observations["split"].eq("train")].dropna(
            subset=["longitude", "latitude", "value"])

    @staticmethod
    def _local_geometry(context):
        from dataclasses import replace
        from pyproj import CRS
        from pyproj.exceptions import CRSError
        from .open_source_stations import METPY_TARGET_ROLE,metpy_geometry_context

        if context.parameters.get(METPY_TARGET_ROLE) is None:
            return context,False
        approved=metpy_geometry_context(context).parameters["target_grid"]
        if (not context.sources or set(approved.coords)!={"lat","lon"}
                or not all(np.all(np.diff(approved[axis].values)>0) for axis in ("lat","lon"))):
            raise SchemaError("Scoped IDW requires actual increasing latitude and longitude geometry")
        try:
            native=CRS.from_user_input(context.sources[0].dataset.attrs.get("crs"))
            target=CRS.from_user_input(approved.attrs["crs"])
        except (CRSError,TypeError,ValueError) as error:
            raise SchemaError("Scoped IDW requires actual matching CRS") from error
        if not native.equals(target,ignore_axis_order=True):
            raise SchemaError("Scoped IDW target CRS differs from the parent CRS")
        if (context.observations is not None and
                len(context.observations)*approved.sizes["lat"]*approved.sizes["lon"]>2_000_000):
            raise SchemaError("Scoped IDW geometry exceeds the bounded distance-work budget")
        return replace(context,target_lat=tuple(approved.lat.values),target_lon=tuple(approved.lon.values)),True

    @staticmethod
    def _live_detail_instant(context, epoch):
        if context.parameters.get("_live_detail_measured_idw_target") is not LIVE_DETAIL_IDW_GEOMETRY:
            return False
        history=context.sources[0].history
        if (len(history)<2 or history[-1].method!="bridge.select_time"
                or history[-2].method!="fusion.spatiotemporal_detail"):
            return False
        from .native_nearest_edk import _identity, _protected
        from .raster_reconstruction_task import _utc_declared
        from .station_rf_model_feature import _checked_raw_station

        raw=context.sources[0].dataset
        field=raw.get(context.variable)
        t=raw.coords.get("time")
        evidence=history[-1].parameters
        if (epoch is None or t is None or field is None or field.dims!=("time","lat","lon")
                or t.size!=1 or not _utc_declared(raw,field) or t.dtype.kind!="M"
                or t.values[0]!=epoch or t.attrs.get("bounds") or t.encoding.get("bounds") or "time_bounds" in raw
                or field.attrs.get("temporal_semantics")!="instantaneous" or field.attrs.get("spatial_semantics")!="cell_mean"
                or _protected(raw.attrs,field.attrs) or evidence.get("selected_steps")!=1
                or evidence.get("interpolated") is not False or history[-2].parameters.get("reference_used") is not False
                or not _checked_raw_station(context.observations,field)
                or _identity(context.observations)==_identity(raw)):
            raise SchemaError("IDW on live selected Detail geometry needs independent original measured stations at the same verified UTC instant")
        return True

    @staticmethod
    def _check_verified_epoch(context, train):
        from ecodata.algorithms.open_source_stations import _epoch_for_targets, verified_station_epoch

        # A is a geometry input, not a training observation. Compare clocks
        # only when both sides independently establish a single UTC instant.
        # A missing or unverified clock keeps the old, unverified behavior.
        observed = verified_station_epoch(train, context)
        epoch=_epoch_for_targets(observed, context.sources[0].dataset, label="IDW") if observed is not None else None
        IDWPlugin._live_detail_instant(context,epoch)
        return epoch

    def compatibility(self, context):
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        required = {"longitude", "latitude", "value", "split"}
        if context.observations is not None and not required.issubset(context.observations):
            reasons.append("观测缺少 longitude/latitude/value/split")
        if not context.sources or not {"lat", "lon"}.issubset(context.sources[0].dataset.coords):
            reasons.append("缺少规则目标网格")
        if not reasons:
            try:
                context,_=self._local_geometry(context)
                self._check_verified_epoch(context, self._training(context))
            except (SchemaError, ValueError, TypeError) as exc:
                reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from pyproj import CRS, Transformer
        started = perf_counter()
        context, scoped_target = self._local_geometry(context)
        target = context.sources[0].dataset
        if context.target_lat is not None and context.target_lon is not None:
            target = xr.Dataset(coords={"lat": list(context.target_lat), "lon": list(context.target_lon)},
                                attrs=dict(target.attrs))
        train = self._training(context)
        if len(train) < 1:
            raise SchemaError("IDW 没有有效训练观测")
        epoch=self._check_verified_epoch(context, train)
        paired=context.parameters.get('paired_target',False)
        if paired and (target.lon.dims!=('point',) or target.lat.dims!=('point',)):
            raise SchemaError('IDW paired target requires longitude/latitude on the same point axis')
        lon, lat = ((target.lon.values,target.lat.values) if paired else
                    np.meshgrid(target.lon.values, target.lat.values))
        source = train[["longitude", "latitude"]].to_numpy(float)
        points = np.column_stack([lon.ravel(), lat.ravel()])
        target_crs = target.attrs.get("crs")
        source_crs = context.parameters.get("observation_crs") or target_crs
        if not source_crs or not target_crs:
            raise SchemaError("IDW 需要明确观测和目标网格 CRS")
        source_crs = CRS.from_user_input(source_crs)
        target_crs = CRS.from_user_input(target_crs)
        metric_crs = source_crs
        if source_crs.is_geographic:
            center_lon, center_lat = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True).transform(
                float(np.mean(lon)), float(np.mean(lat)), errcheck=True)
            metric_crs = CRS.from_proj4(
                f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84 +units=m")
        px, py = Transformer.from_crs(target_crs, metric_crs, always_xy=True).transform(
            points[:, 0], points[:, 1], errcheck=True)
        sx, sy = Transformer.from_crs(source_crs, metric_crs, always_xy=True).transform(
            source[:, 0], source[:, 1], errcheck=True)
        from ecodata.fusion.point_weights import interpolate_metric_values

        values_raw = train.value.to_numpy(float)
        src_ds = context.sources[0].dataset
        src_unit = src_ds[context.variable].attrs.get("units") if context.variable in src_ds else None
        unit = context.parameters.get("unit") or context.model_constraints.get("unit") or (
            str(train.unit.iloc[0]) if "unit" in train and train.unit.nunique() == 1 else src_unit
        )
        if not unit:
            raise SchemaError("IDW 输出需要明确单位")
        if "unit" in train and not train["unit"].dropna().empty:
            if train["unit"].nunique() != 1:
                raise SchemaError("IDW 训练观测包含多种单位")
            obs_u = str(train["unit"].iloc[0])
            if obs_u != unit:
                from ecodata.engines.units import UnitEngine

                try:
                    scale, offset = UnitEngine().affine(obs_u, unit)
                except Exception as exc:
                    raise SchemaError(f"IDW 训练观测单位 {obs_u} 与目标单位 {unit} 不兼容") from exc
                values_raw = values_raw * scale + offset
        values = interpolate_metric_values(values_raw[None, :], np.column_stack([sx, sy]),
                                           np.column_stack([px, py]),
                                           float(context.parameters.get("power", 2.0)),
                                           mask_missing=False)[0]
        output = target.copy(deep=True)
        output[context.variable] = (('point',) if paired else ("lat", "lon"), values.reshape(lon.shape))
        output[context.variable].attrs.update(units=unit, data_kind="continuous", physical_variable=context.variable)
        output.attrs.update(processing_stage="fused", fusion_method="IDW")
        report=dict(status="PASS",training_count=len(train),distance_crs=metric_crs.to_string())
        from .station_rf_separate_model_fit import FOREST_FIT_SCOPE

        if context.parameters.get(FOREST_FIT_SCOPE) is True and not paired:
            from scipy.spatial import Delaunay, QhullError
            from .gp_observation_interpolation_parent import attest, RECEIPT

            try:
                footprint = Delaunay(np.column_stack((sx, sy)))
            except QhullError as exc:
                raise SchemaError("IDW model before joint forest needs non-collinear real station support") from exc
            outside = footprint.find_simplex(np.column_stack((px, py))) < 0
            report.update(outside_station_hull_fraction=float(outside.mean()), test_used_for_fitting=False)
            if not outside.any() and (site_fit := attest(context, src_ds, self.spec.id, train, epoch,
                                                        dropped=0, axes=("lat", "lon"))):
                report[RECEIPT] = site_fit
        if scoped_target:
            report["target_geometry_source"]="explicit_scoped_station_interpolation_target_grid"
        calibration_keys = None
        measured=context.observations.attrs
        # Keep old unverified clocks unverified. Only a known actual
        # instantaneous measured cohort can authenticate a new result epoch.
        clock=src_ds.coords.get("time")
        live_detail_geometry=self._live_detail_instant(context,epoch)
        actual_scalar_or_untimed = (live_detail_geometry or clock is None or (clock.dims == () and
            not (clock.attrs.get("bounds") or clock.encoding.get("bounds") or "time_bounds" in src_ds)))
        source_id=measured.get("source_id")
        independent=(isinstance(source_id,str) and source_id.strip()
                     and source_id.strip()!=str(src_ds.attrs.get("source_id") or "").strip())
        if (epoch is not None and actual_scalar_or_untimed and independent
                and measured.get("source_role") in {"measured","observation","observations","station_observations"}
                and measured.get("temporal_semantics") in {"instant","instantaneous","point_in_time"}
                and ("qc_flag" not in train or train.qc_flag.eq("VALID").all())):
            output=output.drop_vars("time_bounds",errors="ignore").assign_coords(
                time=xr.DataArray(epoch,attrs=dict(timezone="UTC",standard_name="time")))
            support=dict(spatial_semantics="point_estimate" if paired else "grid_estimate",
                         source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                         temporal_semantics="instantaneous")
            output.attrs.update(support,time_basis="UTC")
            output[context.variable].attrs.update(support)
            report["verified_observation_epoch"]=str(output.time.values)
            if live_detail_geometry:
                report.update(verified_live_detail_target_geometry_only=True,parent_numeric_values_used=False)
            # Calibration-ready only for physically identified, verified measured
            # rows. Geometry's file ID is not the source of the estimated values.
            physical = src_ds[context.variable].attrs if context.variable in src_ds else {}
            from pyproj.exceptions import CRSError
            try:
                declared_crs = CRS.from_user_input(measured.get("crs"))
                verified_input_crs = source_crs.equals(declared_crs,ignore_axis_order=True)
            except (CRSError, TypeError, ValueError):
                verified_input_crs = False
            if (verified_input_crs and {"variable","station_id","qc_flag","unit"} <= set(train)
                    and physical.get("physical_variable")
                    and set(train.variable) == {physical["physical_variable"]}
                    and train.station_id.notna().all() and train.station_id.is_unique
                    and not train.station_id.astype(str).str.strip().eq("").any()
                    and train.qc_flag.eq("VALID").all() and not paired):
                from hashlib import sha256
                import json
                from .open_source_stations import training_station_keys
                from dataclasses import replace

                use = replace(context,parameters={**context.parameters,"observation_crs":source_crs.to_string()})
                evidence = dict(version="verified-idw-total-error-v1",measured_source=source_id,
                    distance_crs=metric_crs.to_string(), observation_crs=source_crs.to_string(),
                    output_crs=target_crs.to_string(),lat=lat.tolist(),lon=lon.tolist(),
                    physical_variable=physical["physical_variable"],unit=unit,power=float(context.parameters.get("power",2.0)),
                    station_keys=training_station_keys(train,use),
                    station_config=sorted((str(i).strip().casefold(),float(y),float(x))
                        for i,y,x in zip(train.station_id,train.latitude,train.longitude)))
                output[context.variable].attrs.update(
                    physical_variable=physical["physical_variable"],time_basis="UTC")
                if physical.get("physical_definition"):
                    output[context.variable].attrs["physical_definition"]=physical["physical_definition"]
                report.update(uncertainty_recipe_fingerprint=sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest(),
                              uncertainty_measured_source_id=source_id)
                # Only the live transform gets the station fingerprints for a
                # separately observed downstream calibration, never the grid file.
                calibration_keys = evidence["station_keys"]
        history_evidence = dict(report, power=context.parameters.get("power", 2.0))
        if calibration_keys:
            history_evidence["training_station_keys"] = calibration_keys
        record = TransformRecord(self.spec.id, history_evidence,
                                 len(train), output[context.variable].size, perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(output, context.sources[0].history + (record,)), self.spec.id, report)


class QPPlugin:
    spec = AlgorithmSpec(
        id="downscale.qp", name="Constrained quadratic-program downscaling", version="P3.2",
        category="constrained_downscaling", status="available", input_kinds=("grid", "station_table"),
        semantic_types=("continuous",), requires_observations=True,
        physical_constraints=("nonnegative", "coarse_consistency", "optional_peak_constraint"),
        compute="medium", license="Apache-2.0/BSD dependencies", backend="CVXPY + OSQP",
        input_contract=dict(source_arity=1, optional_resources=["qp_independent_station_observations","qp_area_target_grid"]),
        source_url="https://www.cvxpy.org/",
    )

    def compatibility(self, context):
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        if context.target_lat is None or context.target_lon is None:
            reasons.append("缺少目标网格")
        if not reasons:
            try:
                from .qp_forest_prior import bind as verified_forest_prior

                check,_,_=verified_forest_prior(context)
                from .qp_original_for_selected_joint import prepare as prepare_qp_forest

                check,_=prepare_qp_forest(check)
                from .qp_live_area_mean import plan as prepare_area_mean

                check,_=prepare_area_mean(check)
                from .qp_total_error import KEY as QP_TOTAL_ERROR, prepare as prepare_total_error

                if check.parameters.get(QP_TOTAL_ERROR) is True:
                    check,_=prepare_total_error(check,self._downscaler(check).config)
                self._downscaler(check).validate_input(check.sources[0], check.observations)
            except (SchemaError, SemanticError, ValueError, TypeError) as exc:
                reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    @staticmethod
    def _downscaler(context):
        from ecodata.optimization.downscaling import ConstrainedDownscaler, DownscalingConfig
        allowed = {item.name for item in fields(DownscalingConfig)} - {"target_lat", "target_lon", "variable"}
        options = {key: value for key, value in context.parameters.items() if key in allowed}
        from .detail_qp_area import KEY

        config = DownscalingConfig(context.target_lat, context.target_lon, variable=context.variable, **options)
        from .qp_s2_toa import plan as optical_plan

        optical=optical_plan(context)
        seeded=context.parameters.get(KEY)
        if optical is not None and seeded is not None:
            raise SchemaError("Verified optical native pixels cannot reuse a separate station area constraint")
        proof=optical[0] if optical is not None else seeded
        if proof is not None and config.beta <= 0:
            raise SchemaError("Scoped area refinement must use the independent measured station constraints")
        return ConstrainedDownscaler(config, verified_area=proof)

    def run(self, context):
        from .qp_forest_prior import bind as verified_forest_prior

        context,model_prior,forest_scope=verified_forest_prior(context)
        from .qp_original_for_selected_joint import prepare as prepare_qp_forest, RECEIPT as QP_JOINT_PROOF

        context,qp_joint=prepare_qp_forest(context)
        from .qp_live_area_mean import plan as prepare_area_mean

        context,mean_scope=prepare_area_mean(context)
        from .qp_total_error import KEY as QP_TOTAL_ERROR, prepare as prepare_total_error

        weight_proof=None
        if context.parameters.get(QP_TOTAL_ERROR) is True:
            context,weight_proof=prepare_total_error(context,self._downscaler(context).config)
        result = self._downscaler(context).apply(context.sources[0], context.observations,model_prior=model_prior)
        report = {"status": "PASS", "backend": self.spec.backend,**(forest_scope or {}),**(mean_scope or {})}
        if qp_joint is not None:
            from dataclasses import replace

            if result.data.dataset.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area":
                raise SchemaError("QP-to-joint RF requires an actually solved native spherical area model")
            h=result.data.history
            last=replace(h[-1],parameters={**h[-1].parameters,QP_JOINT_PROOF:qp_joint})
            result=replace(result,data=replace(result.data,history=(*h[:-1],last)))
        from .qp_s2_toa import optical_receipt

        optical_receipt(context, result, report)
        if result.data.dataset.attrs.get("coarse_consistency_operator") == "verified_spherical_cell_area":
            report["coarse_consistency_operator"] = "verified_spherical_cell_area"
            report["coarse_consistency_max_abs_error"] = result.data.dataset.attrs["coarse_consistency_max_abs_error"]
        if weight_proof is not None:
            from dataclasses import replace

            if report.get("coarse_consistency_operator")!="verified_spherical_cell_area":
                raise SchemaError("Weighted QP requires actually solved spherical fine-cell areas")
            h=result.data.history
            result=replace(result,data=replace(result.data,history=(*h[:-1],
                replace(h[-1],parameters={**h[-1].parameters,**weight_proof}))))
            report.update(uncertainty_recipe_fingerprint=weight_proof["uncertainty_recipe_fingerprint"])
        from .detail_qp_area import RAW, CERT
        if originals:=context.parameters.get(RAW):
            from dataclasses import replace
            from .native_nearest_edk import _identity

            if report.get("coarse_consistency_operator")!="verified_spherical_cell_area":
                raise SchemaError("The original modeled refinement cannot prove an actual area operator")
            attest=dict(original_area_roles=tuple(originals),independent_training_station=_identity(context.observations))
            h=result.data.history
            last=replace(h[-1],parameters={**h[-1].parameters,CERT:attest})
            result=replace(result,data=replace(result.data,history=(*h[:-1],last)))
            report[CERT]=True
        return AlgorithmResult(result.data, self.spec.id, report)


_VERIFIED_STATION_MONTHLY_RATIO_RESAMPLE = object()


class TemporalSemanticPlugin:
    spec = AlgorithmSpec(
        id="temporal.semantic_resample", name="Semantic temporal resampling", version="1",
        category="temporal_scale", status="available", input_kinds=("time_grid", "time_table"),
        semantic_types=("continuous", "accumulation"), physical_constraints=("interval_semantics", "interval_conservation"),
        compute="low", license="project", backend="EcoData overlap-weighted temporal resampler",
        capabilities=("temporal_accumulation", "temporal_mean_resampling", "temporal_interpolation"),
        preconditions=("time_coordinate", "temporal_semantics", "target_time_frequency"),
        verification_evidence=("tests/test_p2_temporal.py", "tests/test_post_conversion_validation.py"),
        input_contract=dict(source_arity=1),
    )

    @staticmethod
    def _station_monthly_input(context):
        """Convert known 24-hour totals to mm, retaining anchored UTC support."""
        from pandas.tseries.frequencies import to_offset
        import pandas as pd
        import numpy as np
        from ecodata.algorithms.station_grid_fusion import _daily, canonical_daily_bounds, declared_utc_day
        from ecodata.temporal.semantic import normalize_frequency

        token = context.parameters.get("_station_monthly_ratio_resample")
        source = context.sources[0].dataset
        field = source[context.variable]
        methods = {"fusion.station_grid_monthly_ratio": "monthly_ratio",
                   "fusion.station_grid_affine": "affine", "fusion.station_grid_ratio": "ratio"}
        fusion = source.attrs.get("fusion_method")
        if (fusion not in {f"station_grid_prior_{m}" for m in methods.values()}
                and token is not _VERIFIED_STATION_MONTHLY_RATIO_RESAMPLE):
            return None
        if token is not _VERIFIED_STATION_MONTHLY_RATIO_RESAMPLE:
            raise SchemaError("Station monthly precipitation requires actual monthly-ratio lineage, actual station-affine lineage, or actual fixed station-ratio lineage to preserve observation and estimated-day provenance")
        method = methods.get(context.parameters.get("_station_monthly_resample_parent_algorithm"))
        report = context.parameters.get("_station_monthly_resample_parent_report") or {}
        if method in {"affine", "ratio"}:
            replay = report.get("historical_replay") or {}
            if (replay.get("status") != "BOUND" or replay.get("application_labels_used_for_fitting") is not False
                    or report.get("reference_used") is not False or report.get("point_source") != source.attrs.get("point_source_id")
                    or report.get("grid_source") != source.attrs.get("grid_source_id")):
                raise SchemaError("Station affine or fixed-ratio accumulation needs an actual scoped earlier fit and distinct retained measurement/model sources")
        if (not method or fusion != f"station_grid_prior_{method}"
                or report.get("method") != method or type(report.get("filled")) is not int
                or report.get("filled") < 0 or not source.attrs.get("point_source_id")
                or not source.attrs.get("grid_source_id")
                or source.attrs.get("point_source_id") == source.attrs.get("grid_source_id")
                or field.dims != ("time", "lat", "lon") or field.shape[1:] != (1, 1)
                or field.attrs.get("units") != "mm/day" or field.attrs.get("spatial_semantics") != "point"
                or field.attrs.get("physical_variable") != "precipitation_amount"
                or field.attrs.get("temporal_semantics") != "accumulation"):
            raise SchemaError("Station monthly precipitation requires the actual located daily accumulation output")
        if (to_offset(normalize_frequency(context.parameters["target_time_frequency"])) != pd.offsets.MonthBegin(1)
                or context.model_constraints.get("output_unit") != "mm"):
            raise SchemaError("Verified daily station output can only be aggregated to explicitly requested UTC calendar-month precipitation in mm; no subdaily inference")
        ds = canonical_daily_bounds(source)
        declared_utc_day(ds, context.variable)
        _daily(ds, context.variable)
        daily_bounds = ds.time_bounds.values
        if (method in {"affine", "ratio"}
                and (not np.array_equal(daily_bounds[:, 0], daily_bounds[:, 0].astype("datetime64[D]"))
                     or np.any(daily_bounds[:-1, 1] != daily_bounds[1:, 0])
                     or pd.Timestamp(daily_bounds[0, 0]).day != 1 or pd.Timestamp(daily_bounds[-1, 1]).day != 1)):
            raise SchemaError("Station affine or fixed-ratio aggregation needs complete UTC calendar months; no partial day or month")
        amount = ds[context.variable].values
        if not np.isfinite(amount).all() or np.any(amount < 0):
            raise SchemaError("Station monthly precipitation needs every actual daily accumulation, not a missing day or fabricated zero")
        if not ds.attrs.get("station_id") or not ds.attrs.get("crs"):
            raise SchemaError("Station monthly precipitation needs the actual surveyed site and its declared CRS")
        mark = ds[context.variable].attrs.get("recovery_mask")
        mask = ds.get(mark) if mark else None
        if (mask is None or mask.dims != field.dims or mask.dtype.kind not in "biu"
                or not np.isin(mask.values, (0, 1)).all()):
            raise SchemaError("Station monthly precipitation needs the real upstream estimated-day mask")
        ds = ds.copy(deep=False)
        # Each validated interval is exactly 1 UTC day: depth = rate × 1 day.
        ds[context.variable].attrs = dict(ds[context.variable].attrs, units="mm",
            source_role="mixed_observation_and_model_estimate")
        ds.attrs["source_role"] = "mixed_observation_and_model_estimate"
        ds.attrs["ecodata_resource_provenance"] = "mixed_observation_and_model_estimate"
        ds.attrs.pop("ecodata_resource_role", None)
        ds[context.variable].attrs["ecodata_resource_provenance"] = "mixed_observation_and_model_estimate"
        return ds, report["filled"]

    @staticmethod
    def _daily_recovery_month(context):
        import pandas as pd
        from ecodata.temporal.semantic import normalize_frequency
        from .verified_daily_recovery_output import verified_daily_recovery_output
        from .station_grid_fusion import canonical_daily_bounds, declared_utc_day

        previous = context.sources[0].history
        predecessor = previous[-1].method if previous else None
        if normalize_frequency(context.parameters["target_time_frequency"]) != "1MS":
            if predecessor == "reconstruction.daily_month_mean":
                raise SchemaError("Recovered calendar climatology is only verified for complete UTC calendar months, not finer or shifted reporting periods")
            return None
        if predecessor not in {"reconstruction.daily_linear","reconstruction.daily_nearest","reconstruction.daily_ffill",
                               "reconstruction.daily_month_mean"}:
            return None
        if truth := verified_daily_recovery_output(context,predecessor):
            if context.model_constraints.get("output_unit") != "mm":
                raise SchemaError("Recovered daily precipitation requires explicit UTC calendar-month depth in mm")
            source, filled = truth
            source = canonical_daily_bounds(source)
            declared_utc_day(source,context.variable)
            ends = pd.DatetimeIndex([source.time_bounds.values[0,0],source.time_bounds.values[-1,1]])
            if not (ends.is_month_start.all() and (ends == ends.normalize()).all()):
                raise SchemaError("Calendar-month precipitation requires complete original bounded UTC calendar months")
            native = source.copy(deep=False)
            native[context.variable].attrs = dict(native[context.variable].attrs,units="mm",source_role="model_estimate")
            attribution = predecessor.removeprefix("reconstruction.")
            return native,filled,attribution
        return None

    @classmethod
    def _source(cls, context):
        source=context.sources[0]
        if monthly := cls._station_monthly_input(context) or cls._daily_recovery_month(context):
            return EcoDataBundle(monthly[0], source.history)
        field=source.dataset[context.variable]
        meaning=field.attrs.get('temporal_semantics',source.dataset.attrs.get('temporal_semantics'))
        alias='mean' if meaning=='interval_mean' else None
        if meaning=='interval_total' and cls._verified_hourly_history_precipitation(context):
            alias='accumulation'
        if not alias:return source
        ds=source.dataset.copy(deep=False)
        ds[context.variable].attrs=dict(field.attrs,temporal_semantics=alias)
        return EcoDataBundle(ds,source.history)

    @staticmethod
    def _verified_hourly_history_precipitation(context):
        """Canonical station totals keep the original meaning, not a manufactured day."""
        import numpy as np
        from ecodata.algorithms.station_series import _regular_times, _intervals, _same_station, _station_location, _not_protected
        from ecodata.engines.units import normalize_unit
        from ecodata.temporal.semantic import normalize_frequency

        bundle=context.sources[0]
        ds=bundle.dataset
        field=ds[context.variable]
        target=context.parameters.get("verified_station_target")
        role={"model_estimate","forecast","simulation"}
        recent = bundle.history[-1] if bundle.history else None
        if (not target or recent is None
                or recent.method not in {"baseline.temporal_hour_median", "baseline.temporal_calendar_knn"}
                or field.dims!=("time",)
                or field.attrs.get("spatial_semantics")!="point"
                or field.attrs.get("temporal_semantics")!="interval_total"
                or field.attrs.get("physical_variable")!="precipitation_amount"
                or normalize_unit(field.attrs.get("units"))!="mm"
                or ds.attrs.get("source_role") not in role
                or field.attrs.get("source_role",ds.attrs["source_role"]) not in role
                or normalize_frequency(context.parameters["target_time_frequency"])!="1D"):
            return False
        if recent.method == "baseline.temporal_calendar_knn":
            _not_protected(ds, field)
            filled = recent.parameters.get("filled")
            mask = ds.get(field.attrs.get("recovery_mask", ""))
            if (recent.parameters.get("native_units_only") is not True
                    or type(filled) is not int or filled <= 0
                    or mask is None or mask.dims != ("time",) or mask.dtype.kind not in "biu"
                    or not np.isin(mask.values, [0, 1]).all() or int(mask.sum()) < filled):
                raise SchemaError("Daily aggregation needs the live KNN bounded-hour recovery and its true model-only recovery mask")
        _same_station(_station_location(ds,context.variable),target)
        hour=np.timedelta64(1,"h")
        clocks=_regular_times(ds,field,hour)
        _intervals(ds,clocks,hour,required=True)
        return True

    def compatibility(self, context):
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        if not context.parameters.get("target_time_frequency"):
            reasons.append("缺少 target_time_frequency")
        if not context.sources or "time" not in context.sources[0].dataset.coords:
            reasons.append("缺少时间坐标")
        if not reasons:
            from ecodata.temporal.semantic import SemanticTimeConfig, SemanticTimeResampler
            from .eqm_interval_semantics import verified_earlier_eqm_hourly_windows

            try:
                from .station_rf_visible_epochs import before_semantic

                before_semantic(context)
                verified_earlier_eqm_hourly_windows(context)
                SemanticTimeResampler(SemanticTimeConfig(context.parameters['target_time_frequency'],context.variable,context.parameters.get('temporal_interpolation','linear'))).validate_input(self._source(context))
            except (ValueError,KeyError,TypeError,SchemaError,SemanticError) as exc:reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons), result.warnings)

    def run(self, context):
        from dataclasses import replace
        from ecodata.temporal.semantic import SemanticTimeConfig, SemanticTimeResampler
        from .eqm_interval_semantics import verified_earlier_eqm_hourly_windows

        from .station_rf_visible_epochs import before_semantic, semantic_output

        original_rf_extent=before_semantic(context)
        eqm_windows = verified_earlier_eqm_hourly_windows(context)
        normalized = self._source(context)
        transformed = SemanticTimeResampler(SemanticTimeConfig(context.parameters["target_time_frequency"], context.variable,context.parameters.get('temporal_interpolation','linear'))).apply(normalized)
        original=context.sources[0].dataset[context.variable].attrs.get('temporal_semantics')
        if original=='interval_mean':transformed.data.dataset[context.variable].attrs['temporal_semantics']=original
        output = transformed.data.dataset
        self._retain_located_daily_precipitation(context, output)
        from .hourly_disjoint_backup import preserve_hourly_site

        from .residual_semantic_clock import finish as finish_residual_clock

        output=preserve_hourly_site(context,output)
        output,residual_clock=finish_residual_clock(context,output)
        transformed=replace(transformed,data=replace(transformed.data,dataset=output))
        evidence = semantic_output(context,output,original_rf_extent) if original_rf_extent is not None else {}
        evidence.update(residual_clock)
        if monthly := self._station_monthly_input(context):
            import numpy as np
            import pandas as pd
            from ecodata.algorithms.open_source_time import _carry_station_rate_days

            source, filled = monthly
            edges = output.time_bounds.values
            starts, ends = pd.DatetimeIndex(edges[:, 0]), pd.DatetimeIndex(edges[:, 1])
            daily_dates = source.time_bounds.values[:, 0]
            mask = source[context.variable].attrs["recovery_mask"]
            original_count = int(np.count_nonzero(source[mask].values))
            if original_count != filled:
                raise SchemaError("Station monthly precipitation estimated-day count must match actual upstream recovery")
            # Source may include edge days that lie outside the checked full target
            # months. Report only days contributing to the emitted intervals.
            selection = (daily_dates >= edges[0, 0]) & (daily_dates < edges[-1, 1])
            source = source.isel(time=selection)
            coverage = (edges[:, 1] - edges[:, 0]) / np.timedelta64(1, "D")
            count = int(np.count_nonzero(source[mask].values))
            tags = _carry_station_rate_days(source, output, context.variable,
                                            (starts, ends, coverage), count)
            output[context.variable].attrs.pop("recovery_mask", None)
            output[context.variable].attrs.update(
                physical_definition="Total precipitation depth over a complete UTC calendar month",
                cell_methods="time: sum", monthly_estimated_day_count="station_grid_estimated_day_count",
                source_role="mixed_observation_and_model_estimate")
            evidence = {"daily_kernel_integrated_days": coverage.astype(int).tolist(),
                        "daily_station_contributions": tags}
        # Temporal overlap changes the CF time windows, not the real native
        # spatial geometry that every period uses.
        from .semantic_raster_footprint import copy_bounds

        footprint, retained = copy_bounds(context.sources[0].dataset, output, context.variable)
        if retained:
            transformed = replace(transformed, data=replace(transformed.data, dataset=footprint))
            evidence["unchanged_verified_native_cell_bounds"] = True
            from .semantic_native_spatial_gap import proof as prove_native_spatial_gaps

            if windows := prove_native_spatial_gaps(context,footprint):
                evidence["verified_original_native_hourly_aggregate_gaps"] = windows
        if recovered := self._daily_recovery_month(context):
            import numpy as np
            import pandas as pd
            from .open_source_time import _carry_station_rate_days

            source, filled, attribution = recovered
            bounds = output.time_bounds.values
            coverage = (bounds[:,1]-bounds[:,0])/np.timedelta64(1,"D")
            if int(np.sum(coverage)) != source.sizes["time"]:
                raise SchemaError("Calendar-month precipitation overlaps unsupported or missing UTC days")
            flags = _carry_station_rate_days(source,output,context.variable,
                    (pd.DatetimeIndex(bounds[:,0]),pd.DatetimeIndex(bounds[:,1]),coverage),
                    filled,prefix=attribution)
            output[context.variable].attrs.pop("recovery_mask",None)
            output[context.variable].attrs.update(physical_definition="Modeled precipitation depth over a complete UTC calendar month",
                monthly_estimated_day_count=attribution+"_estimated_day_count",cell_methods="time: sum",
                source_role="model_estimate")
            evidence = {"daily_station_contributions":flags,"verified_daily_amounts_in_month":coverage.astype(int).tolist()}
        from .station_rf_selected_model import attest_semantic

        if native_receipt:=attest_semantic(context,transformed.data.dataset):
            evidence.update(native_receipt)
            last=transformed.data.history[-1]
            updated=replace(last,parameters={**last.parameters,**native_receipt,
                                             "station_rf_verified_semantic_operator":self.spec.id})
            transformed=replace(transformed,data=replace(transformed.data,history=(*transformed.data.history[:-1],updated)))
        target_semantics = normalized.dataset[context.variable].attrs.get("temporal_semantics")
        alias = f"{original} -> {target_semantics}" if original and original != target_semantics else None
        return AlgorithmResult(transformed.data, self.spec.id, {"status": "PASS", "backend": self.spec.backend,
            "semantic_alias": alias, **eqm_windows, **evidence})

    @staticmethod
    def _retain_located_daily_precipitation(context, output):
        """Preserve actual single-site support and recovered contributions, never invent a clock."""
        import numpy as np
        from ecodata.algorithms.station_series import _regular_times, _intervals, _same_station, _station_location
        from ecodata.engines.units import normalize_unit

        target = context.parameters.get("verified_station_target")
        source = context.sources[0].dataset
        field = source[context.variable]
        role = {"model_estimate", "forecast", "simulation"}
        final = output[context.variable]
        if (not target or field.dims != ("time",) or final.dims != ("time",)
                or source.attrs.get("source_role") not in role
                or field.attrs.get("source_role", source.attrs["source_role"]) not in role
                or field.attrs.get("physical_variable") != "precipitation_amount"
                or field.attrs.get("spatial_semantics") != "point"
                or not (field.attrs.get("temporal_semantics") == "accumulation"
                        or TemporalSemanticPlugin._verified_hourly_history_precipitation(context))
                or normalize_unit(field.attrs.get("units")) != "mm"
                or not all(axis in field.coords and field[axis].ndim == 0 for axis in ("lat", "lon"))
                or "time_bounds" not in output or output.sizes["time"] < 2):
            return
        day = np.timedelta64(1, "D")
        bounds = output.time_bounds.values
        if (not np.all(bounds[:,1] - bounds[:,0] == day)
                or not np.array_equal(bounds[:,0], bounds[:,0].astype("datetime64[D]"))):
            return
        hour = np.timedelta64(1, "h")
        interval_steps = 24
        step = hour
        source_bounds = source.get(source.time.attrs.get("bounds", "time_bounds"))
        if (field.attrs.get("temporal_semantics") == "accumulation"
                and source_bounds is not None and source_bounds.shape == (field.sizes["time"], 2)
                and source_bounds.dtype.kind == "M"
                and np.all(source_bounds.values[:, 1] - source_bounds.values[:, 0] == np.timedelta64(12, "h"))):
            # Native half-day depth is accepted only from actual CF widths
            # and two matching bounded UTC intervals, not just 12-hour labels.
            step, interval_steps = np.timedelta64(12, "h"), 2
        clocks = _regular_times(source, field, step)
        _, earlier, _ = _intervals(source, clocks, step, required=True)
        locs = np.searchsorted(earlier.values[:,0], bounds)
        if (not np.all(locs[:,1]-locs[:,0] == interval_steps)
                or not np.array_equal(earlier.values[locs[:,0],0], bounds[:,0])
                or not np.array_equal(earlier.values[locs[:,1]-1,1], bounds[:,1])):
            raise ValueError("Daily amount must contain exactly 24 true UTC hours or two true bounded 12-hour UTC intervals")
        _same_station(_station_location(source, context.variable), target)
        output.coords.update(dict(lat=field.lat, lon=field.lon))
        final.attrs["physical_definition"] = "UTC daily accumulated precipitation depth"
        name = field.attrs.get("recovery_mask")
        if name:
            mask = source.get(name)
            if (mask is None or mask.dims != ("time",) or mask.dtype.kind not in "biu"
                    or not np.isin(mask.values, [0, 1]).all()):
                raise ValueError("Subdaily recovery mask must describe the actual bounded source samples")
            cum = np.r_[0, np.cumsum(mask.values, dtype=np.int64)]
            recovered = (cum[locs[:,1]] > cum[locs[:,0]]) & np.isfinite(final.values)
            output[name] = ("time", recovered.astype("uint8"))


class NeuralReconstructionPlugin:
    def __init__(self, backend: str):
        self.backend = backend
        modules = ("torch", "neuralop") if backend == "fno" else ("torch", "neuralop", "focal_frequency_loss")
        installed = all(find_spec(module) is not None for module in modules)
        self.spec = AlgorithmSpec(
            id=f"neural.{backend}", name=backend.replace("_", " ").upper(), version="existing",
            category="learned_reconstruction", status="available" if installed else "dependency_missing",
            input_kinds=("time_grid", "station_table"), semantic_types=("continuous",),
            requires_training=True, requires_observations=True, physical_constraints=("coarse_consistency", "variable_policy"),
            compute="high", license="MIT dependencies / project wrapper", backend="neuraloperator + PyTorch",
            input_contract=dict(source_arity=1),
            source_url="https://github.com/neuraloperator/neuraloperator",
        )

    def compatibility(self, context):
        result = _basic_compatibility(self.spec, context)
        reasons = list(result.reasons)
        if context.sources:
            field = context.sources[0].dataset.get(context.variable)
            if field is None or field.dtype.kind not in "biuf" or set(field.dims) != {"time", "lat", "lon"} or any(
                    field.sizes[axis] < 2 for axis in ("lat", "lon")):
                reasons.append("神经重构需要带时间轴且经纬度各至少两个格点的背景网格")
        if context.validation_role not in {"validation", "independent_validation"}:
            reasons.append("神经重构需要明确验证集，最终测试集不能用于选型")
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context):
        from ecodata.fusion.neural_reconstruction import NeuralReconstructionConfig, run_neural_reconstruction
        allowed = {item.name for item in fields(NeuralReconstructionConfig)} - {"backend"}
        options = {key: value for key, value in context.parameters.items() if key in allowed}
        source = context.sources[0].dataset
        bounds = source.time.attrs.get("bounds", "time_bounds")
        fields_to_run = [context.variable, *([bounds] if bounds in source and bounds != context.variable else [])]
        result = run_neural_reconstruction(source[fields_to_run], context.observations, auxiliaries=context.auxiliaries,
                                           config=NeuralReconstructionConfig(backend=self.backend, **options))
        return AlgorithmResult(EcoDataBundle(result.field), self.spec.id, result.report, result.report.get("metrics", {}))


def builtin_plugins():
    from ecodata.algorithms.open_source_spatial import spatial_plugins
    from ecodata.algorithms.open_source_stations import station_plugins
    from ecodata.algorithms.open_source_bias import bias_plugins
    from ecodata.algorithms.galileo import GalileoFeaturePlugin
    from ecodata.algorithms.quality_aware import QualityAwareFusionPlugin
    from ecodata.algorithms.cross_scale import SemanticCrossScaleStackPlugin

    plugins = [
        RegridPlugin("nearest", ("continuous", "categorical", "integer_count")),
        RegridPlugin("bilinear", ("continuous",)),
        RegridPlugin("conservative", ("continuous", "integer_count", "cell_total", "flux", "accumulation")),
        IDWPlugin(), ResidualFusionPlugin(), WeightedFusionPlugin(), QPPlugin(), TemporalSemanticPlugin(),
        NeuralReconstructionPlugin("fno"), NeuralReconstructionPlugin("multiscale_uno"), NeuralReconstructionPlugin("observation_guided_uno"),
        GalileoFeaturePlugin(),
        QualityAwareFusionPlugin(),
        SemanticCrossScaleStackPlugin(),
    ]
    candidates = (
        AlgorithmSpec("super_resolution.zssr", "ZSSR", "official CVPR 2018", "single_source_self_supervised", "research_only", ("image",), ("continuous",), requires_training=True, compute="high", license="WIS/Yeda Academic Non-Commercial", backend="official standalone code", source_url="https://github.com/assafshocher/ZSSR", notes="Commercial use is not granted; official input path is PNG/image oriented and environmental NetCDF semantics are not integrated."),
        AlgorithmSpec("super_resolution.thera", "Thera", "TMLR 2025", "continuous_scale_representation", "gpu_required", ("image",), ("continuous",), requires_training=False, requires_weights=True, compute="gpu", license="Apache-2.0", backend="JAX official code", source_url="https://github.com/prs-eth/thera", notes="GPU_REQUIRED: official environment is Linux, Python 3.10 and NVIDIA GPU; no weights downloaded or inference performed.", capabilities=("arbitrary_scale_image_reconstruction",), input_contract={"training_domain": "natural RGB images", "supported_input": "image", "hardware": "NVIDIA GPU", "environmental_field_validated": False}),
        AlgorithmSpec("super_resolution.liif", "LIIF", "CVPR 2021", "implicit_representation", "research_only", ("image",), ("continuous",), requires_training=True, requires_weights=True, compute="gpu", license="BSD-3-Clause", backend="official PyTorch 1.6 code", source_url="https://github.com/yinboc/liif", notes="DIV2K image checkpoints are not valid environmental-field priors."),
        AlgorithmSpec("super_resolution.diin", "DIIN", "IJCAI 2025", "implicit_representation", "research_only", ("image",), ("continuous",), requires_training=True, requires_weights=True, compute="gpu", license="unverified", backend="official research repository", source_url="https://github.com/Song-1205/DIIN", notes="License and environmental compatibility require verification before redistribution or execution."),
        AlgorithmSpec("spatial.cubic", "Cubic interpolation", "planned", "single_source_scale", "research_only", ("rectilinear_grid",), ("continuous",), compute="low", license="not selected", notes="No verified project backend yet; bilinear is the current safe fallback."),
        AlgorithmSpec("downscale.topopyscale", "TopoPyScale", "8668a5bf6adb", "weather_downscaling", "blocked", ("climate_grid", "DEM"), ("continuous",), requires_auxiliary=True, license="MIT", backend="official TopoPyScale workflow", source_url="https://github.com/ArcticSnow/TopoPyScale", capabilities=("topography_assisted_climate_downscaling",), preconditions=("Python>=3.13 for checked revision", "pressure-level climate", "DEM", "time/CRS alignment"), notes="Catalogue entry only; no executable adapter. The checked revision requires Python >=3.13, pressure-level climate input and a DEM."),
        AlgorithmSpec("downscale.granite_wxc", "Granite / Prithvi WxC", "a6c4f3165660", "weather_downscaling", "checkpoint_missing", ("MERRA2_task_tensor", "ECCC_task_tensor"), ("continuous",), requires_weights=True, compute="gpu", license="Apache-2.0 / Prithvi MIT", backend="official Granite WxC", source_url="https://github.com/IBM/granite-wxc", capabilities=("weather_downscaling",), preconditions=("task-specific weights", "normalization statistics", "official variable/channel schema"), notes="RESOURCE_BLOCKED: no task checkpoint loaded; no MERRA2-temperature official inference executed; not generic environmental SR."),
        AlgorithmSpec("super_resolution.sentinel5p", "Sentinel-5P Super-Resolution", "98ee2c8c357d", "sensor_specific_reconstruction", "license_unverified", ("TROPOMI_hyperspectral",), ("continuous",), requires_weights=True, compute="gpu", license="no explicit license found", backend="official supervised/self-supervised code", source_url="https://github.com/hyamomar/Sentinel-5P-Super-Resolution", capabilities=("sentinel5p_hyperspectral_super_resolution",), preconditions=("TROPOMI sensor data", "authorized code use", "compatible checkpoint"), notes="BLOCKED: checked tree contains no explicit license; no installation/inference."),
        AlgorithmSpec("fusion.primer", "PRIMER", "07166483591c", "precipitation_fusion", "license_unverified", ("precipitation_grid", "gauge"), ("continuous", "accumulation"), requires_weights=True, requires_observations=True, compute="gpu", license="no explicit license found", backend="official coordinate diffusion", source_url="https://github.com/sunmoumou1/PRIMER", capabilities=("multi_source_precipitation_fusion",), preconditions=("precipitation-specific checkpoint", "CUDA-compatible environment", "authorized code use"), notes="RESOURCE_BLOCKED / LICENSE_UNVERIFIED: authors report 2xA100 training environment, not a proven inference minimum; no checkpoint run."),
        AlgorithmSpec("fusion.precipitation_fusion", "PrecipitationFusion PDFN", "60bc16dac9e7", "precipitation_fusion", "checkpoint_missing", ("precipitation_grid", "gauge"), ("continuous", "accumulation"), requires_weights=True, compute="high", license="MIT", backend="official PDFN code", source_url="https://github.com/kgavahi/PrecipitationFusion", capabilities=("multi_source_precipitation_fusion",), preconditions=("trained PDFN weights", "matching time/space source products"), notes="BLOCKED: checked tree has no pretrained weight file or directly runnable inference sample; training not attempted."),
    )
    plugins.extend(CatalogOnlyPlugin(item) for item in candidates)
    plugins.extend(spatial_plugins())
    plugins.extend(station_plugins())
    plugins.extend(bias_plugins())
    from ecodata.algorithms.open_source_time import XclimStatisticsPlugin
    from ecodata.algorithms.fords import ForDsPressurePlugin
    plugins.extend((XclimStatisticsPlugin(), ForDsPressurePlugin()))
    from ecodata.algorithms.expansion_v2 import candidate_specs
    plugins.extend(CatalogOnlyPlugin(spec) for spec in candidate_specs())
    from ecodata.algorithms.dual_times_field import DualTimesFieldPlugin
    plugins.append(DualTimesFieldPlugin())
    from ecodata.algorithms.climatelearn import ClimateLearnTemperaturePlugin
    from ecodata.algorithms.fords_temperature import ForDsTemperaturePlugin
    plugins.extend((ClimateLearnTemperaturePlugin(), ForDsTemperaturePlugin()))
    from ecodata.algorithms.expansion_v5 import v5_plugins
    plugins.extend(v5_plugins())
    from ecodata.algorithms.soil_spline import SoilSplinePlugin
    plugins.append(SoilSplinePlugin())
    from ecodata.algorithms.gp_residual import GPResidualPlugin
    plugins.append(GPResidualPlugin())
    from ecodata.algorithms.station_calibration import StationAffineCalibrationPlugin
    plugins.append(StationAffineCalibrationPlugin())
    from ecodata.algorithms.station_feature_prediction import StationFeatureForest
    plugins.extend(StationFeatureForest(group) for group in ("background", "weather", "joint"))
    from ecodata.algorithms.raster_gap_prediction import plugins as raster_gap_plugins
    plugins.extend(raster_gap_plugins())
    from ecodata.algorithms.raster_complements import plugins as raster_complement_plugins
    plugins.extend(raster_complement_plugins())
    from ecodata.algorithms.advanced_complements import plugins as advanced_complement_plugins
    plugins.extend(advanced_complement_plugins())
    from ecodata.algorithms.composable_plugins import composable_core_plugins
    plugins.extend(composable_core_plugins())
    return tuple(plugins)

