from __future__ import annotations

from dataclasses import replace
import re
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord


def fit_affine_source(prediction: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Shared existing source-calibration component; callers enforce fit isolation."""
    valid = np.isfinite(prediction) & np.isfinite(reference)
    if valid.sum() < 3:
        raise SchemaError("至少需要3条有效训练配对拟合偏差校正")
    design = np.column_stack([prediction[valid], np.ones(valid.sum())])
    if np.linalg.matrix_rank(design) != 2:
        raise SchemaError("偏差校正训练背景无变化，无法识别斜率")
    slope, intercept = np.linalg.lstsq(design, reference[valid], rcond=None)[0]
    return float(slope), float(intercept)


def fit_affine_frames(prediction, reference):
    """Vectorized OLS over time x retained station pairs; unidentified dates use identity.

    Returns the number of such dates so the caller must expose that fallback.
    This is the same affine model as fit_affine_source, not a learned preference.
    """
    valid=np.isfinite(prediction)&np.isfinite(reference);count=valid.sum(axis=1,keepdims=True)
    xm=np.divide(np.where(valid,prediction,0).sum(axis=1,keepdims=True),count,out=np.zeros_like(count,dtype=float),where=count>0)
    ym=np.divide(np.where(valid,reference,0).sum(axis=1,keepdims=True),count,out=np.zeros_like(count,dtype=float),where=count>0)
    xx=np.where(valid,prediction-xm,0);yy=np.where(valid,reference-ym,0);den=(xx*xx).sum(axis=1,keepdims=True)
    okay=(count>=3)&(den>np.finfo(float).eps)
    slope=np.divide((xx*yy).sum(axis=1,keepdims=True),den,out=np.ones_like(den),where=okay)
    intercept=np.where(okay,ym-slope*xm,0.)
    return slope,intercept,int((~okay).sum())


def fit_ratio_frames(prediction, reference):
    """Existing spatial ratio of sums, with explicit identifiable-date mask."""
    valid=np.isfinite(prediction)&np.isfinite(reference)
    denominator=np.where(valid,prediction,0).sum(axis=1,keepdims=True)
    numerator=np.where(valid,reference,0).sum(axis=1,keepdims=True)
    okay=(valid.sum(axis=1,keepdims=True)>=2)&(denominator>0)
    return np.divide(numerator,denominator,out=np.ones_like(numerator),where=okay),okay


_UTC_LABELS = {"utc", "etc/utc", "z", "+00:00"}


def _quality_epoch(value, bases):
    """Accept a dated instant with explicit UTC or an actual numeric UTC offset."""
    from datetime import datetime

    if isinstance(value, str):
        # Reporting dates alone do not identify an instant.
        if not any(separator in value for separator in ("T", " ")) or ":" not in value:
            return None
    elif not isinstance(value, (np.datetime64, datetime)):
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(stamp):
        return None
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC")
    labels = {str(basis).strip().casefold() for basis in bases if basis}
    return stamp.tz_localize("UTC") if labels and labels <= _UTC_LABELS else None


# Conservative known identities only. Free-form/custom descriptors and old
# fields without a declaration do not become a guessed quantity. This check
# is not a converter and does not establish matching footprints or levels.
_QA_KNOWN_QUANTITIES={
    "PM2.5": {"pm25","pm2p5","pm25massconcentration","pm2p5massconcentration",
               "surfacemassconcentrationpm25","massconcentrationofpm25ambientaerosolinair",
               "massconcentrationofpm2p5ambientaerosolinair","massconcentrationofpm2p5ambientaerosolparticlesinair",
               "massconcentrationofpm25ambientaerosolparticlesinair"},
    "PM10": {"pm10","pm10massconcentration","massconcentrationofpm10ambientaerosolinair",
               "massconcentrationofpm10ambientaerosolparticlesinair"},
    "air_temperature": {"airtemperature"},
}


def _declared_qa_quantity(value):
    if isinstance(value,str):
        normalized=re.sub(r"[^a-z0-9]+","",value.strip().casefold())
        return next((name for name,aliases in _QA_KNOWN_QUANTITIES.items() if normalized in aliases),None)
    return None


def _quality_observation_metadata(context, observations, fields):
    """Reject declared conflicts without changing the historical recipe with no metadata."""
    from pyproj import CRS

    reasons = []
    strict = context.parameters.get("require_verified_quality_observations") is True
    rows = observations[observations.split.isin({"train", "validation", "test"})]
    if strict:
        # Equal units do not make different particulate fractions interchangeable.
        # Compare only recognized, explicit declarations, never column names.
        keys = ("physical_variable", "standard_name")
        confirmed = {name for _, field in fields for key in keys
                     if (name := _declared_qa_quantity(field.attrs.get(key)))}
        observed = set()
        for key in (*keys, "variable"):
            if name := _declared_qa_quantity(observations.attrs.get(key)):
                observed.add(name)
            if key in rows:
                observed.update(_declared_qa_quantity(value) for value in rows[key].dropna().unique())
        observed.discard(None)
        if len(confirmed)>1:
            reasons.append("Known QA model physical quantities conflict: " + ", ".join(sorted(confirmed)))
        elif len(confirmed | observed) > 1:
            reasons.append("Known QA observation physical quantities conflict: " + ", ".join(sorted(confirmed | observed)))
        protected = {"test", "final_test", "holdout", "heldout", "formal", "validation",
                     "validation_reference", "independent_validation", "acceptance", "evaluation"}
        labels = ("partition", "role", "source_role", "data_split")
        if (not observations.split.isin({"train", "validation"}).all()
                or any(str(observations.attrs.get(key, "")).strip().casefold() in protected for key in (*labels, "split"))
                or any(observations[key].astype(str).str.strip().str.casefold().isin(protected).any()
                       for key in labels if key in observations)
                or str(observations.attrs.get("protected", "")).casefold() in {"true", "1"}
                or observations.attrs.get("quality_validation_scope") != "development_only"):
            reasons.append("Verified quality fusion requires development-only fit/weight observations, not protected scoring data")

    units = {str(value).strip() for value in rows["unit"].dropna() if str(value).strip()} if "unit" in rows else set()
    units.update(str(observations.attrs[key]).strip() for key in ("unit", "units") if observations.attrs.get(key))
    field_units = {str(field.attrs["units"]).strip() for _, field in fields if field.attrs.get("units")}
    if units and field_units and units != field_units:
        from ecodata.engines.units import UnitEngine

        if any(a != b and not UnitEngine().equivalent(a, b) for a in units for b in field_units):
            reasons.append("QA observation units conflict with the actual field units")
    if strict and (not units or ("unit" in rows and
                    (rows.unit.isna().any() or rows.unit.astype(str).str.strip().eq("").any()))):
        reasons.append("QA observation units are not verified")

    obs_crs = {value for value in (context.parameters.get("observation_crs"), observations.attrs.get("crs")) if value}
    if "crs" in rows:
        obs_crs.update(str(value).strip() for value in rows.crs.dropna() if str(value).strip())
    field_crs = {str(ds.attrs["crs"]) for ds, _ in fields if ds.attrs.get("crs")}
    if obs_crs and field_crs:
        from pyproj.exceptions import CRSError

        try:
            if len({CRS.from_user_input(value) for value in obs_crs | field_crs}) != 1:
                reasons.append("QA observation CRS conflicts with the actual field CRS")
        except (CRSError, TypeError, ValueError):
            reasons.append("QA observation or field CRS is invalid")
    elif strict:
        reasons.append("QA observation CRS is not verified")

    confirmed_fields = []
    for ds, field in fields:
        clock = field.coords.get("time")
        if clock is not None and clock.ndim == 0:
            confirmed_fields.append(_quality_epoch(clock.values[()], (
                clock.attrs.get("time_basis"), clock.attrs.get("timezone"),
                field.attrs.get("time_basis"), ds.attrs.get("time_basis"), ds.attrs.get("timezone"))))
        else:
            confirmed_fields.append(None)
    obs_clocks = [_quality_epoch(value, (observations.attrs.get("time_basis"), observations.attrs.get("timezone"),
                    context.parameters.get("observation_time_basis"))) for value in rows["time"].unique()] if "time" in rows else []
    field_epochs = set(confirmed_fields) - {None}
    observation_epochs = set(obs_clocks) - {None}
    if len(field_epochs) > 1 or (field_epochs and observation_epochs - field_epochs):
        reasons.append("QA observation timestamp conflicts with the actual field epoch")
    if strict and (len(field_epochs) != 1 or None in confirmed_fields or not obs_clocks or None in obs_clocks):
        reasons.append("QA observation and actual field need one verified common UTC timestamp")
    return reasons


def _quality_uncertainty_recipe(context, train, validation, fields):
    """Fingerprint the executed estimator, not the realized residual spread."""
    from hashlib import sha256
    import json

    from .quality_scoped_residual import scoped_residual_event

    if any(scoped_residual_event(s) for s in context.sources):
        # The actual A measured cohort is sealed by hashes, rather than
        # exported as raw source IDs available for later covariance checks.
        # A QA source-spread product is not independently calibrated sigma.
        return {}
    source_id = [bundle.dataset.attrs.get("source_id") for bundle in context.sources]
    measured = context.observations.attrs
    measured_id = measured.get("source_id")
    if (context.parameters.get("require_verified_quality_observations") is not True
            or measured.get("source_role") not in {"measured","observation","station_observations"}
            or any(not isinstance(x,str) or not x.strip() for x in (*source_id,measured_id))
            or len(set(source_id)) != len(source_id) or measured_id in source_id):
        return {}
    quantities = {field.attrs.get("physical_variable") for field in fields}
    sites = []
    for rows in (train,validation):
        if (not {"station_id","variable"} <= set(rows)
                or len(quantities) != 1 or None in quantities or set(rows.variable) != quantities
                or rows.station_id.isna().any() or rows.station_id.astype(str).str.strip().eq("").any()):
            return {}
        records = {(str(i).strip().casefold(), float(y), float(x))
                   for i,y,x in zip(rows.station_id,rows.latitude,rows.longitude)}
        if len(records) != len(rows):
            return {}
        sites.append(sorted(records))
    if ({i for i,_,_ in sites[0]} & {i for i,_,_ in sites[1]}
            or {(y,x) for _,y,x in sites[0]} & {(y,x) for _,y,x in sites[1]}):
        return {}
    recipe = dict(version="verified-quality-total-error-v1", model_ids=source_id, measured_id=measured_id,
        reference_quantity=next(iter(quantities)), train_and_weight_sites=sites,
        rmse_floor=float(context.parameters.get("rmse_floor",1e-6)),
        input_geometry=[dict(crs=b.dataset.attrs["crs"], unit=f.attrs["units"],
                 lat=f.lat.values.tolist(),lon=f.lon.values.tolist(),
                 support=f.attrs.get("spatial_semantics"),temporal=f.attrs.get("temporal_semantics"),
                 physical_definition=f.attrs.get("physical_definition"))
               for b,f in zip(context.sources,fields)])
    from .quality_declared_primary import PRIMARY, RECEIPT
    contributors=[]
    weighted_parents=[]
    for bundle, identity in zip(context.sources,source_id):
        parent=next((r for r in reversed(bundle.history) if r.method==PRIMARY),None)
        origins=parent.parameters.get(RECEIPT,()) if parent else ()
        contributors.extend(origins or (identity,))
        if origins:
            weighted_parents.append(dict(model_id=identity,contributors=origins,
                                         weights=parent.parameters["weights"]))
    if weighted_parents:
        recipe["actually_declared_parent_weights"]=weighted_parents
    return dict(uncertainty_recipe_fingerprint=sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
                uncertainty_contributors=[*contributors,measured_id])


def _quality_repair_snapshot(context):
    """Take the already-existing date from one actual interior-repaired native model plane."""
    from dataclasses import replace
    from .open_source_stations import _is_utc_basis
    from .pressure_plane import _pressure_axes

    if context.parameters.get("require_verified_quality_observations") is not True:
        return context
    adjusted=[]
    for bundle in context.sources:
        event = bundle.history[-1] if bundle.history else None
        ds=bundle.dataset;field=ds.get(context.variable)
        methods={"reconstruction.grid_gap_nearest":"nearest", "reconstruction.grid_gap_linear":"linear",
                 "reconstruction.grid_gap_cubic":"cubic"}
        if (not event or event.method not in methods or field is None
                or field.dims!=("time","lat","lon") or ds.sizes["time"]!=1):
            adjusted.append(bundle)
            continue
        stamp=field.time
        method=methods[event.method]
        proof=event.parameters.get(f"verified_single_utc_{method}_interior")
        if (not proof or proof.get("epoch")!=str(stamp.values[0]) or not proof.get("reconstructed")
                or field.attrs.get("spatial_semantics")!="grid_estimate"
                or not _is_utc_basis(*(meta.get(key) for meta in (ds.attrs,field.attrs,stamp.attrs)
                                       for key in ("time_basis","timezone")))
                or field.attrs.get("temporal_semantics") not in {"instantaneous","instant","point_in_time"}
                or {"time_bounds","time_bnds"} & set(ds.variables)
                or stamp.attrs.get("bounds") or stamp.encoding.get("bounds")
                or (method != "nearest" and event.parameters.get("boundary_nearest_cells") != 0)
                or "z" in field.coords or _pressure_axes(field)):
            raise SchemaError("QA requires an actual interior repaired instantaneous UTC model snapshot, not an interval, layer or extrapolated repair")
        adjusted.append(replace(bundle,dataset=ds.isel(time=0)))
    if all(l is r for l,r in zip(adjusted,context.sources)):
        return context
    obs=context.observations
    source_ids=[b.dataset.attrs.get("source_id") for b in adjusted]
    observed=obs.attrs.get("source_id") if isinstance(obs,pd.DataFrame) else None
    if (any(not isinstance(v,str) or not v.strip() for v in (*source_ids,observed))
            or len({v.strip().casefold() for v in (*source_ids,observed)}) != len(source_ids)+1
            or obs.attrs.get("source_role") not in {"measured","observation","observations","station_observations"}):
        raise SchemaError("QA repaired snapshot requires distinct model IDs and separate measured observations")
    return replace(context,sources=tuple(adjusted))


def _quality_weighted_lineage(context):
    """A verified QA peer cannot recycle an actual inverse-variance contributor."""
    if context.parameters.get("require_verified_quality_observations") is not True:
        return
    weighted = "fusion.uncertainty_weighted"
    events=[next((r for r in reversed(s.history) if r.method==weighted),None) for s in context.sources]
    if not any(events):
        return
    seen=set()
    observations=context.observations
    observed=observations.attrs.get("source_id") if isinstance(observations,pd.DataFrame) else None
    if not isinstance(observed,str) or not observed.strip():
        raise SchemaError("QA after inverse variance needs a distinct identified measured source")
    seen.add(observed.strip().casefold())
    for bundle,event in zip(context.sources,events):
        source=bundle.dataset.attrs.get("source_id")
        if event is not None:
            identities=event.parameters.get("direct_weighted_source_identities")
            if not identities or len(identities)<2 or source not in identities:
                raise SchemaError("QA after inverse variance needs the actual weighted contributor identities")
        else:
            identities=[source]
        if any(not isinstance(v,str) or not v.strip() for v in identities):
            raise SchemaError("QA after inverse variance needs verified identities for every numerical contributor")
        canonical={v.strip().casefold() for v in identities}
        if len(canonical)!=len(identities) or seen & canonical:
            raise SchemaError("QA model peers and measured cohort cannot reuse an actual inverse-variance contributor")
        seen.update(canonical)


def _quality_actual_fallback_lineage(context):
    """Independent QA branches cannot recycle a source which really filled another model."""
    if context.parameters.get("require_verified_quality_observations") is not True:
        return
    active = [[event for event in bundle.history
               if event.method == "fusion.series_missing_fallback" and event.parameters.get("filled", 0)]
              for bundle in context.sources]
    if not any(active):
        return
    obs = context.observations
    observed = obs.attrs.get("source_id") if isinstance(obs,pd.DataFrame) else None
    if (not isinstance(observed,str) or not observed.strip()
            or obs.attrs.get("source_role") not in {"measured","observation","observations","station_observations"}):
        raise SchemaError("QA after active fallback needs a distinct identified real measured cohort")
    seen = {observed.strip().casefold()}
    for source, events in zip(context.sources,active):
        identities = [source.dataset.attrs.get("source_id")]
        identities.extend(e.parameters.get("contributing_fallback_source_id") for e in events)
        if any(not isinstance(value,str) or not value.strip() for value in identities):
            raise SchemaError("QA after active fallback needs actual model and used fallback source identities")
        own = {value.strip().casefold() for value in identities}
        if own & seen:
            raise SchemaError("QA model peers and measured cohort cannot reuse an actual numerical fallback contributor")
        seen.update(own)


def _quality_detail_exact_instant(context):
    """Verified selected Detail can be one predictor, never a measured station."""
    from hashlib import sha256
    from .native_nearest_edk import _identity, _protected
    from .raster_reconstruction_task import _utc_declared
    from .pressure_plane import _pressure_axes

    active=[(i,b) for i,b in enumerate(context.sources) if len(b.history)>=2
            and b.history[-2].method=="fusion.spatiotemporal_detail" and b.history[-1].method=="bridge.select_time"]
    if not active or context.parameters.get("require_verified_quality_observations") is not True:
        return context,None
    msg="Quality fusion after Detail needs one verified native instantaneous UTC frame and independent original peer and development stations"
    if len(active)!=1 or len(context.sources)!=2:
        raise SchemaError(msg)
    i,sel=active[0]
    ds=sel.dataset
    f=ds.get(context.variable)
    parent=sel.history[-2].parameters
    signatures=parent.get("native_detail_sources_for_selected_quality")
    if (not isinstance(signatures,(tuple,list)) or len(signatures)!=4 or len(set(signatures))!=4
            or not all(isinstance(v,str) and len(v)==64 for v in signatures)
            or ds.attrs.get("data_role")!="spatiotemporal_reconstruction"
            or parent.get("coarse_constraint")!="exact declared cell-mean operator" or parent.get("reference_used") is not False
            or sel.history[-1].parameters.get("selected_steps")!=1 or sel.history[-1].parameters.get("interpolated") is not False
            or f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1 or f.size>131072):
        raise SchemaError(msg)
    other=context.sources[1-i]
    raw=context.observations
    ids=[_identity(other.dataset),_identity(raw)] if isinstance(raw,pd.DataFrame) else []
    if (other.history or len(ids)!=2 or not all(ids) or ids[0]==ids[1]
            or any(sha256(k.encode()).hexdigest() in signatures for k in ids)
            or other.dataset.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or raw.attrs.get("source_role") not in {"measured","observations","station_observations"}
            or not {"station_id","latitude","longitude","split","qc_flag","unit","variable","time"}<=set(raw)
            or raw.station_id.isna().any() or not raw.station_id.astype(str).str.strip().str.casefold().is_unique
            or raw.duplicated(["latitude","longitude"]).any() or not raw.qc_flag.eq("VALID").all()
            or not raw.variable.eq(f.attrs.get("physical_variable")).all() or not raw.unit.eq(f.attrs.get("units")).all()
            or {"z","pressure","elevation_unit","pressure_unit"}&set(raw)):
        raise SchemaError(msg)
    adjusted=list(context.sources)
    normalized=ds.isel(time=0,drop=False)
    adjusted[i]=replace(sel,dataset=normalized)
    actual=normalized.time.values
    for b in adjusted:
        x=b.dataset
        g=x.get(context.variable)
        if (g is None or g.dims!=("lat","lon") or g.size>131072 or "time" not in g.coords
                or g.time.dims or g.time.dtype.kind!="M" or np.isnat(g.time.values) or g.time.values!=actual
                or not _utc_declared(x,g) or g.attrs.get("temporal_semantics")!="instantaneous"
                or g.time.attrs.get("bounds") or g.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(x.variables)
                or x.attrs.get("crs")!="EPSG:4326" or _protected(x.attrs,g.attrs) or "z" in g.coords
                or _pressure_axes(g) or not np.isfinite(g).all()
                or not all(np.array_equal(g[axis],f[axis]) for axis in ("lat","lon"))
                or not all(g.attrs.get(k) and g.attrs[k]==f.attrs.get(k) for k in ("physical_variable","units"))):
            raise SchemaError(msg)
    return replace(context,sources=tuple(adjusted)),str(actual)


class QualityAwareFusionPlugin:
    """Bias-correct gridded sources and weight them using held-out validation observations."""

    spec = AlgorithmSpec(
        id="fusion.quality_aware",
        name="Observation-validated quality-aware fusion",
        version="1",
        category="multi_source_fusion",
        status="available",
        input_kinds=("aligned_grids", "station_table"),
        semantic_types=("continuous",),
        requires_observations=True,
        physical_constraints=("same_variable", "same_unit", "same_crs", "train_validation_separation"),
        input_contract=dict(min_sources=2, optional_resources=["qa_independent_station_observations"]),
        compute="low",
        license="project",
        backend="NumPy least-squares + inverse validation-error weighting",
        notes="Training observations fit source-specific linear bias correction; validation observations select weights. Test observations are never used to fit or weight.",
    )

    @staticmethod
    def _grid(dataset: xr.Dataset, variable: str) -> xr.DataArray:
        if variable not in dataset:
            raise SchemaError(f"输入缺少目标变量 {variable}")
        field = dataset[variable]
        if set(field.dims) != {"lat", "lon"}:
            raise SchemaError("当前质量感知融合要求每个来源为二维 lat/lon 网格")
        return field.transpose("lat", "lon")

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        from .native_monthly_qa import scoped_monthly_qa

        try:
            from .station_rf_qa_epoch import scope as independent_rf_qa
            context, _ = independent_rf_qa(context)
            context,_=scoped_monthly_qa(context)
            context = _quality_repair_snapshot(context)
            context,_ = _quality_detail_exact_instant(context)
            _quality_weighted_lineage(context)
            _quality_actual_fallback_lineage(context)
            from .quality_declared_primary import check_declared_primary_qa
            check_declared_primary_qa(context)
            from .quality_scoped_residual import verify_distinct_residual_qa
            verify_distinct_residual_qa(context)
        except (SchemaError,ValueError,TypeError) as error:
            return Compatibility(False,(str(error),))
        reasons = []
        if len(context.sources) < 2:
            reasons.append("质量感知融合至少需要两个目标变量来源")
        units = set()
        crs_values = set()
        fields = []
        for source in context.sources:
            try:
                field = self._grid(source.dataset, context.variable)
            except SchemaError as exc:
                reasons.append(str(exc))
                continue
            fields.append((source.dataset, field))
            unit = field.attrs.get("units")
            if not unit:
                reasons.append("每个来源必须明确目标变量单位")
            else:
                units.add(str(unit))
            crs = source.dataset.attrs.get("crs")
            if not crs:
                reasons.append("每个来源必须明确 CRS")
            else:
                crs_values.add(str(crs))
        if len(units) > 1:
            reasons.append("目标变量单位不一致，必须先换算")
        if len(crs_values) > 1:
            reasons.append("来源 CRS 不一致，必须先转换")
        observations = context.observations
        required = {"longitude", "latitude", "value", "split"}
        if observations is None or not required.issubset(observations.columns):
            reasons.append("需要含 longitude/latitude/value/split 的可靠观测")
        else:
            if len(observations[observations.split.eq("train")]) < 3:
                reasons.append("至少需要3条训练观测拟合偏差校正")
            if len(observations[observations.split.eq("validation")]) < 2:
                reasons.append("至少需要2条独立验证观测确定数据源权重")
            reasons.extend(_quality_observation_metadata(context, observations, fields))
        return Compatibility(not reasons, tuple(dict.fromkeys(reasons)))

    @staticmethod
    def _sample(field: xr.DataArray, observations: pd.DataFrame) -> np.ndarray:
        points = "point"
        sampled = field.interp(
            lat=xr.DataArray(observations.latitude.to_numpy(float), dims=points),
            lon=xr.DataArray(observations.longitude.to_numpy(float), dims=points),
            method="linear",
        )
        return np.asarray(sampled.values, dtype=float)

    @staticmethod
    def _metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
        valid = np.isfinite(prediction) & np.isfinite(reference)
        if not valid.any():
            return {"count": 0, "RMSE": float("nan"), "MAE": float("nan"), "bias": float("nan")}
        error = prediction[valid] - reference[valid]
        return {
            "count": int(valid.sum()),
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAE": float(np.mean(np.abs(error))),
            "bias": float(np.mean(error)),
        }

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        from .native_monthly_qa import scoped_monthly_qa

        compatibility = self.compatibility(context)
        if not compatibility.eligible:
            raise SchemaError("质量感知融合不可执行：" + "；".join(compatibility.reasons))
        from .station_rf_qa_epoch import scope as independent_rf_qa
        context, forest_receipt = independent_rf_qa(context)
        context,month=scoped_monthly_qa(context)
        context = _quality_repair_snapshot(context)
        context,detail_utc = _quality_detail_exact_instant(context)
        started = perf_counter()
        observations = context.observations
        assert observations is not None
        train = observations[observations.split.eq("train")].dropna(subset=["longitude", "latitude", "value"])
        validation = observations[observations.split.eq("validation")].dropna(subset=["longitude", "latitude", "value"])
        test = observations[observations.split.eq("test")].dropna(subset=["longitude", "latitude", "value"])

        reference = self._grid(context.sources[0].dataset, context.variable)
        corrected_fields = []
        reports = []
        for index, source in enumerate(context.sources):
            dataset = source.dataset
            field = self._grid(dataset, context.variable)
            same_grid = np.array_equal(field.lat.values, reference.lat.values) and np.array_equal(field.lon.values, reference.lon.values)
            if not same_grid:
                field = field.interp(lat=reference.lat, lon=reference.lon, method="linear")
            if not np.isfinite(field.values).all():
                raise SchemaError("来源尺度匹配后含 NaN；空间范围必须完整覆盖参考网格")
            train_prediction = self._sample(field, train)
            valid = np.isfinite(train_prediction) & np.isfinite(train.value.to_numpy(float))
            if valid.sum() < 3:
                raise SchemaError("某来源与训练观测有效重叠不足3条")
            slope, intercept = fit_affine_source(train_prediction[valid], train.value.to_numpy(float)[valid])
            corrected = slope * field + intercept
            validation_raw = self._metrics(self._sample(field, validation), validation.value.to_numpy(float))
            validation_corrected = self._metrics(self._sample(corrected, validation), validation.value.to_numpy(float))
            source_id = str(dataset.attrs.get("source_id", f"source_{index + 1}"))
            reports.append({
                "source_id": source_id,
                "scale_matching": "none" if same_grid else "bilinear_to_reference_grid",
                "bias_correction": {"slope": float(slope), "intercept": float(intercept), "fit_split": "train"},
                "validation_raw": validation_raw,
                "validation_corrected": validation_corrected,
            })
            corrected_fields.append(corrected)

        rmse = np.asarray([item["validation_corrected"]["RMSE"] for item in reports], dtype=float)
        if not np.isfinite(rmse).all():
            raise SchemaError("验证观测与某来源无有效重叠，不能自动判断数据源质量")
        inverse_error = 1.0 / np.maximum(rmse, float(context.parameters.get("rmse_floor", 1e-6))) ** 2
        weights = inverse_error / inverse_error.sum()
        stack = xr.concat(corrected_fields, dim="source")
        weight_array = xr.DataArray(weights, dims="source")
        fused = (stack * weight_array).sum("source")
        uncertainty = np.sqrt((((stack - fused) ** 2) * weight_array).sum("source"))

        output = xr.Dataset(
            {
                context.variable: fused.astype(np.float32),
                "fusion_uncertainty": uncertainty.astype(np.float32),
            },
            attrs={
                **context.sources[0].dataset.attrs,
                "processing_stage": "quality_aware_fused",
                "fusion_method": self.spec.id,
                "weight_basis": "inverse squared validation RMSE after train-only linear bias correction",
            },
        )
        output[context.variable].attrs.update(reference.attrs)
        if detail_utc is not None:
            from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

            estimates=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
                ecodata_resource_provenance="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                spatial_support_basis="same-UTC point-calibrated model blend; no verified destination area mean")
            output.attrs.update(estimates)
            output[context.variable].attrs.update(estimates)
        if month is not None:
            clock=context.sources[0].dataset.time.copy(deep=True)
            clock.attrs.update(bounds="time_bounds",time_basis="UTC",timezone="UTC")
            clock.encoding={k:v for k,v in clock.encoding.items() if k!="bounds"}
            output=output.assign_coords(time=clock)
            output["time_bounds"]=("bounds",np.array([month["starts"],month["ends"]]))
            output[context.variable].attrs["temporal_semantics"]="interval_mean"
        output["fusion_uncertainty"].attrs.update(units=reference.attrs.get("units", ""), long_name="weighted source spread")
        for item, weight in zip(reports, weights):
            item["weight"] = float(weight)

        validation_fused = self._metrics(self._sample(fused, validation), validation.value.to_numpy(float))
        test_fused = self._metrics(self._sample(fused, test), test.value.to_numpy(float)) if len(test) else None
        elapsed = perf_counter() - started
        report = {
            "status": "PASS",
            "sources": reports,
            "validation_fused": validation_fused,
            "test_fused_independent": test_fused,
            "test_used_for_fitting_or_weighting": False,
            "uncertainty_mean": float(uncertainty.mean()),
            "runtime_seconds": elapsed,
            "limitations": ["验证集用于确定权重，因此 validation_fused 不是最终独立精度", "只有 test 指标可作为本次独立评价"],
        }
        recipe = _quality_uncertainty_recipe(context, train, validation,
                    [self._grid(s.dataset,context.variable) for s in context.sources])
        report.update(recipe)
        report.update(forest_receipt)
        if detail_utc is not None:
            report.update(actual_detail_verified_quality_UTC=detail_utc,destination_area_statistic_verified=False)
        if month is not None:
            report.update(actual_verified_utc_month_days=month["actual_month_days"],
                          measured_period_checked=True,instantaneous_observations_used=False)
        # Only a live verified instantaneous graph can attest independent
        # downstream calibration. Keep pseudonymous site/coordinate keys out
        # of the public report and never hash protected or held rows.
        cohort_record = {}
        if (month is None and context.parameters.get("require_verified_quality_observations") is True
                and observations.attrs.get("source_role") in {"measured", "observations", "station_observations"}
                and isinstance(observations.attrs.get("source_id"), str) and observations.attrs["source_id"].strip()
                and reference.attrs.get("temporal_semantics") == "instantaneous"
                and "time" in reference.coords and reference.time.ndim == 0
                and all(name in observations for name in ("station_id", "unit", "variable", "qc_flag", "time"))
                and observations.qc_flag.eq("VALID").all()
                and observations.station_id.notna().all() and observations.station_id.astype(str).str.strip().ne("").all()
                and observations.variable.eq(reference.attrs.get("physical_variable")).all()
                and observations.unit.eq(reference.attrs.get("units")).all()):
            from .open_source_stations import training_station_keys

            obs_crs = context.parameters.get("observation_crs") or observations.attrs.get("crs")
            if obs_crs:
                typed = replace(context, parameters={**context.parameters, "observation_crs": obs_crs})
                cohort_record = dict(
                    verified_affine_quality_station_keys=training_station_keys(pd.concat([train, validation]), typed),
                    verified_affine_quality_station_source=observations.attrs["source_id"],
                    verified_affine_quality_epoch=str(reference.time.values),
                )
        record = TransformRecord(
            self.spec.id,
            {"weights": {item["source_id"]: item["weight"] for item in reports}, "fit_split": "train",
             "weight_split": "validation", **recipe, **cohort_record},
            sum(int(self._grid(source.dataset, context.variable).size) for source in context.sources),
            int(fused.size),
            elapsed,
        )
        history = tuple(record for source in context.sources for record in source.history) + (record,)
        return AlgorithmResult(EcoDataBundle(output, history), self.spec.id, report, test_fused or {})
