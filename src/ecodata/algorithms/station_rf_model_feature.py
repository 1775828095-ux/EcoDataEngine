"""A reviewed continuous upstream model field is one actual joint-forest predictor."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .workflow_station_ports import MEASURED
from .station_rf_native_roles import _covariate_instant, _is_surface

from .station_rf_fallback_background import FALLBACK,check_joint_fallback_parent
from .station_rf_separate_model_fit import FITTED_MODELS, distinct_fitted_scope
from .gp_observation_interpolation_parent import FOREST_SURFACE
from .station_rf_points_lineage import POINTS, bind_points_to_forest
from .station_rf_prior_affine import A as PRIOR_AFFINE
from .rf_prior_native_snapshot import SCALING
from .rf_original_nearest import A as RASTER_NEAREST_RF, LINEAR as RASTER_LINEAR_RF
from .rf_native_spatial_predictors import JOINT as NATIVE_JOINT, BOUND as NATIVE_JOINT_PROOF, checked_input
from .station_rf_visible_selected import A as VISIBLE
from .qp_original_for_selected_joint import QP as AREA_QP
from .station_rf_surface_edk import A as EDK

QDM = "bias.xsdba_qdm"
BACKGROUND = "fusion.station_rf_background"
WEATHER = "fusion.station_rf_weather"
CRESSMAN = "station.metpy_cressman"
UNIVERSAL = "station.pykrige_universal"
SAMPLE_MIN = "spatial.xarray_min"
EQM = "bias.xsdba_eqm"
SELECT = "bridge.select_time"
DETAIL = "fusion.spatiotemporal_detail"
HOURLY_LINEAR = "baseline.temporal_linear"
COARSE_PROJECTION = "raster_task.coarse_consistency"
AREA_OPERATIONS = {"spatial.conservative","spatial.regrid.conservative"}
CUBIC = "reconstruction.grid_gap_cubic"
RASTER_IDW = "raster_task.fusion.idw"
RANGE = "constraint.declared_range_projection"
NONNEGATIVE = "constraint.series_nonnegative"
SPIKE = "quality.robust_spike_mask"
HOURLY_MODELS = {HOURLY_LINEAR,"baseline.temporal_ffill","baseline.temporal_nearest"}
SELECTED_FIT_MODEL = "reconstruction.prior_grid_forest"
TEMPORAL_MODELS = {"temporal.semantic","temporal.semantic_resample"}
NEAREST_GAP = "reconstruction.grid_gap_nearest"
LINEAR_GAP = "reconstruction.grid_gap_linear"
PCHIP = "raster_task.pchip"
QA = "fusion.quality_aware"
CLIP = "raster_task.nonnegative"
REPROJECT_MODEL = "bridge.reproject_crs"
RESAMPLED_JOINT = {"raster_task.spatial.bilinear","spatial.xarray_cubic"}
CENTRES_REPORT = "_executor_verified_joint_rf_new_centres"

COARSE_REPORT = "_executor_verified_joint_rf_coarse_report"
VERIFIED_RUNTIME_REPORT = "_executor_actual_joint_rf_model_report"
JOINT_OBS = "rf_joint_independent_station_observations"
JOINT_WEATHER = "rf_joint_independent_weather"
PARENTS = {"spatial.bilinear", "units.harmonize", "spatial.median_filter", "fusion.primary_weighted_mean",
           "spatial.conservative", "raster_task.station.pykrige_ordinary", "raster_task.station.metpy_linear", QDM, EQM, SCALING, RASTER_NEAREST_RF, RASTER_LINEAR_RF, BACKGROUND, WEATHER, CRESSMAN, UNIVERSAL, COARSE_PROJECTION, DETAIL, SAMPLE_MIN, SELECT, FALLBACK, CUBIC, RASTER_IDW, RANGE, REPROJECT_MODEL, *RESAMPLED_JOINT, NEAREST_GAP, "spatial.regrid.bilinear", PRIOR_AFFINE, NONNEGATIVE, SPIKE, *FITTED_MODELS, *AREA_OPERATIONS, *NATIVE_JOINT, *FOREST_SURFACE,
           LINEAR_GAP, PCHIP, QA, CLIP, POINTS, EDK}
NAME = "__verified_live_upstream_model_background"
PRODUCER = "_verified_direct_joint_rf_model_feature"
AREA_INDEX = "_joint_rf_area_direct_raw_index"
AREA_ROOT = "_joint_rf_area_actual_native_source"


def prepare_joint(context):
    groups = context.parameters.get("feature_groups", {})
    producer = context.parameters.get(PRODUCER)
    independent_roles=JOINT_OBS in context.parameters or JOINT_WEATHER in context.parameters
    if producer not in PARENTS or len(context.sources) != 1 or not isinstance(groups, dict) or "joint" in groups:
        if independent_roles:
            raise SchemaError("Dedicated joint RF roles need an actual compatible live fitted parent and no substitute joint features")
        return context, {}
    if producer in {BACKGROUND,WEATHER,CRESSMAN,UNIVERSAL}:
        context=_separate_fitted_station_feature(context,producer)
    elif producer in {*FITTED_MODELS, *FOREST_SURFACE, EDK}:
        context=distinct_fitted_scope(context,producer,station=context.parameters.get(JOINT_OBS),
                                      weather=context.parameters.get(JOINT_WEATHER),joint=True)
    elif producer==POINTS:
        context=bind_points_to_forest(context, context.parameters.get(JOINT_OBS),
                                      context.parameters.get(JOINT_WEATHER),joint=True)
    elif producer==QA:
        from .station_rf_pchip_background import _separate_quality_background

        event=context.sources[0].history[-1] if context.sources[0].history else None
        proof=event.parameters if event and event.method==QA else {}
        actual=context.parameters.get(VERIFIED_RUNTIME_REPORT) or {}
        checked=_separate_quality_background(context, {
            **context.parameters, "rf_background_independent_station_observations": context.parameters.get(JOINT_OBS)}, actual)
        cov=context.parameters.get(JOINT_WEATHER)
        a_sources=set(str(x.get("source_id","")).strip().casefold() for x in actual.get("sources",()))
        if a_sources!=set(str(k).strip().casefold() for k in proof.get("weights",{})):
            raise SchemaError("Quality-to-joint RF needs the actual earlier model contributors")
        if (not isinstance(cov,xr.Dataset) or not _identity(cov) or _identity(cov) in a_sources|{_identity(context.observations)}):
            raise SchemaError("Quality-to-joint RF needs distinct original weather and independent raw fit stations")
        context=replace(checked,auxiliaries=(cov,))
    elif producer==CLIP:
        from .station_rf_pchip_background import _checked_physical_clip

        _checked_physical_clip(context, CLIP, context.parameters.get(VERIFIED_RUNTIME_REPORT) or {})
    elif independent_roles and producer!=SELECT:
        raise SchemaError("Dedicated joint RF station and weather roles need a live surface interpolation or earlier forest")
    if producer==PCHIP and (context.parameters.get(VERIFIED_RUNTIME_REPORT) or {}).get(
            "bounded_actual_same_utc_pchip_centres") is not True:
        raise SchemaError("Joint RF needs actual distinct PCHIP model centers within the native UTC footprint")
    if producer==PRIOR_AFFINE:
        from .station_rf_prior_affine import plane

        context=plane(context)
    donor=None
    bracket=None
    if producer==RASTER_NEAREST_RF:
        from .rf_original_nearest import source_plane

        context,donor=source_plane(context)
    if producer==RASTER_LINEAR_RF:
        from .rf_original_nearest import bracketed_plane

        context,bracket=bracketed_plane(context)
    if producer==QDM:
        context=_single_utc_qdm_model(context)
    if producer in {EQM,SCALING}:
        from .station_rf_selected_model import prior_plane

        context=prior_plane(context,producer,require_registered_fit=producer==SCALING)
    if producer==SELECT:
        from .station_rf_selected_model import selected_plane

        old_archive=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
        context,producer=selected_plane(context)
        if producer==SELECTED_FIT_MODEL:
            station=context.observations
            cov=context.parameters.get(JOINT_WEATHER)
            if (not isinstance(cov,xr.Dataset) or not _identity(cov) or old_archive is None
                    or _identity(cov) in {_identity(station),_identity(old_archive),_identity(context.sources[0].dataset)}
                    or _protected(cov.attrs) or JOINT_OBS in context.parameters):
                raise SchemaError("Joint RF after earlier grid forest needs an independent original current weather resource and measured stations")
            context=replace(context,auxiliaries=(cov,))
        elif producer==AREA_QP:
            # selected_plane verified the true original QP fit, independent
            # original coarse area and distinct live B station/weather inputs.
            pass
        elif independent_roles or producer not in {SELECT,VISIBLE,*TEMPORAL_MODELS,*HOURLY_MODELS}:
            raise SchemaError("This selected predecessor is not an approved joint RF model feature")
    if producer in {CUBIC,NEAREST_GAP,LINEAR_GAP}:
        from .station_rf_pchip_background import _actual_repaired_plane

        context=_actual_repaired_plane(context,producer)
    if producer==NONNEGATIVE:
        from .raster_reconstruction_task import _selection_context

        source=context.sources[0]
        field=source.dataset.get(context.variable)
        event=source.history[-1] if source.history else None
        proof=event.parameters if event and event.method==NONNEGATIVE else {}
        clipped=proof.get("clipped_values")
        if (field is None or field.dims!=("time","lat","lon") or field.sizes["time"]!=1
                or field.attrs.get("physical_variable")!="fractional_vegetation_cover"
                or field.attrs.get("units")!="1" or field.attrs.get("series_nonnegative_projected")!=1
                or field.attrs.get("distribution_transform")!=proof.get("distribution_transform")
                or context.model_constraints.get("nonnegative") is not True
                or type(clipped) is not int or not 1<=clipped<=16
                or not np.isfinite(field).all() or np.any((field<0.)|(field>1.))):
            raise SchemaError("Joint RF requires actual same-UTC explicit nonnegative continuous FVC model, not unknown or measured fractions")
        context=_selection_context(context)
    if producer==SPIKE:
        from .station_rf_scoped_weather_upstream import check_spike

        check_spike(context)
    if producer==RANGE:
        event=context.sources[0].history[-1] if context.sources[0].history else None
        p=event.parameters if event and event.method==RANGE else {}
        proj=context.sources[0].dataset.get(context.variable)
        if (p.get("declared_bounds")!=[0,1] or type(p.get("actual_physical_projected_values")) is not int
                or not 1<=p["actual_physical_projected_values"]<=16 or p.get("reference_used") is not False
                or proj is None or proj.attrs.get("physical_variable")!="fractional_vegetation_cover"
                or proj.attrs.get("units")!="1" or np.any((proj<0.)|(proj>1.))):
            raise SchemaError("Joint RF requires a verified real fractional vegetation model projection, not a generic clipped or re-labeled quantity")
    if producer in NATIVE_JOINT:
        context=checked_input(context,producer,context.parameters.get(NATIVE_JOINT_PROOF) or {})
    if producer==SAMPLE_MIN:
        event=context.sources[0].history[-1] if context.sources[0].history else None
        if not event or event.method!=SAMPLE_MIN or event.parameters.get("verified_native_model_centre_sample_min") is not True:
            raise SchemaError("Joint RF needs the actual minimum of original modeled centres, never measured area minima")
    ds = context.sources[0].dataset
    f = ds.get(context.variable)
    weather = groups.get("weather")
    raw = context.observations
    cov = context.auxiliaries[0] if len(context.auxiliaries) == 1 else None
    if (f is None or cov is None or not _is_surface(ds, f) or f.size > 4096
            or f.attrs.get("spatial_semantics") != ("cell_mean" if producer in {*AREA_OPERATIONS,COARSE_PROJECTION,DETAIL,AREA_QP,*HOURLY_MODELS}
                                                 else "point_estimate" if producer in {CRESSMAN,UNIVERSAL,*FOREST_SURFACE}-{"fusion.idw"} else "grid_estimate")
            or f.attrs.get("source_role", ds.attrs.get("source_role")) not in {"simulation", "forecast", "model_estimate"}
            or f.attrs.get("data_kind") not in (None, "", "continuous")
            or not f.attrs.get("units") or not f.attrs.get("physical_variable")
            or not _identity(ds) or ds.attrs.get("crs") != "EPSG:4326"
            or not np.isfinite(f.values).all() or _protected(ds.attrs, f.attrs, cov.attrs)
            or cov.attrs.get("crs") != "EPSG:4326" or not _identity(cov) or _identity(cov) == _identity(ds)
            or not isinstance(weather, (list, tuple)) or not 1 <= len(weather) <= 4
            or len(set(weather)) != len(weather) or set(cov.data_vars) != set(weather) or NAME in cov
            or not _covariate_instant(cov, weather, f.time.values)
            or not all(np.array_equal(cov[axis], f[axis]) for axis in ("lat", "lon"))
            or not all(cov[name].dims == f.dims and cov[name].attrs.get("physical_variable") for name in weather)
            or not _checked_raw_station(raw, f)
            or _identity(raw) in {_identity(cov), _identity(ds)}):
        raise SchemaError("Joint RF needs actual compatible finite same-UTC modeled background, separate weather fields and measured stations")
    if producer=="fusion.primary_weighted_mean":
        from .quality_declared_primary import PRIMARY, RECEIPT

        bundle=context.sources[0]
        event=bundle.history[-1] if bundle.history else None
        contributors=event.parameters.get(RECEIPT) if event and event.method==PRIMARY else None
        if (not isinstance(contributors,(list,tuple)) or len(contributors)<2
                or not all(isinstance(item,str) and item.strip() for item in contributors)):
            raise SchemaError("Weighted RF background needs actual distinct native original model contributors")
        exact={item.strip().casefold() for item in contributors}
        if len(exact)!=len(contributors) or exact & {_identity(cov),_identity(raw)}:
            raise SchemaError("Weighted RF weather and measured fields may not reuse either model contributor")
    if producer==FALLBACK:
        check_joint_fallback_parent(context.sources[0],cov,raw,f)
    if producer in AREA_OPERATIONS:
        _checked_native_area_model(context,ds,f)
    if producer==COARSE_PROJECTION:
        _checked_actual_coarse_predictor(context,ds,f,raw,cov)
    if producer in RESAMPLED_JOINT and context.parameters.get(CENTRES_REPORT) is not True:
        raise SchemaError("Joint RF requires actual in-footprint independently approved model centres, not edge padding or relabeling")
    if producer==REPROJECT_MODEL:
        history=context.sources[0].history
        record=history[-1] if history and history[-1].method==REPROJECT_MODEL else None
        if not record or record.parameters.get("verified_rf_native_reprojected_model_instant") is not True:
            raise SchemaError("Joint RF needs the actual nontrivial same-UTC modeled WGS84 warp, not a cached raster")
        if context.parameters.get("calibration_observations") is not None and context.parameters["calibration_observations"] is not raw:
            raise SchemaError("Joint RF warped background has conflicting independent measured station roles")
        context=replace(context,parameters={**context.parameters,"calibration_observations":raw})
    if producer in {QA,"fusion.idw","station.metpy_barnes"}:
        if context.parameters.get("calibration_observations") is not None:
            if context.parameters["calibration_observations"] is not raw:
                raise SchemaError("Joint RF has conflicting explicitly measured calibration networks")
        context=replace(context,parameters={**context.parameters,"calibration_observations":raw})
    joined = cov.assign({NAME: f})
    return replace(context, auxiliaries=(joined,), parameters={**context.parameters,
        "feature_groups": {**groups, "joint": [*weather, NAME]}}), {
            "actual_upstream_model_feature_used": True, "model_feature_parent": producer,
            "model_feature_epoch": str(f.time.values),
            "model_feature_original_spatial_support": f.attrs["spatial_semantics"],
            **({"original_spherical_QP_used_as_modeled_predictor":True} if producer==AREA_QP else {}),
            **({"model_feature_true_original_nearest_donor_UTC":donor} if donor is not None else {}),
            **({"model_feature_true_original_linear_UTC_bracket":bracket} if bracket is not None else {}),
        }



def _checked_raw_station(raw, f):
    required={"station_id","latitude","longitude","variable","time","split","qc_flag","value","unit"}
    return (isinstance(raw,pd.DataFrame) and 4<=len(raw)<=250 and required<=set(raw)
            and _identity(raw) and not _protected(raw.attrs)
            and raw.attrs.get("source_role") in MEASURED and raw.attrs.get("crs")=="EPSG:4326"
            and raw.attrs.get("temporal_semantics")=="instantaneous"
            and not {"z","height","pressure","pressure_unit","elevation_unit"}&set(raw)
            and raw.split.eq("train").all() and raw.qc_flag.eq("VALID").all()
            and raw.station_id.notna().all() and raw.station_id.astype(str).str.strip().ne("").all()
            and raw.station_id.astype(str).str.strip().str.casefold().is_unique
            and not raw.duplicated(["latitude","longitude"]).any()
            and not any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any()
                        for k in _ROLE_LABELS if k in raw)
            and ("source_role" not in raw or raw.source_role.str.strip().str.casefold().isin(MEASURED).all())
            and set(raw.variable)=={f.attrs["physical_variable"]} and set(raw.unit)=={f.attrs["units"]})



def _checked_native_area_model(context,ds,f):
    from .raster_reconstruction_task import edges, grid_edges
    from ecodata.spatial.regridding import uses_unverified_centre_support

    origin=context.parameters.get(AREA_ROOT)
    target=context.parameters.get("target_grid")
    v=context.variable
    if (not isinstance(origin,xr.Dataset) or not isinstance(target,xr.Dataset)
            or not _identity(target) or _identity(target)==_identity(origin)
            or _identity(origin)!=_identity(ds) or target.attrs.get("crs")!="EPSG:4326"
            or v not in origin or not _is_surface(origin,origin[v]) or origin[v].time.values!=f.time.values
            or origin[v].attrs.get("spatial_semantics")!="cell_mean" or _protected(origin.attrs,origin[v].attrs,target.attrs)
            or uses_unverified_centre_support(origin,v) or uses_unverified_centre_support(ds,v)
            or not np.isfinite(origin[v].values).all()
            or tuple(origin[v].attrs.get(k) for k in ("units","physical_variable"))!=
               tuple(f.attrs.get(k) for k in ("units","physical_variable"))):
        raise SchemaError("Joint RF area predictor needs actual original area model and distinct authorized destination geometry")
    for axis in ("lat","lon"):
        if axis not in target.coords or not np.array_equal(target[axis],f[axis]):
            raise SchemaError("Joint RF area predictor target must be the actual weighted area destination")
        for d in (origin,target):
            bound=d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds")
            if (not bound or bound not in d
                    or not np.allclose(grid_edges(d,axis),edges(d[axis]),rtol=0,atol=1e-10)):
                raise SchemaError("Joint RF area predictor needs explicit native and target edges identical to the kernel cell edges")
        src,q=grid_edges(origin,axis),grid_edges(target,axis)
        if q.min() < src.min()-1e-10 or q.max() > src.max()+1e-10:
            raise SchemaError("Joint RF area predictor cannot extend outside covered original area")



def _single_utc_qdm_model(context):
    from .raster_reconstruction_task import _selection_context

    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    history=bundle.history
    last=history[-1] if history else None
    selected=bool(last and last.method=="bridge.select_time" and last.parameters.get("selected_steps")==1)
    event=history[-2] if selected and len(history)>=2 else last
    proof=event.parameters if event and event.method==QDM else {}
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1 or f.time.dtype.kind!="M"
            or np.isnat(f.time.values[0]) or f.attrs.get("temporal_semantics")!="instantaneous"
            or ds.attrs.get("bias_adjustment_applied")!=QDM
            or proof.get("training_application_overlap")!=0 or proof.get("test_used_for_fitting") is not False
            or type(proof.get("application_samples")) is not int
            or (not selected and proof.get("application_samples")!=1)
            or (selected and not 2<=proof.get("application_samples")<=128)
            or type(proof.get("training_samples")) is not int
            or proof["training_samples"]<20 or proof.get("training_end") is None):
        raise SchemaError("QDM forest predictor needs its live original same-hour model and an independent strictly earlier calibrated fit")
    epoch=pd.Timestamp(f.time.values[0])
    start=pd.Timestamp(proof.get("application_start"))
    stop=pd.Timestamp(proof.get("application_end"))
    if pd.isna(start) or pd.isna(stop) or not pd.Timestamp(proof["training_end"]) < start <= epoch <= stop:
        raise SchemaError("QDM forest predictor needs the actual applied UTC, separate from earlier training")
    current=context.observations
    weather=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
    ref=context.parameters.get("training_reference")
    sim=context.parameters.get("historical_simulation")
    identities=tuple(_identity(w) if w is not None else "" for w in (ds,ref,current,weather))
    if (not all(identities) or len(set(identities))!=len(identities) or sim is None or _identity(sim)!=identities[0]
            or ref.attrs.get("source_role") not in MEASURED or ref.attrs.get("split")!="train"
            or sim.attrs.get("split")!="train" or _protected(ref.attrs,sim.attrs)):
        raise SchemaError("QDM RF forecast feature must have distinct identified earlier original model and measured references, and separate current weather and station data")
    return _selection_context(context)


def _separate_fitted_station_feature(context,producer):
    from .gp_pressure_parent import cohort_receipt
    from .gp_observation_interpolation_parent import RECEIPT
    from .station_rf_edk_epoch import FIT, _fingerprint
    from .station_rf_native_roles import CLOCK

    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    prior=event.parameters if event and event.method==producer else {}
    forest=producer in {BACKGROUND,WEATHER}
    first=prior.get(FIT if forest else "_universal_measured_cohort" if producer==UNIVERSAL else RECEIPT, {})
    raw=context.parameters.get(JOINT_OBS)
    cov=context.parameters.get(JOINT_WEATHER)
    if (f is None or not _is_surface(ds,f) or not isinstance(cov,xr.Dataset)
            or not _checked_raw_station(raw,f) or not first.get("source_fingerprint") or not first.get("station_keys")
            or prior.get(CLOCK if forest else "verified_observation_epoch")!=str(f.time.values)
            or (forest and (len(context.auxiliaries)!=1 or not first.get("covariate_fingerprint")
                            or _fingerprint(context.auxiliaries[0])!=first["covariate_fingerprint"]))
            or (not forest and (context.auxiliaries or prior.get("outside_station_hull_fraction")!=0.))
            or (producer==CRESSMAN and prior.get("nan_fraction")!=0.)
            or (producer==UNIVERSAL and (prior.get("auxiliary_used") is not False
                 or prior.get("test_used_for_fitting") is not False or not _checked_raw_station(context.observations,f)))):
        raise SchemaError("Joint RF needs a real existing same-UTC model and a separate original train station network plus weather")
    roles = (_fingerprint(ds),_fingerprint(raw),_fingerprint(cov),first.get("source_fingerprint"),
             *((first.get("covariate_fingerprint"),) if forest else ()))
    if not all(roles) or len(set(roles))!=len(roles):
        raise SchemaError("Joint RF actual source, forecast weather, and preparation station roles must have distinct identities")
    ready=replace(context,observations=raw,auxiliaries=(cov,))
    if set(first["station_keys"])&set(cohort_receipt(ready,raw)["station_keys"]):
        raise SchemaError("Joint RF independent station IDs and locations cannot overlap with the original A fit")
    return ready


def _checked_actual_coarse_predictor(context,ds,f,raw,weather,*,report=None):
    from .raster_reconstruction_task import grid_edges
    from ecodata.spatial.regridding import uses_unverified_centre_support

    coarse=context.parameters.get("coarse_reference")
    proof=(context.parameters.get(COARSE_REPORT) or {}) if report is None else report
    v=context.variable
    field=coarse.get(v) if isinstance(coarse,xr.Dataset) else None
    identities=tuple(_identity(x) for x in (ds,coarse,raw,weather) if x is not None)
    error=proof.get("coarse_max_abs_error")
    if (field is None or not _is_surface(coarse,field)
            or field.time.values!=f.time.values or field.attrs.get("spatial_semantics")!="cell_mean"
            or field.attrs.get("source_role",coarse.attrs.get("source_role")) not in MEASURED
            or coarse.attrs.get("crs")!="EPSG:4326" or _protected(coarse.attrs,field.attrs)
            or len(identities)!=(4 if weather is not None else 3)
            or not all(identities) or len(set(identities))!=len(identities)
            or uses_unverified_centre_support(ds,v) or uses_unverified_centre_support(coarse,v)
            or proof.get("solver")!="OSQP" or proof.get("solver_status")!="optimal"
            or not isinstance(error,(int,float)) or not 0<=error<=1e-5
            or proof.get("physical_total_conservation_asserted") is not False):
        raise SchemaError("Joint RF coarse-projected feature needs actual same-hour modeled area projection and independent measured coarse source")
    for axis in ("lat","lon"):
        if coarse[axis].size>=ds[axis].size:
            raise SchemaError("Joint RF coarse reference must be a distinct real coarse support")
        for source in (ds,coarse):
            name=source[axis].attrs.get("bounds")
            if not name or name not in source:
                raise SchemaError("Joint RF coarse area predictor needs original declared area geometry")
            grid_edges(source,axis)
