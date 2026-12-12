"""Only exact live modeled surface fields can provide the station forest background predictor."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .open_source_stations import verified_station_epoch
from .gp_observation_interpolation_parent import FOREST_SURFACE
from .station_rf_points_lineage import POINTS, bind_points_to_forest
from .station_rf_model_feature import _checked_raw_station
from .station_rf_separate_model_fit import FITTED_MODELS, distinct_fitted_scope, UNIVERSAL, RESIDUAL
from .station_rf_native_roles import JOINT, A as WEATHER, CLOCK, _is_surface
from .rf_original_nearest import LINEAR as RASTER_LINEAR_RF, bracketed_plane

from .rf_ordinary_model_parent import A as ORDINARY_RF, checked as original_ordinary
from .station_rf_prior_affine import A as AFFINE_RF
from .rf_prior_native_snapshot import SELECTED_PRIOR
from .station_rf_prior_monthly import A as MONTHLY_RF

RECEIPT = "_executor_verified_pchip_predictor_roles"
NAME = "__real_pchip_background_predictor"
RESOURCE = "rf_background_independent_station_observations"
CUBIC = "reconstruction.grid_gap_cubic"
GAP_NEAREST = "reconstruction.grid_gap_nearest"
GAP_LINEAR = "reconstruction.grid_gap_linear"
RASTER_IDW = "raster_task.fusion.idw"
SAMPLE_MAX = "spatial.xarray_max"
EQM = "bias.xsdba_eqm"
QA = "fusion.quality_aware"
NATURAL = "station.metpy_natural_neighbor"
CRESSMAN = "station.metpy_cressman"
CRESSMAN_NAME = "__actual_cressman_independent_model_predictor"
REGRESSION = "station.pykrige_regression"
REGRESSION_NAME = "__actual_terrain_kriging_independent_model_predictor"
SCALING = "bias.xsdba_scaling"
QDM = "bias.xsdba_qdm"
HOURLY_LINEAR = "baseline.temporal_linear"
SELECT = "bridge.select_time"
SERIES_CLIP = "constraint.series_nonnegative"
SPIKE = "quality.robust_spike_mask"
METPY = "raster_task.station.metpy_linear"
METPY_NAME = "__verified_metpy_model_center_predictor"
IDW = "fusion.idw"
IDW_NAME = "__actual_idw_independent_fit_model_predictor"
NEAREST = "spatial.regrid.nearest"
LEGACY_NEAREST = "spatial.nearest"
CLIP = "raster_task.nonnegative"
REPROJECT = "bridge.reproject_crs"
NEAREST_NAME = "__verified_actual_nearest_model_predictor"
NEAREST_RECEIPT = "actual_in_hull_nearest_changed_centres"


def bind(context, actual):
    params=dict(context.parameters)
    params.pop(RECEIPT,None)
    context=replace(context,parameters=params)
    groups=params.get("feature_groups") or {}
    method=actual.get("algorithm")
    from .rf_native_spatial_predictors import BG as NATIVE_BG, checked_input

    if method not in {UNIT_MODEL, PRIMARY_MODEL, AREA_MODEL, RASTER_LINEAR_RF, *CENTRE_MODELS, *NATIVE_BG, "raster_task.pchip", CUBIC, JOINT, METPY, SPIKE, NEAREST, IDW, LEGACY_NEAREST, CLIP, REPROJECT, GAP_NEAREST, SAMPLE_MAX, EQM, QA, WEATHER, NATURAL, CRESSMAN, REGRESSION, SCALING, QDM, AFFINE_RF, ORDINARY_RF, MONTHLY_RF, SELECT, UNIVERSAL, *FITTED_MODELS,*FOREST_SURFACE,GAP_LINEAR,RASTER_IDW,POINTS,"raster_task.coarse_consistency"} or len(context.sources)!=1:
        if RESOURCE in params:
            raise SchemaError("Independent RF measurements need the actual live joint forest parent")
        return context
    if method in {JOINT,WEATHER,NATURAL,CRESSMAN,REGRESSION}:
        context=_separate_before_background(context,params,method)
    elif method==IDW:
        context=_separate_idw_background(context,params)
    elif method in {*FITTED_MODELS,UNIVERSAL,*FOREST_SURFACE}:
        if "background" in groups:
            raise SchemaError("The verified station-model predictor cannot be substituted by a background covariate")
        context=distinct_fitted_scope(context,method,station=params.get(RESOURCE,context.observations if method==RESIDUAL else None))
    elif method==POINTS:
        if "background" in groups:
            raise SchemaError("Point-derived model cannot be substituted by another background predictor")
        from .verified_native_sample_forest import consume

        native_sample=consume(context,actual)
        if native_sample:
            if RESOURCE in params or context.auxiliaries:
                raise SchemaError("Native sampled RF background needs one independent original measurement network, not extra substitute features")
        else:
            context=bind_points_to_forest(context, params.get(RESOURCE))
    elif method==QA:
        context=_separate_quality_background(context,params,actual.get("report") or {})
    elif method==RASTER_LINEAR_RF and ("background" in groups or context.auxiliaries):
        raise SchemaError("Background RF native linear feature cannot be substituted with another predictor or role")
    elif "background" in groups or (context.auxiliaries and method!=SELECT):
        return context
    bracket=None
    if method==RASTER_LINEAR_RF:
        context,bracket=bracketed_plane(context,role="Background RF")
    if method in NATIVE_BG:
        context=checked_input(context,method,actual.get("report") or {})
    if method==AFFINE_RF:
        from .station_rf_prior_affine import plane

        context=plane(context,background=True)
    if method==MONTHLY_RF:
        from .station_rf_prior_monthly import plane

        context=plane(context)
    if method==ORDINARY_RF:
        original_ordinary(context,actual.get("report") or {})
    if method in {CUBIC,GAP_NEAREST,GAP_LINEAR}:
        context=_actual_repaired_plane(context,method)
    if method in {EQM,SCALING,QDM}:
        from .station_rf_selected_model import prior_plane
        context=prior_plane(context,method,require_registered_fit=method==QDM)
    if method==SELECT:
        from .station_rf_selected_model import selected_plane

        history=context.sources[0].history
        if len(history)>=2 and history[-2].method in SELECTED_PRIOR:
            from .station_rf_selected_model import prior_plane

            method=history[-2].method
            context=prior_plane(context,method,require_registered_fit=True,selected_prior=True)
        else:
            context,method=selected_plane(context,background_only=True)
        if method is None:
            return context
        if context.auxiliaries:
            raise SchemaError("Background RF selected model cannot substitute an unrelated auxiliary predictor")
    if method in {*CENTRE_MODELS,AREA_MODEL}:
        expected="cell_mean" if method==AREA_MODEL else "grid_estimate"
        if (actual.get("report") or {}).get(SPATIAL_PREDICTOR)!=expected:
            raise SchemaError("Background RF requires actual in-footprint approved spatial predictor geometry; no synthetic boundary extension or borrowed area")
    if method==PRIMARY_MODEL:
        _actual_primary_background(context,actual)
    named_stack=False
    if method==UNIT_MODEL:
        from .stack_named_pm_station import checked as checked_named_stack

        named_stack=checked_named_stack(context)
        from .raster_reconstruction_task import _utc_declared
        from ecodata.engines.units import UnitEngine

        u=actual.get("report") or {}
        bb,=context.sources
        z=bb.dataset
        fv=z.get(context.variable)
        prior=bb.history[-1] if bb.history else None
        f=u.get("from_unit")
        dest=u.get("to_unit")
        proved=actual.get("verified_unit_conversion")
        if (prior is None or prior.method!=UNIT_MODEL or prior.parameters!=u or fv is None
                or fv.attrs.get("physical_variable") not in {"pm25","pm2p5_mass_concentration",
                    "mass_concentration_of_pm2p5_ambient_aerosol_in_air","surface_mass_concentration_pm25"}
                or not f or not dest or not proved or not UnitEngine().equivalent(proved,fv.attrs.get("units"))
                or UnitEngine().affine(f,dest) not in {(1000.,0.),(.001,0.)}
                or (u.get("scale"),u.get("offset"))!=UnitEngine().affine(f,dest)
                or not _is_surface(z,fv) or not _utc_declared(z,fv) or bool((fv<0.).any())):
            raise SchemaError("Background RF needs actual mass-concentration physical unit conversion with its exact same UTC model")
    if method==SAMPLE_MAX:
        bundle,=context.sources
        field=bundle.dataset.get(context.variable)
        last=bundle.history[-1] if bundle.history else None
        if (not last or last.method!=SAMPLE_MAX or (actual.get("report") or {}).get("method")!="max"
                or field is None or field.attrs.get("spatial_statistic")!="sample_max"
                or field.attrs.get("source_spatial_semantics")!="grid_estimate"):
            raise SchemaError("Background RF needs actual sample maximum of modeled centres, not measured area maxima")
    if method in {NEAREST, LEGACY_NEAREST} and (actual.get("report") or {}).get(NEAREST_RECEIPT) is not True:
        raise SchemaError("Background RF requires actual in-domain nearest model centres on a distinct approved UTC/grid")
    if method==CLIP:
        proof=actual.get("report") or {}
        count=proof.get("negative_projection_count")
        if (context.model_constraints.get("nonnegative") is not True
                or type(count) is not int or not 1<=count<=16):
            raise SchemaError("Background RF needs actual bounded projection of an expressly nonnegative modeled field")
    if method==REPROJECT:
        proof=actual.get("report") or {}
        if proof.get("verified_rf_native_reprojected_model_instant") is not True:
            raise SchemaError("Background RF needs an actual nontrivial WGS84 warp of the same finite original modeled instant")
    if method in {METPY, RASTER_IDW}:
        proof=actual.get("report") or {}
        if (proof.get("upstream")!=method.removeprefix("raster_task.") or type(proof.get("boundary_extended_pixels")) is not int
                or proof["boundary_extended_pixels"]!=0 or proof.get("selected_height_m") is not None
                or proof.get("selected_pressure") is not None):
            raise SchemaError("Background RF requires a live same-UTC surface MetPy result inside the modeled source hull, without boundary extension")
    bundle=context.sources[0]
    if method==SPIKE:
        last=bundle.history[-1] if bundle.history else None
        qc=last.parameters if last and last.method==SPIKE else {}
        if (qc.get("clip_mode")!="median" or type(qc.get("quarantined")) is not int
                or not 0<qc["quarantined"]<=16 or not qc.get("uncertainty_recipe_fingerprint")):
            raise SchemaError("Background RF needs actual finite model-only median QC with one or more screened spikes")
    ds=bundle.dataset
    field=ds.get(context.variable)
    obs=context.observations
    if (field is None or not _is_surface(ds,field) or field.size>4096 or not np.isfinite(field.values).all()
            or ds.attrs.get("crs")!="EPSG:4326" or not _identity(ds) or _protected(ds.attrs,field.attrs)
            or field.attrs.get("source_role",ds.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or field.attrs.get("spatial_semantics")!=("point_estimate" if method in {NATURAL,CRESSMAN,UNIVERSAL,REGRESSION,*FOREST_SURFACE}-{IDW} else
                "cell_mean" if method in {HOURLY_LINEAR,AREA_MODEL,"raster_task.coarse_consistency"} else "grid_estimate")
            or not field.attrs.get("units") or not field.attrs.get("physical_variable")
            or not _checked_raw_station(obs,field) or _identity(obs)==_identity(ds)
            or verified_station_epoch(obs,context)!=field.time.values
            or context.validation_reference is not None
            or any(want is None or not np.array_equal(ds[ax],want) for ax,want in
                   (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError(f"Background RF needs live finite {method} model centres and separate exact-UTC original train stations")
    if method in {CLIP,SERIES_CLIP}:
        _checked_physical_clip(context, method, actual.get("report") or {})
    if method=="raster_task.coarse_consistency":
        from .station_rf_model_feature import _checked_actual_coarse_predictor

        _checked_actual_coarse_predictor(context, ds, field, obs, None, report=actual.get("report") or {})
    # The predecessor is one modeled predictor, not a new source or
    # measured truth. The isolated B observation fit is its second role.
    name={METPY:METPY_NAME,NEAREST:NEAREST_NAME,IDW:IDW_NAME,LEGACY_NEAREST:NEAREST_NAME,CRESSMAN:CRESSMAN_NAME,REGRESSION:REGRESSION_NAME}.get(method,NAME)
    if method==RASTER_LINEAR_RF:
        name="__verified_native_bracketed_linear_model_centres"
    elif method in NATIVE_BG:
        name="__verified_native_spatial_model_centres"
    elif method in CENTRE_MODELS:
        name="__verified_native_resampled_model_centres"
    elif method==UNIT_MODEL:
        name="__verified_physical_converted_pm_model"
    elif method==AREA_MODEL:
        name="__verified_native_conservative_cell_mean"
    elif method==PRIMARY_MODEL:
        name="__verified_independent_weighted_model"
    aux=ds[[context.variable]].rename({context.variable:name})
    receipt=dict(actual_upstream_background_model=method,
                 actual_background_predictor_epoch=str(field.time.values),separate_original_measurements=True)
    if bracket:
        receipt["actual_background_true_original_linear_UTC_bracket"]=bracket
    if method==POINTS and native_sample:
        from .verified_native_sample_forest import PREDICTOR

        receipt[PREDICTOR]=native_sample
    if method=="raster_task.pchip":
        receipt.update(actual_upstream_pchip_background_used=True,actual_pchip_predictor_epoch=str(field.time.values))
    if named_stack:
        receipt.update(actual_verified_named_stack_pm_channel=True,physical_unit_conversion_used=True)
    if method in {METPY,RASTER_IDW}:
        receipt.update(actual_upstream_model_sampled_centres=True)
    if method==METPY:
        receipt.update(actual_upstream_metpy_background_used=True,actual_metpy_predictor_epoch=str(field.time.values),
                       zero_model_boundary_extension=True)
    if method in {NEAREST,LEGACY_NEAREST}:
        receipt.update(actual_upstream_nearest_background_used=True,zero_model_boundary_extension=True)
    if method in {QA, "station.metpy_barnes"}:
        params["calibration_observations"]=context.observations
    if method==REPROJECT:
        if params.get("calibration_observations") is not None and params["calibration_observations"] is not obs:
            raise SchemaError("Background RF has conflicting raw measured calibration roles")
        params["calibration_observations"]=obs
    if method==CRESSMAN:
        receipt.update(actual_distinct_Cressman_station_cohorts=True,zero_model_boundary_extension=True)
    if method==REGRESSION:
        receipt.update(actual_distinct_regression_station_cohorts=True,
                       upstream_terrain_not_reused_as_B_measured_or_weather=True)
    if method==IDW:
        receipt.update(actual_distinct_IDW_station_cohorts=True)
        # Reuse the historical two-cohort IDW check inside background_stations;
        # this is the actual checked B table, not a public opt-in.
        params["calibration_observations"]=context.observations
    return replace(context,auxiliaries=(aux,),parameters={**params,"feature_groups":{**groups,"background":[name]},
        RECEIPT:receipt})


def _checked_physical_clip(context, method, actual_report):
    from ecodata.engines.units import UnitEngine

    bundle,=context.sources
    field=bundle.dataset.get(context.variable)
    count=actual_report.get("negative_projection_count")
    if (field is None or field.attrs.get("physical_variable") not in {
            "pm2p5_mass_concentration","pm10_mass_concentration","surface_mass_concentration_pm25",
            "ozone_mass_concentration","aerosol_optical_depth"}
            or (method==CLIP and context.model_constraints.get("nonnegative") is not True)
            or not context.model_constraints.get("unit") or not field.attrs.get("units")
            or not UnitEngine().equivalent(field.attrs["units"],context.model_constraints["unit"])
            or bool((field<0).any()) or (method==CLIP and (type(count) is not int or not 1<=count<=16))):
        raise SchemaError("Station forest cannot treat generic clipping as physical model projection")


def _separate_before_background(context,params,method):
    from .gp_pressure_parent import cohort_receipt
    from .station_rf_edk_epoch import FIT, _fingerprint
    from .gp_observation_interpolation_parent import RECEIPT

    bundle,=context.sources
    f=bundle.dataset.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    forest=method in {JOINT,WEATHER}
    proof=event.parameters if event and event.method==method else {}
    first=proof.get(FIT if forest else RECEIPT)
    raw=params.get(RESOURCE)
    if (not first or not first.get("source_fingerprint") or not first.get("station_keys")
            or f is None or not _is_surface(bundle.dataset,f)
            or proof.get(CLOCK if forest else "verified_observation_epoch")!=str(f.time.values)
            or "background" in (params.get("feature_groups") or {})
            or (forest and (len(context.auxiliaries)!=1 or not first.get("covariate_fingerprint")
                            or _fingerprint(context.auxiliaries[0])!=first["covariate_fingerprint"]))
            or (not forest and (proof.get("outside_station_hull_fraction")!=0.
                 or (method!=REGRESSION and (context.auxiliaries or proof.get("nan_fraction")!=0.))))
            or not _checked_raw_station(raw,f)):
        raise SchemaError("Background RF needs the actual joint model and a separate originally identified B station network")
    if method==CRESSMAN:
        original=context.observations
        if (proof.get("method")!="cressman" or proof.get("parent_numeric_values_used") is not False
                or proof.get("test_used_for_fitting") is not False or not _checked_raw_station(original,f)
                or verified_station_epoch(original,context)!=f.time.values
                or _fingerprint(original)!=first["source_fingerprint"]
                or cohort_receipt(context,original)["station_keys"]!=first["station_keys"]):
            raise SchemaError("Background RF requires the actual original Cressman fit and its native in-hull modeled centres")
    if method==REGRESSION:
        from .gp_observation_interpolation_parent import _collateral

        original=context.observations
        terrain=_collateral(context)
        if (not terrain or first.get("regression_elevation_fingerprint")!=_fingerprint(context.auxiliaries[0])
                or proof.get("test_used_for_fitting") is not False
                or not _checked_raw_station(original,f) or verified_station_epoch(original,context)!=f.time.values
                or _fingerprint(original)!=first["source_fingerprint"]
                or cohort_receipt(context,original)["station_keys"]!=first["station_keys"]):
            raise SchemaError("Background RF requires live terrain regression on the original station cohort and separate native static elevation")
    checked=replace(context,observations=raw,auxiliaries=())
    second=cohort_receipt(checked,raw)
    if (second["source_fingerprint"] in {first["source_fingerprint"],first.get("covariate_fingerprint"),
                                         first.get("regression_elevation_fingerprint"),_fingerprint(bundle.dataset)}
            or set(second["station_keys"]) & set(first["station_keys"])):
        raise SchemaError("The second RF originals must be disjoint by source, station ID, and station coordinates")
    return checked


def _separate_idw_background(context,params):
    from .open_source_stations import training_station_keys

    bundle,=context.sources
    ds=bundle.dataset;f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    record=event.parameters if event and event.method==IDW else {}
    first=context.observations
    second=params.get(RESOURCE)
    old=record.get("training_station_keys")
    origin=record.get("uncertainty_measured_source_id")
    if (f is None or not _is_surface(ds,f) or not _checked_raw_station(first,f)
            or not _checked_raw_station(second,f) or not origin or not old
            or context.auxiliaries or "background" in (params.get("feature_groups") or {})
            or record.get("verified_observation_epoch")!=str(f.time.values)
            or verified_station_epoch(first,context)!=f.time.values
            or verified_station_epoch(second,replace(context,observations=second))!=f.time.values
            or _identity(first)!=str(origin).strip().casefold()
            or _identity(first)==_identity(ds)
            or _identity(second) in {_identity(first),_identity(ds)}
            or set(training_station_keys(first,context))!=set(old)
            or set(training_station_keys(second,context)) & set(old)):
        raise SchemaError("Background RF needs the actual live same-UTC IDW fit and a separately measured disjoint B source, station IDs and locations")
    return replace(context,observations=second,auxiliaries=())


def _actual_repaired_plane(context,method):
    from .native_nearest_edk import _grid
    from .raster_reconstruction_task import _selection_context

    bundle,=context.sources
    ds=bundle.dataset
    field=_grid(ds,context.variable,label="Actual bounded recovery background RF")
    event=bundle.history[-1] if bundle.history else None
    report=event.parameters if event and event.method==method else {}
    if method==CUBIC:
        info=report.get("verified_single_utc_cubic_interior",{})
        n=info.get("reconstructed")
    else:
        n=report.get("bounded_interior_cells_estimated")
        info={"epoch":str(field.time.values[0])}
    mask=ds.get("grid_gap_recovered")
    if (field.sizes["time"]!=1 or type(n) is not int or not 1<=n<=16 or info.get("epoch")!=str(field.time.values[0])
            or report.get("grid_gap_recovered_cells")!=n or report.get("boundary_nearest_cells")!=0
            or report.get("visible_values_preserved") is not True or report.get("analytic_identity")
            or mask is None or mask.dims!=field.dims or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,(0,1)).all() or int(mask.sum())!=n):
        raise SchemaError("Background RF needs the actual bounded interior repair receipt and original one-instant mask")
    values=mask.values.astype(bool)
    if values[:,0,:].any() or values[:,-1,:].any() or values[:,:,0].any() or values[:,:,-1].any():
        raise SchemaError("Bounded background RF cannot use synthetic edge extension")
    return _selection_context(context)

def attest_nearest_grid(context,output):
    source=context.sources[0].dataset
    origin=source.get(context.variable)
    field=output.get(context.variable)
    target=context.parameters.get("target_grid")
    if (origin is None or field is None or not _is_surface(source,origin) or not _is_surface(output,field)
            or source.attrs.get("crs")!="EPSG:4326" or output.attrs.get("crs")!="EPSG:4326"
            or origin.time.values!=field.time.values or origin.size>4096 or field.size>4096
            or not np.isfinite(origin).all() or not np.isfinite(field).all()
            or _protected(source.attrs,origin.attrs,output.attrs,field.attrs)
            or not isinstance(target,type(source)) or target.data_vars
            or target.attrs.get("crs")!="EPSG:4326" or _protected(target.attrs) or not _identity(source)
            or not _identity(target) or _identity(target)==_identity(source) or set(target.coords)-{"lat","lon","time"}):
        return {}
    if "time" in target.coords:
        from .raster_reconstruction_task import _utc_declared
        if (target.time.ndim or target.time.dtype.kind!="M" or not _utc_declared(target,target.time)
                or target.time.values!=origin.time.values):
            return {}
    changed=False
    for axis,wanted,limit in (("lat",context.target_lat,90),("lon",context.target_lon,180)):
        if axis not in target.coords or target[axis].dims!=(axis,):
            return {}
        a,g=source[axis].values,target[axis].values
        if (wanted is None or a.dtype.kind not in "fiu" or g.dtype.kind not in "fiu"
                or not np.isfinite(a).all() or not np.isfinite(g).all() or abs(a).max()>limit
                or not np.array_equal(g,wanted) or not np.array_equal(g,output[axis])
                or g.min()<a.min() or g.max()>a.max()):
            return {}
        changed |= not np.isin(g,a).all()
    return {NEAREST_RECEIPT:True} if changed else {}


def attest_reprojected_model(origin,output,variable,method):
    from .raster_reconstruction_task import _utc_declared

    f=origin.get(variable)
    out=output.get(variable)
    time=origin.coords.get("time")
    if (method not in {"nearest","bilinear"} or f is None or out is None
            or f.dims!=("y","x") or set(f.coords)!={"y","x","time"} or time is None
            or time.ndim or time.dtype.kind!="M" or np.isnat(time.values)
            or not _utc_declared(origin,f) or time.attrs.get("bounds") or time.encoding.get("bounds")
            or {"time_bounds","time_bnds"} & set(origin.variables)
            or not _is_surface(output,out) or out.time.values!=time.values
            or f.size>4096 or out.size>4096 or not np.isfinite(f.values).all()
            or not np.isfinite(out.values).all() or _protected(origin.attrs,f.attrs,output.attrs,out.attrs)
            or not _identity(origin) or _identity(origin)!=_identity(output)
            or f.attrs.get("source_role",origin.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or f.attrs.get("spatial_semantics")!="grid_estimate" or out.attrs.get("spatial_semantics")!="grid_estimate"
            or any(not f.attrs.get(k) or out.attrs.get(k)!=f.attrs[k] for k in ("physical_variable","units"))):
        return {}
    return {"verified_rf_native_reprojected_model_instant":True}


def _separate_quality_background(context,params,report):
    from .open_source_stations import training_station_keys

    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    before=bundle.history[-1] if bundle.history else None
    info=before.parameters if before and before.method==QA else {}
    contributor_ids={str(i.get("source_id","")).strip().casefold() for i in report.get("sources",())}
    first=_identity(context.observations)
    raw=params.get(RESOURCE)
    if (f is None or not _is_surface(ds,f) or not _checked_raw_station(raw,f)
            or len(contributor_ids)<2 or "" in contributor_ids or first in contributor_ids
            or not first or _identity(raw) in contributor_ids|{first}
            or not info.get("verified_affine_quality_station_keys")
            or str(info.get("verified_affine_quality_station_source","")).strip().casefold()!=first
            or info.get("verified_affine_quality_epoch")!=str(f.time.values)
            or report.get("test_used_for_fitting_or_weighting") is not False
            or context.auxiliaries or "background" in (params.get("feature_groups") or {})):
        raise SchemaError("Quality-to-RF needs live model output and a disjoint independent raw measured network")
    ready=replace(context,observations=raw)
    if set(training_station_keys(raw,ready))&set(info["verified_affine_quality_station_keys"]):
        raise SchemaError("Quality-to-RF may not reuse quality fitting or development-weight stations/locations")
    return ready


# Incoming candidate spatial operations consume different, verified physical support.
SPATIAL_PREDICTOR = "actual_RF_verified_spatial_model_feature"
UNIT_MODEL = "units.harmonize"
CENTRE_MODELS = {"raster_task.spatial.xarray_cubic","spatial.regrid.bilinear", "spatial.bilinear",
                 "raster_task.spatial.bilinear","raster_task.spatial.nearest"}
AREA_MODEL = "spatial.regrid.conservative"
PRIMARY_MODEL = "fusion.primary_weighted_mean"


def attest_spatial_model(context,output,method,report):
    """A live complete in-support center or native-area result, no external support substitution."""
    src,=context.sources
    ds=src.dataset
    f=ds.get(context.variable)
    q=output.get(context.variable)
    if (f is None or q is None or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or any(not f.attrs.get(k) or f.attrs.get(k)!=q.attrs.get(k) for k in ("physical_variable","units"))):
        return {}
    if method in {*CENTRE_MODELS,"spatial.xarray_cubic","spatial.nearest"}:
        if (method.startswith("raster_task.") and report.get("boundary_extended_pixels")!=0
                or not attest_nearest_grid(context,output).get(NEAREST_RECEIPT)
                or q.attrs.get("spatial_semantics")!="grid_estimate"):
            return {}
        return {SPATIAL_PREDICTOR:"grid_estimate"}
    if method!=AREA_MODEL:
        return {}
    from .raster_reconstruction_task import edges,grid_edges,overlap_weights
    from ecodata.spatial.regridding import uses_unverified_centre_support
    import xarray as xr

    g=context.parameters.get("target_grid")
    if (src.history or not isinstance(g,xr.Dataset) or not all(_identity(x) for x in (ds,g))
            or _identity(ds)==_identity(g) or ds.attrs.get("crs")!="EPSG:4326"
            or g.attrs.get("crs")!="EPSG:4326" or output.attrs.get("crs")!="EPSG:4326"
            or not _is_surface(ds,f) or not _is_surface(output,q) or q.time.values!=f.time.values
            or _protected(ds.attrs,f.attrs,g.attrs,output.attrs,q.attrs) or set(g.coords)!={"lat","lon"}
            or f.attrs.get("spatial_semantics")!="cell_mean" or q.attrs.get("spatial_semantics")!="cell_mean"
            or f.size>4096 or not np.isfinite(f).all() or not np.isfinite(q).all()
            or any(uses_unverified_centre_support(x,context.variable) for x in (ds,output))):
        return {}
    native=[]
    names=[]
    for ax in ("lat","lon"):
        if (g[ax].dims!=(ax,) or not np.array_equal(q[ax],g[ax])
                or not np.array_equal(g[ax],getattr(context,"target_"+ax))):
            return {}
        pair=[]
        for x in (ds,g):
            name=x[ax].attrs.get("bounds") or x[ax].encoding.get("bounds")
            if not name or name not in x:
                return {}
            b=grid_edges(x,ax)
            if not np.allclose(b,edges(x[ax]),rtol=0,atol=1e-10):
                return {}
            pair.append(b)
        if len(pair[0])-1 != 2*(len(pair[1])-1) or not np.allclose(pair[0][::2],pair[1],atol=1e-10,rtol=0):
            return {}
        names.append(name)
        native.append(overlap_weights(*pair,latitude=ax=="lat"))
    if set(g.data_vars)!=set(names):
        return {}
    ay,ax=native
    eq=ay@f.values@ax.toarray().T
    if not np.allclose(eq,q.values,atol=1e-7,rtol=0):
        return {}
    return {SPATIAL_PREDICTOR:"cell_mean"}


def _actual_primary_background(context,actual):
    from .quality_declared_primary import RECEIPT as policy
    b,=context.sources
    last=b.history[-1] if b.history else None
    hints=last.parameters.get(policy) if last and last.method==PRIMARY_MODEL else None
    report=actual.get("report") or {}
    if (not isinstance(hints,(list,tuple)) or len(hints)<2 or list(hints)!=list(report.get(policy) or ())
            or any(not isinstance(x,str) or not x.strip() for x in hints)
            or len({x.strip().casefold() for x in hints})!=len(hints)
            or _identity(context.observations) in {x.strip().casefold() for x in hints}):
        raise SchemaError("Background RF needs actual distinct original weighted model contributors and independent original stations")
