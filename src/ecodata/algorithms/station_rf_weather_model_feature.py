"""Verified live meteorological model input, not pseudo-observations, for weather RF."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .detail_weather_forest import TEMPERATURES
from .native_nearest_edk import _identity, _protected
from .open_source_stations import verified_station_epoch
from .quality_declared_primary import RECEIPT
from .station_rf_native_roles import JOINT, _covariate_instant, _is_surface
from .station_rf_separate_model_fit import GP, distinct_fitted_scope
from .station_rf_scoped_weather_upstream import QP,DYNAMIC,bind_fitted_weather

WEIGHTED="fusion.uncertainty_weighted"
PRIMARY="fusion.primary_weighted_mean"
UNITS="units.harmonize"
COARSE="raster_task.coarse_consistency"
NATURAL="station.metpy_natural_neighbor"
APPROVED={WEIGHTED,PRIMARY,UNITS,COARSE,GP,JOINT,QP,DYNAMIC}
OBS="rf_weather_independent_station_observations"
COV="rf_weather_independent_covariates"
FEATURE="__verified_live_earlier_model_temperature"
ACTUAL="actual_upstream_weather_temperature_predictor"


def bind(context, producer, report, originals=()):
    fitted_natural=producer==NATURAL and (OBS in context.parameters or COV in context.parameters)
    if len(context.sources)!=1 or (producer not in APPROVED and not fitted_natural):
        return context, None
    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    if f is None or f.attrs.get("physical_variable") not in TEMPERATURES:
        # Do not silently reinterpret an arbitrary other input as weather.
        if OBS in context.parameters or COV in context.parameters:
            raise SchemaError("Named separate weather roles need verified actual modeled surface temperature")
        return context, None
    h=bundle.history
    event=h[-1] if h and h[-1].method==producer else None
    if producer in {QP,DYNAMIC}:
        context=bind_fitted_weather(context,producer,report,context.parameters.get(OBS),context.parameters.get(COV))
        bundle,=context.sources
        ds=bundle.dataset
        f=ds[context.variable]
    if fitted_natural:
        from .gp_observation_interpolation_parent import RECEIPT as STATION_FIT
        from .gp_pressure_parent import cohort_receipt
        from .station_rf_edk_epoch import _fingerprint
        from .station_rf_model_feature import _checked_raw_station

        proof=event.parameters if event is not None else {}
        earlier=proof.get(STATION_FIT) or {}
        first=context.observations
        measured=context.parameters.get(OBS)
        cov=context.parameters.get(COV)
        if (not _is_surface(ds,f) or f.attrs.get("source_role")!="model_estimate"
                or not _checked_raw_station(first,f) or not _checked_raw_station(measured,f)
                or not isinstance(cov,xr.Dataset) or context.auxiliaries or context.validation_reference is not None
                or proof.get("method")!="natural_neighbor" or proof.get("nan_fraction")!=0.
                or proof.get("outside_station_hull_fraction")!=0. or proof.get("test_used_for_fitting") is not False
                or proof.get("verified_observation_epoch")!=str(f.time.values)
                or verified_station_epoch(first,context)!=f.time.values
                or _fingerprint(first)!=earlier.get("source_fingerprint")
                or not earlier.get("station_keys")
                or cohort_receipt(context,first)["station_keys"]!=earlier["station_keys"]
                or len({_identity(x) for x in (first,measured,cov,ds)})!=4):
            raise SchemaError("Natural-neighbor weather RF needs its original in-hull modeled temperatures and disjoint measured and meteorological sources")
        checked=replace(context,observations=measured,auxiliaries=(cov,))
        if set(earlier["station_keys"]) & set(cohort_receipt(checked,measured)["station_keys"]):
            raise SchemaError("Natural-neighbor Weather RF original measured sites and coordinates must be disjoint")
        context=checked
    elif producer==GP:
        context=distinct_fitted_scope(context,producer,station=context.parameters.get(OBS),
                                      weather=context.parameters.get(COV),joint=True)
    elif producer==JOINT:
        from .station_rf_edk_epoch import DIRECT,RESOURCE,scope,FIT,_fingerprint

        if event is None:
            raise SchemaError("Weather RF needs the actual earlier joint forest, not a detached field")
        ctx=replace(context,parameters={**context.parameters,DIRECT:True,RESOURCE:context.parameters.get(OBS)})
        checked,_=scope(ctx,label="Live joint forest→weather RF",producer=producer)
        cov=context.parameters.get(COV)
        prior=event.parameters.get(FIT) or {}
        if not _fingerprint(cov) or _fingerprint(cov) in {prior.get("source_fingerprint"),prior.get("covariate_fingerprint")}:
            raise SchemaError("Weather RF needs independent original meteorology, not weather used by the actual earlier joint forest")
        context=replace(checked,auxiliaries=(cov,),parameters=context.parameters)
    if not _is_surface(ds,f) or not _identity(ds) or f.size>4096 or not np.isfinite(f).all() or (f<=0.).any():
        raise SchemaError("Weather RF needs finite live modeled Kelvin temperatures on verified identical UTC and regional geometry")
    from .station_rf_model_feature import _checked_raw_station,_checked_actual_coarse_predictor,COARSE_REPORT

    measured=context.observations
    cov=context.auxiliaries[0] if len(context.auxiliaries)==1 else None
    fields=(context.parameters.get("feature_groups") or {}).get("weather")
    allowed={"forecast","model_estimate","simulation"}
    if (f.attrs.get("units")!="K" or f.attrs.get("spatial_semantics")!=("cell_mean" if producer in {COARSE,QP} else "point_estimate" if fitted_natural else "grid_estimate")
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in allowed
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,f.attrs)
            or (fitted_natural and any(not np.array_equal(ds[k],getattr(context,"target_"+k)) for k in ("lat","lon")))
            or not _checked_raw_station(measured,f) or verified_station_epoch(measured,context)!=f.time.values
            or not isinstance(cov,xr.Dataset) or not _identity(cov) or cov.attrs.get("crs")!="EPSG:4326"
            or cov.attrs.get("source_role") not in allowed or _protected(cov.attrs)
            or len({_identity(ds),_identity(cov),_identity(measured)})!=3
            or not isinstance(fields,(tuple,list)) or not 1 <= len(fields) <= 4
            or len(set(fields))!=len(fields) or set(fields)!=set(cov.data_vars) or FEATURE in fields
            or not _covariate_instant(cov,fields,f.time.values)
            or not all(np.array_equal(ds[k],cov[k]) for k in ("lat","lon"))
            or not all(cov[v].dims==f.dims and np.isfinite(cov[v]).all()
                       and cov[v].attrs.get("physical_variable") for v in fields)):
        raise SchemaError("Weather RF needs a same-UTC native calibrated Kelvin model, independent measured train station rows and separate modeled meteorology")
    if producer in {WEIGHTED,PRIMARY}:
        k="direct_weighted_source_identities" if producer==WEIGHTED else RECEIPT
        independent=event.parameters.get(k,()) if event is not None else ()
        ids={a.strip().casefold() for a in independent if isinstance(a,str) and a.strip()}
        if (len(ids)<2 or len(ids)!=len(independent) or ids & {_identity(cov),_identity(measured)}
                or producer==WEIGHTED and report.get("uncertainty_covariance_assumption")!="independent_source_errors"):
            raise SchemaError("Weather RF needs actual independent weighted model origins, neither reused as a measured or weather resource")
        models=[raw.dataset for raw in originals if _identity(raw.dataset) in ids]
        if len(models)!=len(ids) or {_identity(raw) for raw in models}!=ids:
            raise SchemaError("Weather RF needs all original independent weighted temperature inputs in this registered graph")
        for raw in models:
            v=raw.get(context.variable)
            if (v is None or _protected(raw.attrs,v.attrs) or not _is_surface(raw,v)
                    or v.attrs.get("physical_variable")!=f.attrs["physical_variable"] or v.attrs.get("units")!="K"
                    or v.attrs.get("source_role",raw.attrs.get("source_role")) not in allowed
                    or not all(np.array_equal(raw[k],ds[k]) for k in ("lat","lon","time"))):
                raise SchemaError("Weather RF cannot use protected or unmatched original temperature contributors")
            if producer==WEIGHTED:
                sigma=raw.get(event.parameters.get("direct_weighted_uncertainty_variable","uncertainty"))
                if (sigma is None or sigma.dims!=v.dims or sigma.attrs.get("units")!="K"
                        or _protected(sigma.attrs) or sigma.attrs.get("uncertainty_kind")!="standard_deviation"
                        or sigma.attrs.get("uncertainty_for_variable")!=context.variable
                        or not np.isfinite(sigma).all() or (sigma<=0.).any()):
                    raise SchemaError("Weather RF accepts only valid original matched weighted-error inputs, not guessed or inherited spread")
    elif producer==UNITS:
        if event is None or event.parameters.get("to_unit")!="K" or event.parameters.get("from_unit")=="K":
            raise SchemaError("Weather RF needs a live physical Kelvin conversion, not unchanged or unknown units")
    elif producer==COARSE:
        ctx=replace(context,parameters={**context.parameters,COARSE_REPORT:report})
        _checked_actual_coarse_predictor(ctx,ds,f,measured,cov)
    z=f.assign_attrs({**f.attrs,"spatial_semantics":"grid_estimate","source_role":"model_estimate"})
    return replace(context,auxiliaries=(cov.assign({FEATURE:z}),),
        parameters={**context.parameters,"feature_groups":{**context.parameters["feature_groups"],"weather":[*fields,FEATURE]}}), producer
