"""A single live station forest plus separate model and QA development measurements."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .station_rf_edk_epoch import FIT, _fingerprint
from .station_rf_native_roles import A as WEATHER, BACKGROUND, JOINT, CLOCK, _is_surface
from .workflow_station_ports import MEASURED

RESOURCE = "qa_independent_station_observations"
PRODUCERS = {WEATHER, BACKGROUND, JOINT}


def scope(context):
    actual=[]
    for bundle in context.sources:
        event=bundle.history[-1] if bundle.history else None
        if (event and event.method in PRODUCERS) or (not event and bundle.dataset.attrs.get("algorithm_id") in PRODUCERS):
            actual.append((bundle,event))
    if not actual:
        if RESOURCE in context.parameters:
            raise SchemaError("Independent QA observations need a live station forest parent")
        return context,{}
    row=context.parameters.get(RESOURCE)
    if len(context.sources)!=2 or len(actual)!=1 or not actual[0][1]:
        raise SchemaError("Station RF→QA requires one live station forest and one independent modeled peer, not detached or reused forest products")
    ((bundle,event),)=actual
    f=bundle.dataset.get(context.variable)
    before=event.parameters.get(FIT)
    if (f is None or not _is_surface(bundle.dataset,f) or f.size>4096
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.attrs.get("source_role")!="model_estimate"
            or event.parameters.get(CLOCK)!=str(f.time.values) or not before
            or not before.get("station_keys") or not before.get("source_fingerprint")
            or len(context.auxiliaries)!=1 or not before.get("covariate_fingerprint")
            or _fingerprint(context.auxiliaries[0])!=before["covariate_fingerprint"]
            or context.validation_reference is not None):
        raise SchemaError("Station RF→QA needs a verified same-hour forest and its distinct original fitter and A-only predictors")
    origin=set()
    for q in context.sources:
        s=q.dataset;k=s.get(context.variable)
        h=_fingerprint(s)
        if (not h or h in origin or h in {before["source_fingerprint"],before["covariate_fingerprint"]}
                or k is None or not _is_surface(s,k) or k.shape!=f.shape or k.time.values!=f.time.values
                or any(not np.array_equal(k[ax],f[ax]) for ax in ("lat","lon"))
                or s.attrs.get("crs")!="EPSG:4326" or _protected(s.attrs,k.attrs)
                or s.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
                or k.attrs.get("spatial_semantics")!="grid_estimate"
                or any(k.attrs.get(ax)!=f.attrs.get(ax) for ax in ("units","physical_variable"))
                or not np.isfinite(k.values).all()):
            raise SchemaError("Station RF→QA needs independent aligned instantaneous UTC models, never measured or area data")
        origin.add(h)
    cols={"station_id","latitude","longitude","value","variable","unit","time","split","qc_flag"}
    if (not isinstance(row,pd.DataFrame) or not 5<=len(row)<=250 or not cols<=set(row)
            or _protected(row.attrs) or not _identity(row)
            or row.attrs.get("quality_validation_scope")!="development_only"
            or row.attrs.get("source_role") not in MEASURED or row.attrs.get("crs")!="EPSG:4326"
            or row.attrs.get("temporal_semantics")!="instantaneous"
            or {"z","height","pressure","pressure_unit","elevation_unit"}&set(row)
            or not row.split.isin({"train","validation"}).all()
            or any(row[role].astype(str).str.strip().str.casefold().isin(_PROTECTED).any()
                   for role in _ROLE_LABELS if role in row and role!="split")
            or ("source_role" in row and not row.source_role.astype(str).str.strip().str.casefold().isin(MEASURED).all())
            or row.station_id.isna().any() or row.station_id.astype(str).str.strip().eq("").any()
            or not row.station_id.astype(str).str.strip().str.casefold().is_unique
            or row.duplicated(["latitude","longitude"]).any()
            or not row.qc_flag.eq("VALID").all() or not np.isfinite(row[["latitude","longitude","value"]].to_numpy(float)).all()
            or set(row.variable)!={f.attrs.get("physical_variable")} or set(row.unit)!={f.attrs.get("units")}):
        raise SchemaError("Station RF→QA requires separate measured development fitting and weighting stations, never protected rows")
    from .open_source_stations import verified_station_epoch
    if verified_station_epoch(row,replace(context,observations=row))!=f.time.values:
        raise SchemaError("Station RF→QA independent QA measurements must match the actual UTC instant")
    if not row.latitude.between(float(f.lat.min()),float(f.lat.max())).all() or not row.longitude.between(float(f.lon.min()),float(f.lon.max())).all():
        raise SchemaError("Station RF→QA needs all independent measurements in the verified model footprint")
    loc=replace(context,observations=row,auxiliaries=(),parameters={**context.parameters,
        "observation_crs":"EPSG:4326","require_verified_quality_observations":True})
    after=cohort_receipt(loc,row)
    if (after["source_fingerprint"] in origin|{before["source_fingerprint"],before["covariate_fingerprint"]}
            or set(after["station_keys"]) & set(before["station_keys"])):
        raise SchemaError("Station RF→QA measured source, station IDs and places must be disjoint from A fitting")
    return loc,dict(verified_live_joint_RF_background=event.method==JOINT,
                    verified_live_station_RF_background=event.method,disjoint_original_quality_observations=True,
                    quality_measured_epoch=str(f.time.values))
