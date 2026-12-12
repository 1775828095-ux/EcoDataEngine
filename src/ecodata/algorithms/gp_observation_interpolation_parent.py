"""Actual surface station interpolation followed by a genuinely second measured GP fit."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.io.structures import table_dataset, table_frame
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .pressure_plane import _utc_snapshot
from .workflow_station_ports import MEASURED, checked_observation_parent

RESOURCE = "gp_independent_station_observations"
PARENTS = frozenset({"fusion.idw", "station.metpy_natural_neighbor", "station.pykrige_regression"})
RECEIPT = "_verified_interpolation_station_fit"
FOREST_SURFACE = frozenset({"station.metpy_barnes", "station.metpy_linear", "station.pykrige_ordinary", "fusion.idw"})
BACKGROUND_RF = "fusion.station_rf_background"
DIRECT_BACKGROUND_KEY = "_executor_live_background_rf_gp"
DIRECT_BACKGROUND = object()
RF = frozenset({BACKGROUND_RF, "fusion.station_rf_joint", "fusion.station_rf_weather"})


def _collateral(context):
    """Only an independently identified static elevation layer belongs to regression A."""
    if len(context.auxiliaries)!=1 or len(context.auxiliaries[0].data_vars)!=1:
        return ""
    file=context.auxiliaries[0]
    field=next(iter(file.data_vars.values()))
    identity=_identity(file)
    if (not identity or file.attrs.get("crs")!="EPSG:4326" or field.dims!=("lat","lon")
            or set(field.coords)!={"lat","lon"} or field.attrs.get("physical_variable") not in {"altitude","elevation"}
            or field.attrs.get("units")!="m" or _protected(file.attrs,field.attrs) or field.size>2_000_000
            or not np.isfinite(field.values).all()):
        return ""
    return identity


def attest(context, source, role, train, epoch, *, dropped, axes):
    """Emit only an identity fingerprint and hashed verified original station sites."""
    raw=context.observations
    field=source.get(context.variable)
    if (role not in PARENTS | FOREST_SURFACE | {"station.metpy_cressman"} or epoch is None or dropped or axes!=("lat","lon")
            or field is None or source.attrs.get("crs")!="EPSG:4326" or len(train)>250
            or not isinstance(raw,pd.DataFrame) or not _identity(raw) or _identity(raw)==_identity(source)
            or raw.attrs.get("source_role") not in MEASURED or raw.attrs.get("crs")!="EPSG:4326"
            or not raw.attrs.get("temporal_semantics")=="instantaneous"
            or context.parameters.get("observation_crs")!="EPSG:4326"
            or {"z","pressure","height","elevation_unit"} & set(raw)
            or not {"station_id","time","variable","qc_flag","unit","split"}<=set(raw)
            or len(train)!=len(raw) or not raw.split.eq("train").all() or not raw.qc_flag.eq("VALID").all()
            or raw.station_id.isna().any() or raw.station_id.astype(str).str.strip().eq("").any()
            or not raw.station_id.is_unique or not field.attrs.get("physical_variable")
            or set(raw.variable)!={field.attrs["physical_variable"]} or set(raw.unit)!={field.attrs.get("units")}
            or _protected(raw.attrs,source.attrs,field.attrs)
            or any(raw[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in raw)
            or ("source_role" in raw and not raw.source_role.str.strip().str.casefold().isin(MEASURED).all())):
        return None
    if role!="station.pykrige_regression" and context.auxiliaries:
        return None
    second=_collateral(context) if role=="station.pykrige_regression" else None
    if role=="station.pykrige_regression" and (not second or second in {_identity(raw),_identity(source)}):
        return None
    return {**cohort_receipt(context,train),
            "regression_elevation_fingerprint":sha256(second.encode()).hexdigest() if second else None}


def scope(context):
    """Validate the distinct B measured role before any GP numerical fit."""
    bundle,=context.sources
    ds=bundle.dataset; f=ds.get(context.variable)
    event=bundle.history[-1] if bundle.history else None
    op=event.method if event else ""
    if op not in PARENTS and op not in RF:
        archive=ds.attrs.get("station_interpolation_origin") in PARENTS or ds.attrs.get("algorithm_id") in PARENTS | RF
        archive = archive or str(ds.attrs.get("fusion_method","")).casefold()=="idw"
        if archive or RESOURCE in context.parameters:
            raise SchemaError("Distinct interpolation-to-GP needs the actual live surface station fit, not an archived raster or another algorithm")
        return context,None
    if op==BACKGROUND_RF and context.parameters.get(DIRECT_BACKGROUND_KEY) is not DIRECT_BACKGROUND:
        raise SchemaError("Background RF-to-GP needs the actual live surface station fit in this graph, not a detached forest")
    from .station_rf_edk_epoch import FIT as RF_FIT, _fingerprint
    from .station_rf_native_roles import CLOCK as RF_CLOCK

    before=event.parameters.get(RF_FIT if op in RF else RECEIPT)
    if op=="fusion.idw" and not before:
        site=event.parameters.get("uncertainty_measured_source_id")
        keys=event.parameters.get("training_station_keys")
        raw_a=context.observations
        if (site and keys and isinstance(raw_a,pd.DataFrame) and _identity(raw_a)==site.strip().casefold()):
            # Use the IDW's original proven training keys rather than accepting
            # a new table as proof that different stations fitted the model.
            verified=attest(context,ds,op,raw_a,event.parameters.get("verified_observation_epoch"),
                            dropped=0,axes=("lat","lon"))
            if verified and verified["station_keys"]==keys:
                before=verified
    if (not isinstance(before,dict) or not before.get("station_keys") or not before.get("source_fingerprint")
            or f is None or f.dims!=("lat","lon") or set(f.coords)!={"lat","lon","time"}
            or min(f.shape)<3 or f.size>180_000 or not np.isfinite(f.values).all()
            or ds.attrs.get("crs")!="EPSG:4326" or _protected(ds.attrs,f.attrs)
            or f.attrs.get("source_role")!="model_estimate"
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}):
        raise SchemaError("Distinct interpolation-to-GP needs a genuine finite 2D modeled centre estimate and actual original fitter cohort")
    _utc_snapshot(ds,f)
    if (event.parameters.get(RF_CLOCK if op in RF else "verified_observation_epoch")!=str(ds.time.values)
            or f.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in ds or "time_bnds" in ds
            or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")):
        raise SchemaError("Distinct interpolation-to-GP needs the actual same UTC surface instant")
    raw=context.parameters.get(RESOURCE)
    if isinstance(raw,pd.DataFrame) and raw.attrs.get("crs"):
        attrs=dict(raw.attrs)
        if "time" in raw and isinstance(raw.time.dtype,pd.DatetimeTZDtype):
            raw=raw.assign(time=raw.time.map(lambda t:t.isoformat()))
        raw=table_dataset(raw,crs=attrs["crs"]).assign_attrs(attrs)
    if (not isinstance(raw,xr.Dataset) or not _identity(raw) or _identity(raw)==_identity(ds)
            or _protected(raw.attrs) or {"pressure","pressure_unit","z","elevation_unit","height"} & set(raw.variables)
            or "value" not in raw or not 3<=raw.value.size<=250):
        raise SchemaError("Distinct interpolation-to-GP requires separate original measured surface stations (not reused or height/pressure locked data)")
    if (_protected(raw.value.attrs) or any(
            raw[key].dims not in ((),raw.value.dims)
            or np.isin(np.char.lower(np.char.strip(raw[key].values.astype(str))),list(_PROTECTED)).any()
            for key in _ROLE_LABELS if key in raw)):
        raise SchemaError("Distinct interpolation-to-GP cannot fit protected station partitions")
    checked=checked_observation_parent(raw,field_metadata={})
    from pyproj import CRS
    if not CRS.from_user_input(checked.attrs["crs"]).equals(CRS.from_epsg(4326),ignore_axis_order=True):
        raise SchemaError("Distinct interpolation-to-GP needs a verified same WGS84 cohort")
    rows=table_frame(checked)
    rows.attrs.update(checked.attrs)
    if (len(rows)!=raw.value.size or set(rows.unit)!={f.attrs.get("units")}
            or set(rows.variable)!={f.attrs.get("physical_variable")}):
        raise SchemaError("Distinct interpolation-to-GP needs finite valid rows of the same quantity and unit")
    if not pd.to_datetime(rows.time).eq(pd.Timestamp(ds.time.values)).all():
        raise SchemaError("Distinct interpolation-to-GP needs the exact independent measured epoch")
    if op in RF:
        if (len(context.auxiliaries)!=1 or not before.get("covariate_fingerprint")
                or _fingerprint(context.auxiliaries[0])!=before["covariate_fingerprint"]
                or _fingerprint(raw)==before["covariate_fingerprint"]
                or raw.attrs.get("temporal_semantics")!="instantaneous"
                or rows.station_id.astype(str).str.strip().str.casefold().duplicated().any()
                or rows.duplicated(["latitude","longitude"]).any()):
            raise SchemaError("Station RF-to-GP needs one live forest, its checked A-only covariates, and original distinct UTC stations")
    elif context.auxiliaries:
        source=_collateral(context)
        key=sha256(source.encode()).hexdigest() if source else None
        if (op!="station.pykrige_regression" or not key or
                key!=before.get("regression_elevation_fingerprint") or source==_identity(raw)):
            raise SchemaError("Distinct interpolation-to-GP cannot use an unverified substitute auxiliary drift")
    local=replace(context,observations=rows,auxiliaries=(),
                  parameters={**context.parameters,"observation_crs":"EPSG:4326"})
    after=cohort_receipt(local,rows)
    if after["source_fingerprint"]==before["source_fingerprint"] or set(after["station_keys"]) & set(before["station_keys"]):
        raise SchemaError("Distinct interpolation-to-GP measured source, station IDs and actual locations must be disjoint from A fitting")
    return local,dict(verified_observation_epoch=str(ds.time.values),
                      independently_measured_interpolation_parent=op,disjoint_original_surface_fit=True)
