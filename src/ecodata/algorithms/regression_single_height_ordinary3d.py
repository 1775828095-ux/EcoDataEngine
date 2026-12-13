"""Insert one actually regressed metre plane into an independently verified native profile."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .ordinary3d_native_background import _field,bind_verified_profile
from .open_source_stations import training_station_keys,verified_station_epoch
from .workflow_station_ports import MEASURED

A="station.pykrige_regression"
B="station.pykrige_ordinary3d"
PROFILE="ordinary3d_independent_native_metre_profile"
OBS="ordinary3d_distinct_raw_measurements"
TARGET="ordinary3d_independent_metre_target"
STAGE="_executor_actual_regression_metre_stage"
BOUND="_verified_regression_single_metre_plane"


def compile_stages(rows,context):
    if not any(k in context.parameters for k in (PROFILE,OBS,TARGET)):
        return {}
    for key,b in rows.items():
        if b["operation"]!=B or len(b["parents"])!=1:
            continue
        prev,=b["parents"];a=rows[prev]
        if (a["operation"]==A and len(a["parents"])==1 and rows[a["parents"][0]]["operation"]=="source"
                and sum(prev in q["parents"] for q in rows.values())==1):
            return {prev:"fit",key:"residual"}
    raise SchemaError("The approved independent metre profile requires live Regression to Ordinary3D graph, not a detached estimate")


def _afit(context):
    c=context
    a=c.observations
    if (not isinstance(a,pd.DataFrame) or not _identity(a) or len(a)>96 or len(a)<8
            or a.attrs.get("source_role") not in MEASURED or a.attrs.get("crs")!="EPSG:4326"
            or a.attrs.get("temporal_semantics")!="instantaneous" or not a.attrs.get("vertical_datum")
            or _protected(a.attrs) or str(a.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(a.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or not {"station_id","latitude","longitude","value","unit","z","elevation_unit","variable","time","qc_flag","split"}<=set(a)
            or not a.split.eq("train").all() or not a.qc_flag.eq("VALID").all() or a.station_id.isna().any()
            or a.station_id.astype(str).str.strip().eq("").any()
            or a.station_id.astype(str).str.strip().str.casefold().duplicated().any()
            or a.duplicated(["latitude","longitude"]).any()
            or any(a[k].astype(str).str.strip().str.casefold().isin(
                 _PROTECTED if k!="protected" else {"1","true","yes"}).any()
                 for k in (*_ROLE_LABELS,"dataset_split","protected") if k in a)
            or "pressure" in a or "pressure_unit" in a
            or not all(pd.api.types.is_numeric_dtype(a[k]) and np.isfinite(a[k]).all()
                       for k in ("z","latitude","longitude","value"))
            or a.z.nunique()!=1 or not a.elevation_unit.eq("m").all()
            or ("source_role" in a and not a.source_role.astype(str).str.casefold().isin(MEASURED).all())):
        raise SchemaError("Regression before Ordinary3D needs original independent A instruments with one actual measured metre height and datum")
    from .gp_observation_interpolation_parent import _collateral

    dem=_collateral(c)
    if not dem or _identity(a)==dem:
        raise SchemaError("Regression must retain its distinct original static metre DEM, not B's observations or the native profile")
    return a,float(a.z.iloc[0]),a.attrs["vertical_datum"],dem


def before_a(c):
    from .live_station_residual_surface import surface

    a,height,datum,dem=_afit(c)
    source=c.sources[0].dataset
    f=surface(source,source.get(c.variable),cube=False)
    if (_identity(source) in {_identity(a),dem}
            or source.attrs.get("vertical_datum")!=datum or source.attrs.get("reference_height_m")!=height
            or verified_station_epoch(a,c)!=f.time.values or set(a.unit)!={f.attrs["units"]}
            or set(a.variable)!={f.attrs["physical_variable"]}):
        raise SchemaError("Regression actual observations must agree with the original surveyed metre plane, physical units and UTC")
    return c


def bind(c,parent):
    from .live_station_residual_surface import surface

    a,height,datum,dem=_afit(c)
    original=c.sources[0];ds=original.dataset;f=surface(ds,ds.get(c.variable),cube=False)
    proof=parent.get("report") or {}; event=original.history[-1] if original.history else None
    origin=_identity(ds)
    if (parent.get("algorithm")!=A or event is None or event.method!=A or event.parameters!=proof
            or not (proof.get("auxiliary_used") and proof.get("training_count")==len(a)
                     and proof.get("dropped_records")==0 and proof.get("outside_station_hull_fraction")==0)
            or proof.get("verified_observation_epoch")!=str(f.time.values) or
            proof.get("training_station_keys")!=training_station_keys(a,c)
            or ds.attrs.get("vertical_datum")!=datum or ds.attrs.get("reference_height_m")!=height
            or f.attrs.get("source_role")!="model_estimate" or not np.isfinite(f).all()):
        raise SchemaError("Ordinary3D requires the actual live measured Regression plane with verified original metre datum and UTC")
    p=c.parameters
    raw=p.get(PROFILE);obs=p.get(OBS);target=p.get(TARGET)
    if not isinstance(raw,xr.Dataset) or not isinstance(obs,pd.DataFrame):
        raise SchemaError("Regression to 3D needs original native same-datum metre profile and independent truly 3D measurements")
    profile,d=_field(raw,c.variable)
    if (d!=datum or _identity(raw) in {origin,dem,_identity(a),_identity(obs)}
            or _identity(obs) in {origin,dem,_identity(a)}
            or str(raw.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(raw.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or not np.isin(height,profile.z.values) or profile.z.size<3
            or not all(np.array_equal(profile[k],f[k]) for k in ("lat","lon","time"))
            or any(profile.attrs.get(k)!=f.attrs.get(k) for k in ("physical_variable","units","temporal_semantics","physical_definition"))
            or c.model_constraints.get("require_uncertainty") or p.get("require_uncertainty")):
        raise SchemaError("Native profile must be independent, contain the actual A metre layer, and share the true physical quantity, UTC and same datum")
    if (not {"station_id","latitude","longitude"}<=set(obs)
            or set(training_station_keys(a,c)) & set(training_station_keys(obs,c))):
        raise SchemaError("A actual planar instruments and B 3D measured sites must be physically disjoint")
    if str(obs.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED or str(obs.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}:
        raise SchemaError("Regression to Ordinary3D cannot borrow protected measured profiles")
    values=profile.values.copy()
    at=int(np.flatnonzero(profile.z.values==height)[0])
    values[at]=f.values
    verified=raw.copy(deep=False);verified[c.variable]=profile.copy(data=values)
    verified.attrs.update(source_role="model_estimate")
    verified[c.variable].attrs.update(source_role="model_estimate")
    ctx=replace(c,sources=(replace(original,dataset=verified),),observations=obs,auxiliaries=(),
           parameters={**p,"target_grid":target,BOUND:height})
    return bind_verified_profile(ctx,verified[c.variable],datum,A,{origin,dem,_identity(a),_identity(raw)})
