"""Scope observed residuals to exactly verified live native model products."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _PROTECTED, _ROLE_LABELS, _identity, _protected
from .raster_reconstruction_task import _utc_declared

LINEAR="station.metpy_linear"
CRESSMAN="station.metpy_cressman"
SELECT="bridge.select_time"
BILINEAR_ALIAS="spatial.regrid.bilinear"
BILINEAR="spatial.bilinear"
FFILL="baseline.temporal_ffill"
from .station_live_drift import EXTRA, BARNES, UNIVERSAL, REGRESSION, ORDINARY_RASTER, expected as extra_field
from .station_more_verified_backgrounds import UNITS,AREA,AREA_ALIAS,RESIDUAL,COARSE,HOUR_NEAREST,HOUR_LINEAR,STAY,transformed
CLIP="constraint.series_nonnegative"
CALENDAR="baseline.temporal_calendar_knn"

NATIVE_EDGES={LINEAR:{SELECT,BILINEAR_ALIAS,AREA,CLIP},CRESSMAN:{BILINEAR,BILINEAR_ALIAS},
    BARNES:{UNITS,HOUR_NEAREST,AREA_ALIAS,COARSE},UNIVERSAL:{HOUR_NEAREST,ORDINARY_RASTER,AREA},REGRESSION:{RESIDUAL,HOUR_LINEAR,CALENDAR,COARSE},
    "station.pykrige_ordinary":{FFILL}}
for _b,_a in EXTRA.items():
    NATIVE_EDGES.setdefault(_b,set()).update(_a)


def surface(ds,f,*,cube):
    order=("time","lat","lon") if cube else ("lat","lon")
    if (f is None or f.dims!=order or set(f.coords)!={"time","lat","lon"} or
            f.time.dims!=(("time",) if cube else ()) or f.time.dtype.kind!="M"
            or np.isnat(f.time.values).any() or not _utc_declared(ds,f)
            or not _identity(ds) or ds.attrs.get("crs")!="EPSG:4326"
            or ds.attrs.get("source_role") not in {"model_estimate","forecast","simulation"}
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"model_estimate","forecast","simulation"}
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or not all(f.attrs.get(k) for k in ("physical_variable","physical_definition","units"))
            or any(k in ds for k in ("time_bounds","time_bnds")) or f.time.encoding.get("bounds") or f.time.attrs.get("bounds")
            or _protected(ds.attrs,f.attrs,f.time.attrs) or f.dtype.kind not in "fiu" or f.size>385_000
            or str(ds.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or any(str(a.get("protected","")).strip().casefold() in {"1","yes","true"} for a in (ds.attrs,f.attrs))):
        raise SchemaError("Measured residuals need an identified original physical WGS84 surface model at real UTC instants, not a profile, interval, station or held field")
    for key in (*_ROLE_LABELS,"dataset_split","protected"):
        if key in ds.variables and key!=f.name:
            labels=ds[key]
            if labels.size>385_000 or (set(np.char.lower(np.char.strip(labels.values.astype(str))).ravel()) &
                  (_PROTECTED if key!="protected" else {"true","1","yes"})):
                raise SchemaError("Model background includes held or protected data")
    for axis,limit in (("lat",90),("lon",180)):
        x=f[axis].values
        if x.dtype.kind not in "fiu" or x.ndim!=1 or len(x)<3 or not np.isfinite(x).all() or not (np.diff(x)>0).all() or max(abs(x))>limit:
            raise SchemaError("Measured residuals need actual increasing WGS84 model centres")
    if cube and (not 1<=f.time.size<=24 or not (np.diff(f.time.values)>np.timedelta64(0,"ns")).all()):
        raise SchemaError("Measured residuals need a bounded unique increasing UTC axis")
    return f


def _genuine_donor(ctx,orig,live,f,selected,epoch,op):
    from .temporal_native_grid import recover_native_hourly

    audit=ctx.sources[0].history[-1].parameters
    index=pd.DatetimeIndex(f.time.values).get_indexer([pd.Timestamp(epoch)])[0]
    name=f.attrs.get("recovery_mask")
    mask=live.get(name)
    if (index<0 or not audit.get("native_hourly_grid") or not audit.get("exact_hourly_UTC")
            or audit.get("retained_values_unchanged") is not True or audit.get("temporal_extrapolation") is not False
            or audit.get("remaining_missing")!=0 or type(audit.get("filled")) is not int or audit["filled"]<1
            or mask is None or mask.dims!=f.dims or not np.isin(mask,[0,1]).all() or not np.any(mask.values[index])):
        raise SchemaError("Ordinary residual requires the actual modeled filled cells at B's independently measured UTC")
    before=replace(ctx,sources=(orig,),observations=None)
    if op in {HOUR_NEAREST,HOUR_LINEAR} and (np.any(np.isfinite(orig.dataset[ctx.variable].values[index]) & mask.values[index].astype(bool))
            or orig.dataset[ctx.variable].attrs.get("recovery_mask")):
        raise SchemaError("Nearest residual requires exactly its own actual recovered cells, never earlier modeled values as raw anchors")
    old=recover_native_hourly(before,op.rsplit("_",1)[1],op)
    expectation=old.data.dataset
    if (not np.array_equal(expectation[ctx.variable],f) or not np.array_equal(expectation[name],mask)
            or not np.array_equal(expectation.time,f.time) or old.report!=audit):
        raise SchemaError("Station residual requires actual original modeled forward-fill or nearest donors")
    # The mask is still layer-specific provenance, never a table of observations.
    return selected


def checked_plane(context,parent,original,rows,peer=None):
    bundle=context.sources[0]
    live=bundle.dataset
    v=context.variable
    op=parent["algorithm"]
    iff=op in {FFILL,HOUR_NEAREST,HOUR_LINEAR}
    stack=op in {SELECT,CLIP,CALENDAR} or iff
    hist=bundle.history
    approved_history=bool(len(hist)==1 and ((op in {BILINEAR,BILINEAR_ALIAS}
        and hist[0].method==BILINEAR_ALIAS and hist[0].parameters.get("method")=="bilinear"
        and hist[0].parameters.get("variable")==v)
        or (stack and hist[0].method==op and hist[0].parameters==parent.get("report"))))
    if (not approved_history and op not in {UNITS,AREA,AREA_ALIAS,RESIDUAL,COARSE} and not any(op in a for a in EXTRA.values())) or not _identity(original) or _identity(original)!=_identity(live):
        raise SchemaError("Measured residual requires an actual live registered producer, not exported or detached data")
    o=surface(original,original.get(v),cube=stack)
    if (not iff and op!=CALENDAR and not np.isfinite(o).all()) or (stack and len(o.time)<3):
        raise SchemaError("Measured residual requires original finite anchors with actual distinct dates")
    f=surface(live,live.get(v),cube=stack)
    key=sorted(set(pd.to_datetime(rows.time)))
    if len(key)!=1 or set(rows.unit)!={f.attrs["units"]} or set(rows.variable)!={f.attrs["physical_variable"]}:
        raise SchemaError("Measured residual must use independently measured rows at one matching physical quantity, unit and UTC")
    epoch=key[0].to_datetime64()
    if any(o.attrs.get(k)!=f.attrs.get(k) for k in (("physical_variable","physical_definition") if op==UNITS else ("units","physical_variable","physical_definition"))):
        raise SchemaError("Live A changed the original variable or units")
    if stack:
        if (op==SELECT and f.time.size!=1 or epoch not in f.time.values
                or not all(np.array_equal(o[a],f[a]) for a in ("lat","lon"))):
            raise SchemaError("A and independently measured B need one actual matching selected UTC epoch on the exact retained geometry")
        plane=live.sel(time=epoch)
        if op==SELECT:
            if (hist[0].parameters.get("method")!="exact labelled subset" or hist[0].parameters.get("interpolated") is not False
                    or not np.array_equal(o.sel(time=epoch),plane[v])):
                raise SchemaError("Measured residual requires actual selected original model numbers")
        elif op in {CLIP,CALENDAR}:
            from .station_c13_hourly_backgrounds import verify_timed_parent

            verify_timed_parent(context,op,o,f,live,parent,rows,epoch)
        else:
            from ecodata.core.schemas import EcoDataBundle

            plane=_genuine_donor(context,EcoDataBundle(original),live,f,plane,epoch,op)
    else:
        if (not np.array_equal(o.time,f.time) or not np.array_equal(f.time,epoch)
                or (op not in STAY and not any(op in a for a in EXTRA.values()) and all(np.array_equal(o[k],f[k]) for k in ("lat","lon")))
                or any(float(f[k].min())<float(o[k].min()) or float(f[k].max())>float(o[k].max()) for k in ("lat","lon"))):
            raise SchemaError("Bilinear residual background needs actual distinct in-domain A geometry at B's true UTC")
        if op in {UNITS,AREA,AREA_ALIAS,RESIDUAL,COARSE}:
            if op in STAY and not all(np.array_equal(o[k],f[k]) for k in ("lat","lon")):
                raise SchemaError("The original verified physical transform must preserve its actual raster axes")
            expected=transformed(context,o,f,original,rows,parent,peer)
        else:
            expected=(o.interp(lat=f.lat,lon=f.lon).values if op in {BILINEAR,BILINEAR_ALIAS}
                      else extra_field(context,o,f,original,rows,parent))
        if not np.allclose(f.values,expected,atol=1e-8,rtol=0):
            raise SchemaError("Measured residual or drift needs the actual live model values without extension")
        plane=live
    # Use only actual model values in calculations and never carry an input
    # recovery mask as if it described independently measured B points.
    field=plane[v].copy()
    field.attrs={k:x for k,x in field.attrs.items() if k not in {"recovery_mask","ancillary_variables","uncertainty_variable"}}
    field.attrs["spatial_semantics"]="grid_estimate"
    if op==COARSE:
        # An estimated cell mean is here a numerical predictor at its centre,
        # not a measured point and not a different cell's true area.
        field.attrs.pop("cell_methods",None)
        field.attrs["spatial_support_basis"]="verified constrained native model means used only as centre predictors"
        field.attrs["source_role"]="model_estimate"
    plane=field.to_dataset().assign_attrs(live.attrs)
    return replace(context,sources=(replace(bundle,dataset=plane),))


def report_support(result,original,parent,variable):
    """Retain the fitted provenance without promoting model rows to instruments."""
    producer=parent.get("algorithm")
    if producer not in NATIVE_EDGES.get(result.algorithm_id,()) or not result.report.get("parent_numeric_values_used"):
        return result
    ds=result.data.dataset
    report={**result.report,"model_background_clock":str(ds.time.values),"raw_station_values_kept_distinct":True,
            "point_measurements_created":False,"independent_measured_residual_proof":producer}
    ds.attrs.update(station_residual_background_producer=producer,point_measurements_created=0)
    if producer in {AREA,AREA_ALIAS}:
        report["modeled_areal_values_used_as_covariate_not_measured_points"]=True
        ds.attrs["background_represents_modeled_cell_means_not_station_measurements"]=1
    if producer in {CLIP,CALENDAR}:
        from .station_c13_hourly_backgrounds import evidence_at_epoch

        k,n=evidence_at_epoch(original.dataset,ds.time.values,variable,producer,parent)
        report[k]=n
        ds.attrs[k]=n
    if producer in {FFILL,HOUR_NEAREST,HOUR_LINEAR}:
        from .temporal_native_grid import DIMS

        src=original.dataset
        field=src.get(variable)
        if field is None or field.dims!=DIMS or field.attrs.get("recovery_mask") not in src:
            raise SchemaError("Missing scoped forward-fill model evidence")
        mask=src[field.attrs["recovery_mask"]].sel(time=ds.time.values)
        # This records actual model support without assigning any model origin
        # or estimate to the independent sensor cohort.
        count=int(mask.sum())
        method={FFILL:"forward",HOUR_NEAREST:"nearest",HOUR_LINEAR:"linear"}[producer]
        key=f"actual_original_model_cells_{method}_filled_at_b_utc"
        report[key]=count
        ds.attrs[key]=count
    history=result.data.history
    if history and history[-1].method==result.algorithm_id:
        history=history[:-1]+(replace(history[-1],parameters=report),)
    return replace(result,data=replace(result.data,history=history),report=report)
