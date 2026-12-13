"""Run the true single-site calendar kernel for each matched, originally measured site."""
from dataclasses import replace

import numpy as np
import xarray as xr
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

from .contracts import AlgorithmResult
from .native_nearest_edk import _PROTECTED,_ROLE_LABELS,_identity,_protected
from .live_station_residual_surface import surface
from .station_series import _regular_times,prepare_station_history
from .station_c13_hourly_backgrounds import CALENDAR_RECEIPT,CALENDAR_MASK

A="baseline.temporal_calendar_knn"
B="station.pykrige_regression"
HISTORY="native_calendar_independent_prior_surveyed_station_network"
KEY="_executor_native_calendar_matches_observed_grid_centres"


def compile_stages(rows,ctx):
    if ctx.parameters.get(HISTORY) is None:
        return set()
    for k,r in rows.items():
        if r["operation"]!=B or len(r["parents"])!=1:
            continue
        a=r["parents"][0];n=rows[a]
        if n["operation"]==A and len(n["parents"])==1 and rows[n["parents"][0]]["operation"]=="source":
            return {a}
    raise SchemaError("Native calendar-to-Regression needs the actual live per-site model recovery, not an archived raster")


def recorded_site_keys(h):
    if (not isinstance(h,xr.Dataset) or not _identity(h) or not {"latitude","longitude","site"}<=set(h.coords)
            or h.site.dims!=("site",) or any(h[k].dims!=("site",) or h[k].dtype.kind not in "fiu"
                                             or not np.isfinite(h[k]).all() for k in ("latitude","longitude"))):
        raise SchemaError("Calendar needs an actual earlier surveyed multisite network, not a single repeated coordinate")
    names=np.char.lower(np.char.strip(h.site.values.astype(str)))
    coords=[f"{y:.9f},{x:.9f}" for y,x in zip(h.latitude.values,h.longitude.values)]
    if (len(names)!=len(set(names)) or len(coords)!=len(set(coords)) or not 2<=len(names)<=24
            or np.isin(names,["","nan","none","<na>"]).any()):
        raise SchemaError("Earlier surveyed pressure-free sites must be independently identified with distinct actual WGS84 locations")
    return dict(zip(names.tolist(),coords,strict=True))


def assess_raw(ctx):
    bundle,=ctx.sources;d=bundle.dataset;v=ctx.variable;field=surface(d,d.get(v),cube=True)
    h=ctx.parameters.get(HISTORY);keys=recorded_site_keys(h)
    m=h.get(v)
    dates=_regular_times(d,field,np.timedelta64(1,"h"))
    if (bundle.history or ctx.observations is not None or ctx.auxiliaries or ctx.validation_reference is not None
            or ctx.parameters.get("allow_training") is not True or field.attrs.get("spatial_semantics")!="grid_estimate"
            or field.attrs.get("physical_variable")!="air_temperature" or field.attrs.get("units")!="K" or np.isinf(field).any()
            or not 3<=len(dates)<=24 or field.size>8192 or field.attrs.get("ancillary_variables")
            or field.attrs.get("recovery_mask") or field.attrs.get("uncertainty_variable")
            or ctx.parameters.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty")
            or m is None or m.dims!=("time","site") or not np.isfinite(m).all()
            or h.attrs.get("source_role") not in {"measured","observation","station_observations"}
            or h.attrs.get("split")!="train" or str(h.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(h.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or h.attrs.get("crs")!="EPSG:4326" or _protected(h.attrs,m.attrs,*(a.attrs for a in h.coords.values()))
            or h.attrs.get("ecodata_resource_for")!=d.attrs.get("source_id") or _identity(h)==_identity(d)
            or h.attrs.get("ecodata_resource_variable")!=v or not 8*24<=m.time.size<=70*24
            or any(m.attrs.get(k)!=field.attrs.get(k) for k in ("physical_variable","physical_definition","units","temporal_semantics"))
            or m.attrs.get("spatial_semantics")!="point" or set(m.coords)!={"time","site","latitude","longitude"}
            or set(h.data_vars)!={v,"qc_flag"} or h.qc_flag.dims!=m.dims or not (h.qc_flag=="VALID").all()
            or h.time.attrs.get("bounds") or h.time.encoding.get("bounds")):
        raise SchemaError("Calendar requires real screened earlier measured site histories and a bounded original native hourly temperature model, not held sites")
    prior=_regular_times(h,m,np.timedelta64(1,"h"))
    if prior[-1]>=dates[0] or not np.array_equal(prior,prior.astype("datetime64[h]")) or not np.array_equal(dates,dates.astype("datetime64[h]")):
        raise SchemaError("Calendar histories must be strictly earlier on the same genuine UTC hourly clock")
    mask=np.isnan(field.values)
    cells=np.transpose(np.where(mask.any(axis=0)))
    if len(cells)<2 or len(cells)>24 or int(mask.sum())>96 or np.any(mask.all(axis=0)):
        raise SchemaError("Calendar network requires actual temporal gaps at multiple original model centres with unchanged original anchors")
    needed={}
    for j,k in cells:
        y,x=field.lat.values[j],field.lon.values[k]
        idx=np.flatnonzero(np.isclose(h.latitude.values,y,atol=1e-10,rtol=0)&np.isclose(h.longitude.values,x,atol=1e-10,rtol=0))
        if idx.size!=1:
            raise SchemaError("Every missing model cell must be exactly colocated with its own earlier surveyed station; never make station positions")
        needed[(j,k)]=int(idx[0])
    if len(set(needed.values()))!=len(needed):
        raise SchemaError("A single station cannot scaffold multiple independent model grid cells")
    return h,field,mask,keys,needed


def compute(ctx,plugin,prepared):
    h,f,mask,keys,needed=prepared;original=ctx.sources[0];d=original.dataset;v=ctx.variable
    values=f.values.copy()
    for (j,k),i in needed.items():
        y,x=float(f.lat[j]),float(f.lon[k]);sid=str(h.site.values[i]).strip()
        site=dict(lat=y,lon=x,entity_id=sid,crs="EPSG:4326")
        def point(series,dates,attrs,props):
            return xr.Dataset({v:(("time",),series,props)},coords={"time":dates,"lat":y,"lon":x},
                        attrs={**attrs,"entity_id":sid,"station_id":sid,"time_basis":"UTC","crs":"EPSG:4326"})
        native=point(values[:,j,k],d.time,d.attrs,{**f.attrs,"spatial_semantics":"point","source_role":"simulation"})
        earlier=point(h[v].values[:,i],h.time,h.attrs,dict(h[v].attrs))
        p={k:q for k,q in ctx.parameters.items() if k not in {HISTORY,"prior_resources","entity_history","training_reference"}}
        p.update(prior_resources={"training_reference":earlier},verified_station_target=site,allow_training=True)
        local=prepare_station_history(replace(ctx,sources=(EcoDataBundle(native),),parameters=p))
        r=plugin.run(local);after=r.data.dataset[v].values
        if (r.report.get("method")!="calendar_knn" or r.report.get("remaining_missing")!=0
                or not np.array_equal(after[~mask[:,j,k]],values[:,j,k][~mask[:,j,k]])):
            raise SchemaError("Expected actual calendar KNN on targeted one-site series without changing original valid hours")
        values[:,j,k]=after
    out=d.copy(deep=False)
    support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
         areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    out[v]=f.copy(data=values);out[v].attrs.update(support,recovery_mask=CALENDAR_MASK)
    out[CALENDAR_MASK]=(f.dims,mask.astype("uint8"))
    out.attrs.update(support,earlier_history_source=_identity(h))
    report={CALENDAR_RECEIPT:True,"method":"calendar_knn","actual_original_calendar_sites":keys,
         "original_matched_recovered_cells":int(mask.sum()),"native_lattice_restored_without_measured_rows_created":True,
         "earlier_observation_source":_identity(h),"retained_original_values":True}
    return AlgorithmResult(EcoDataBundle(out,(TransformRecord(A,report,f.size,out[v].size),)),A,report)
