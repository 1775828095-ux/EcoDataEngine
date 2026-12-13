"""Actual original UTC-window model and independent measured mean residuals."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.io.structures import table_dataset,table_frame
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .contracts import AlgorithmResult
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from . import semantic_interval_residual as intervals

A=intervals.A
B="station.metpy_barnes"
RESOURCE="barnes_original_independent_measured_window_means"
KEY="_executor_semantic_interval_barnes_stage"
REGRESSION="station.pykrige_regression"
REG_RESOURCE="regression_original_independent_measured_window_means"
REG_KEY="_executor_semantic_interval_regression_stage"


def compile_stages(rows,ctx,*,consumer=B,role=RESOURCE):
    if ctx.parameters.get(role) is None:
        return {}
    for b,r in rows.items():
        if r["operation"]!=consumer or len(r["parents"])!=1:
            continue
        a,=r["parents"];p=rows[a]
        if p["operation"]==A and len(p["parents"])==1 and rows[p["parents"][0]]["operation"]=="source":
            return {a:("prepare",None),b:("consume",int(rows[p["parents"][0]]["parameters"]["source"][6:]))}
    raise SchemaError("Station windows require actual live semantic resampling, not a saved or relabelled raster")


def _table(q,f):
    time=("time","interval_start","interval_end")
    if isinstance(q,pd.DataFrame):
        if not 10<=len(q)<=16384:
            raise SchemaError("Independent measured Barnes window count exceeds its bounded input size")
        attrs=dict(q.attrs);q=q.copy()
        if set(time)<=set(q):
            for k in time:q[k]=pd.to_datetime(q[k],format="mixed",utc=True).dt.tz_localize(None)
        q=table_dataset(q,crs=attrs.get("crs")).assign_attrs(attrs)
    cols={"station_id","value","latitude","longitude","unit","variable","split","qc_flag",*time}
    if (not isinstance(q,xr.Dataset) or not cols<=set(q.variables) or not 10<=q.value.size<=16384
            or not _identity(q) or q.attrs.get("source_role") not in {"measured","observations","observation","station_observations"}
            or q.attrs.get("interval_label")!="end" or _protected(q.attrs,q.value.attrs)
            or str(q.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(q.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or any(np.isin(np.char.lower(np.char.strip(q[k].values.astype(str))),
                   ["1","true","yes"] if k=="protected" else list(_PROTECTED)).any()
                   for k in (*_ROLE_LABELS,"dataset_split","protected") if k in q)
            or not np.all(q.split=="train") or not np.all(q.qc_flag=="VALID")
            or not np.all(q.variable==f.attrs["physical_variable"]) or not np.all(q.unit==f.attrs["units"])
            or not np.isfinite(q.value).all() or q.value.dims!=q.time.dims
            or any(q[k].dtype.kind!="M" for k in time)):
        raise SchemaError("Barnes requires independent original quality-approved measured mean intervals, not snapshots, held rows or modeled substitutes")
    return q


def prepare(context,original,parent,*,consumer=B,role=RESOURCE):
    f=context.sources[0].dataset[context.variable];g=context.parameters.get("target_grid")
    terrain=None
    if consumer==REGRESSION:
        from .gp_observation_interpolation_parent import _collateral
        terrain=_collateral(context)
        if (not terrain or terrain in {_identity(original.dataset),_identity(context.parameters.get(role)),_identity(g)}
                or str(context.auxiliaries[0].attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
                or str(context.auxiliaries[0].attrs.get("protected","")).strip().casefold() in {"true","1","yes"}):
            raise SchemaError("Interval Regression needs independent original static terrain, not the model, target geometry or observations")
    if (context.observations is not None or (context.auxiliaries and not terrain) or context.validation_reference is not None
            or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
        raise SchemaError("Barnes interval fit uses only independent unscored mean windows and cannot estimate total uncertainty")
    raw=_table(context.parameters.get(role),f)
    c=intervals.bind(replace(context,sources=(*context.sources,EcoDataBundle(raw))),original,parent)
    measured=c.sources[1].dataset
    if measured.value.size!=raw.value.size:
        raise SchemaError("Barnes rejects incomplete original independent paired windows")
    if (not isinstance(g,xr.Dataset) or g.data_vars or set(g.coords)!={"lat","lon"}
            or g.attrs.get("source_role")!="target_geometry" or g.attrs.get("crs")!="EPSG:4326"
            or not _identity(g) or _identity(g) in {_identity(original.dataset),_identity(measured)}
            or _protected(g.attrs,*(g[k].attrs for k in g.coords))
            or str(g.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(g.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or any(g[k].dims!=(k,) or not 2<=g[k].size<=48 or g[k].dtype.kind not in "fiu"
                   or not np.isfinite(g[k]).all() or not (np.diff(g[k])>0).all()
                   or not f[k].values[0]<g[k].values[0]<=g[k].values[-1]<f[k].values[-1] for k in ("lat","lon"))):
        raise SchemaError("Barnes matched-window fit needs separate approved target centres inside the live model")
    rows=table_frame(measured)
    cohorts=[]
    for t in f.time.values:
        q=rows.loc[rows.interval_end==t].copy()
        if (not 5<=len(q)<=48 or q.station_id.isna().any() or not q.station_id.astype(str).str.strip().ne("").all()
                or q.station_id.astype(str).str.strip().str.casefold().duplicated().any()):
            raise SchemaError("Every Barnes interval needs complete, unique identified original stations")
        cohorts.append(q.drop(columns=["time","interval_start","interval_end"]))
    return g,cohorts


def compute(ctx,plugin,state):
    start=perf_counter();g,cohorts=state;b=ctx.sources[0];ds=b.dataset;v=ctx.variable;f=ds[v]
    values=[];model=[];residual=[]
    for i,rows in enumerate(cohorts):
        plane=f.isel(time=i,drop=True)
        sample=plane.interp(lat=xr.DataArray(rows.latitude.values,dims="site"),lon=xr.DataArray(rows.longitude.values,dims="site"))
        q=rows.assign(value=rows.value.to_numpy()-sample.values)
        q.attrs.clear()  # not a new measured table or invented instant
        local=replace(ctx,sources=(EcoDataBundle(plane.to_dataset().assign_attrs(ds.attrs)),),observations=q,
            target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
            parameters={**ctx.parameters,"target_grid":g,"observation_crs":"EPSG:4326"})
        r=plugin.run(local);out=r.data.dataset[v]
        if (out.dims!=("lat","lon") or not np.isfinite(out).all() or r.report.get("outside_station_hull_fraction")!=0
                or r.report.get("dropped_records")!=0 or r.report.get("verified_observation_epoch") is not None):
            raise SchemaError("Barnes must fit complete same-interval residuals within actual measured coverage without fabricating an instant")
        bg=plane.interp(lat=g.lat,lon=g.lon)
        model.append(bg.values);residual.append(out.values);values.append(bg.values+out.values)
    sup=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
             areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_support_basis="same-interval model centres plus independently measured residuals")
    r=xr.Dataset({v:(f.dims,np.stack(values),{**f.attrs,**sup}),
               "actual_interval_model_background":(f.dims,np.stack(model),dict(units=f.attrs["units"])),
               "independent_interval_measured_residual":(f.dims,np.stack(residual),dict(units=f.attrs["units"]))},
               coords=dict(time=ds.time,lat=g.lat,lon=g.lon),attrs={**ds.attrs,**sup,"point_measurements_created":0})
    key=ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
    r[key]=ds[key];r.time.attrs.update(bounds=key,time_basis="UTC")
    # Guarantee one consistent CF datetime encoding for the matched label and interval variables.
    for a in (r.time,r[key]):
        a.encoding.update(units="seconds since 1970-01-01 00:00:00",calendar="proleptic_gregorian")
    proof=dict(parent_numeric_values_used=True,parent_input_role="real_measured_same_interval_model_background",
               actual_matched_independent_B_windows=len(cohorts),measured_stations_per_window=[len(q) for q in cohorts],
               invented_instant=False,backend="MetPy Barnes")
    return AlgorithmResult(EcoDataBundle(r,b.history+(TransformRecord(B,proof,f.size,r[v].size,perf_counter()-start),)),B,proof)


def compute_regression(ctx,plugin,state):
    """Regress on actual interval model plus independent static terrain, not as measured records."""
    started=perf_counter();g,cohorts=state; (bundle,)=ctx.sources;ds=bundle.dataset;v=ctx.variable;f=ds[v]
    planes=[];used=[]
    for i,rows in enumerate(cohorts):
        model=f.isel(time=i,drop=True)
        aux=model.rename("live_actual_interval_model_variation").reset_coords(drop=True).to_dataset().assign_attrs(crs="EPSG:4326")
        aux["live_actual_interval_model_variation"].attrs.update(data_kind="continuous",source_role="model_estimate")
        local=replace(ctx,sources=(EcoDataBundle(model.to_dataset().assign_attrs(ds.attrs)),),observations=rows,
             auxiliaries=(*ctx.auxiliaries,aux),target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
             parameters={**ctx.parameters,"target_grid":g,"observation_crs":"EPSG:4326"})
        r=plugin.run(local);estimate=r.data.dataset[v];p=r.report
        if (estimate.dims!=("lat","lon") or not np.isfinite(estimate).all() or p.get("outside_station_hull_fraction")!=0
                or p.get("dropped_records")!=0 or p.get("verified_observation_epoch") is not None
                or not p.get("auxiliary_used") or p.get("training_count")!=len(rows)):
            raise SchemaError("Interval Regression needs both actual covariates and valid original matched measurement means in its measured hull")
        planes.append(estimate.values);used.append(model.interp(lat=g.lat,lon=g.lon).values)
    support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
         areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_support_basis="actual modeled interval drift and independent terrain fitted against true measured means")
    out=xr.Dataset({v:(f.dims,np.stack(planes),{**f.attrs,**support}),
          "actual_interval_model_covariate":(f.dims,np.stack(used),dict(units=f.attrs["units"],source_role="model_diagnostic"))},
          coords=dict(time=ds.time,lat=g.lat,lon=g.lon),attrs={**ds.attrs,**support,"point_measurements_created":0})
    key=ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
    out[key]=ds[key];out.time.attrs.update(bounds=key,time_basis="UTC")
    for a in (out.time,out[key]):
        a.encoding.update(units="seconds since 1970-01-01 00:00:00",calendar="proleptic_gregorian")
    proof=dict(parent_numeric_values_used=True,parent_input_role="native_interval_model_distinct_from_raw_B_means",
               actual_matched_independent_B_windows=len(cohorts),measured_stations_per_window=[len(q) for q in cohorts],
               independent_static_terrain_used=True,invented_instant=False,backend="PyKrige RegressionKriging",
               total_uncertainty_estimated=False)
    rec=TransformRecord(REGRESSION,proof,f.size,out[v].size,perf_counter()-started)
    return AlgorithmResult(EcoDataBundle(out,bundle.history+(rec,)),REGRESSION,proof)
