"""A same-support monthly estimate uses derived observation means, never fake instantaneous stations."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from .contracts import AlgorithmResult
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .xclim_monthly_support import _one_period_per_selected_month

A="temporal.xclim_statistics"
B="station.metpy_barnes"
CRESSMAN="station.metpy_cressman"
MONTHLY_METHODS={B:"barnes_calendar",CRESSMAN:"cressman_calendar"}
RESOURCE="barnes_measured_daily_calendar_rows"
KEY="_executor_completed_month_barnes_original_root"


def stages(records,ctx):
    if ctx.parameters.get(RESOURCE) is None:
        return {}
    found={}
    for key,r in records.items():
        if r["operation"] not in MONTHLY_METHODS or len(r["parents"])!=1:
            continue
        prev=records[r["parents"][0]]
        if prev["operation"]==A and len(prev["parents"])==1 and records[prev["parents"][0]]["operation"]=="source":
            found[key]=int(records[prev["parents"][0]]["parameters"]["source"][6:])
    if not found:
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual requires the actual original xclim monthly model as numerical parent, not a detached monthly raster")
    return found


def _measured(table,ds,dates,f,geom):
    necessary={"station_id","latitude","longitude","value","time","time_end","qc_flag","split","variable","unit"}
    if (not isinstance(table,pd.DataFrame) or not necessary<=set(table) or not _identity(table)
            or _identity(table) in {_identity(ds),_identity(geom)} or _protected(table.attrs)
            or str(table.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(table.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or table.attrs.get("source_role") not in {"measured","observations","observation","station_observations"}
            or table.attrs.get("temporal_semantics")!="interval_mean"
            or table.attrs.get("interval_label")!="start" or table.attrs.get("time_basis")!="UTC"
            or table.attrs.get("crs")!="EPSG:4326" or {"z","pressure","height","pressure_unit"}&set(table)
            or not 5*len(dates)<=len(table)<=36*len(dates)
            or not table.split.eq("train").all() or not table.qc_flag.eq("VALID").all()
            or not table.variable.eq(f.attrs["physical_variable"]).all() or not table.unit.eq(f.attrs["units"]).all()
            or not all(pd.api.types.is_numeric_dtype(table[k]) for k in ("value","latitude","longitude"))
            or not np.isfinite(table[["value","latitude","longitude"]].to_numpy()).all()
            or not table.value.between(150,350).all()):
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual needs separate complete original independently measured daily UTC interval means, not instantaneous or held rows")
    for k in (*_ROLE_LABELS,"dataset_split","protected"):
        if k in table and table[k].astype(str).str.strip().str.casefold().isin(
              _PROTECTED if k!="protected" else {"1","yes","true"}).any():
            raise SchemaError("Calendar Barnes/Cressman monthly measured residual cannot fit held dates or protected measurements")
    if "source_role" in table and not table.source_role.eq(table.attrs["source_role"]).all():
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual cannot treat other modeled values as original observed daily data")
    table=table.copy()
    table["time"]=pd.to_datetime(table.time,format="mixed",utc=True).dt.tz_localize(None)
    end=pd.to_datetime(table.time_end,format="mixed",utc=True).dt.tz_localize(None)
    if not (end-table.time).eq(pd.Timedelta(hours=24)).all():
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual requires matching real UTC 24-hour interval boundaries at every measured site")
    tags=table.station_id.astype(str).str.strip()
    if table.station_id.isna().any() or tags.eq("").any():
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual needs fixed identified observed sites")
    table["station_id"]=tags.str.casefold()
    assembled=[]
    for identity,q in table.groupby("station_id",sort=True):
        q=q.sort_values("time")
        if (not np.array_equal(q.time,dates) or q.latitude.nunique()!=1 or q.longitude.nunique()!=1):
            raise SchemaError("Each independent site needs every actual UTC day in the same calendar month and its real fixed location")
        row=q.iloc[0].copy()
        row["value"]=q.value.mean()
        assembled.append(row)
    out=pd.DataFrame(assembled)
    if out.duplicated(["latitude","longitude"]).any():
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual needs independent actual distinct station coordinates")
    # Internal deterministic monthly residuals are not a new measured table.
    out=out.drop(columns=["time_end","time"])
    out.attrs.update(source_id=_identity(table),temporal_semantics="interval_mean",
                     source_role="monthly_measured_minus_model_residual",time_basis="UTC",crs="EPSG:4326")
    return out


def qualify(context,original,parent):
    x,=context.sources
    live=x.dataset;v=context.variable;f=live.get(v);o=original.get(v)
    event=x.history[-1] if x.history else None
    report=parent.get("report") or {}
    target=context.parameters.get("target_grid")
    if (context.observations is not None or context.auxiliaries or context.validation_reference is not None
            or parent.get("algorithm")!=A or not event or event.method!=A or event.parameters!=report
            or report.get("statistic")!="mean" or f is None or o is None or
            f.dims!=("time","lat","lon") or o.dims!=f.dims or f.time.size!=1
            or o.time.size not in range(28,32) or f.size>40_000 or not np.isfinite(f).all()
            or not np.isfinite(o).all() or not _identity(original) or _identity(original)!=_identity(live)
            or original.attrs.get("crs")!="EPSG:4326" or not _utc_declared(original,o)
            or original.attrs.get("source_role") not in {"forecast","simulation","model_estimate"}
            or o.attrs.get("temporal_semantics")!="interval_mean" or f.attrs.get("temporal_semantics")!="interval_mean"
            or o.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("physical_variable")!="air_temperature"
            or o.attrs.get("units")!="K" or f.attrs.get("units")!="K"
            or _protected(live.attrs,original.attrs,f.attrs,o.attrs) or not report.get("input_samples")==o.time.size
            or any(k in original and k!=v for k in (*_ROLE_LABELS,"dataset_split","protected"))
            or str(original.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(original.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")):
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual requires an actual complete original xclim monthly temperature interval mean in K, not an hourly snapshot or held data")
    bounds=_one_period_per_selected_month(f)
    dates=pd.date_range(bounds[0,0],bounds[0,1],freq="D",inclusive="left").to_numpy()
    if ("time_bounds" not in live or "time_bounds" not in original or not np.array_equal(live.time_bounds,bounds)
            or not np.array_equal(original.time_bounds,np.c_[dates,dates+np.timedelta64(1,"D")])
            or not np.array_equal(o.time,dates)
            or any(not np.array_equal(f[k],o[k]) for k in ("lat","lon"))
            or not np.allclose(f.values[0],o.values.mean(0),rtol=0,atol=1e-9)):
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual requires actual complete daily and monthly CF intervals and A's computed monthly numeric values")
    if (not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"lat","lon"}
            or not _identity(target) or _identity(target)==_identity(original) or target.attrs.get("crs")!="EPSG:4326"
            or target.attrs.get("source_role")!="target_geometry"
            or _protected(target.attrs,*(axis.attrs for axis in target.coords.values()))
            or str(target.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(target.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or any(target[k].dims!=(k,) or not 2<=target[k].size<=32 or not (np.diff(target[k])>0).all()
              or not np.isfinite(target[k]).all() or not f[k].values[0]<target[k].values[0]<=target[k].values[-1]<f[k].values[-1]
              for k in ("lat","lon"))):
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual requires separate approved interior physical reporting geometry")
    rows=_measured(context.parameters.get(RESOURCE),original,dates,f,target)
    plane=f.isel(time=0,drop=True).reset_coords(drop=True)
    y=rows.latitude.to_numpy();w=rows.longitude.to_numpy()
    model=plane.interp(lat=xr.DataArray(y,dims="site"),lon=xr.DataArray(w,dims="site"))
    if not np.isfinite(model).all():
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual cannot extrapolate the monthly A background to measured sites outside support")
    rows["value"]=rows.value.to_numpy()-model.values
    ctx=replace(context,sources=(EcoDataBundle(plane.to_dataset().assign_attrs(live.attrs)),), observations=rows,
        target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
        parameters={**context.parameters,"target_grid":target,"observation_crs":"EPSG:4326"})
    return ctx,live,f,plane,dates


def compute(ctx,plugin,state,*,operation=None,namespace=None,background_mode="live_xclim_monthly_background"):
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    operation=operation or plugin.spec.id
    namespace=namespace or MONTHLY_METHODS[operation]
    monthly=operation in MONTHLY_METHODS and background_mode=="live_xclim_monthly_background"
    start=perf_counter()
    local,live,f,plane,dates=state
    fitted=plugin.run(local); r=fitted.report
    z=fitted.data.dataset[ctx.variable]
    if (z.dims!=("lat","lon") or not np.isfinite(z).all() or r.get("outside_station_hull_fraction")!=0
            or r.get("verified_observation_epoch") is not None or r.get("dropped_records")!=0):
        raise SchemaError("Calendar Barnes/Cressman monthly measured residual must fit actual residuals on the independent in-hull monthly reporting sites, with no fabricated instant")
    background=plane.interp(lat=z.lat,lon=z.lon)
    support=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
         areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_support_basis=("monthly" if monthly else "daily")+" model centre estimates with independently measured same-interval residuals")
    coords=dict(time=live.time,lat=z.lat,lon=z.lon)
    out=xr.Dataset({ctx.variable:(("time","lat","lon"),(background.values+z.values)[None],{**f.attrs,**support}),
       namespace+"_live_background":(("time","lat","lon"),background.values[None],dict(units="K")),
       namespace+"_measured_residual":(("time","lat","lon"),z.values[None],dict(units="K"))},coords=coords,
       attrs={**live.attrs,**support})
    out["time_bounds"]=live["time_bounds"]
    out["contributing_station_days"]=("time",[len(dates)])
    out.time.attrs.update(bounds="time_bounds",time_basis="UTC")
    for k in ("xclim_support_start","xclim_support_end","xclim_daily_count"):
        if k in live.coords:
            out=out.assign_coords({k:live[k]})
    out.attrs.update(point_measurements_created=0)
    out.attrs["verified_monthly_residual" if monthly else "verified_daily_extreme_residual"]=True
    report={**r,"parent_numeric_values_used":True,"parent_input_role":background_mode,
        "actual_matched_daily_intervals":len(dates),"independent_original_measured_cohort":True,"invented_instant":False}
    prev=ctx.sources[0].history
    record=TransformRecord(operation,report,int(f.size),int(out[ctx.variable].size),perf_counter()-start)
    return AlgorithmResult(EcoDataBundle(out,prev+(record,)),operation,report)
