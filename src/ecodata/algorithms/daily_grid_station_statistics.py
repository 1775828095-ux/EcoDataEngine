"""Consume original daily model centre statistics only at a verified station."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _daily_units, _regular_times, _same_station
from .station_spatial_prior_support import _spacing

MEAN="spatial.xarray_mean"
MEDIAN="spatial.xarray_median"
MIN="spatial.xarray_min"
MAX="spatial.xarray_max"
LINEAR="reconstruction.daily_linear"
RECIPES={MEAN:{LINEAR},MEDIAN:{"reconstruction.daily_ffill",LINEAR},
         MIN:{"reconstruction.daily_ffill"},MAX:{"reconstruction.daily_nearest"}}
RECOVERIES=frozenset().union(*RECIPES.values())
BRIDGE="bridge.station_series"
KEY="_c9_native_daily_grid_station_statistic"
RECEIPT="verified_original_daily_grid_station_statistic"
MODEL={"model","simulation","forecast","model_estimate"}


def infer(rows,key,context):
    row=rows[key]
    if (row["operation"] not in RECIPES or row["parameters"] or len(row["parents"])!=1
            or rows[row["parents"][0]]["operation"]!="source"):
        return False
    source=rows[row["parents"][0]]["parameters"]["source"]
    field=context.sources[int(source[6:])].dataset.get(context.variable)
    bridges={i for i,n in rows.items() if n["operation"]==BRIDGE and n["parents"]==[key]
             and n["parameters"]=={"series_kind":"daily_precipitation"}}
    if row["operation"]!=MEDIAN:  # Monthly mean/quantiles retain separately reviewed routes.
        bridges={i for i in bridges if any(n["operation"] in RECIPES[row["operation"]] and n["parents"]==[i]
                                          for n in rows.values())}
    return (field is not None and field.dims==("time","lat","lon")
            and field.attrs.get("physical_variable")=="precipitation_amount" and bool(bridges))


def finish(context, output, report, method):
    if context.parameters.get(KEY) is not True:
        return output
    original,=context.sources
    source=original.dataset
    v=context.variable
    f,g=source[v],output[v]
    geometry=context.parameters.get("target_grid")
    loc=context.parameters.get("verified_station_target")
    if (original.history or source.attrs.get("crs")!="EPSG:4326"
            or not _identity(source) or _held(source,f) or f.size>2_000_000 or f.dtype.kind!="f"
            or f.attrs.get("spatial_semantics")!="grid_estimate" or not f.attrs.get("physical_definition")
            or source.attrs.get("source_role") not in MODEL or f.attrs.get("source_role",source.attrs.get("source_role")) not in MODEL
            or any(a.get(k) for a in (source.attrs,f.attrs) for k in
                   ("spatial_statistic","fusion_method","calibration_signature","recovery_mask","ancillary_variables","algorithm_id",RECEIPT))
            or not isinstance(geometry,xr.Dataset) or geometry.attrs.get("crs")!="EPSG:4326"
            or not _identity(geometry) or _identity(geometry)==_identity(source) or _held(geometry,f)
            or set(geometry.coords)!={"lat","lon"} or geometry.data_vars
            or not isinstance(loc,dict) or loc.get("crs")!="EPSG:4326" or not loc.get("entity_id")
            or not loc.get("source_id") or loc["source_id"].strip().casefold() in {_identity(source),_identity(geometry)}):
        raise SchemaError("Daily centre statistics need untreated model rain, independent located station and distinct approved geometry, not measured or derived fields")
    times=_regular_times(source,f,np.timedelta64(1,"D"))
    _daily_units(source,f,f.attrs["units"],times)
    if (g.dims!=f.dims or not np.array_equal(f.time,g.time) or np.isinf(f).any()
            or np.any(f.values[np.isfinite(f.values)]<0)):
        raise SchemaError("Daily centre statistics must preserve actual native UTC labels and valid nonnegative model rain")
    finite=np.isfinite(f.values).reshape(len(times),-1)
    retained=finite.all(axis=1)
    if not retained.any() or np.any(finite.any(axis=1)!=retained):
        raise SchemaError("Daily centre statistics need complete original planes or real whole-day outages")
    cuts=[]
    for axis in ("lat","lon"):
        old,d=_spacing(source,axis)
        new,D=_spacing(geometry,axis)
        edge=np.r_[new-D/2,new[-1]+D/2]
        original_edges=np.r_[old-d/2,old[-1]+d/2]
        hit=[np.flatnonzero(np.isclose(original_edges,point,rtol=0,atol=1e-8)) for point in edge]
        if (not np.array_equal(new,g[axis]) or any(len(i)!=1 for i in hit)
                or len(new)>=len(old) or not np.isclose(new,loc[axis],rtol=0,atol=1e-8).any()):
            raise SchemaError("Daily centre statistics need a verified site on a complete nested target centre bin, not a substituted location")
        cut=np.array([i[0] for i in hit])
        if (np.diff(cut)<2).any():
            raise SchemaError("Daily centre statistics need at least two original samples in each spatial direction")
        cuts.append(cut)
    reduce={"mean":np.mean,"median":np.median,"min":np.min,"max":np.max}[method]
    values=f.values[retained]
    yc,xc=cuts
    oracle=np.stack([np.stack([reduce(values[:,y0:y1,x0:x1],axis=(1,2)) for x0,x1 in zip(xc[:-1],xc[1:])],axis=1)
                    for y0,y1 in zip(yc[:-1],yc[1:])],axis=1)
    if not np.allclose(g.values[retained],oracle,rtol=0,atol=1e-8) or not np.isnan(g.values[~retained]).all():
        raise SchemaError("Actual daily grid statistic differs from original centre samples or manufactured a missing day")
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
               areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_statistic="sample_"+method,**{RECEIPT:True})
    output.attrs.update(attrs);g.attrs.update(attrs)
    report.update(attrs,station_site=dict(loc),destination_area_statistic_verified=False,
                  original_missing_model_days=int((~retained).sum()))
    return output


def verify_bridge(source,target,variable):
    ds=source.dataset
    event=source.history[-1] if source.history else None
    if not ds[variable].attrs.get(RECEIPT):
        return
    if (event is None or event.method not in RECIPES or event.parameters.get(RECEIPT) is not True
            or not isinstance(target,dict)):
        raise SchemaError("Station estimate needs the actual live daily centre statistic and proper surveyed target")
    site=event.parameters["station_site"]
    _same_station(site,target)
    if site["source_id"]!=target.get("source_id"):
        raise SchemaError("Daily centre station locator must keep the original independent site identity")


def preserved_phase(context,method):
    source,=context.sources
    h=source.history
    return (context.parameters.get("_workflow_calendar_window") is not None and len(h)==2 and h[-1].method==BRIDGE
            and h[-1].parameters.get("time_bounds_verified") is True
            and h[-1].parameters.get("mode")=="daily_precipitation"
            and h[-2].parameters.get(RECEIPT) is True and method in RECIPES.get(h[-2].method,()))

def extrema_gap_limit(context,method):
    h=context.sources[0].history
    if (len(h)==2 and h[-1].method==BRIDGE and h[-1].parameters.get("time_bounds_verified") is True
            and h[-2].method in {MIN,MAX} and h[-2].parameters.get(RECEIPT) is True
            and "reconstruction.daily_"+method in RECIPES[h[-2].method]):
        return 2 if method=="ffill" else 1
    return None
