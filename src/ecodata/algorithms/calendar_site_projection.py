"""Actual live station-calendar output: project only its original surveyed location."""
from dataclasses import replace

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from .dag import DAGError
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .station_series import _station_location, _regular_times, _hourly_definition

A="baseline.temporal_calendar_knn"
B="bridge.reproject_crs"


def prepare(context,parent):
    if parent.get("algorithm")!=A:
        return None
    src,=context.sources
    ds=src.dataset
    var=context.variable
    f=ds.get(var)
    report=parent.get("report") or {}
    actual=src.history[-1] if src.history else None
    geometry=context.parameters.get("target_grid")
    if (f is None or f.dims!=("time",) or set(f.coords)!={"time","lat","lon"}
            or f.lat.ndim or f.lon.ndim or not _identity(ds) or ds.attrs.get("crs")!="EPSG:4326"
            or not f.attrs.get("units") or not f.attrs.get("physical_variable") or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"simulation","model_estimate","forecast"}
            or _protected(ds.attrs,f.attrs,*(z.attrs for z in f.coords.values()))
            or any(np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in ds)
            or f.size>10_000 or not np.isfinite(f).all() or actual is None or actual.method!=A
            or report.get("method")!="calendar_knn" or actual.parameters.get("filled",0)<1
            or context.observations is not None or context.auxiliaries or geometry is not None
            or context.target_lat is not None or context.target_lon is not None):
        raise SchemaError("Calendar projection needs one actual live modeled station, not an imported grid or another site")
    loc=_station_location(ds,var)
    time=_regular_times(ds,f,np.timedelta64(1,"h"))
    _hourly_definition(ds,f,time)
    identity=loc["entity_id"]
    x,y=float(f.lon),float(f.lat)
    if not (-180<x<180 and -90<y<90):
        raise SchemaError("Projection needs actual surveyed WGS84 station coordinates")
    dst=CRS.from_user_input(context.parameters.get("target_crs") or "EPSG:4326")
    if dst==CRS.from_epsg(4326):
        reason="The live station is already in the requested CRS; no new information"
        raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
              no_operation=dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,reason=reason,retained_values=int(f.size),
                               reason_code="EXACT_STATION_CRS_ALREADY_PRESENT",preserved_source_index=0)))
    if not dst.is_projected or len(dst.axis_info)!=2 or any(not np.isclose(a.unit_conversion_factor,1.) for a in dst.axis_info):
        raise SchemaError("Station projection requires a verified 2-D projected destination in metres")
    area=dst.area_of_use
    if (area is None or not area.south<=y<=area.north or not
            (area.west<=x<=area.east if area.west<=area.east else x>=area.west or x<=area.east)):
        raise SchemaError("Surveyed station lies outside the requested projected CRS area of use")
    prog=Transformer.from_crs("EPSG:4326",dst,always_xy=True)
    inverse=Transformer.from_crs(dst,"EPSG:4326",always_xy=True)
    px,py=prog.transform(x,y,errcheck=True)
    if not np.isfinite([px,py]).all() or not np.allclose(inverse.transform(px,py,errcheck=True),[x,y],atol=1e-8,rtol=0):
        raise SchemaError("Surveyed station coordinate projection must round-trip without moving the site")
    return dst,px,py,identity


def run(context,plan):
    dst,x,y,identity=plan
    src=context.sources[0]
    ds=src.dataset
    field=ds[context.variable]
    out=ds.drop_vars(["lat","lon"]).assign_coords(
        x=xr.DataArray(x,attrs=dict(standard_name="projection_x_coordinate",units="m")),
        y=xr.DataArray(y,attrs=dict(standard_name="projection_y_coordinate",units="m")))
    out.attrs.update(crs=dst.to_string(),spatial_x="x",spatial_y="y",spatial_semantics="point",algorithm_id=B)
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    out.attrs.update(attrs);out[context.variable].attrs.update(attrs)
    evidence=dict(geometry_only=True,resampled_values=False,from_crs="EPSG:4326",to_crs=dst.to_string(),
                 retained_station_id=identity,retained_same_site=True,area_observation=False,
                 actual_number_of_changed_values=0)
    record=TransformRecord(B,evidence,int(field.size),int(field.size))
    return AlgorithmResult(replace(src,dataset=out,history=src.history+(record,)),B,evidence)
