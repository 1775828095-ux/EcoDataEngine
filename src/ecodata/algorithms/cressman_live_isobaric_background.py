"""Complete live MetPy pressure plane with independently measured same-pressure residuals."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle,TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .contracts import AlgorithmResult
from .native_nearest_edk import _identity,_protected,_PROTECTED
from .pressure_plane import _pressure_axes,_verified_values,_SCALES,_utc_snapshot,matching_pressure_observations,selected_metpy_pressure
from .live_station_residual_surface import surface

A="vertical.metpy"
B="station.metpy_cressman"
RESOURCE="cressman_independent_original_isobaric_measurements"
KEY="_executor_cressman_live_isobaric_parent"


def compile_stages(rows,ctx):
    if ctx.parameters.get(RESOURCE) is None:
        return {}
    for key,b in rows.items():
        if b["operation"]!=B or len(b["parents"])!=1:
            continue
        a=rows[b["parents"][0]]
        if a["operation"]==A and len(a["parents"])==1 and rows[a["parents"][0]]["operation"]=="source":
            return {key:int(rows[a["parents"][0]]["parameters"]["source"][6:])}
    raise SchemaError("Isobaric Cressman needs the actual live vertical MetPy parent, not an archived or detached plane")


def _held(ds):
    return (str(ds.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(ds.attrs.get("protected","")).strip().casefold() in {"1","true","yes"})


def prepare(ctx,orig,parent):
    source=ctx.sources[0];ds=source.dataset;v=ctx.variable
    o=orig.get(v);f=ds.get(v);old=_pressure_axes(o) if o is not None else []
    rows=ctx.parameters.get(RESOURCE)
    if (len(old)!=1 or f is None or parent.get("algorithm")!=A or not source.history or source.history[-1].method!=A
            or source.history[-1].parameters!=parent.get("report") or ctx.observations is not None
            or ctx.auxiliaries or ctx.validation_reference is not None
            or ctx.parameters.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty")
            or orig.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or not _identity(orig) or _identity(orig)!=_identity(ds)
            or not isinstance(rows,pd.DataFrame) or not 5<=len(rows)<=64
            or rows.attrs.get("vertical_sampling")!="measured_isobaric_sample"
            or rows.attrs.get("physical_definition")!=o.attrs.get("physical_definition") or _protected(rows.attrs) or _held(rows)
            or not {"pressure","pressure_unit","split","station_id","qc_flag"}<=set(rows)
            or {"z","height","elevation_unit"}&set(rows) or not rows.split.eq("train").all()
            or not rows.qc_flag.eq("VALID").all() or rows.station_id.isna().any()):
        raise SchemaError("Isobaric Cressman requires original matching-physics measured pressure data and its actual live model pressure parent")
    sl,pres=selected_metpy_pressure(ctx)
    if pres is None:
        raise SchemaError("Isobaric Cressman requires one actual selected pressure, not a metre or pooled profile")
    _utc_snapshot(orig,o);pax,=old;native=_verified_values(pax)
    if (o.dims!=(pax.name,"lat","lon") or not 3<=len(native)<=12 or o.size>180000
            or not np.isfinite(o).all() or _protected(orig.attrs,o.attrs,pax.attrs) or _held(orig)
            or not all(np.array_equal(o[k],f[k]) for k in ("lat","lon","time"))
            or any(o.attrs.get(k)!=f.attrs.get(k) for k in ("units","physical_variable","physical_definition","temporal_semantics"))):
        raise SchemaError("Cressman requires the same actual bounded original pressure levels, physical quantity and UTC")
    pa=float(pres.item())*_SCALES[pres.attrs["units"]]
    native=native*_SCALES[pax.attrs["units"]];order=np.argsort(native);xp=native[order]
    if not xp[0]<=pa<=xp[-1]:
        raise SchemaError("Cressman requires an in-range actual MetPy pressure")
    num=np.log if source.history[-1].parameters.get("log_vertical") else lambda x:x
    xp=num(xp);q=num(pa)
    expect=np.array([np.interp(q,xp,o.values[order,y,x]) for y,x in np.ndindex(o.shape[-2:])]).reshape(o.shape[-2:])
    plane=sl.sources[0].dataset[v].drop_vars(pres.name)
    if not np.allclose(plane.values,expect,atol=1e-9,rtol=0):
        raise SchemaError("Cressman requires actual numerical MetPy interpolation, not just a pressure plane's geometry")
    clean=plane.to_dataset().assign_attrs(ds.attrs);surface(clean,plane,cube=False)
    m=matching_pressure_observations(replace(sl,observations=rows),pres,purpose="Actual Cressman pressure fit").observations
    if (len(m)!=len(rows) or _identity(m)!=_identity(rows) or m.station_id.astype(str).str.strip().eq("").any()
            or m.station_id.astype(str).str.strip().str.casefold().duplicated().any()):
        raise SchemaError("Cressman requires a complete and unique original same-pressure cohort")
    g=ctx.parameters.get("target_grid")
    if (not isinstance(g,xr.Dataset) or g.data_vars or set(g.coords)!={"lat","lon","time"}
            or not _identity(g) or _identity(g) in {_identity(orig),_identity(m)} or _held(g)
            or g.attrs.get("source_role")!="target_geometry" or g.attrs.get("crs")!="EPSG:4326"
            or _protected(g.attrs,*(g[k].attrs for k in g.coords))
            or any(g[k].dims!=(k,) or not 2<=g[k].size<=48 or g[k].dtype.kind not in "fiu" or not np.isfinite(g[k]).all()
                   or not (np.diff(g[k])>0).all() or not f[k].values[0]<g[k].values[0]<=g[k].values[-1]<f[k].values[-1]
                   for k in ("lat","lon"))):
        raise SchemaError("Cressman requires separate approved interior reporting geometry")
    _utc_snapshot(g,g.time)
    if not np.array_equal(g.time,f.time):
        raise SchemaError("Approved Cressman geometry must match actual same-pressure observation UTC")
    q=plane.interp(lat=xr.DataArray(m.latitude.values,dims="station"),lon=xr.DataArray(m.longitude.values,dims="station"))
    if not np.isfinite(q).all():
        raise SchemaError("Cressman requires finite actual live A values at the independent measuring locations")
    m=m.drop(columns=["pressure","pressure_unit"],errors="ignore").assign(value=m.value.to_numpy()-q.values)
    c=replace(ctx,sources=(EcoDataBundle(clean),),observations=m,target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values),
              parameters={**ctx.parameters,"target_grid":g.drop_vars("time"),"observation_crs":"EPSG:4326"})
    return c,plane,pres,g


def compute(ctx,plugin,state):
    local,plane,pres,g=state;start=perf_counter();v=ctx.variable
    r=plugin.run(local);f=r.data.dataset[v]
    if (f.dims!=("lat","lon") or not np.isfinite(f).all() or not np.array_equal(f.time,g.time)
            or r.report.get("outside_station_hull_fraction")!=0 or r.report.get("dropped_records")!=0):
        raise SchemaError("Cressman must fit independently measured same-pressure residuals within their actual hull")
    bg=plane.interp(lat=g.lat,lon=g.lon)
    sup=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
             areal_support_status=UNVERIFIED_CENTRE_SUPPORT,spatial_support_basis="true isobaric model centres and independent measured residuals")
    base=ctx.sources[0]
    out=xr.Dataset({v:(f.dims,bg.values+f.values,{**plane.attrs,**sup}),
             "actual_metpy_pressure_model_plane":(f.dims,bg.values,dict(units=plane.attrs["units"])),
             "independent_measured_pressure_residual":(f.dims,f.values,dict(units=plane.attrs["units"]))},
             coords={"lat":g.lat,"lon":g.lon,"time":g.time,pres.name:pres},attrs={**base.dataset.attrs,**sup})
    out.attrs.pop("algorithm_id",None)
    out.attrs.update(point_measurements_created=0,station_interpolation_origin=B)
    proof={**r.report,"parent_numeric_values_used":True,"parent_input_role":"actual_metpy_pressure_plane",
            "actual_independent_measured_pressure":float(pres.item()),"actual_pressure_unit":pres.attrs["units"]}
    return AlgorithmResult(EcoDataBundle(out,base.history+(TransformRecord(B,proof,plane.size,out[v].size,perf_counter()-start),)),B,proof)
