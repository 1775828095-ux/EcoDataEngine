"""Real same-datum 3D model background for registered PyKrige measured residuals."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import Delaunay

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
from .open_source_stations import station_inputs,verified_station_epoch
from .pressure_plane import _utc_snapshot
from .workflow_station_ports import MEASURED

A="spatial.nearest"
B="station.pykrige_ordinary3d"
UNIVERSAL="station.pykrige_universal3d"
UNITS="units.harmonize"
PRIMARY="fusion.primary_weighted_mean"
MEAN="spatial.xarray_mean"
MEAN_TARGET="native3d_mean_intermediate_grid"
MEAN_STAGE="_executor_native3d_mean_before_universal"
KEY="_executor_ordinary3d_actual_native_model"
BOUND="_ordinary3d_checked_native_model"
TOKEN=object()


def producer(records,row):
    if len(row["parents"])!=1:return None
    p=records[row["parents"][0]]
    if row["operation"] in {B,UNIVERSAL} and p["operation"]==A and len(p["parents"])==1:
        r=records[p["parents"][0]]
        return int(r["parameters"]["source"][6:]) if r["operation"]=="source" else None
    if row["operation"]==UNIVERSAL and ((p["operation"] in {UNITS,MEAN} and len(p["parents"])==1)
                                  or (p["operation"]==PRIMARY and len(p["parents"])==2)):
        roots=[records[k] for k in p["parents"]]
        if all(r["operation"]=="source" for r in roots):
            return tuple(int(r["parameters"]["source"][6:]) for r in roots)
    return None


def _field(d,v):
    f=d.get(v)
    z=d.coords.get("z")
    datum=z.attrs.get("vertical_datum") if z is not None else None
    if (f is None or f.dims!=("z","lat","lon") or f.size>65_536 or min(f.shape)<2
            or set(f.coords)!={"lat","lon","z","time"}
            or not np.isfinite(f).all() or _protected(d.attrs,f.attrs,z.attrs)
            or not isinstance(datum,str) or datum.strip().lower() in {"","unknown","none","nan"}
            or z.attrs.get("units")!="m" or z.attrs.get("standard_name") not in (None,"height","altitude")
            or z.attrs.get("bounds") or z.encoding.get("bounds")
            or (d.attrs.get("vertical_datum") and d.attrs["vertical_datum"]!=datum)
            or not _identity(d) or d.attrs.get("crs")!="EPSG:4326"
            or d.attrs.get("source_role",f.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or f.attrs.get("source_role",d.attrs.get("source_role")) not in {"simulation","forecast","model_estimate"}
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or f.attrs.get("data_kind") not in (None,"continuous")
            or not all(f.attrs.get(k) for k in ("physical_variable","units"))
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(d.variables)):
        raise SchemaError("PyKrige 3D residual mode needs actual native metres and one explicit datum on finite unprotected 3D model estimates")
    for a in ("z","lat","lon"):
        x=f[a].values
        if (f[a].dims!=(a,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
                or not np.all(np.diff(x)>0) or (a!="z" and np.max(abs(x))>(90 if a=="lat" else 180))):
            raise SchemaError("PyKrige 3D residual mode requires increasing real height and WGS84 axes")
    for role in _ROLE_LABELS:
        if role in d and role!=v:
            labels=d[role]
            if labels.size>65_536 or np.isin(np.char.lower(np.char.strip(labels.values.astype(str))),
                                              list(_PROTECTED)).any():
                raise SchemaError("PyKrige 3D residual excludes protected model data")
    _utc_snapshot(d,f)
    return f,datum


def compiled_mean(records,key,context):
    prev=records[key]
    children=[r for r in records.values() if key in r["parents"]]
    if not (prev["operation"]==MEAN and len(children)==1 and children[0]["operation"]==UNIVERSAL
            and children[0]["parents"]==[key] and len(prev["parents"])==1):
        return False
    raw=records[prev["parents"][0]]
    if raw["operation"]!="source":
        return False
    field=context.sources[int(raw["parameters"]["source"][6:])].dataset.get(context.variable)
    return context.parameters.get(MEAN_TARGET) is not None or (field is not None and "z" in field.dims)


def _regular_block_sizes(original,axes):
    blocks=[]
    for name,axis in zip(("lat","lon"),axes):
        x=original[name].values
        n,remainder=divmod(len(x),len(axis))
        if (remainder or n<2 or not np.allclose(np.diff(x),np.diff(x)[0],rtol=0,atol=1e-10)
                or not np.allclose(x.reshape(-1,n).mean(1),axis,rtol=0,atol=1e-10)):
            raise SchemaError("Universal3D mean needs complete regular native centre blocks at each original metre height")
        blocks.append(n)
    return blocks


def mean_geometry(context,native,original,datum):
    from .metpy_centre_handoff import _geometry,_axes,_checked_clock

    grid=_geometry(context.parameters.get(MEAN_TARGET),"Approved native 3D mean intermediate geometry")
    if (grid.attrs.get("vertical_datum")!=datum
            or _identity(grid)==_identity(native)
            or context.parameters.get("ape_complete_cells")):
        raise SchemaError("Universal3D mean geometry uses true native metre datum; sample means do not certify an area")
    _checked_clock(grid,original)
    axes=_axes(grid)
    _regular_block_sizes(original,axes)
    if any(grid[k].attrs.get("bounds") or grid[k].encoding.get("bounds") for k in ("lat","lon")):
        raise SchemaError("Universal3D mean is a statistic of native model samples, not declared area support")
    return grid,axes


def bind_mean_parent(context):
    from .metpy_centre_handoff import _geometry,_axes,_checked_clock

    root=context.sources[0].dataset
    original,datum=_field(root,context.variable)
    mid,axes=mean_geometry(context,root,original,datum)
    terminal=_geometry(context.parameters.get("target_grid"),"Approved final Universal3D centres")
    _checked_clock(terminal,original)
    coords=_axes(terminal)
    if (_identity(terminal) in {_identity(root),_identity(mid)} or terminal.attrs.get("vertical_datum")!=datum
            or any(not (a[0]<t[0]<=t[-1]<a[-1]) for a,t in zip(axes,coords))):
        raise SchemaError("Universal3D final geometry must be distinct, inside the approved intermediate grid, and share its real datum")
    # The input's real UTC was checked above. xarray-regrid's horizontal
    # geometry accepts no scalar time axis; never send a new timeline to it.
    horizontal=mid.drop_vars("time") if "time" in mid.coords else mid
    return replace(context,target_lat=tuple(axes[0]),target_lon=tuple(axes[1]),
                   parameters={**context.parameters,"target_grid":horizontal})


def bind(context,root,parent):
    clean={**context.parameters,BOUND:None}
    roots=root if isinstance(root,tuple) else (root,) if root is not None else ()
    if not roots or all((x:=d.get(context.variable)) is None or x.dims==("lat","lon") for d in roots):
        # A 2D source geometry never becomes an estimate at multiple heights.
        return replace(context,parameters=clean)
    raw=context.sources[0].dataset
    prior,datum=_field(raw,context.variable)
    scoped=[_field(d,context.variable) for d in roots]
    original=scoped[0][0]
    origins={_identity(d) for d in roots}
    op=parent.get("algorithm")
    if (op not in {A,UNITS,PRIMARY,MEAN} or context.auxiliaries or context.validation_reference is not None
            or context.parameters.get("require_uncertainty") or context.model_constraints.get("require_uncertainty")
            or len(origins)!=len(roots) or _identity(raw) not in origins
            or any(datum!=registered or any(not np.array_equal(prior[x],field[x]) for x in ("time","z"))
                   or prior.attrs["physical_variable"]!=field.attrs["physical_variable"] for field,registered in scoped)):
        raise SchemaError("3D residual needs the actual native same-UTC live model and datum; local residual variance is not total uncertainty")
    proof=parent.get("report") or {}
    if op==A:
        if len(roots)!=1 or prior.attrs["units"]!=original.attrs["units"]:
            raise SchemaError("Ordinary3D residual needs the actual live native nearest result")
        for axis in ("lat","lon"):
            a=prior[axis].values;b=original[axis].values
            if a[0]<b[0] or a[-1]>b[-1]:
                raise SchemaError("Ordinary3D nearest background cannot leave native spatial coverage")
        numerical=original.sel(lat=prior.lat,lon=prior.lon,method="nearest").values
    elif op==MEAN:
        grid,axes=mean_geometry(context,roots[0],original,datum)
        iy,ix=_regular_block_sizes(original,axes)
        if (len(roots)!=1 or prior.attrs["units"]!=original.attrs["units"] or proof.get("method")!="mean"
                or any(not np.array_equal(prior[k],grid[k]) for k in ("lat","lon"))):
            raise SchemaError("Universal3D residual needs the actual average model result from each native height")
        numerical=original.values.reshape(prior.sizes["z"],prior.sizes["lat"],iy,prior.sizes["lon"],ix).mean((2,4))
    else:
        if any(not np.array_equal(prior[k],f[k]) for f,_ in scoped for k in ("lat","lon")):
            raise SchemaError("Universal3D residual needs actual identical native model geography on every height")
        unit=prior.attrs["units"]
        if op==UNITS:
            from ecodata.engines.units import UnitEngine

            before=original.attrs["units"]
            if (len(roots)!=1 or parent.get("verified_unit_conversion")!=unit or before==unit
                    or proof.get("from_unit")!=before or proof.get("to_unit")!=unit):
                raise SchemaError("Universal3D residual needs an actual dimensional conversion, not a changed label")
            scale,offset=UnitEngine().affine(before,unit)
            numerical=scale*original.values+offset
        else:
            w=np.asarray(proof.get("weights"),dtype=float)
            if (len(roots)!=2 or w.shape!=(2,) or not np.isfinite(w).all() or (w<=0).any()
                    or not np.isclose(w.sum(),1.,atol=1e-12,rtol=0)
                    or any(f.attrs["units"]!=unit for f,_ in scoped)):
                raise SchemaError("Universal3D residual needs two independently identified physical input models and actual policy weights")
            numerical=sum(a*f.values for a,(f,_) in zip(w,scoped))
    if not np.allclose(numerical,prior.values,atol=1e-9,rtol=0):
        raise SchemaError("3D residual cannot rely on a substituted detached or inconsistent model field")
    return bind_verified_profile(context,prior,datum,op,origins|({_identity(grid)} if op==MEAN else set()))


def bind_verified_profile(context,prior,datum,op,origins):
    """Residual kernel shared only after independently verified model support."""
    clean={**context.parameters,BOUND:None}
    obs=context.observations
    if (not isinstance(obs,pd.DataFrame) or not _identity(obs) or _identity(obs) in origins
            or obs.attrs.get("source_role") not in MEASURED or obs.attrs.get("crs")!="EPSG:4326"
            or obs.attrs.get("vertical_datum")!=datum or obs.attrs.get("temporal_semantics")!="instantaneous"
            or _protected(obs.attrs) or not 8<=len(obs)<=160
            or not {"station_id","unit","z","elevation_unit","time","value","variable","qc_flag","split","latitude","longitude"}<=set(obs)
            or any(obs[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in obs)
            or not obs.split.eq("train").all() or not obs.qc_flag.eq("VALID").all()
            or obs.station_id.isna().any() or obs.station_id.astype(str).str.strip().eq("").any()
            or obs.station_id.astype(str).str.strip().str.casefold().duplicated().any()
            or obs.duplicated(["latitude","longitude","z"]).any()
            or set(obs.variable)!={prior.attrs["physical_variable"]} or set(obs.unit)!={prior.attrs["units"]}
            or set(obs.elevation_unit)!={"m"}
            or ("source_role" in obs and not obs.source_role.str.strip().str.casefold().isin(MEASURED).all())):
        raise SchemaError("PyKrige 3D residual requires independent original measured stations with same metre datum, units and development role")
    if verified_station_epoch(obs,context)!=prior.time.values:
        raise SchemaError("PyKrige 3D residual measurements and background must share the same actual UTC")
    target=context.parameters.get("target_grid")
    conflicting_ids=origins|{_identity(obs)}
    if (not isinstance(target,xr.Dataset) or target.data_vars or not _identity(target)
            or _identity(target) in conflicting_ids or target.attrs.get("crs")!="EPSG:4326"
            or _protected(target.attrs) or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or target.attrs.get("vertical_datum")!=datum):
        raise SchemaError("PyKrige 3D residual requires independent approved target geography and the same height datum")
    if "time" in target.coords:
        _utc_snapshot(target,target.time)
        if target.time.values!=prior.time.values:
            raise SchemaError("PyKrige 3D target geography has a different UTC")
    context=replace(context,target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values))
    _,target,axes,table,p,q,_,drop=station_inputs(context,8)
    if axes!=("lat","lon") or drop or context.parameters.get("vertical_unit")!="m":
        raise SchemaError("PyKrige 3D residual requires explicit metre levels and approved rectilinear queries")
    levels=np.atleast_1d(np.asarray(context.parameters.get("target_z"),float))
    if (levels.ndim!=1 or not 1<=len(levels)<=16 or len(levels)*len(q)>16_384
            or not np.isfinite(levels).all() or not np.all(np.diff(levels)>0)
            or not np.isin(levels,prior.z.values).all()
            or any(not np.array_equal(target[k],getattr(context,"target_"+k)) for k in ("lat","lon"))
            or _protected(target.attrs)):
        raise SchemaError("PyKrige 3D residual target needs exact existing metre levels and approved geography")
    for axis,col in (("lat","latitude"),("lon","longitude"),("z","z")):
        x=prior[axis].values
        if not table[col].between(x[0],x[-1]).all() or (axis!="z" and (
                float(target[axis].min())<x[0] or float(target[axis].max())>x[-1])):
            raise SchemaError("PyKrige 3D residual stations and target must stay inside actual model support")
    z=np.asarray(table.z,float)
    support=np.column_stack([p,z]);query=np.column_stack([np.tile(q,(len(levels),1)),np.repeat(levels,len(q))])
    if not np.isfinite(support).all() or np.linalg.matrix_rank(support-support.mean(0))!=3:
        raise SchemaError("PyKrige 3D residual requires actual noncoplanar station geometry")
    if (Delaunay(support).find_simplex(query)<0).any():
        raise SchemaError("PyKrige 3D residual does not extrapolate outside actual 3D measured support")
    f=prior.interp(z=xr.DataArray(z,dims="sample"),
                   lat=xr.DataArray(table.latitude.values,dims="sample"),
                   lon=xr.DataArray(table.longitude.values,dims="sample"))
    bg=prior.interp(z=levels,lat=target.lat,lon=target.lon)
    if not np.isfinite(f).all() or not np.isfinite(bg).all():
        raise SchemaError("PyKrige 3D residual requires finite model support at every real station and query")
    residual=table.copy(deep=True)
    residual["value"]=table.value.to_numpy(float)-f.values
    residual.attrs.update(obs.attrs)
    return replace(context,observations=residual,parameters={**clean,BOUND:(TOKEN,bg,datum,op)})
