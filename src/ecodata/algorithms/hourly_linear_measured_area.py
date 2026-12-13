"""Use the independently measured coarse epoch, only when A truly restored that UTC."""
from dataclasses import replace
import numpy as np
import xarray as xr
from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .live_station_residual_surface import surface
from .native_nearest_edk import _identity,_protected
from .raster_reconstruction_task import grid_edges,_utc_declared
from .measured_area_centre_prior import ESTIMATED
from .temporal_native_grid import recover_native_hourly

A='baseline.temporal_linear'
B='raster_task.coarse_consistency'
KEY='_executor_actual_hourly_linear_independent_coarse'
META=('units','physical_variable','physical_definition','spatial_semantics','temporal_semantics','cell_methods')
MEASURED={'measured','observation','original_measurement'}

def root(records,row,ctx):
    if (row['operation']!=B or len(row['parents'])!=1
        or not isinstance(ctx.parameters.get('coarse_reference'),xr.Dataset)):
        return None
    a=records[row['parents'][0]]
    if a['operation']!=A or len(a['parents'])!=1:
        return None
    origin=records[a['parents'][0]]
    name=origin['parameters'].get('source')
    if origin['operation']!='source' or not isinstance(name,str) or not name.startswith('source') or not name[6:].isdigit():
        return None
    ix=int(name[6:])
    f=ctx.sources[ix].dataset.get(ctx.variable)
    return ix if f is not None and f.dims==('time','lat','lon') else None

def support(ctx,original,metadata):
    live,=ctx.sources
    d,raw,c,v=live.dataset,original.dataset,ctx.parameters['coarse_reference'],ctx.variable
    f=surface(d,d.get(v),cube=True); o=surface(raw,raw.get(v),cube=True); p=c.get(v)
    r=metadata.get('report') or {}; event=live.history[-1] if live.history else None
    if (original.history or event is None or event.method!=A or event.parameters!=r or metadata.get('algorithm')!=A
        or not r.get('native_hourly_grid') or r.get('method')!='linear' or not r.get('exact_hourly_UTC')
        or r.get('retained_values_unchanged') is not True or r.get('temporal_extrapolation') is not False
        or not _identity(raw) or _identity(d)!=_identity(raw) or not _identity(c) or _identity(c)==_identity(d)
        or raw.attrs.get('source_role') not in {'forecast','simulation'} or o.attrs.get('recovery_mask')
        or not np.isfinite(f).all() or any(not np.array_equal(f[k],o[k]) for k in ('time','lat','lon'))
        or p is None or p.dims!=('lat','lon') or set(p.coords)!={'lat','lon','time'} or p.size>=f.lat.size*f.lon.size
        or c.attrs.get('crs')!='EPSG:4326' or _protected(c.attrs,p.attrs,*(x.attrs for x in p.coords.values()))
        or c.attrs.get('source_role') not in MEASURED or p.attrs.get('source_role',c.attrs.get('source_role')) not in MEASURED
        or c.attrs.get('ecodata_resource_provenance','measured') not in MEASURED
        or any(x.attrs.get(k) for x in (c,p) for k in ('algorithm_id','fusion_method','bias_adjustment_applied','recovery_mask'))
        or not np.isfinite(p).all() or bool((p<0).any()) or p.time.dims or p.time.dtype.kind!='M' or np.isnat(p.time.values)
        or not _utc_declared(c,p) or p.time.values not in f.time.values or p.time.attrs.get('bounds') or p.time.encoding.get('bounds')
        or {'time_bounds','time_bnds'} & set(c.variables)
        or any(tuple(x.attrs.get(k) for k in META)!=tuple(o.attrs.get(k) for k in META) for x in (f,p))
        or (p.attrs.get('spatial_semantics'),p.attrs.get('cell_methods'))!=('cell_mean','area: mean')
        or any(uses_unverified_centre_support(x,v) for x in (raw,d,c))):
        raise SchemaError('Requires live original hourly modeled cell means and independently measured same-quantity exact UTC coarse areas')
    target=ctx.parameters.get('target_grid')
    for k in ('lat','lon'):
        objs=(raw,d,c) if target is None else (raw,d,c,target)
        if not all(isinstance(x,xr.Dataset) and k in x and x.attrs.get('crs')=='EPSG:4326' and
            (x[k].attrs.get('bounds') or x[k].encoding.get('bounds')) in x for x in objs):
            raise SchemaError('Original true CF bounds required')
        x,y,z,*target_edges=(grid_edges(e,k) for e in objs)
        wanted=getattr(ctx,'target_'+k)
        if (not np.array_equal(x,y) or not np.allclose(x[[0,-1]],z[[0,-1]],atol=1e-10,rtol=0) or len(z)>=len(x)
            or wanted is not None and not np.array_equal(wanted,o[k])
            or target_edges and (not np.array_equal(target[k],o[k]) or not np.array_equal(target_edges[0],x))):
            raise SchemaError('Area projection cannot replace verified original physical footprint')
    pos=int(np.flatnonzero(f.time.values==p.time.values)[0]); mask=d.get(f.attrs.get('recovery_mask'))
    if (mask is None or mask.dims!=f.dims or not np.isin(mask,[0,1]).all() or not np.array_equal(mask.values,np.isnan(o.values))
        or not bool(mask.values[pos].any()) or pos in (0,len(f.time)-1)
        or not np.array_equal(o.values[~mask.values.astype(bool)],f.values[~mask.values.astype(bool)])):
        raise SchemaError('Need actual repaired cell at the independently measured UTC')
    check=recover_native_hourly(replace(ctx,sources=(original,)),'linear',A)
    if check.report!=r or not np.array_equal(check.data.dataset[v],f):
        raise SchemaError('Live actual original per-cell recovery required')
    want=ctx.parameters.get('raster_target_times')
    if want is not None and not np.array_equal(np.asarray(want,dtype='datetime64[ns]'),np.atleast_1d(p.time.values.astype('datetime64[ns]'))):
        raise SchemaError('Requested UTC differs from measured original UTC')
    return replace(ctx,sources=(replace(live,dataset=d.isel(time=pos)),),target_lat=tuple(f.lat.values),target_lon=tuple(f.lon.values)),mask.isel(time=pos)

def finish(ctx,result,mask):
    d=result.data.dataset
    d['actual_interpolated_model_cells_before_coarse_constraint']=mask.assign_attrs(long_name='Temporally restored original model cells; not observations')
    d[ctx.variable].attrs.pop('recovery_mask',None)
    for attrs in (d.attrs,d[ctx.variable].attrs):
        attrs.update(source_role='model_estimate',areal_support_status=ESTIMATED)
    return replace(result,report={**result.report,'actual_linear_model_used':True,'independent_measured_coarse_areas':True,
        'verified_original_native_UTC_footprint_retained':True,'recovered_native_cells_at_measured_epoch':int(mask.sum())})
