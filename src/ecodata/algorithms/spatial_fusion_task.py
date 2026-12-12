"""Spatial relationship adapter for the public random-mutation service.

Paired locations stay paired; gridded estimates never become station observations.
This task adds ports to the existing DAG executor, cost ledger and random driver.
It is for continuous spatial estimation, not categorical or conservative remapping.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS
from scipy.spatial import cKDTree, Delaunay
from threadpoolctl import threadpool_limits
from ecodata.algorithms.dag import Artifact, Port, Node, NodeAdapter, NumericalDAGExecutor, DAGError
from ecodata.algorithms.numerical_search import save
from ecodata.algorithms.search_accounting import SearchAccount, SearchBudgetExceeded
from ecodata.algorithms.search_stopping import SearchStopper, policy
from ecodata.fusion.point_weights import coincident_positions, interpolate_weighted_values
from ecodata.fusion.residual import residual_difference, residual_addition
from ecodata.algorithms.quality_aware import fit_affine_frames,fit_ratio_frames
from ecodata.evaluation.quality_gates import RawInputQualityGate,ResultQualityGate
from ecodata.io.structures import table_frame
from ecodata.algorithms.spatial_selection_protocol import split_locations, fixed_support, xskillscore_assessment

VERSION = 'spatial_relationship_fusion_v1_5_date_region'
COMPONENTS = {
    'spatial.source': dict(kind='source',backend='xarray / SciPy cKDTree sampling'),
    'spatial.observations': dict(kind='source',backend='Explicit retained-observation matrix; held labels absent'),
    'spatial.auxiliary': dict(kind='source',backend='Explicit independently unit-labelled covariate sampling'),
    'spatial.idw': dict(kind='estimate',backend='fusion.point_weights; same distance kernel as fusion.idw'),
    'spatial.aux_affine': dict(kind='fit',backend='quality_aware.fit_affine_frames, retained observations only'),
    'spatial.affine': dict(kind='fit',backend='quality_aware.fit_affine_frames'),
    'spatial.ratio': dict(kind='fit',backend='NumPy retained-pair ratio of sums'),
    'spatial.smooth_ratio': dict(kind='combine',backend='Thin-plate spline on retained positive log ratios'),
    'spatial.local_ratio': dict(kind='combine',backend='Metric IDW of retained positive log ratios'),
    'spatial.residual_idw': dict(kind='combine',backend='fusion.residual_difference / residual_addition + metric IDW'),
    'spatial.blend': dict(kind='combine',backend='declared convex source weighting; not inverse-uncertainty weighting'),
}


def graph_components(registry,*,allow_training=True,has_auxiliary=True):
    """Existing task operations and their actual named-port arities, no rankings."""
    from ecodata.algorithms.port_contracts import contract_for_spec
    from ecodata.algorithms.spatial_registry_binding import field_operations, operations
    from ecodata.algorithms.port_contracts import KIND_POINT_TABLE, KIND_PAIRED_ESTIMATE
    def bound(spec):
        return (allow_training or not spec.requires_training) and (has_auxiliary or not spec.requires_auxiliary)
    obs_ops = {k:s for k,s in operations(registry).items() if bound(s)}
    fld_ops = {k:s for k,s in field_operations(registry).items() if bound(s) and
               contract_for_spec(s,registry.get(k)).output_transform.get('kind') in (None,KIND_POINT_TABLE,KIND_PAIRED_ESTIMATE)}
    components={
        'spatial.idw':dict(source_arity=1,parameter_domains=dict(power=[1.,2.,3.])),
        'spatial.affine':dict(source_arity=2,parameter_domains={}),
        'spatial.aux_affine':dict(source_arity=2,parameter_domains={}),
        'spatial.ratio':dict(source_arity=2,parameter_domains={}),
        'spatial.smooth_ratio':dict(source_arity=2,parameter_domains={}),
        'spatial.local_ratio':dict(source_arity=2,parameter_domains={}),
        'spatial.residual_idw':dict(source_arity=2,parameter_domains=dict(power=[1.,2.,3.])),
        'spatial.blend':dict(source_arity=2,parameter_domains=dict(weight=[.25,.5,.75])),
        **{identifier:dict(source_arity=1,parameter_domains=dict(contract_for_spec(spec,registry.get(identifier)).parameter_domains))
           for identifier,spec in obs_ops.items()},
        **{identifier:dict(source_arity=(2 if (spec.requires_observations and int(spec.input_contract.get('source_arity') or spec.input_contract.get('min_sources') or 1) == 1) else int(spec.input_contract.get('source_arity') or spec.input_contract.get('min_sources') or 1)),
                           parameter_domains=dict(contract_for_spec(spec,registry.get(identifier)).parameter_domains))
           for identifier,spec in fld_ops.items()}}
    for identifier,contract in components.items():
        if identifier in fld_ops:
            spec_f = fld_ops[identifier]
            arity = contract['source_arity']
            if spec_f.requires_observations and arity == 2:
                names = ['field', 'observations']
            else:
                names = ['left','right'] if arity == 2 else ['input']
        else:
            names=(['left','right'] if identifier=='spatial.blend' else ['covariate','observations']
                if identifier=='spatial.aux_affine' else ['field','observations']
                if identifier in {'spatial.affine','spatial.ratio','spatial.residual_idw','spatial.local_ratio','spatial.smooth_ratio'} else ['observations'])
        kind={'observations':'spatial_conditioning_matrix','covariate':'spatial_covariate_matrix'}
        contract.update(input_ports={name:kind.get(name,'spatial_estimate_pair') for name in names},
            output_port='spatial_estimate_pair',target_geometry='Actual paired query and retained positions bound by this task',
            applicability='Actual retained inputs and additional resource requirements checked at execution')
    if not allow_training:
        for operation in ('spatial.affine','spatial.ratio','spatial.aux_affine','spatial.smooth_ratio'):
            components.pop(operation)
    elif not has_auxiliary:
        components.pop('spatial.aux_affine')
    return components


def blend_fields(left, right, weight):
    return weight * left + (1 - weight) * right


def applies(parsed, request):
    if request.get('task') not in {'spatial', 'multisource'} or request.get('adapter'):
        return False
    if any(role in {'coarse_reference','state','training_reference','historical_simulation'} for role,_ in parsed):
        return False  # These ports are bound by the full-field executor.
    if request.get('processing_goal') == 'spatial_fusion':
        return True
    if any(role == 'observations' for role, _ in parsed):
        return True
    variable = request.get('variable')
    return any(role == 'primary' and variable in ds and 'time' in ds[variable].dims
               and set(ds[variable].dims) != {'time','lat','lon'} for role, ds in parsed)


def positions(ds):
    if not ds.attrs.get('crs') or not CRS.from_user_input(ds.attrs['crs']).equals(CRS.from_epsg(4326)):
        raise ValueError('Spatial fusion currently requires explicit EPSG:4326; project coordinates first')
    if not {'lat','lon'} <= set(ds.coords):
        raise ValueError('Explicit spatial coordinates required')
    if ds.lat.dims == ('lat',) and ds.lon.dims == ('lon',):
        x,y = np.meshgrid(ds.lon.values, ds.lat.values)
        return np.column_stack([x.ravel(),y.ravel()]), ('lat','lon'), (len(ds.lat),len(ds.lon))
    if ds.lat.ndim == ds.lon.ndim == 1 and ds.lat.dims == ds.lon.dims:
        return np.column_stack([ds.lon.values,ds.lat.values]), ds.lat.dims, ds.lat.shape
    raise ValueError('Rectilinear grid or paired locations required; curvilinear grids need an explicit adapter')


def _values(ds, variable, times):
    _, dims, shape = positions(ds)
    a = ds[variable]
    if set(a.dims) == set(dims):
        return np.broadcast_to(a.transpose(*dims).values.reshape(1,-1), (len(times),int(np.prod(shape))))
    if set(a.dims) != {'time',*dims}:
        raise ValueError('Value axes must match declared time and spatial coordinates')
    a=a.transpose('time',*dims)
    if not pd.DatetimeIndex(times).isin(ds.time.values).all():
        if a.attrs.get('temporal_semantics')=='instantaneous':
            native=pd.DatetimeIndex(ds.time.values)
            if native.has_duplicates or not native.is_monotonic_increasing or len(native)<2:
                raise ValueError('Temporal interpolation needs unique increasing observation dates')
            # Linear sampling of an instantaneous covariate only. Interval totals
            # and means cannot enter this branch; no temporal extrapolation.
            return a.interp(time=times,method='linear').values.reshape(len(times),-1)
        raise ValueError('Source does not cover target dates; no implicit resampling of time intervals')
    return a.sel(time=times).values.reshape(len(times),-1)


def sample(ds, variable, times, query):
    """Sample covariates, explicitly retaining their spatial support."""
    xy, dims, _ = positions(ds)
    values = _values(ds,variable,times)
    if not np.isfinite(xy).all() or len(np.unique(xy,axis=0)) != len(xy):
        raise ValueError('Nonfinite or duplicate source locations')
    if ds[variable].attrs.get('spatial_semantics') == 'cell_mean':
        index = cKDTree(xy).query(query)[1]
        if not np.allclose(xy[index],query,rtol=0,atol=1e-9):
            raise ValueError('Changing cell-average support requires conservative remapping, not point sampling')
        return values[:,index]
    if dims == ('lat','lon'):
        distance, index = cKDTree(xy).query(query)
        exact = distance < 1e-9
        if exact.all():
            return values[:,index]
        a=xr.DataArray(values.reshape(len(times),len(ds.lat),len(ds.lon)),dims=('time','lat','lon'),
            coords=dict(time=times,lat=ds.lat,lon=ds.lon))
        result = a.interp(lon=xr.DataArray(query[:,0],dims='query'),
                          lat=xr.DataArray(query[:,1],dims='query'),method='linear').values
        result[:,exact] = values[:,index[exact]]
        return result
    # This selects supplied locations, not unknown native pixel centres.
    distance,index = cKDTree(xy).query(query)
    inside = distance < 1e-9
    if not inside.all() and len(xy)>=3 and np.linalg.matrix_rank(xy-xy.mean(axis=0))==2:
        inside |= Delaunay(xy).find_simplex(query)>=0
    result = values[:,index].astype(float,copy=True)
    result[:,~inside] = np.nan
    return result


def mosaic_fields(fields, variable, times):
    """Same declared product pieces are a mosaic, not independent measurements.

    No inferred group from filenames. Unknown identity/processing, time mismatch
    and conflicting overlap stop this operation; no averaging resolves conflicts.
    """
    groups={};result=[];relations=[];order={ds.attrs['source_id']:i for i,ds in enumerate(fields)}
    for ds in fields:
        group=ds.attrs.get('mosaic_group')
        if group:groups.setdefault(group,[]).append(ds)
        else:result.append(ds)
    for group,members in groups.items():
        if len(members)==1:result.extend(members);continue
        if any(not ds.attrs.get('mosaic_evidence') or not ds.attrs.get('source_product') or not ds.attrs.get('processing_level') for ds in members):
            raise ValueError('Mosaic requires evidenced common product and processing identity')
        if len({(ds.attrs['source_product'],ds.attrs['processing_level']) for ds in members})!=1:
            raise ValueError('Mosaic product/processing identities conflict')
        points=[];columns=[];lookup={};overlap=0
        for ds in members:
            if ds[variable].attrs.get('spatial_semantics')!='grid_estimate' or 'time' not in ds or not np.array_equal(ds.time.values,times.values):
                raise ValueError('Mosaic needs common native dates and gridded-estimate support')
            xy,_,_=positions(ds);values=_values(ds,variable,times)
            for i,location in enumerate(xy):
                key=tuple(location)
                if key not in lookup:
                    lookup[key]=len(points);points.append(location);columns.append(values[:,i].copy())
                else:
                    j=lookup[key];a=columns[j];b=values[:,i];both=np.isfinite(a)&np.isfinite(b)
                    if not np.allclose(a[both],b[both],rtol=1e-12,atol=1e-12):
                        raise ValueError('Mosaic overlap conflicts; values cannot be silently averaged or overwritten')
                    a[~np.isfinite(a)]=b[~np.isfinite(a)];overlap+=1
        xy=np.asarray(points)
        members_ids=[ds.attrs['source_id'] for ds in members]
        identity='mosaic:'+sha256(json.dumps([group,members_ids]).encode()).hexdigest()[:20]
        ds=xr.Dataset({variable:(('time','point'),np.column_stack(columns))},
            coords=dict(time=times,point=np.arange(len(xy)),lat=('point',xy[:,1]),lon=('point',xy[:,0])),
            attrs=dict(members[0].attrs,source_id=identity,mosaic_members=json.dumps(members_ids)))
        ds[variable].attrs=dict(members[0][variable].attrs)
        if 'time_bounds' in members[0]:ds['time_bounds']=members[0].time_bounds
        result.append(ds)
        relations.append(dict(operation='same_product_spatial_mosaic',group=group,members=members_ids,
            output_source_id=identity,output_locations=len(xy),identical_overlap_locations=overlap,
            conflict_resolution='reject conflicting finite values; fill unknown from identical-product piece',
            evidence=[m.attrs['mosaic_evidence'] for m in members]))
    result.sort(key=lambda ds:min(order[sid] for sid in json.loads(ds.attrs['mosaic_members'])) if 'mosaic_members' in ds.attrs else order[ds.attrs['source_id']])
    return result,relations


@dataclass
class SpatialTask:
    fields: list
    auxiliary: list
    observations: pd.DataFrame
    template: xr.Dataset
    times: pd.DatetimeIndex
    request: dict
    audit: list
    self_reference: bool = False
    relationships: list = None
    evaluation_observations: pd.DataFrame = None
    reference_grid: xr.Dataset = None
    reference_operator: object = None
    target_alignment: list = None
    native_fields: list = None

    @classmethod
    def build(cls, parsed, request, audit):
        if request.get('semantic_type') != 'continuous' or not request.get('unit') or request['unit']=='UNKNOWN':
            raise ValueError('Continuous variable and confirmed unit required for spatial estimation')
        from ecodata.models.scientific_schema import compare_units, convert_matched_field, declared_quantity, identity,scoped_spatial_input

        variable = request['variable']; fields=[]; auxiliary=[]; observations=[]; targets=[]; primary=None
        requested_quantity=identity('',{'physical_variable':request.get('physical_variable','')})[0] or request.get('physical_variable')
        for role, ds in parsed:
            if role=='observations':
                frame=table_frame(ds).copy()
                if 'crs' not in frame and ds.attrs.get('crs'):frame['crs']=ds.attrs['crs']
                if {'unit','value','variable'} <= set(frame.columns):
                    frame=frame.reset_index(drop=True)
                    if not frame.unit.eq(request['unit']).all():
                        frame['value']=frame.value.astype(float)
                    for (name,source_unit), group in frame.groupby(['variable','unit'],sort=False):
                        quantity=identity('',{'physical_variable':name})[0] or name
                        if requested_quantity and quantity!=requested_quantity:
                            raise ValueError('Observation physical variable conflict')
                        if source_unit!=request['unit']:
                            report=compare_units(requested_quantity or quantity,request['unit'],quantity,source_unit)
                            if report["status"] not in {"equivalent","convertible"}:
                                raise ValueError('Observation physical identity or unit mismatch')
                            frame.loc[group.index,'value']=group.value*report["scale"]+report["offset"]
                            frame.loc[group.index,'unit']=request['unit']
                        frame.loc[group.index,'variable']=quantity
                observations.append(frame)
            elif role=='target':
                targets.append(ds)
            elif role in {'primary','background'}:
                selected=request.get('source_fields',{}).get(role,variable)
                if selected not in ds.data_vars and selected==variable and role not in request.get('source_fields',{}):
                    matches=[name for name in ds.data_vars if requested_quantity and
                             declared_quantity(name,ds[name].attrs)==requested_quantity]
                    if len(matches)==1:selected=matches[0]
                if selected not in ds.data_vars:
                    raise ValueError('Same-variable source missing unambiguous target; other variables must be auxiliary')
                confirmed=declared_quantity(selected,ds[selected].attrs)
                if selected!=variable:
                    if not confirmed or confirmed!=requested_quantity or variable in ds:
                        raise ValueError('Ambiguous source field or physical variable conflict')
                    ds=ds.rename({selected:variable})
                ds=scoped_spatial_input(ds,variable)
                physical_label=ds[variable].attrs.get('physical_variable')
                identity_label=confirmed or identity(physical_label,{})[0] or physical_label
                if ds[variable].attrs.get('units') != request['unit']:
                    quantity=requested_quantity or identity_label
                    ds=ds.assign({variable:convert_matched_field(ds[variable],quantity,request['unit'],
                                                                 verified_quantity=identity_label)})
                if identity_label and physical_label!=identity_label:
                    ds=ds.assign({variable:ds[variable].assign_attrs(physical_variable=identity_label)})
                if not ds[variable].attrs.get('physical_definition'):
                    derived_def = (ds[variable].attrs.get('long_name')
                                   or ds[variable].attrs.get('standard_name')
                                   or ds[variable].attrs.get('physical_variable')
                                   or identity_label)
                    if derived_def:
                        ds = ds.assign({variable: ds[variable].assign_attrs(physical_definition=str(derived_def))})
                support = ds[variable].attrs.get('spatial_semantics')
                if support not in {'point','grid_estimate','cell_mean'}:
                    raise ValueError('Unknown spatial support or unsupported cell totals/flux')
                if (ds.attrs.get('crs')
                        and not CRS.from_user_input(ds.attrs['crs']).equals(CRS.from_epsg(4326))
                        and (({'lat', 'lon'} <= set(ds[variable].dims) and ds.sizes.get('lat', 0) >= 2 and ds.sizes.get('lon', 0) >= 2)
                             or ({'y', 'x'} <= set(ds[variable].dims) and ds.sizes.get('y', 0) >= 2 and ds.sizes.get('x', 0) >= 2))):
                    from ecodata.spatial.regridding import reproject_dataset_to_4326
                    ds = reproject_dataset_to_4326(ds, variable, method='nearest' if support == 'point' else 'bilinear')
                positions(ds)
                if role=='primary':
                    if primary is not None: raise ValueError('One primary source required')
                    primary=ds
                if support=='point':
                    if ds[variable].attrs.get('units')!=request['unit'] or ds[variable].attrs.get('data_kind') not in {None,'continuous'}:
                        raise ValueError('Point source unit or data kind conflicts with request')
                    xy,dims,_=positions(ds)
                    if 'time' not in ds[variable].dims: raise ValueError('Point observation dates required')
                    t=pd.DatetimeIndex(ds.time.values); a=_values(ds,variable,t)
                    if ds[variable].attrs.get('temporal_semantics')=='accumulation':
                        if ('time_bounds' not in ds or ds.time_bounds.shape!=(len(t),2)
                                or not np.array_equal(ds.time_bounds.values[:,0],t.values)
                                or not np.all(ds.time_bounds.values[:,1]-ds.time_bounds.values[:,0]==np.timedelta64(1,'D'))):
                            raise ValueError('Accumulated point observations require explicit matching daily bounds')
                    observations.append(pd.DataFrame(dict(time=np.repeat(t,len(xy)),
                        station_id=np.tile([f'{ds.attrs.get("source_id","point")}:{i}' for i in range(len(xy))],len(t)),
                        longitude=np.tile(xy[:,0],len(t)),latitude=np.tile(xy[:,1],len(t)),value=a.ravel(),
                        unit=request['unit'],variable=ds[variable].attrs.get('physical_variable'),split='train',
                        temporal_semantics=ds[variable].attrs.get('temporal_semantics'),crs='EPSG:4326',
                        interval_seconds=86400 if ds[variable].attrs.get('temporal_semantics')=='accumulation' and 'time_bounds' in ds else np.nan)))
                else: fields.append(ds)
            elif role=='auxiliary': auxiliary.append(ds)
            else: raise ValueError('Unsupported spatial-fusion resource role: '+role)
        if primary is None and not observations: raise ValueError('A spatial field or station observations required')
        if len(targets)>1: raise ValueError('Ambiguous target geometry')
        if (request.get('target_lat') is None)!=(request.get('target_lon') is None):
            raise ValueError('Both target grid axes are required; use a target dataset for paired positions')
        if targets:
            t_ds = targets[0]
            if (t_ds.attrs.get('crs')
                    and not CRS.from_user_input(t_ds.attrs['crs']).equals(CRS.from_epsg(4326))
                    and (({'lat', 'lon'} <= set(t_ds.dims) and t_ds.sizes.get('lat', 0) >= 2 and t_ds.sizes.get('lon', 0) >= 2)
                         or ({'y', 'x'} <= set(t_ds.dims) and t_ds.sizes.get('y', 0) >= 2 and t_ds.sizes.get('x', 0) >= 2))):
                from ecodata.spatial.regridding import reproject_dataset_to_4326
                t_var = variable if variable in t_ds.data_vars else next(iter(t_ds.data_vars), None)
                if t_var:
                    t_ds = reproject_dataset_to_4326(t_ds, t_var, method='bilinear')
            template = t_ds
        elif request.get('target_lat') is not None and request.get('target_lon') is not None:
            template=xr.Dataset(coords=dict(lat=request['target_lat'],lon=request['target_lon']),attrs=dict(crs='EPSG:4326'))
        elif primary is not None: template=primary
        else: raise ValueError('Stations need an explicit target geometry')
        xy,_,_=positions(template)
        if not np.isfinite(xy).all() or (abs(xy[:,0])>180).any() or (abs(xy[:,1])>90).any():
            raise ValueError('Invalid target coordinates')
        if request.get('target_times') is not None: times=pd.DatetimeIndex(request['target_times'])
        elif primary is not None and 'time' in primary: times=pd.DatetimeIndex(primary.time.values)
        elif 'time' in template: times=pd.DatetimeIndex(template.time.values)
        else: times=pd.DatetimeIndex(sorted(pd.to_datetime(pd.concat(observations).time).unique()))
        if not len(times) or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError('Unique increasing target dates required')
        physical=requested_quantity
        for ds in fields:
            a=ds[variable]; attrs=a.attrs
            if attrs.get('units')!=request['unit'] or not attrs.get('physical_variable') or not attrs.get('physical_definition'):
                raise ValueError('Same-variable sources require unit, physical variable and definition')
            physical=physical or attrs['physical_variable']
            if attrs['physical_variable']!=physical: raise ValueError('Physical variable conflict')
            if fields and attrs.get('physical_definition')!=fields[0][variable].attrs.get('physical_definition'):
                raise ValueError('Physical definition conflict')
            if request.get('temporal_semantics') and attrs.get('temporal_semantics')!=request['temporal_semantics']:
                raise ValueError('Temporal semantics conflict')
            values=_values(ds,variable,times)
            if np.isinf(values).any() or (request.get('nonnegative') and (values<0).any()):
                raise ValueError('Invalid source values; missing sentinels require documented input decoding')
            report=RawInputQualityGate().validate(ds,variable=variable,requires_spatial=True,expected_unit=request['unit'])
            if report['status']=='BLOCK':raise ValueError('Raw input quality gate blocked spatial source: '+str(report))
            if attrs.get('temporal_semantics')=='accumulation':
                if 'time_bounds' not in ds or ds.time_bounds.dims!=('time','bounds'):
                    raise ValueError('Accumulations require explicit interval bounds')
                b=ds.time_bounds.sel(time=times).values
                if not np.array_equal(b[:,0],times.values) or not np.all(b[:,1]-b[:,0]==np.timedelta64(1,'D')):
                    raise ValueError('Reviewed accumulation path requires matching daily intervals')
        native_fields=sorted(fields,key=lambda ds:0 if ds is primary else 1)
        reference_grid=None;reference_operator=None;target_alignment=[]
        if request.get('target_grid'):
            if observations or auxiliary or primary is None or any(d[variable].attrs.get('spatial_semantics')!='cell_mean' for d in fields):
                raise ValueError('Explicit cell-grid reconstruction currently requires same-variable cell-mean fields; station/auxiliary target operators must be declared separately')
            from ecodata.spatial.regridding import resolve_target_grid,GridRegridder,RegridConfig,require_target_grid,contained_cell_grid
            from ecodata.core.schemas import EcoDataBundle
            from ecodata.algorithms.raster_reconstruction_task import edges,overlap_weights
            from scipy import sparse
            target=resolve_target_grid(fields,request['target_grid'])
            if targets or request.get('target_lat') is not None:
                for axis in ('lat','lon'):
                    if not np.array_equal(template[axis],target[axis]):raise ValueError('Conflicting target grid declarations')
            template=target
            reference_grid=contained_cell_grid(primary,target)
            ay=overlap_weights(edges(target.lat),edges(reference_grid.lat),True)
            ax=overlap_weights(edges(target.lon),edges(reference_grid.lon))
            reference_operator=sparse.kron(ay,ax,format='csr')
            aligned=[];primary_index=fields.index(primary) if len(fields)==1 else next(i for i,d in enumerate(fields) if d is primary)
            for ds in fields:
                clipped=ds
                for axis in ('lat','lon'):
                    halo=abs(float(ds[axis][1]-ds[axis][0]))*2
                    clipped=clipped.sel({axis:slice(float(target[axis][0])-halo,float(target[axis][-1])+halo)})
                result=GridRegridder(RegridConfig('conservative',tuple(target.lat.values),tuple(target.lon.values),variable)).apply(EcoDataBundle(clipped))
                out=result.data.dataset
                if 'time_bounds' in ds:out['time_bounds']=ds.time_bounds
                require_target_grid(out,target,variable)
                aligned.append(out);target_alignment.append(dict(operation='spatial.regrid.conservative',status='PASS',source_id=ds.attrs['source_id'],record=result.record.as_dict()))
            fields=aligned;primary=fields[primary_index]
            request=dict(request,target_lat=target.lat.values.tolist(),target_lon=target.lon.values.tolist(),
                completed_preparation=[*request.get('completed_preparation',[]),*target_alignment])
        self_reference=not observations
        if self_reference:
            if primary is None: raise ValueError('No visible validation anchors')
            reference=reference_grid if reference_grid is not None else primary
            pxy,_,_=positions(reference); values=_values(reference,variable,times)
            observations=[pd.DataFrame(dict(time=np.repeat(times,len(pxy)),station_id=np.tile(np.arange(len(pxy)).astype(str),len(times)),
                longitude=np.tile(pxy[:,0],len(times)),latitude=np.tile(pxy[:,1],len(times)),value=values.ravel(),
                unit=request['unit'],variable=physical,split='train',temporal_semantics=primary[variable].attrs.get('temporal_semantics')))]
        obs=pd.concat(observations,ignore_index=True).copy()
        if 'variable' not in obs and (physical or requested_quantity):
            obs['variable'] = physical or requested_quantity
        if 'temporal_semantics' not in obs and request.get('temporal_semantics'):
            obs['temporal_semantics'] = request['temporal_semantics']
        if 'split' not in obs and request.get('desktop_user_observations'):
            obs['split'] = 'train'
        required={'time','station_id','longitude','latitude','value','unit','variable','split','temporal_semantics'}
        if not required<=set(obs) or not obs.split.isin(['train','test']).all() or not obs.split.eq('train').any():
            raise ValueError('Declared training observations required; only train/test splits are supported, test never enters fitting')
        obs.time=pd.to_datetime(obs.time,errors='raise'); obs.station_id=obs.station_id.astype(str)
        observation_crs=request.get('observation_crs',request.get('parameters',{}).get('observation_crs',request.get('crs')))
        if 'crs' in obs:
            if obs.crs.isna().any() or any(not CRS.from_user_input(c).equals(CRS.from_epsg(4326)) for c in obs.crs.unique()):
                raise ValueError('Station coordinates need explicit EPSG:4326')
        elif not observation_crs or not CRS.from_user_input(observation_crs).equals(CRS.from_epsg(4326)):
            if not self_reference:raise ValueError('Observation CRS unknown; confirm before fusion')
        if obs.duplicated(['station_id','time']).any(): raise ValueError('Duplicate station/date')
        if obs[['longitude','latitude']].isna().any().any() or obs.groupby('station_id')[['longitude','latitude']].nunique().gt(1).any().any():
            raise ValueError('Station identity must bind stable finite coordinates')
        station_xy=obs.drop_duplicates('station_id')[['longitude','latitude']].to_numpy(float)
        if (not np.isfinite(station_xy).all() or len(np.unique(station_xy,axis=0))!=len(station_xy)
                or (abs(station_xy[:,0])>180).any() or (abs(station_xy[:,1])>90).any()):
            raise ValueError('Invalid or duplicate station coordinates')
        if obs.unit.isna().any():
            raise ValueError('Observation quantity/unit unknown or conflicting')
        if not obs.unit.eq(request['unit']).all():
            from ecodata.engines.units import UnitEngine

            eng_u = UnitEngine()
            for u in obs.unit.unique():
                if str(u).strip().upper() in {'', 'UNKNOWN', 'UNCONFIRMED', 'NONE'}:
                    raise ValueError('Observation quantity/unit unknown or conflicting')
                if str(u) != request['unit']:
                    try:
                        scale, offset = eng_u.affine(str(u), request['unit'])
                    except Exception as exc:
                        raise ValueError('Observation quantity/unit unknown or conflicting') from exc
                    mask_u = obs.unit.eq(u)
                    obs.loc[mask_u, 'value'] = obs.loc[mask_u, 'value'].to_numpy(float) * scale + offset
                    obs.loc[mask_u, 'unit'] = request['unit']
        if obs.variable.isna().any() or obs.variable.nunique()!=1:
            raise ValueError('Observation quantity/unit unknown or conflicting')
        physical=physical or obs.variable.iloc[0]
        if not obs.variable.eq(physical).all(): raise ValueError('Observation/background physical variable conflict')
        temporal=request.get('temporal_semantics') or (fields[0][variable].attrs.get('temporal_semantics') if fields else obs.temporal_semantics.iloc[0])
        if temporal not in {'instantaneous','accumulation'}:
            raise ValueError('Temporal support '+repr(temporal)+' is unsupported or UNKNOWN: spatial estimation currently accepts instantaneous values or explicitly bounded daily accumulations; no guessed interval/window')
        if not obs.temporal_semantics.eq(temporal).all() or any(ds[variable].attrs.get('temporal_semantics')!=temporal for ds in fields):
            raise ValueError('Source temporal semantics differ')
        request=dict(request,temporal_semantics=temporal)
        if request.get('temporal_semantics') and not obs.temporal_semantics.eq(request['temporal_semantics']).all():
            raise ValueError('Observation temporal support conflicts with task')
        if request.get('temporal_semantics')=='accumulation' and not self_reference:
            if 'interval_seconds' not in obs or not obs.interval_seconds.eq(86400).all():
                raise ValueError('Daily accumulated observations need declared 86400-second intervals')
        if np.isinf(obs.value).any() or (request.get('nonnegative') and (obs.value<0).any()):
            raise ValueError('Invalid observation values')
        evaluation=obs.loc[obs.split.eq('test')].copy()
        obs=obs.loc[obs.split.eq('train')].copy()
        if not evaluation.empty:
            if set(evaluation.station_id)&set(obs.station_id):
                raise ValueError('Final test locations must be disjoint from training locations')
            if not set(evaluation.time)<=set(times):
                raise ValueError('Final test dates outside application time support')
        if obs.station_id.nunique()<3: raise ValueError('At least three spatial locations required for leave-location-out validation')
        for ds in auxiliary:
            positions(ds)
            if any(not a.attrs.get('units') for n,a in ds.data_vars.items() if n!='time_bounds'):
                raise ValueError('Auxiliary quantities require their own units')
        fields.sort(key=lambda ds:0 if ds is primary else 1)
        identities=[ds.attrs.get('source_id') for ds in fields]
        if any(not sid for sid in identities) or len(set(identities))!=len(identities):
            raise ValueError('Spatial fields require distinct stable source identities')
        if self_reference:
            root=primary.attrs.get('source_id')
            for ds in [*fields[1:],*auxiliary]:
                lineage=ds.attrs.get('derived_from',[])
                if isinstance(lineage,str):
                    try:lineage=json.loads(lineage)
                    except json.JSONDecodeError:lineage=[lineage]
                if root in lineage or ds.attrs.get('source_id')==root:
                    raise ValueError('Derived reference alias requires replay after masking; cannot leak held anchors')
        request=dict(request,physical_variable=physical)
        fields,relationships=mosaic_fields(fields,variable,times)
        return cls(fields,auxiliary,obs,template,times,request,audit,self_reference,relationships,evaluation,
                   reference_grid,reference_operator,target_alignment,native_fields)

    def query_grid(self,query):
        return positions(self.template)[0] if self.reference_grid is not None else query

    def observe_grid(self,values,query):
        if self.reference_grid is None:return values
        xy,_,_=positions(self.reference_grid)
        index=cKDTree(xy).query(query)[1]
        if not np.allclose(xy[index],query,rtol=0,atol=1e-9):raise ValueError('Evaluation locations must be original reference cells')
        if values.shape[1]!=self.reference_operator.shape[1]:raise ValueError('Candidate did not execute the complete target grid')
        return (self.reference_operator@values.T).T[:,index]

    def cohort(self, train_ids, query, times):
        stations=self.observations.drop_duplicates('station_id').set_index('station_id').loc[train_ids]
        sxy=stations[['longitude','latitude']].to_numpy(float)
        y=self.observations.pivot(index='time',columns='station_id',values='value').reindex(index=times,columns=train_ids).to_numpy(float)
        allxy=np.concatenate([query,sxy]); sources=[]; aux=[]
        for ds in self.fields:
            if self.self_reference and ds is self.fields[0]:
                # Replay the primary after removing held locations, including all dates.
                original=self.reference_grid if self.reference_grid is not None else ds
                xy, _, _ = positions(original)
                visible = coincident_positions(xy, sxy)
                vals = _values(original, self.request['variable'], times)[:, visible]
                sources.append(interpolate_weighted_values(vals, xy[visible], allxy))
            elif self.reference_grid is not None:
                targetxy=positions(self.template)[0]
                if not np.array_equal(query,targetxy):raise ValueError('Candidate query is not the declared target grid')
                fine=_values(ds,self.request['variable'],times)
                sources.append(np.concatenate([fine,self.observe_grid(fine,sxy)],axis=1))
            else: sources.append(sample(ds,self.request['variable'],times,allxy))
        for ds in self.auxiliary:
            for name in ds.data_vars:
                if name!='time_bounds': aux.append((name,sample(ds,name,times,allxy),ds[name].attrs['units']))
        variable = self.request['variable']
        geometry = ({name: tuple(self.template[name].values) for name in ('lat', 'lon')}
                    if all(name in self.template.coords and self.template[name].dims == (name,)
                           for name in ('lat', 'lon')) else {})
        return dict(y=y,query_count=len(query),sources=sources,aux=aux,sxy=sxy,allxy=allxy,times=pd.DatetimeIndex(times),auxiliary_fields=self.auxiliary,
                    conditioning_role='degraded_product' if self.self_reference else 'station_observations',
                    source_attrs=[dict(ds[variable].attrs) for ds in self.fields],
                    source_ids=[ds.attrs.get('source_id', f'paired-{i}') for i,ds in enumerate(self.fields)],
                    source_bounds={i:ds.time_bounds.sel(time=times) for i,ds in enumerate(self.fields)
                                   if 'time_bounds' in ds and 'time' in ds.time_bounds.dims and pd.Index(times).isin(ds.time.values).all()},
                    **{f'target_{name}': values for name, values in geometry.items()})


def development_block_feedback(candidate, baseline, source):
    """Bounded paired diagnostics on the same development dates and regions."""
    from collections import defaultdict

    def groups(row):
        results = defaultdict(list)
        for block in row['blocked_validation']['blocks']:
            results[block['date'], block['region']].append(block['metrics'])
        return results

    left, right = groups(candidate), groups(baseline)
    if left.keys() != right.keys():
        return None
    rows = []
    for (date, region), scores in left.items():
        controls = right[date, region]
        if [s['count'] for s in scores] != [s['count'] for s in controls]:
            return None
        count = sum(s['count'] for s in scores)

        def pool(items):
            return (float(np.sqrt(sum(s['RMSE'] ** 2 * s['count'] for s in items) / count)),
                    sum(s['Bias'] * s['count'] for s in items) / count)

        rmse, bias = pool(scores)
        baseline_rmse, baseline_bias = pool(controls)
        rows.append(dict(date=date, region=region, count=count, coverage=1.,
                         RMSE_change=rmse-baseline_rmse, candidate_bias=bias, baseline_bias=baseline_bias))
    ordered = sorted(rows, key=lambda block: block['RMSE_change'])
    return dict(comparator=source, count=len(rows),
                improved=sum(block['RMSE_change'] < -1e-12 for block in rows),
                degraded=sum(block['RMSE_change'] > 1e-12 for block in rows),
                largest_gains=[block for block in ordered if block['RMSE_change'] < -1e-12][:3],
                largest_losses=[block for block in reversed(ordered) if block['RMSE_change'] > 1e-12][:3])


class SpatialGraph:
    """Execute the same typed graph on a supplied prediction-only spatial cohort."""

    def __init__(self,request,budget):
        self.request=request
        self.budget=budget
        self.records={}
        from ecodata.algorithms.platform_search import platform_registry
        from ecodata.algorithms.spatial_registry_binding import operations
        self.registry=platform_registry()
        from ecodata.algorithms.spatial_registry_binding import field_operations
        self.registry_operations=operations(self.registry) if request.get('registry_expansion',True) else {}
        self.field_operations=field_operations(self.registry) if request.get('registry_expansion',True) else {}
        self.components=dict(COMPONENTS,**{identifier:dict(kind='estimate',backend=spec.backend)
            for identifier,spec in {**self.registry_operations,**self.field_operations}.items()})
        self.account=SearchAccount(budget['objective_limit'],budget['wall_seconds'],total_calls=budget.get('total_call_limit'))

    def recommendation_ports(self, aux_count):
        contracts=graph_components(self.registry,allow_training=self.request.get('allow_training',False),
                                  has_auxiliary=bool(aux_count))
        components = {name: spec for name, spec in contracts.items() if name in self.components}
        for name, spec in components.items():
            if name in self.registry_operations:
                spec['first_round_eligible'] = name in getattr(self,'compatible_station_operations',())
                spec['binding_evidence'] = ('Real plugin compatibility passed on first retained observation frame'
                    if spec['first_round_eligible'] else 'Conditional on station compatibility; no proved native binding')
            elif name in self.field_operations:
                spec['first_round_eligible'] = name in getattr(self,'compatible_field_operations',())
                spec['binding_evidence'] = ('Real plugin compatibility passed on retained field parents'
                    if spec['first_round_eligible'] else 'Conditional on different parents/parameters; not globally unavailable')
            else:
                spec['first_round_eligible'] = True
                spec['binding_evidence'] = 'Task-native operation with bound resource types; numerical admission still required'
        if not (self.request.get('parameters') or {}).get('target_valid_range'):
            components.pop('constraint.declared_range_projection',None)
        resources = {'observations': self.intern('spatial.observations', [], {})}
        for index in range(aux_count):
            resources[f'aux:{index}'] = self.intern('spatial.auxiliary', [], dict(index=index))
        return components, resources

    def bind_recommendation(self,proposal,sources,components,resources,*,measured_observations=True):
        from ecodata.algorithms.registered_graph import validate
        graph=validate(proposal,self.registry,len(sources),components=components,resources=resources,
                       for_recommendation=True)
        bindings={f'source:{i}':key for i,key in enumerate(sources)}
        bindings.update(resources)
        for node in graph['nodes']:
            operation=node['algorithm']
            parents = [bindings[p] for p in node['parents']]
            parameters = node['parameters']
            observations = resources.get('observations') if measured_observations else None
            if observations is not None:
                spec = self.field_operations.get(operation)
                if (spec is not None and spec.requires_observations
                        and self.input_names(operation) == ['field', 'observations']
                        and len(parents) == 1 and parents[0] != observations):
                    # The spatial task has a unique retained observation resource for this role.
                    parents.append(observations)
                elif (operation in {'fusion.primary_weighted_mean', 'fusion.series_missing_fallback'}
                        and observations in parents and self.request.get('temporal_semantics') == 'instantaneous'):
                    # The station leaf is a sparse conditioning matrix. The consumer needs
                    # a field at the very same times and query positions as its grid parent.
                    # Keep parent order and primary index; this is an estimate from retained stations.
                    estimate = self.intern('spatial.idw', [observations], dict(power=2.))
                    parents = [estimate if parent == observations else parent for parent in parents]
            if operation == 'raster_task.nonnegative' and self.request.get('nonnegative') is True:
                # The equivalent existing clipping kernel supports named timed axes.
                operation = 'constraint.series_nonnegative'
            if operation not in components or len(parents) != len(self.input_names(operation)):
                if operation in COMPONENTS:
                    raise ValueError('Task operation requires its declared resources or training permission: '+operation)
                bindings[node['id']] = self.intern_registry_proposal(operation, parents, parameters)
                continue
            if operation in {'spatial.idw','spatial.residual_idw'}:parameters={'power':2.,**parameters}
            if operation=='spatial.blend':parameters={'weight':.5,**parameters}
            bindings[node['id']]=self.intern(operation,parents,parameters)
        return bindings[graph['output']]

    def intern_registry_proposal(self, operation, parents, parameters):
        """Bind an explicitly proposed Registry operation without changing mutation pools."""
        from ecodata.algorithms.contracts import accepts_source_count
        from ecodata.algorithms.port_contracts import is_executable_plugin

        plugin = self.registry.get(operation)
        spec = plugin.spec
        if not is_executable_plugin(spec, plugin) or spec.category == 'validation':
            raise ValueError(f'{operation} is unavailable for processing ({spec.status})')
        if spec.requires_training and not self.request.get('allow_training'):
            raise ValueError(f'{operation} needs training permission')
        roles = [self.records[parent]['operation'] for parent in parents]
        uses_observations = 'spatial.observations' in roles
        if uses_observations and (roles[-1] != 'spatial.observations' or roles.count('spatial.observations') != 1
                                  or not spec.requires_observations):
            raise ValueError(f'{operation} has no matching explicit retained-observation edge')
        if 'spatial.auxiliary' in roles:
            raise ValueError(f'{operation} needs a task binding that preserves auxiliary variable identity and unit')
        count = len(parents) - uses_observations
        if count < 1 or not accepts_source_count(spec.input_contract, count):
            raise ValueError(f'{operation} cannot use {count} paired field parents')
        if spec.requires_observations and not uses_observations:
            raise ValueError(f'{operation} requires an explicit observations parent')
        row = dict(operation=operation, parents=list(parents), parameters=parameters,
                   registry_proposal=True, uses_observations=uses_observations)
        key = sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()[:20]
        self.records.setdefault(key, row)
        return key

    def intern(self,op,parents,parameters):
        parents=list(parents)
        if op=='spatial.smooth_ratio' and not self.request.get('allow_training'):
            raise ValueError('Smooth ratio needs training permission')
        if op in self.field_operations and self.field_operations[op].requires_training and not self.request.get('allow_training'):
            raise ValueError(f'{op} needs training permission')
        if op in self.registry_operations and not parents:
            parents=[self.intern('spatial.observations',[],{})]
        if op in {'spatial.idw','spatial.aux_affine','spatial.affine','spatial.ratio','spatial.residual_idw','spatial.local_ratio','spatial.smooth_ratio'}:
            observations=self.intern('spatial.observations',[],{})
            if op=='spatial.idw' and not parents:parents=[observations]
            elif op=='spatial.aux_affine' and not parents:
                parents=[self.intern('spatial.auxiliary',[],dict(index=parameters['index'])),observations]
            elif op in {'spatial.affine','spatial.ratio','spatial.residual_idw','spatial.local_ratio','spatial.smooth_ratio'} and len(parents)==1:
                parents.append(observations)
        if op=='spatial.blend' and parents[0]==parents[1]:return parents[0]
        if op in {'spatial.affine','spatial.ratio'} and self.records.get(parents[0],{}).get('operation')==op:return parents[0]
        row=dict(operation=op,parents=list(parents),parameters=parameters)
        key=sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()[:20];self.records.setdefault(key,row)
        return key

    def nodes(self,key):
        result=[];seen=set();paired={key};datasets=set()
        def is_registry(row):
            return row.get('registry_proposal') or row['operation'] in self.field_operations
        def visit(k):
            if k in seen:return
            seen.add(k);r=self.records[k]
            for p in r['parents']:
                if not is_registry(r):paired.add(p)
                elif is_registry(self.records[p]):datasets.add(p)
                visit(p)
            params = r['parameters']
            if r.get('registry_proposal'):
                count = len(r['parents']) - r['uses_observations']
                names = [f'field_{i}' for i in range(count)]
                if r['uses_observations']:
                    names.append('observations')
            else:
                names = self.input_names(r['operation'])
            edges = {name:(p, 'dataset' if is_registry(r) and is_registry(self.records[p]) else 'field')
                     for name,p in zip(names,r['parents'])}
            result.append(Node(k,r['operation'],edges,params))
        visit(key)
        # One branch can feed a second registered algorithm while another feeds the paired scorer.
        for node in result:
            if is_registry(self.records[node.id]):
                node.parameters = dict(node.parameters, _registry_node=node.id, _paired_output=node.id in paired,
                                       _dataset_output=node.id in datasets)
        return result

    def input_names(self,op):
        if op in self.registry_operations:return ['observations']
        if op in self.field_operations:
            spec = self.field_operations[op]
            arity = spec.input_contract.get('source_arity') or spec.input_contract.get('min_sources') or 1
            if spec.requires_observations and arity == 1:
                return ['field', 'observations']
            return ['left','right'] if arity == 2 else ['input']
        if op in {'spatial.source','spatial.observations','spatial.auxiliary'}:return []
        if op=='spatial.idw':return ['observations']
        if op=='spatial.aux_affine':return ['covariate','observations']
        if op=='spatial.blend':return ['left','right']
        return ['field','observations']

    def executor(self,cohort,phase):
        port=Port('spatial_estimate_pair',('units',)); nq=cohort['query_count']; allxy=cohort['allxy']; sxy=cohort['sxy']
        def interpolate(values, power):
            return interpolate_weighted_values(values, sxy, allxy, power)
        def operation(op):
            def run(inputs,p,external):
                token=self.account.before(op,phase,p,requires_training=op in {'spatial.affine','spatial.ratio','spatial.aux_affine','spatial.smooth_ratio'})
                try:
                    detail={}
                    output_kind='spatial_estimate_pair'
                    y=inputs['observations'].value if 'observations' in inputs else None
                    if op in self.registry_operations:
                        from ecodata.algorithms.spatial_registry_binding import execute
                        deadline=self.budget.get('kernel_seconds',self.request.get('kernel_seconds'))
                        if deadline is not None:
                            remaining=(self.account.deployment_seconds-(perf_counter()-self.account.deployment_started)
                                if self.account.deployment_started is not None and phase in {'deploy','validation_audit'} else
                                self.account.seconds-self.account.deployment_time_reserve-(perf_counter()-self.account.started))
                            deadline=max(.001,min(float(deadline),remaining))
                        result,detail=execute(self.registry.get(op),y,cohort,self.request,parameters=p,timeout=deadline)
                    elif op=='spatial.observations':
                        result=cohort['y'].copy();output_kind='spatial_conditioning_matrix'
                        detail.update(coordinates=sxy.tolist(),role='retained observations only')
                    elif op=='spatial.auxiliary':
                        result=cohort['aux'][p['index']][1].copy();output_kind='spatial_covariate_matrix'
                        detail.update(name=cohort['aux'][p['index']][0],units=cohort['aux'][p['index']][2],role='covariate; never a target observation')
                    elif op=='spatial.source':
                        i = p['index']
                        result=cohort['sources'][i].copy()
                        detail.update(source_index=i, source_id=cohort['source_ids'][i] if cohort.get('source_ids') else f'paired-{i}',
                                      source_attrs=cohort['source_attrs'][i] if cohort.get('source_attrs') else {})
                    elif op=='spatial.idw': result=interpolate(y,p['power'])
                    elif op=='spatial.aux_affine':
                        x=inputs['covariate'].value;slope,intercept,failed=fit_affine_frames(x[:,nq:],y)
                        result=slope*x+intercept
                        if failed: raise ValueError('Auxiliary affine response cannot be identified in every date; no invented coefficient')
                    elif op=='spatial.blend':
                        a=inputs['left'].value;b=inputs['right'].value;w=p['weight']
                        if not np.isfinite(w) or not 0<=w<=1:raise ValueError('Convex blend weight must be in [0,1]')
                        result=blend_fields(a,b,w)
                    else:
                        a=inputs['field'].value; station=a[:,nq:]
                        if op=='spatial.affine':
                            slope,intercept,failed=fit_affine_frames(station,y);result=slope*a+intercept
                            detail['unidentifiable_dates_identity']=failed
                            detail.update(coefficient_sha256=sha256(slope.tobytes()+intercept.tobytes()).hexdigest(),
                                slope_range=[float(slope.min()),float(slope.max())],intercept_range=[float(intercept.min()),float(intercept.max())])
                        elif op=='spatial.ratio':
                            ratio,ok=fit_ratio_frames(station,y);result=ratio*a
                            detail['unidentifiable_dates_identity']=int((~ok).sum())
                        elif op in {'spatial.local_ratio','spatial.smooth_ratio'}:
                            if not self.request.get('nonnegative') or (a<0).any() or (y<0).any():
                                raise ValueError('Local scaling requires nonnegative quantities')
                            valid=(station>0)&(y>0)&np.isfinite(station)&np.isfinite(y)
                            if (valid.sum(axis=1)<3).any():
                                raise ValueError('Insufficient positive station pairs for local scaling')
                            log_ratio=np.full(y.shape,np.nan)
                            log_ratio[valid]=np.log(y[valid])-np.log(station[valid])
                            if op=='spatial.local_ratio':
                                result=a*np.exp(interpolate(log_ratio,2.))
                            else:
                                from .spatial_selection_protocol import smooth_ratio
                                result=smooth_ratio(a,allxy,sxy,station,log_ratio)
                            detail.update(positive_pairs=valid.sum(axis=1).tolist())
                        elif op=='spatial.residual_idw':
                            delta = residual_difference(y, station)
                            correction = interpolate(delta, p['power'])
                            result = residual_addition(a, correction)
                            # Compute fallback only when the background actually has gaps.
                            if not np.isfinite(a).all():
                                result = np.where(np.isfinite(a), result, interpolate(y, p['power']))
                        else:raise ValueError('Unregistered spatial operation')
                    self.account.after(token)
                    metadata=dict(operation=op,units=self.request['unit'],**detail) if 'units' not in detail else dict(operation=op,**detail)
                    return dict(field=Artifact(output_kind,result,metadata))
                except Exception as exc:
                    self.account.after(token,error=exc);raise
            return run
        adapters={}
        observations=Port('spatial_conditioning_matrix',('units',));covariate=Port('spatial_covariate_matrix',('units',))
        for op in self.components:
            names=self.input_names(op)
            output=observations if op=='spatial.observations' else covariate if op=='spatial.auxiliary' else port
            ports={n:observations if n=='observations' else covariate if n=='covariate' else port for n in names}
            adapters[op,'run']=NodeAdapter(ports,{'field':output},operation(op),version=VERSION,
                decision_contract=dict(self.components[op],scope='paired spatial-estimate task component; not a new scientific method'))
        runtime = self

        class PairedProposalExecutor(NumericalDAGExecutor):
            def adapter(self, node):
                if '_registry_node' not in node.parameters:
                    return super().adapter(node)
                names = tuple(name for name in node.inputs if name != 'observations')
                uses_observations = 'observations' in node.inputs
                as_paired = node.parameters['_paired_output']
                as_dataset = node.parameters['_dataset_output']
                key = (node.id, tuple(node.inputs.items()), as_paired, as_dataset)
                if key not in self.adapters:
                    from ecodata.algorithms.spatial_registry_binding import execute_registry_field, adapt_paired_output

                    plugin = runtime.registry.get(node.operation)
                    dataset_port = Port('spatial_registry_dataset', ())
                    inputs = {name: dataset_port if node.inputs[name][1] == 'dataset' else port for name in names}
                    if uses_observations:
                        inputs['observations'] = observations

                    def run(bound, parameters, external):
                        p = {name: value for name, value in parameters.items() if name not in ('_registry_node','_paired_output','_dataset_output')}
                        row = runtime.records[node.id]
                        can_plan = not row.get('frozen_route') and phase not in {'deploy','validation_audit','fixed_control_audit'}
                        data, detail = execute_registry_field(runtime.registry, plugin.spec.id,
                            [(bound[name].value,bound[name].metadata) for name in names], cohort, runtime.request,
                            parameters=p, retained=bound['observations'].value if uses_observations else None,
                            native_binding=not row.get('registry_proposal'),
                            frozen_graph=row.get('resolved_field_graph'), allow_planning=can_plan,
                            account=runtime.account, phase=phase)
                        metadata=dict(operation=plugin.spec.id, **detail)
                        output={}
                        if as_dataset:
                            output['dataset']=Artifact(dataset_port.kind, data, metadata)
                        if as_paired:
                            values, boundary=adapt_paired_output(runtime.registry,data,cohort,runtime.request,
                                frozen_graph=row.get('resolved_paired_graph'), allow_planning=can_plan,
                                account=runtime.account, phase=phase)
                            evidence=metadata if not as_dataset else {'operation':plugin.spec.id}
                            output['field']=Artifact(port.kind,values,dict(units=runtime.request['unit'],**evidence,**boundary))
                            row.setdefault('resolved_paired_graph',boundary['resolved_paired_graph'])
                        row.setdefault('resolved_field_graph',detail['resolved_field_graph'])
                        return output

                    outputs = {**({'dataset':dataset_port} if as_dataset else {}), **({'field':port} if as_paired else {})}
                    self.adapters[key] = NodeAdapter(inputs, outputs, run, version=VERSION)
                return self.adapters[key]

        return PairedProposalExecutor(adapters, version=VERSION)


def predict_cohort_graph(graph,cohort,request):
    """Execute one frozen graph without access to reference values or a search loop."""
    runtime=SpatialGraph(request,dict(objective_limit=64,wall_seconds=30,kernel_seconds=10))
    sources=[runtime.intern('spatial.source',[],dict(index=i)) for i in range(len(cohort['sources']))]
    components,resources=runtime.recommendation_ports(len(cohort['aux']))
    key=runtime.bind_recommendation(graph,sources,components,resources,
        measured_observations=cohort.get('conditioning_role') != 'degraded_product')
    result=runtime.executor(cohort,'sample_review').run(runtime.nodes(key),key)
    values=result['outputs']['field'].value[:,:cohort['query_count']]
    if request.get('nonnegative'):values=np.maximum(values,0.)
    return values,result['trace']


class SpatialSearch(SpatialGraph):
    def __init__(self,task,folder,budget,seed,model=None,progress=None):
        self.progress=progress
        self.task=task; self.folder=Path(folder); self.request=task.request; self.rng=np.random.default_rng(seed)
        self.seed=seed
        self.budget=budget
        super().__init__(self.request,budget)
        self.registry_operations = {key: spec for key, spec in self.registry_operations.items()
                                    if not spec.requires_auxiliary or task.auxiliary}
        # Selected graph + fixed single-source comparator require a protected
        # post-selection allowance, in addition to final product deployment.
        self.account.protect_deployment(96,min(30.,budget['wall_seconds']*.2))
        self.account.configure_deployment(32,min(30.,budget['wall_seconds']*.2))
        declaration=policy(self.request)
        if not declaration.get('calibration_scope_match',False) and not self.request.get('search_stopping'):
            declaration=dict(enabled=False,evidence='Existing stopping thresholds not calibrated for this spatial task; numerical/time budget applies')
        self.stopper=SearchStopper(declaration,np.finfo(float).eps)
        self.records={};self.rows=[];self.transitions=[];self.attempts=0;self.novel_executions=0;self.numerical_rounds=0
        self.recommendation_receipts=[];self.recommended_parents=[]
        self.promotion_baseline=None;self.promotion_support=False;self.folds=[];self.executors=[];self.state_seen={}
        meta=task.observations.drop_duplicates('station_id').sort_values(['longitude','latitude','station_id'])
        explicit=task.evaluation_observations is not None and not task.evaluation_observations.empty
        self.location_protocol=split_locations(meta,seed,explicit_test=explicit,
            declaration=self.request.get('spatial_validation'),
            target_xy=None if task.self_reference else positions(task.template)[0])
        selection_ids=self.location_protocol['selection_ids']
        groups=[held for _,held in self.location_protocol['folds']]
        # Last date block is confirmation only and cannot influence search/stop.
        from ecodata.algorithms.spatial_selection_protocol import split_dates
        self.search_times,self.confirm_times,self.date_protocol=split_dates(task.times)
        self.groups=groups
        if 'confirmation_times' in self.request:
            requested=pd.DatetimeIndex(self.request['confirmation_times'])
            if requested.hasnans or requested.has_duplicates:
                raise ValueError('Invalid pre-reserved confirmation times')
            self.confirm_times=task.times.intersection(requested)
            self.search_times=task.times.difference(self.confirm_times)
            if len(self.confirm_times)!=len(requested):
                raise ValueError('Reserved confirmation times are absent from actual search input')
            temporal_proxy = task.self_reference and self.request.get('aligned_joint_support') and self.request.get('temporal_semantics') == 'instantaneous'
            if len(requested) and (not len(self.search_times) or
                    (self.confirm_times.min() <= self.search_times.max() if temporal_proxy else
                     self.confirm_times.min().normalize() <= self.search_times.max().normalize())):
                raise ValueError('Reserved confirmation must be strictly later than selection')
            self.date_protocol.update(version='explicit_reserved_dates',
                selection_times=[str(t) for t in self.search_times],confirmation_times=[str(t) for t in self.confirm_times],
                selection_dates=int(self.search_times.normalize().nunique()),confirmation_dates=int(self.confirm_times.normalize().nunique()),
                sufficient=self.search_times.normalize().nunique()>=3 and self.confirm_times.normalize().nunique()>=3,
                date_overlap=bool(len(self.search_times.normalize().intersection(self.confirm_times.normalize()))))
            reservation=self.request.get('recommendation_isolation',{})
            if reservation.get('status')=='RESERVED':
                previous=pd.DatetimeIndex(reservation['recommendation_review_times'])
                if len(previous.intersection(self.confirm_times)):
                    raise ValueError('Recommendation and mutation confirmation units overlap')
        # Outer test values cannot affect even tie resolution or stopping.
        visible=task.observations[task.observations.station_id.isin(selection_ids)&task.observations.time.isin(self.search_times)]
        finite=visible.value.to_numpy(float);finite=finite[np.isfinite(finite)]
        if not len(finite):raise ValueError('No finite selection labels')
        self.resolution=np.finfo(float).eps*max(1,len(finite))*max(1.,float(np.max(abs(finite))))
        for retained,held in self.location_protocol['folds']:
            query=meta.set_index('station_id').loc[held,['longitude','latitude']].to_numpy(float)
            reference=task.observations.pivot(index='time',columns='station_id',values='value').reindex(index=self.search_times,columns=held).to_numpy(float)
            cohort=task.cohort(retained,task.query_grid(query),self.search_times)
            if not np.isfinite(reference).any(): raise ValueError('Spatial holdout has no finite labels')
            self.folds.append(dict(held=list(held),train=retained,query=query,reference=reference,cohort=cohort,
                support_sha256=fixed_support(reference,held,self.search_times)))
            self.executors.append(self.executor(cohort,'search'))
        self.reconstruction=None;self.reconstruction_predictions={}
        from ecodata.evaluation.fusion_protocol import prepare
        reviewed_native=bool(task.native_fields) and all(d[self.request['variable']].attrs.get('spatial_semantics')=='cell_mean' for d in task.native_fields)
        evaluation_policy=self.request.get('evaluation_policy','evidence_adaptive_v1' if task.reference_grid is not None or not task.self_reference or reviewed_native else 'legacy_primary_grid_v1')
        if evaluation_policy not in {'evidence_adaptive_v1','legacy_primary_grid_v1'}:
            raise ValueError('Unknown spatial evaluation policy')
        self.evaluation_plan,self.reconstruction=prepare(task,self.search_times,seed) if evaluation_policy=='evidence_adaptive_v1' else (
            dict(version='legacy_primary_grid_v1',mode='PRIMARY_GRID_RECONSTRUCTION_PROXY' if task.self_reference else 'OBSERVATION_HOLDOUT',
                 accuracy_established=False,selection_meaning='Legacy held-location proxy; not fine-scale accuracy',source_bonus=0),None)
        if self.reconstruction is not None:
            self.reconstruction_executor=self.executor(self.reconstruction['cohort'],'search')
            self.resolution=np.finfo(float).eps
        self.review_axes=['space','time'] if len(task.times.normalize().unique())>=6 or 'confirmation_times' in self.request else ['space']
        if self.progress:
            self.progress('评价依据：'+self.evaluation_plan['mode']+'；'+self.evaluation_plan['selection_meaning'])
        save(self.folder/'evaluation_protocol.json',self.evaluation_plan)
        from ecodata.algorithms.spatial_registry_binding import compatible_field_operations

        self.bridge_field_candidates = {}
        self.bridge_field_rejections = {}
        self.compatible_field_operations = (
            compatible_field_operations(self.registry, self.folds[0]['cohort'], self.request,
                                        bridge_candidates=self.bridge_field_candidates,bridge_rejections=self.bridge_field_rejections)
            if self.folds and self.request.get('registry_expansion', True)
            else {}
        )
        from ecodata.algorithms.spatial_registry_binding import compatible_station_operations
        self.compatible_station_operations = (compatible_station_operations(self.registry,self.folds[0]['cohort'],
            self.request,self.registry_operations) if self.folds and self.registry_operations else set())
        for fold in self.folds[1:]:
            if not self.compatible_station_operations:
                break
            self.compatible_station_operations.intersection_update(compatible_station_operations(
                self.registry,fold['cohort'],self.request,self.compatible_station_operations))
        # A free regional trend is unbounded past the observed domain.
        # Do not propose it for one-sided extrapolation without covariates.
        if (self.location_protocol.get('geometry','').endswith('_strips')
                and not self.folds[0]['cohort'].get('auxiliary_fields')):
            self.compatible_station_operations = {
                k for k in self.compatible_station_operations
                if 'external_drift_estimation' not in self.registry_operations[k].capabilities}
        source_leaf_keys = [self.intern('spatial.source', [], dict(index=i)) for i in range(len(task.fields))]
        self.leaves = list(source_leaf_keys)
        self.leaves += [self.intern('spatial.idw', [], dict(power=p)) for p in (1., 2., 3.)]
        self.leaves += [self.intern(identifier, [], {}) for identifier in self.registry_operations if identifier in self.compatible_station_operations]
        obs_leaf = self.intern('spatial.observations', [], {}) if task.observations is not None and not task.observations.empty else None
        for identifier, spec_f in self.compatible_field_operations.items():
            arity = spec_f.input_contract.get('source_arity') or spec_f.input_contract.get('min_sources') or 1
            if spec_f.requires_observations and arity == 1 and obs_leaf is not None and source_leaf_keys:
                self.leaves.append(self.intern(identifier, [source_leaf_keys[0], obs_leaf], {}))
            elif arity == 2 and len(source_leaf_keys) >= 2:
                self.leaves.append(self.intern(identifier, [source_leaf_keys[0], source_leaf_keys[1]], {}))
            elif arity == 1 and not spec_f.requires_observations and source_leaf_keys:
                self.leaves.append(self.intern(identifier, [source_leaf_keys[0]], {}))
        if self.request.get('allow_training'):
            for i in range(len(self.folds[0]['cohort']['aux'])):
                self.leaves.append(self.intern('spatial.aux_affine', [], dict(index=i)))
        self.portraits=None
        if self.request.get('spatial_soft_guidance',False):
            if model is None or not model.get('state_policy'):
                raise ValueError('Spatial soft guidance requires an explicit registered model portrait policy')
            from ecodata.algorithms.spatial_portraits import SpatialPortraits
            self.portraits=SpatialPortraits(self,model)
        self.candidate_pool=self.request.get('spatial_candidate_pool',1)
        if type(self.candidate_pool) is not int or not 1<=self.candidate_pool<=16:
            raise ValueError('Spatial candidate pool must be an integer in 1..16')

    def candidate_sources(self,key):
        identities=set()
        for node in self.nodes(key):
            if node.operation=='spatial.source':
                identities.add('field:'+self.task.fields[node.parameters['index']].attrs['source_id'])
            elif node.operation=='spatial.observations':
                identities.add('field:'+self.task.fields[0].attrs['source_id'] if self.task.self_reference else 'conditioning_observations')
            elif node.operation=='spatial.auxiliary':
                identities.add('auxiliary:'+str(node.parameters['index']))
        return sorted(identities)

    def apply_prepared_recommendation(self):
        """Present only the real retained cohort, never held labels or raw aliases."""
        from ecodata.algorithms.registered_graph import has_recommender,run_evidence_agent
        from ecodata.algorithms.fusion_agent_evidence import Evidence
        if self.request.get('recommendations_frozen'):
            return  # User-confirmed, contract-checked starting graphs must not be silently replaced.
        if not has_recommender():return
        from ecodata.algorithms.contracts import AlgorithmContext
        from ecodata.core.schemas import EcoDataBundle
        cohort=self.folds[0]['cohort'];xy=cohort['sxy'];sources=[]
        first = cohort['query_count']
        for original,values in zip(self.task.fields,cohort['sources']):
            dataset=xr.Dataset({self.request['variable']:(('time','point'),values[:,first:])},
                coords=dict(time=self.search_times,lat=('point',xy[:,1]),lon=('point',xy[:,0])),
                attrs=dict(crs='EPSG:4326',source_id=original.attrs['source_id'],
                    feature_scope='Actual first retained cohort preparation; held labels excluded'))
            dataset[self.request['variable']].attrs=dict(original[self.request['variable']].attrs)
            dataset[self.request['variable']].attrs.update(spatial_semantics='point',
                support_evidence='Prepared field estimates sampled at paired positions; not original cell means or measured station labels')
            sources.append(EcoDataBundle(dataset))
        times=len(self.search_times);stations=len(cohort['sxy'])
        observations=pd.DataFrame(dict(time=np.repeat(self.search_times,stations),
            longitude=np.tile(cohort['sxy'][:,0],times),latitude=np.tile(cohort['sxy'][:,1],times),
            value=cohort['y'].ravel(),unit=self.request['unit'],split='train'))
        context=AlgorithmContext(tuple(sources),self.request['variable'],'continuous',observations=observations,
            parameters=dict(paired_target_positions=True, allow_training=bool(self.request.get('allow_training'))),
            model_constraints=dict(unit=self.request['unit'],nonnegative=self.request.get('nonnegative',False)))
        proposal_request=dict(self.request)
        proposal_request.setdefault('operation','spatial_estimation')
        retained = {f'source:{i}': values[:, first:] for i,values in enumerate(cohort['sources'])}
        retained['observations'] = cohort['y']
        clocks = {'observations': tuple(map(str,self.search_times))}
        windows = {'observations': dict(semantics=self.request.get('temporal_semantics'), bounds_digest=None)}
        native = {field.attrs.get('source_id'):field for field in (self.task.native_fields or [])}
        for i, prepared in enumerate(self.task.fields):
            field = native.get(prepared.attrs.get('source_id'), prepared)
            key = f'source:{i}'
            times = field.time.values if 'time' in field.coords else self.search_times
            clock = pd.DatetimeIndex(times)
            allowed = clock[clock.isin(self.search_times)]
            clocks[key] = tuple(map(str,allowed))
            bounds = field.time_bounds.sel(time=allowed).values if 'time_bounds' in field and len(allowed) else None
            windows[key] = dict(semantics=field[self.request['variable']].attrs.get('temporal_semantics'),
                                bounds_digest=sha256(np.asarray(bounds, dtype='datetime64[ns]').tobytes()).hexdigest()
                                    if bounds is not None else None,
                                median_step_seconds=float(np.median(np.diff(allowed.to_numpy(dtype='datetime64[s]').astype('int64'))))
                                    if len(allowed) > 1 else None)
        evidence = Evidence(retained, cohort['sxy'], clocks, windows,
                            ((f'aux:{i}', values[:, first:]) for i, (_, values, _) in enumerate(cohort['aux'])),
                            auxiliary_metadata={f'aux:{i}': dict(variable=name, unit=unit)
                                                for i,(name,_,unit) in enumerate(cohort['aux'])})
        components, resources = self.recommendation_ports(len(self.folds[0]['cohort']['aux']))
        previous_graphs = self.request.get('recommended_graphs', [])
        baseline = []
        for index, key in enumerate(k for k in self.leaves if self.records[k]['operation'] == 'spatial.source'):
            self.execute(key, 'family_baseline')
            baseline.append(dict(source=f'source:{index}', **self.development_trial(key)))
        if not self.task.self_reference:
            station_key = self.intern('spatial.idw', [], dict(power=2.))
            self.execute(station_key, 'family_baseline')
            baseline.append(dict(source='observations:idw', **self.development_trial(station_key)))

        ranked_baselines = [row for row in baseline if row['status'] == 'PASS']
        comparator = min(ranked_baselines, key=lambda row: row['objective'], default=None)

        def trial(proposal):
            self.request['recommended_graphs'] = [proposal]
            try:
                self.validate_recommendations(graphs_only=True)
                row = self.recommendation_receipts[-1]
                return self.development_trial(row['keys'][0], comparator=comparator) if row['keys'] else dict(
                    status=row['status'], error=row.get('error'), failure=row.get('failure'), coverage=None)
            finally:
                self.request['recommended_graphs'] = previous_graphs

        def exclude_network_wait(seconds):
            self.account.started += seconds

        # Publish native operators alongside registry entries, without sending a task-specific shortlist.
        public_operations = {name: dict(contract, id=name, backend=COMPONENTS[name]["backend"],
                                  requires_training=COMPONENTS[name]["kind"] == "fit",
                                  **({"requires_auxiliary": True} if name == "spatial.aux_affine" else {}))
                             for name, contract in graph_components(self.registry).items() if name in COMPONENTS}
        receipt = run_evidence_agent(self.registry,context,proposal_request,self.folder,evidence=evidence,
            trial=trial,baseline=baseline,components=components,resources=resources,
            on_wait=exclude_network_wait,public_operations=public_operations)
        if receipt:
            self.agent_audit = receipt
            if receipt['status'] == 'SEARCH_PROPOSAL':
                self.request.update(initial_algorithms=[], recommended_recipes=[], recommended_graphs=[])

    def development_trial(self, key, *, comparator=None):
        row = next((row for row in self.rows if row['key'] == key), None)
        if row is None:
            return dict(status='BUDGET_STOP', coverage=None)
        metrics = row.get('metrics') or {}
        error = row.get('error')
        result = dict(key=key, status=row['status'], family=row['source_family'],
                      bound_algorithms=[node.operation for node in self.nodes(key)],
                      metrics={field:metrics[field] for field in ('MAE','RMSE','Bias','count') if field in metrics},
                      objective=metrics.get('objective'),
                      coverage=metrics.get('coverage', row.get('failed_coverage')),
                      error=error, reference_basis=self.evaluation_plan['mode'])
        if row.get('failure'):
            result['failure'] = row['failure']
        if comparator and row['status'] == 'PASS':
            baseline = next(item for item in self.rows if item['key'] == comparator['key'])
            if row['fixed_support_sha256'] == baseline['fixed_support_sha256']:
                result['paired_blocks'] = development_block_feedback(row, baseline, comparator['source'])
        return result

    def comparison_seeds(self):
        # These are scored candidates, never a forced fusion/final weighting.
        # Keep the existing random driver and component implementations intact.
        sources=[k for k in self.leaves if self.records[k]['operation']=='spatial.source']
        seeds=[]
        for source in sources:
            k=self.intern('spatial.residual_idw',[source],dict(power=2.))
            if len(self.candidate_sources(k))>1:
                seeds.append(k)
                if self.request.get('nonnegative') and not self.task.self_reference:
                    seeds.append(self.intern('spatial.local_ratio',[source],{}))
                    if self.request.get('allow_training'):
                        seeds.append(self.intern('spatial.smooth_ratio',[source],{}))
        for left,right in zip(sources,sources[1:]):
            seeds.append(self.intern('spatial.blend',[left,right],dict(weight=.5)))
        return list(dict.fromkeys(seeds))

    def validate_recommendations(self, *, graphs_only=False):
        """Compile ordered recipes into real typed parent edges, then score them."""
        for proposal in self.request.get('recommended_graphs',[]):
            receipt=dict(recommendation=proposal,status='REJECTED',keys=[])
            try:
                if proposal.get('scope',{}).get('variable')!=self.request['variable']:
                    raise ValueError('Recommended graph variable scope mismatch')
                sources=[k for k in self.leaves if self.records[k]['operation']=='spatial.source']
                components, resources = self.recommendation_ports(len(self.folds[0]['cohort']['aux']))
                key=self.bind_recommendation(proposal["graph"],sources,components,resources,
                                             measured_observations=not self.task.self_reference)
                self.execute(key,'recommended_graph')
                row=next((r for r in self.rows if r['key']==key),None)
                receipt.update(keys=[key],status=row['status'] if row else 'BUDGET_STOP',error=row.get('error') if row else None)
                if row and row['status']=='PASS':self.recommended_parents.append(key)
            except (ValueError,KeyError,TypeError) as exc:
                from .registered_graph import failure_feedback
                receipt.update(error=str(exc), failure=failure_feedback(exc))
            self.recommendation_receipts.append(receipt)
        if graphs_only:
            return
        for recipe in self.request.get('recommended_recipes',[]):
            receipt=dict(recipe=recipe,status='REJECTED',keys=[])
            try:
                current=None
                for operation in recipe['steps']:
                    if operation in {'engineering.port_binding','engineering.precipitation_adaptation'}:
                        if current is not None:raise ValueError('Engineering preparation must precede numerical nodes')
                        evidence=[e for e in self.request.get('completed_preparation',[])
                                  if e.get('operation')==operation and e.get('status')=='PASS']
                        if not evidence:raise ValueError('Engineering preparation has not actually passed: '+operation)
                        receipt.setdefault('preparation',[]).extend(evidence)
                        continue
                    if operation=='spatial.regrid.conservative':
                        if current is not None:raise ValueError('Grid preparation must precede spatial estimation')
                        evidence=self.request.get('completed_preparation',[])
                        if not any(e.get('operation')==operation and e.get('status')=='PASS' for e in evidence):
                            raise ValueError('Recommended conservative regrid has not actually been executed')
                        receipt['preparation']=evidence
                        continue
                    if operation=='spatial.blend':
                        if len(self.task.fields)!=2:raise ValueError('Recommended blend requires exactly two bound same-variable fields')
                        left=current or self.leaves[0]
                        current=self.intern(operation,[left,self.leaves[1]],dict(weight=.5))
                    elif operation=='spatial.idw':
                        if current is not None:raise ValueError('IDW does not consume an upstream estimated field')
                        current=self.intern(operation,[],dict(power=2.))
                    elif operation in {'spatial.residual_idw','spatial.affine','spatial.ratio'}:
                        if operation!='spatial.residual_idw' and not self.request.get('allow_training'):
                            raise ValueError('Recommended fitted operation requires explicit training permission')
                        if current is None:
                            if not self.task.fields:raise ValueError('Recommended correction needs an actual background parent')
                            current=self.leaves[0]
                        current=self.intern(operation,[current],dict(power=2.) if operation=='spatial.residual_idw' else {})
                    else:raise ValueError('Unsupported recommended operation for spatial ports: '+operation)
                if current is None:
                    receipt['status']='PREPARATION_ONLY'
                else:
                    for node in self.nodes(current):
                        if len(node.inputs)!=len(self.input_names(node.operation)):
                            raise ValueError('Recommended graph has missing required parent ports')
                    cached=any(r['key']==current for r in self.rows)
                    self.execute(current,'recommended_initial')
                    row=next((r for r in self.rows if r['key']==current),None)
                    receipt.update(keys=[current],cache_hit=cached,status=row['status'] if row else 'NOT_EXECUTED_BUDGET',
                        metrics=row.get('metrics') if row else None,error=row.get('error') if row else None)
                    if row and row['status']=='PASS':
                        self.recommended_parents.append(current)
            except (ValueError,KeyError,IndexError) as exc:receipt['error']=str(exc)
            self.recommendation_receipts.append(receipt)

    def recommendation_parent(self):
        while self.recommended_parents:
            key=self.recommended_parents.pop(0)
            return key
        # Measured structure tradeoffs are actual search parents, not log-only
        # alternatives. Visit each once; the existing proposal/call budget holds.
        frontier=self.reference_frontier()
        visited=getattr(self,'structure_parents_used',set())
        for key in frontier.get('keys',[]):
            if key!=self.best()['key'] and key not in visited:
                visited.add(key);self.structure_parents_used=visited
                return key
        return None

    def reference_frontier(self):
        from ecodata.algorithms.reliable_selection import reference_frontier
        mode=self.request.get('spatial_objective_mode','reference_pareto_v1')
        if mode=='rmse_v1':return dict(status='EXPLICIT_RMSE_ONLY',keys=[])
        if mode!='reference_pareto_v1':raise ValueError('Unknown spatial objective mode')
        return reference_frontier(self.rows)

    def recommendation_mutation_family(self,key):
        return 'recommendation_parameters' if self.records[key]['operation'] in {'spatial.blend','spatial.idw','spatial.residual_idw'} else 'structure'

    def comparison_report(self,best):
        families={}
        for name in ['SINGLE_SOURCE','MULTISOURCE']:
            rows=[r for r in self.rows if r.get('source_family')==name]
            passed=[r for r in rows if r['status']=='PASS']
            value=min((r['metrics']['objective'] for r in passed),default=None)
            winner=min((r for r in passed if r['metrics']['objective']<=value+self.resolution),
                       key=lambda r:(r['algorithm_nodes'],r['key'])) if passed else None
            families[name]=dict(evaluated=len(rows),passed=len(passed),
                best_key=winner['key'] if winner else None,metrics=winner['metrics'] if winner else None,
                coarse_reference_diagnostic=winner.get('coarse_reference_diagnostic') if winner else None,
                blocked_validation=winner.get('blocked_validation') if winner else None)
        intermediate_scores={
            name: (row['metrics'] or {}).get('intermediate_scale', dict(status='NOT_EVALUATED'))
            for name,row in families.items()
        }
        single=intermediate_scores['SINGLE_SOURCE']
        multi=intermediate_scores['MULTISOURCE']
        intermediate_comparison=dict(status='NOT_COMPARABLE', scores=intermediate_scores)
        if single['status']==multi['status']=='PASS' and single['support_sha256']==multi['support_sha256']:
            intermediate_comparison.update(status='PASS', count=single['count'],
                RMSE_change=multi['RMSE']-single['RMSE'])
        ablations=[]
        for source in ['field:'+d.attrs['source_id'] for d in self.task.fields]:
            rows=[r for r in self.rows if r['status']=='PASS' and source not in r['source_identities']]
            winner=min(rows,key=lambda r:(r['metrics']['objective'],r['algorithm_nodes'],r['key'])) if rows else None
            ablations.append(dict(omitted_source=source,status='PASS' if winner else 'NOT_EVALUATED',
                best_key=winner['key'] if winner else None,metrics=winner['metrics'] if winner else None,
                scope='Best among actually evaluated graphs excluding this source; not exhaustive'))
        paired=None
        if self.reconstruction is not None and all(f['best_key'] for f in families.values()):
            from ecodata.evaluation.fusion_protocol import paired_report
            r=self.reconstruction
            paired=paired_report(self.reconstruction_predictions[families['SINGLE_SOURCE']['best_key']],
                self.reconstruction_predictions[families['MULTISOURCE']['best_key']],r['reference'],r['selected'],r['split'])
        paired_blocks=None
        if all(f.get('blocked_validation') for f in families.values()):
            single={ (b['date'],b['region']):b for b in families['SINGLE_SOURCE']['blocked_validation']['blocks'] }
            multi={ (b['date'],b['region']):b for b in families['MULTISOURCE']['blocked_validation']['blocks'] }
            if single.keys()!=multi.keys():raise ValueError('Candidate date-region comparison queues differ')
            changes=[dict(date=k[0],region=k[1],RMSE_change=multi[k]['metrics']['RMSE']-single[k]['metrics']['RMSE']) for k in sorted(single)]
            paired_blocks=dict(blocks=changes,improved_blocks=sum(b['RMSE_change']<0 for b in changes),
                mean_RMSE_change=float(np.mean([b['RMSE_change'] for b in changes])),
                uncertainty='Descriptive paired blocks; adjacent dates/regions are not independent replicates')
        return dict(protocol='spatial_selection_assessment_v2',evaluation_protocol=self.evaluation_plan,
            decision_after_scoring=True,selection_metric=best['metrics'].get('objective_name','RMSE'),
            fixed_support_sha256=[f['support_sha256'] for f in self.folds],
            families=families,intermediate_scale=intermediate_comparison,selected_key=best['key'],selected_family=best['source_family'],
            comparison_status='BOTH_FAMILIES_SCORED' if all(f['passed'] for f in families.values()) else 'COMPARISON_INCOMPLETE_OR_SINGLE_SOURCE_ONLY',
            reference_basis='PRIMARY_GRID_RECONSTRUCTION_PROXY' if self.task.self_reference else 'HELD_STATION_OBSERVATIONS',
            selection_reference_basis=self.evaluation_plan['mode'],source_ablations=ablations,paired_selection=paired,paired_date_regions=paired_blocks,
            accuracy_improvement='NOT_ESTABLISHED',
            source_identity_scope='Declared source identities, not proof of statistical independence')

    def post_selection_assessment(self,keys):
        """Evaluate frozen winners only. Results never feed best()/stopper."""
        if self.reconstruction is not None:
            from ecodata.algorithms.spatial_selection_protocol import error_metrics
            r=self.reconstruction;index=r['test'];schemes={}
            times=self.search_times
            predictions=self.reconstruction_predictions
            traces={}
            if 'time' in self.review_axes:
                if not len(self.confirm_times):
                    return dict(status='NO_SEPARATE_DATE_BLOCK',used_for_selection=False,schemes={})
                from ecodata.evaluation.fusion_protocol import prepare
                _,outer=prepare(self.task,self.confirm_times,self.seed)
                if outer is None or not np.array_equal(outer['test'],index) or not np.array_equal(outer['query'],r['query']):
                    return dict(status='CONFIRMATION_SUPPORT_UNAVAILABLE',used_for_selection=False,schemes={})
                r=outer;times=self.confirm_times;predictions={}
                executor=self.executor(r['cohort'],'validation_audit')
                for key in set(keys.values())-{None}:
                    try:
                        executed=executor.run(self.nodes(key),key)
                        values=executed['outputs']['field'].value[:,:r['cohort']['query_count']]
                        if self.request.get('nonnegative'):values=np.maximum(values,0.)
                        if not np.isfinite(values[np.isfinite(r['reference'])]).all():
                            raise ValueError('Incomplete reserved confirmation output')
                        predictions[key]=values;traces[key]=executed['trace']
                    except (SearchBudgetExceeded,DAGError,ValueError) as exc:
                        traces[key]=dict(error=str(exc))
            for name,key in keys.items():
                if key is not None and key in predictions and len(index):
                    from ecodata.algorithms.spatial_selection_protocol import blocked_validation
                    schemes[name]=dict(status='PASS',key=key,metrics=error_metrics(predictions[key][:,index],r['reference'][:,index]),
                        blocked_validation=blocked_validation(predictions[key][:,index],r['reference'][:,index],times,index,r['split']['block_by_station']),
                        trace=traces.get(key))
                    from ecodata.evaluation.spatial_structure import paired_grid
                    schemes[name]['metrics']['spatial_structure']=paired_grid(predictions[key],r['reference'],r['query'],times,index,
                        self.request['unit'],threshold=self.request.get('event_threshold'))
                    from ecodata.evaluation.intermediate_scale import score as score_intermediate
                    schemes[name]['metrics']['intermediate_scale']=score_intermediate(
                        r.get('intermediate_grid'),predictions[key],r['reference'],index)
            return dict(status='PASS' if schemes else 'NO_SEPARATE_LOCATION_TEST',used_for_selection=False,
                source='FROZEN_REDUCED_SCALE_OUTER_BLOCKS',reference_basis=self.evaluation_plan['mode'],
                statistical_independence_verified=False,accuracy_improvement='NOT_ESTABLISHED',schemes=schemes,
                metric_backend='Shared error_metrics; cached genuine numerical predictions, no new fitted graphs',
                test_ids=index.tolist(),conditioning='Degraded primary only; fine test labels never used in fitting',
                review_support=dict(locations=list(map(str,index)),times=[str(t) for t in times],reference_key=sha256(r['reference'][:,index].tobytes()).hexdigest()))
        task=self.task;explicit=task.evaluation_observations
        if explicit is not None and not explicit.empty:
            frame=explicit;origin='EXPLICIT_TEST_LOCATIONS'
        else:
            frame=task.observations[task.observations.station_id.isin(self.location_protocol['test_ids'])]
            origin=self.location_protocol['reason']
        if 'time' in self.review_axes:frame=frame[frame.time.isin(self.confirm_times)]
        report=dict(used_for_selection=False,source=origin,metric_backend='xskillscore',
            reference_basis='PRIMARY_GRID_RECONSTRUCTION_PROXY' if task.self_reference else 'STATION_OBSERVATIONS_UPSTREAM_INDEPENDENCE_UNKNOWN',
            statistical_independence_verified=False,accuracy_improvement='NOT_ESTABLISHED')
        if frame.empty:return dict(report,status='NO_SEPARATE_LOCATION_TEST')
        meta=frame.drop_duplicates('station_id').sort_values(['longitude','latitude','station_id'])
        ids=meta.station_id.tolist();query=meta[['longitude','latitude']].to_numpy(float)
        times=pd.DatetimeIndex(sorted(frame.time.unique()))
        reference=frame.pivot(index='time',columns='station_id',values='value').reindex(index=times,columns=ids).to_numpy(float)
        cohort=task.cohort(self.location_protocol['selection_ids'],task.query_grid(query),times)
        report.update(test_station_ids=ids,conditioning_station_ids=self.location_protocol['selection_ids'],
            reference_sha256=sha256(reference.tobytes()).hexdigest(),support_sha256=fixed_support(reference,ids,times),
            schemes={},times=[str(t) for t in times])
        from ecodata.algorithms.spatial_selection_protocol import spatial_blocks,blocked_validation
        groups={str(i):int(group) for i,group in zip(ids,spatial_blocks(meta))}
        report['review_support']=dict(locations=list(map(str,ids)),times=[str(t) for t in times],reference_key=sha256(reference.tobytes()).hexdigest())
        executor=self.executor(cohort,'validation_audit')
        scored={}
        for name,key in keys.items():
            if key is None:continue
            if key in scored:
                report['schemes'][name]=dict(scored[key])
                continue
            try:
                executed=executor.run(self.nodes(key),key)
                prediction=executed['outputs']['field'].value[:,:cohort['query_count']]
                if self.request.get('nonnegative'):prediction=np.maximum(prediction,0.)
                prediction=task.observe_grid(prediction,query)
                bounds=self.request.get('parameters',{}).get('target_valid_range')
                mask=np.isfinite(reference)
                if bounds is not None and ((prediction[mask]<bounds[0])|(prediction[mask]>bounds[1])).any():
                    raise ValueError('Assessment prediction outside declared application range')
                report['schemes'][name]=dict(status='PASS',key=key,metrics=xskillscore_assessment(prediction,reference),trace=executed['trace'],
                    blocked_validation=blocked_validation(prediction,reference,times,ids,groups))
            except Exception as exc:
                report['schemes'][name]=dict(status='NOT_EVALUATED_RESOURCE_LIMIT' if isinstance(exc,SearchBudgetExceeded) or getattr(exc,'details',{}).get('budget_exhausted') else 'FAILED',key=key,error=str(exc))
            scored[key]=report['schemes'][name]
        report['status']='PASS' if report['schemes'] and all(s['status']=='PASS' for s in report['schemes'].values()) else 'INCOMPLETE'
        if report['status']=='PASS' and 'selected' in report['schemes'] and 'single_source_baseline' in report['schemes']:
            report['RMSE_reduction_vs_single_on_this_reference']=(report['schemes']['single_source_baseline']['metrics']['RMSE']-report['schemes']['selected']['metrics']['RMSE'])
        return report

    def bind_graph(self,graph):
        visiting=set();rebound={}
        def bind(key):
            if key in rebound:return rebound[key]
            if key in visiting:raise ValueError('Cycle in spatial graph')
            visiting.add(key);row=graph['records'][key]
            parents = [bind(p) for p in row['parents']]
            if row.get('registry_proposal'):
                rebound[key] = self.intern_registry_proposal(row['operation'], parents, row['parameters'])
            else:
                if row['operation'] not in self.components:raise ValueError('Unknown spatial component')
                rebound[key]=self.intern(row['operation'],parents,row['parameters'])
            if row.get('registry_proposal') or row['operation'] in self.field_operations:
                restored=self.records[rebound[key]]
                restored['frozen_route']=True
                for route in ('resolved_field_graph','resolved_paired_graph'):
                    if route in row:
                        restored[route]=row[route]
            visiting.remove(key);return rebound[key]
        return bind(graph['key'])

    def execute(self,key,phase='initial'):
        if any(r['key']==key for r in self.rows): return
        nodes=self.nodes(key)
        if len(nodes)>32:return
        if not self.account.can_search(len(nodes)*(len(self.folds)+(self.reconstruction is not None)),self.account.reserve):return
        identities=self.candidate_sources(key)
        row=dict(key=key,phase=phase,algorithm_nodes=len(nodes),source_identities=identities,
            source_family='MULTISOURCE' if len(identities)>1 else 'SINGLE_SOURCE',
            fixed_support_sha256=[f['support_sha256'] for f in self.folds]+(
                [self.evaluation_plan['fixed_support_sha256']] if self.reconstruction is not None else []))
        row['bridge_field_candidates']=sorted({node.operation for node in nodes if node.operation in self.bridge_field_candidates})
        if self.portraits is not None:row['candidate_prior']=self.portraits.score(key)
        predictions=[];labels=[];traces=[];blocked_parts=[]
        try:
            for fold,executor in zip(self.folds,self.executors):
                executed=executor.run(nodes,key);trace=executed['trace'];raw=executed['outputs']['field'].value
                if self.task.reference_grid is not None:
                    expected=(len(self.search_times),fold['cohort']['query_count']+len(fold['train']))
                    if raw.shape!=expected:raise ValueError('Candidate violates complete target-grid output shape')
                a=raw[:,:fold['cohort']['query_count']]
                if self.request.get('nonnegative'):a=np.maximum(a,0.)
                if self.task.reference_grid is not None:
                    if not np.isfinite(a).all():raise ValueError('Candidate has incomplete target-grid coverage')
                    bounds=self.request.get('parameters',{}).get('target_valid_range')
                    if bounds is not None and ((a<bounds[0])|(a>bounds[1])).any():raise ValueError('Candidate target grid violates declared physical bounds')
                    row['target_grid_check']=dict(status='PASS',shape=[len(self.search_times),self.task.template.sizes['lat'],self.task.template.sizes['lon']],
                        scoring='Area aggregation to original held reference cells; no upsampled truth')
                a=self.task.observe_grid(a,fold['query'])
                mask=np.isfinite(fold['reference'])
                if not np.isfinite(a[mask]).all():
                    row['failed_coverage']=float(np.isfinite(a[mask]).mean())
                    raise ValueError('Incomplete predictions on fixed held-location development cohort')
                bounds=self.request.get('parameters',{}).get('target_valid_range')
                if bounds is not None and ((a[mask]<bounds[0])|(a[mask]>bounds[1])).any():
                    raise ValueError('Candidate outside declared application range')
                predictions.append(a[mask]);labels.append(fold['reference'][mask]);traces.append(trace)
                from ecodata.algorithms.spatial_selection_protocol import blocked_validation
                blocked_parts.append(blocked_validation(a,fold['reference'],self.search_times,fold['held'],
                    self.location_protocol['block_by_station']))
            values=np.concatenate(predictions);truth=np.concatenate(labels)
            if self.task.self_reference:
                coarse_error=values-truth
                row['coarse_reference_diagnostic']=dict(RMSE=float(np.sqrt(np.mean(coarse_error**2))),MAE=float(np.mean(abs(coarse_error))),
                    Bias=float(coarse_error.mean()),count=len(coarse_error),used_for_selection=self.reconstruction is None,
                    meaning='Held primary coarse product reconstruction, not independent truth')
            if self.reconstruction is not None:
                r=self.reconstruction;cohort=r['cohort']
                executed=self.reconstruction_executor.run(nodes,key)
                raw=executed['outputs']['field'].value
                if raw.shape!=(len(self.search_times),cohort['query_count']+len(cohort['sxy'])):
                    raise ValueError('Reduced-scale candidate output shape mismatch')
                predicted=raw[:,:cohort['query_count']]
                if self.request.get('nonnegative'):predicted=np.maximum(predicted,0.)
                selection_prediction=predicted[:,r['selected']]
                mask=np.isfinite(r['reference'][:,r['selected']])
                row['failed_coverage']=float(np.isfinite(selection_prediction[mask]).mean())
                if not np.isfinite(selection_prediction[mask]).all():raise ValueError('Incomplete common reduced-scale development support')
                row['reconstruction_trace']=executed['trace']
                self.reconstruction_predictions[key]=predicted
                values=predicted[:,r['selected']][np.isfinite(r['reference'][:,r['selected']])]
                truth=r['reference'][:,r['selected']][np.isfinite(r['reference'][:,r['selected']])]
                self.folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(self.folder/(key+'-evaluation.npz'),prediction=predicted,reference=r['reference'],
                    selection_ids=r['selected'],test_ids=r['test'],reference_coordinates=r['query'])
            digest=sha256(values.tobytes()).hexdigest()
            if digest in self.state_seen:
                row['same_validation_predictions_as']=self.state_seen[digest]
            else:self.state_seen[digest]=key
            error=values-truth;rmse=float(np.sqrt(np.mean(error**2)))
            row.update(status='PASS',evaluation_mode=self.evaluation_plan['mode'],
                metrics=dict(objective=rmse,RMSE=rmse,MAE=float(np.mean(abs(error))),Bias=float(error.mean()),
                             coverage=1.,failure_rate=0.,count=len(error)),traces=traces)
            from ecodata.algorithms.spatial_selection_protocol import blocked_validation
            selection_policy=self.request.get('selection_policy','date_region_v1')
            if selection_policy not in {'date_region_v1','pooled_rmse_v1'}:raise ValueError('Unknown selection policy')
            if self.reconstruction is not None:
                r=self.reconstruction
                report=blocked_validation(predicted[:,r['selected']],r['reference'][:,r['selected']],self.search_times,
                    r['selected'],r['split']['block_by_station'])
            else:
                blocks=[block for part in blocked_parts for block in part['blocks']]
                report=dict(objective=float(np.mean([b['metrics']['RMSE'] for b in blocks])),blocks=blocks,
                    objective_name='equal_date_region_RMSE',source_bonus=0,
                    date_count=len({b['date'] for b in blocks}),region_count=len({b['region'] for b in blocks}),
                    robustness_status='MULTIPLE_DATES_AND_REGIONS' if len({b['date'] for b in blocks})>=3 and len({b['region'] for b in blocks})>=2 else 'INSUFFICIENT_DATE_OR_REGION_REPLICATION')
            errors=np.asarray([b['metrics']['RMSE'] for b in report['blocks']])
            report.update(pooled_RMSE=float(rmse),worst_block_RMSE=float(errors.max()),
                          block_RMSE_std=float(errors.std()))
            row['blocked_validation']=report
            if self.reconstruction is not None:
                from ecodata.evaluation.spatial_structure import paired_grid
                r=self.reconstruction
                row['metrics']['spatial_structure']=paired_grid(predicted,r['reference'],r['query'],self.search_times,r['selected'],self.request['unit'],
                    threshold=self.request.get('event_threshold'))
                from ecodata.evaluation.intermediate_scale import score as score_intermediate
                row['metrics']['intermediate_scale']=score_intermediate(
                    r.get('intermediate_grid'),predicted,r['reference'],r['selected'])
            row['metrics']['objective']=report['objective'] if selection_policy=='date_region_v1' else rmse
            row['metrics']['objective_name']='equal_date_region_RMSE' if selection_policy=='date_region_v1' else 'pooled_RMSE'
            row['reconstruction_reference_used_for_selection']=self.reconstruction is not None
        except SearchBudgetExceeded: return
        except Exception as exc:
            if getattr(exc,'details',{}).get('budget_exhausted'):return
            from .registered_graph import failure_feedback
            row.update(status='FAILED',error=str(exc) or type(exc).__name__,failure=failure_feedback(exc))
        self.rows.append(row);self.novel_executions+=1
        if self.progress:
            best=self.best()
            stage={'initial':'初始候选','family_baseline':'单源/融合对照','mutation':'变异候选','confirmed_initial':'推荐初始图'}.get(phase,phase)
            route=' → '.join(n.operation for n in nodes)
            result=(f"RMSE {row['metrics']['RMSE']:.5g}，MAE {row['metrics']['MAE']:.5g}，样本 {row['metrics']['count']}"
                    if row['status']=='PASS' else '失败：'+row['error'])
            current=f"；当前最佳 RMSE {best['metrics']['RMSE']:.5g}" if best else '；暂无通过候选'
            self.progress(f"{stage} #{len(self.rows)} · {key} · {route} · {result}{current}")

    def best(self):
        rows=[r for r in self.rows if r['status']=='PASS']
        if not rows:return None
        value=min(r['metrics']['objective'] for r in rows)
        near=[r for r in rows if r['metrics']['objective']<=value+self.resolution]
        front=self.reference_frontier().get('keys',[])
        eligible=[r for r in near if r['key'] in front] or near
        return min(eligible,key=lambda r:(r['algorithm_nodes'],r['key']))

    def exhausted(self):
        return bool(self.stopper.reason or self.attempts>=self.budget['proposal_limit'] or self.account.exhausted()
                    or not self.account.can_search(1,self.account.reserve))

    def destroy(self,key,rng):return dict(reset=bool(rng.integers(2)))

    def candidate(self,current,family,rng,destruction=None):
        self.attempts+=1;row=self.records[current]
        if family=='recommendation_parameters':
            parameter='weight' if row['operation']=='spatial.blend' else 'power'
            domain=[.25,.5,.75] if parameter=='weight' else [1.,2.,3.]
            values=[v for v in domain if v!=row['parameters'][parameter]]
            return self.intern(row['operation'],row['parents'],dict(row['parameters'],**{parameter:float(rng.choice(values))}))
        if family in {'algorithm','source'} or (destruction and destruction['reset']):
            child=str(rng.choice(self.leaves))
        elif family=='parameters' and row['operation'] in {'spatial.idw','spatial.residual_idw','spatial.blend'}:
            p=dict(row['parameters']);p.update(weight=float(rng.choice([.25,.5,.75]))) if row['operation']=='spatial.blend' else p.update(power=float(rng.choice([1.,2.,3.])))
            child=self.intern(row['operation'],row['parents'],p)
        else:
            options=['spatial.residual_idw','spatial.blend','delete']
            if self.request.get('allow_training'):
                options+=['spatial.affine','spatial.ratio']
            # Keep directly eligible operations in their original mutation slots.
            pool_fops = getattr(self, 'compatible_field_operations', self.field_operations)
            dynamic_ops = []
            for fid, spec_f in pool_fops.items():
                if spec_f.requires_training and not self.request.get('allow_training'):
                    continue
                arity = spec_f.input_contract.get('source_arity') or spec_f.input_contract.get('min_sources') or 1
                if arity == 2 and len(self.leaves) < 2:
                    continue
                dynamic_ops.append(fid)
            options.extend(dynamic_ops)
            # Also include non-3d / resource-satisfied observation station estimators in mutation choices.
            for rid, rspec in self.registry_operations.items():
                if rid not in self.compatible_station_operations:
                    continue
                options.append(rid)
            # Reserve one choice among the ordinary mutations for all bridge-dependent
            # candidates together. They consume the same search budget when drawn.
            bridged=getattr(self,'bridge_field_candidates',{})
            if bridged:
                options.append('registered_bridge_candidate')
            op=str(rng.choice(options))
            if op=='registered_bridge_candidate':
                op=str(rng.choice(list(bridged)))
            anchor=str(rng.choice([current,*self.leaves]))
            if op=='delete':
                candidates=[p for p in row['parents'] if self.records[p]['operation'] not in {'spatial.observations','spatial.auxiliary'}]
                child=str(rng.choice(candidates)) if candidates else current
            elif op in self.registry_operations:
                child=self.intern(op, [], {})
            elif op=='spatial.blend':
                child=self.intern(op,[anchor,str(rng.choice(self.leaves))],dict(weight=float(rng.choice([.25,.5,.75]))))
            elif op in self.field_operations:
                spec_f = self.field_operations[op]
                arity = spec_f.input_contract.get('source_arity') or spec_f.input_contract.get('min_sources') or 1
                if spec_f.requires_observations and arity == 1:
                    parents_f = [anchor, self.intern('spatial.observations', [], {})]
                elif arity == 2:
                    other_leaves = [k for k in self.leaves if k != anchor] or [anchor]
                    parents_f = [anchor, str(rng.choice(other_leaves))]
                else:
                    parents_f = [anchor]
                child=self.intern(op, parents_f, {})
            else:
                child=self.intern(op,[anchor],dict(power=float(rng.choice([1.,2.,3.]))) if op=='spatial.residual_idw' else {})
        return child

    def propose(self,current,family,strategy,rng,destruction=None):
        choices=[]
        for _ in range(self.candidate_pool):
            if self.exhausted():break
            choices.append(self.candidate(current,family,rng,destruction))
        if not choices:return None
        random_child=choices[0];child=random_child
        prior=None
        if strategy=='portrait' and self.portraits is not None:
            child=min(choices,key=lambda k:(self.portraits.order_key(k),k))
            prior=self.portraits.score(child)
        before=len(self.rows);self.execute(child,'mutation')
        self.transitions.append(dict(parent=current,child=child,family=family,
            strategy=strategy if self.portraits is not None else 'random',
            actual_execution=len(self.rows)>before,candidates=choices,random_child=random_child,
            guidance_changed_choice=child!=random_child,candidate_prior=prior))
        return child

    def product(self,key):
        task=self.task;xy,dims,shape=positions(task.template)
        ids=(self.location_protocol['selection_ids'] if self.request.get('spatial_validation')
             else task.observations.drop_duplicates('station_id').station_id.tolist())
        cohort=task.cohort(ids,xy,task.times)
        self.account.begin_deployment();executor=self.executor(cohort,'deploy')
        graph = self.nodes(key)
        executed=executor.run(graph,key);trace=executed['trace'];a=executed['outputs']['field'].value[:,:len(xy)]
        variable = self.request['variable']
        conditioning_counts = np.isfinite(cohort['y']).sum(axis=1)
        background_fallback = np.zeros(len(task.times), dtype=bool)
        projected=int(np.sum(a<0)) if self.request.get('nonnegative') else 0
        if self.request.get('nonnegative'):a=np.maximum(a,0.)
        if self.request.get('aligned_joint_support'):
            if len(task.fields) != 2 or not task.self_reference or any(
                    not np.array_equal(positions(source)[0],xy) for source in task.fields):
                raise ValueError('Joint grid support requires two pre-aligned grids on the product geometry')
            support = np.logical_and.reduce([np.isfinite(_values(source,self.request['variable'],task.times))
                                            for source in task.fields])
            if not support.any() or not np.isfinite(a[support]).all():
                raise ValueError('Final field is incomplete on the fixed joint support')
            a = np.where(support,a,np.nan)
        elif not np.isfinite(a).all():
            missing = ~np.isfinite(a).all(axis=1)
            hours_without_stations = missing & (conditioning_counts == 0)
            if hours_without_stations.any():
                raw = executed['outputs']['field'].value[hours_without_stations, :len(xy)]
                hours_without_stations[hours_without_stations] = ~np.isinf(raw).any(axis=1)
            if (hours_without_stations.any() and not task.self_reference and task.reference_grid is None
                    and task.native_fields and task.fields):
                primary = task.native_fields[0]
                source_id = primary.attrs.get('source_id')
                source_xy, source_dims, source_shape = positions(primary)
                times = task.times[hours_without_stations]
                if ({'conditioning_observations', 'field:' + str(source_id)} <= set(self.candidate_sources(key))
                        and source_id == task.fields[0].attrs.get('source_id')
                        and source_dims == dims and source_shape == shape and np.array_equal(source_xy, xy)
                        and 'time' in primary[variable].dims and times.isin(primary.time.values).all()):
                    background = _values(primary, variable, times)
                    if np.isfinite(background).all():
                        if np.shares_memory(a, executed['outputs']['field'].value):
                            a = a.copy()
                        a[hours_without_stations] = background
                        background_fallback = hours_without_stations
            if not np.isfinite(a).all():
                raise ValueError('Final field incomplete; missing values remain after checking exact background support')
        bounds=self.request.get('parameters',{}).get('target_valid_range')
        if bounds is not None and ((a<bounds[0])|(a>bounds[1])).any():
            raise ValueError('Final estimate outside declared application range')
        out=xr.Dataset(coords={n:task.template[n] for n in task.template.coords if n!='time' and 'time' not in task.template[n].dims})
        out=out.assign_coords(time=task.times)
        out[variable]=(('time',*dims),a.reshape(len(task.times),*shape))
        out[variable].attrs.update(units=self.request['unit'],physical_variable=self.request['physical_variable'],
            physical_definition=task.fields[0][variable].attrs['physical_definition'] if task.fields else self.request['physical_variable'],
            temporal_semantics=self.request.get('temporal_semantics','instantaneous'),spatial_semantics='grid_estimate',
            data_kind='continuous',estimate_kind='spatial model estimate, not additional observed stations')
        stations=cohort['sxy']
        outside=np.ones(len(xy),bool)
        if len(stations)>=3 and np.linalg.matrix_rank(stations-stations.mean(axis=0))==2:
            outside=Delaunay(stations).find_simplex(xy)<0
        out['outside_station_hull']=(dims,outside.reshape(shape).astype('int8'))
        out.outside_station_hull.attrs.update(long_name='Outside conditioning-location convex hull; no accuracy guarantee',units='1')
        out['conditioning_location_count']=('time',conditioning_counts.astype('int32'))
        out.conditioning_location_count.attrs.update(units='1',long_name='Available input conditioning locations on each date')
        if background_fallback.any():
            out['background_fallback_without_observations'] = ('time', background_fallback.astype('int8'))
            out.background_fallback_without_observations.attrs.update(
                long_name='Original background retained because no valid station observations were available',
                flag_values=np.array([0, 1], dtype='int8'),
                flag_meanings='candidate_estimate original_background')
            out.attrs['background_fallback'] = json.dumps(dict(
                mode='no_valid_station_observations', source_id=task.native_fields[0].attrs['source_id'],
                time_count=int(background_fallback.sum()), times=[stamp.isoformat() for stamp in task.times[background_fallback]],
                cells_per_time=len(xy), total_time_count=len(task.times), used_for_selection=False))
        if self.request.get('temporal_semantics')=='accumulation':
            out['time_bounds']=(('time','bounds'),np.stack([task.times.values,(task.times+pd.Timedelta(days=1)).values],axis=1))
        out.attrs.update(crs='EPSG:4326',processing_stage='spatial_estimation',fusion_method=VERSION,
            selected_graph=key,uncertainty_status='UNKNOWN',nonnegative_projection_count=projected,
            executed_algorithm_chain=json.dumps([node.operation for node in graph]),
            product_source_family=('SINGLE_SOURCE' if background_fallback.all() or len(self.candidate_sources(key)) == 1
                                   else 'MULTISOURCE'),
            point_geometry='paired positions' if dims!=('lat','lon') else 'rectilinear analysis grid',
            source_lineage=json.dumps([ds.attrs.get('source_id','UNKNOWN') for ds in task.fields]),
            sampling_operator='Rectilinear linear / nearest supplied paired position inside hull; instantaneous covariates may interpolate time linearly without extrapolation; no interval-total interpolation or native-cell equivalence',
            observation_role='contemporaneous model conditioning; no forecasting claim')
        quality=ResultQualityGate().validate(task.fields[0] if task.fields else out,out,variable=variable,
            nonnegative=bool(self.request.get('nonnegative')),expected_output_unit=self.request['unit'])
        if quality['status']=='BLOCK':raise ValueError('Result quality gate blocked spatial output: '+str(quality))
        if task.reference_grid is not None:
            from ecodata.spatial.regridding import require_target_grid
            out.attrs['target_grid_validation']=json.dumps(require_target_grid(out,task.template,variable))
            out[variable].attrs.update(spatial_semantics='cell_mean',estimate_kind='Reconstructed target-cell mean estimate; not independently observed fine detail')
            out.attrs['sampling_operator']='Sources conservatively reconstructed before graph; every candidate executes full target field; area-mean observation operator scores original reference cells'
        return out,trace


@threadpool_limits.wrap(limits=1)
def submit(parsed,request,audit,folder,*,budget,seed=11,progress=None):
    from ecodata.algorithms.composition_optimizers import random_graph_search
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():raise ValueError('Immutable spatial request already exists')
    model=None
    if request.get('model_profile') or request.get('application_contract'):
        from ecodata.algorithms.profile_matching import prepare_model_request
        request,model=prepare_model_request(request)
        if set(model['matching_requirements']['hard'])-{'nonnegative'}:
            raise ValueError('Unsupported hard model requirement for spatial-estimation adapter')
        if 'nonnegative' in model['matching_requirements']['hard']:request=dict(request,nonnegative=True)
    if request.get('preferences'):
        raise ValueError('Custom multiobjective preference scoring is not yet supported for the new spatial ports')
    task=SpatialTask.build(parsed,request,audit)
    request=task.request
    if 'kernel_seconds' in budget:request['kernel_seconds']=budget['kernel_seconds']
    save(folder/'request.json',dict(request=request,inputs=audit,budget=budget,seed=seed,version=VERSION))
    if progress:progress('搜索准备：按固定评价队列比较真实候选；评分不等于独立实测精度，搜索不保证全局最优')
    search=SpatialSearch(task,folder,budget,seed,model=model,progress=progress);search.budget=budget
    search.apply_prepared_recommendation()
    save(folder/'request.json',dict(request=request,inputs=audit,budget=budget,seed=seed,version=VERSION))
    search.validate_recommendations()
    if progress:
        for receipt in search.recommendation_receipts:
            progress('推荐契约核验：'+json.dumps(receipt,ensure_ascii=False))
    leaves=sorted(search.leaves,key=lambda k:(search.portraits.order_key(k),k)) if search.portraits else search.leaves
    seed_receipt=[]
    requested=request.get('initial_algorithms',[])
    allowed_initial = {'spatial.idw','spatial.residual_idw','spatial.blend'} | set(search.registry_operations) | set(search.field_operations)
    if not isinstance(requested,list) or any(x not in allowed_initial for x in requested):
        raise ValueError('Unsupported initial algorithm ID')
    for operation in dict.fromkeys(requested):
        keys=[k for k in [*leaves,*search.comparison_seeds()] if search.records[k]['operation']==operation]
        if operation=='spatial.idw':
            keys=[k for k in keys if search.records[k]['parameters'].get('power')==2. and task.observations is not None and not task.observations.empty]
        source_keys = [k for k in search.leaves if search.records[k]['operation'] == 'spatial.source']
        if not keys and operation in search.field_operations and source_keys:
            spec_f = search.field_operations[operation]
            arity = spec_f.input_contract.get('source_arity') or spec_f.input_contract.get('min_sources') or 1
            if spec_f.requires_observations and arity == 1:
                parents_new = [source_keys[0], search.intern('spatial.observations', [], {})]
            elif arity == 2 and len(source_keys) >= 2:
                parents_new = [source_keys[0], source_keys[1]]
            else:
                parents_new = [source_keys[0]]
            keys = [search.intern(operation, parents_new, {})]
        if not keys:raise ValueError('Initial algorithm prerequisites not met: '+operation)
        key=keys[0]
        search.execute(key,'confirmed_initial')
        row=next((r for r in search.rows if r['key']==key),None)
        if row is None:raise ValueError('Insufficient search budget for confirmed initial candidate')
        seed_receipt.append(dict(algorithm=operation,key=key,status=row['status'],metrics=row.get('metrics'),error=row.get('error')))
    if requested:save(folder/'confirmed_initial.json',seed_receipt)
    for key in leaves:
        if search.exhausted():break
        # New Registry neighbours remain reachable in mutation. Do not consume
        # the whole numerical budget evaluating every newly discovered leaf
        # before the first graph edit (legacy comparison seeds stay explicit).
        op_name = search.records[key]['operation']
        if op_name in search.registry_operations or op_name in search.field_operations:continue
        search.execute(key)
    for key in search.comparison_seeds():
        if search.exhausted():break
        search.execute(key,'family_baseline')
    initial=search.best()
    if not initial:raise ValueError('No executable spatial estimator passed every spatial validation fold')
    initial_key=initial['key'];search.stopper.start(initial)
    backend=request.get('mutation_control','random')
    if backend not in {'random','none'}:raise ValueError('Spatial task supports random mutation or explicit no-mutation control')
    if progress:progress('开始变异搜索；缓存复用不重复记为新候选评价' if backend=='random' else '本请求关闭变异，仅比较实际候选')
    optimizer=random_graph_search(search,request,dict(portraits_enabled=search.portraits is not None)) if backend=='random' else dict(backend='none')
    if (backend=='random' and request.get('continue_proposal_search') and search.attempts>=search.budget['proposal_limit']
            and not search.stopper.reason and search.account.can_search(1,search.account.reserve) and not search.account.exhausted()):
        search.budget=dict(search.budget,proposal_limit=2*search.budget['proposal_limit'])
        optimizer=random_graph_search(search,request,dict(portraits_enabled=search.portraits is not None))
        optimizer['continued_after_proposal_limit']=True
    search_coverage=None
    if request.get('continue_proposal_search'):
        from collections import Counter
        tried={row['key'] for row in search.rows}
        actual=Counter(search.records[key]['operation'] for key in tried)
        search_coverage=dict(evaluated_by_output_algorithm=dict(actual),
            proposed_not_evaluated=sorted(set(search.records)-tried),
            budget_exhausted=backend=='random' and search.exhausted() and search.stopper.reason in (None,'RESOURCE_BUDGET_EXHAUSTED'),
            continued=bool(optimizer.get('continued_after_proposal_limit')),global_space_complete=False)
        save(folder/'search_coverage.json',search_coverage)
    best=search.best()
    if progress:progress(f"搜索停止 · 已评价 {len(search.rows)} 图，提议 {search.attempts} 次，真实节点调用 {search.account.receipt()['used']}；预算内最佳 {best['key']}，RMSE {best['metrics']['RMSE']:.5g}。正在生成产品及回读。")
    comparison=search.comparison_report(best)
    # A station-only winner is also the strongest single-source graph.
    # Freeze a separate conventional reference for a meaningful paired audit.
    station_control=None
    if not task.fields and not task.self_reference:
        station_control=next((r['key'] for r in search.rows if r['status']=='PASS'
            and search.records[r['key']]['operation']=='spatial.idw'
            and search.records[r['key']]['parameters']['power']==2.),None)
    bounded_control=None
    if station_control and search.location_protocol.get('geometry','').endswith('_strips'):
        # Only convex combinations of normalized positive distance weights
        # remain within the retained range for arbitrary query distances.
        safe=[r for r in search.rows if r['status']=='PASS' and all(
            n.operation in {'spatial.observations','spatial.idw','spatial.blend'}
            for n in search.nodes(r['key']))]
        from .spatial_selection_protocol import stable_distance_control
        bounded_control=stable_distance_control(safe,station_control)
    frontier=search.reference_frontier()
    structure_key=frontier.get('minimum_gradient_error_key')
    intermediate_key=frontier.get('minimum_intermediate_error_key')
    baseline_key = comparison['families']['SINGLE_SOURCE']['best_key']
    baseline = next((row for row in search.rows if row['key'] == baseline_key and row['status'] == 'PASS'), None)
    development_scores = dict(evaluated=len(search.rows), scored=sum(row['status'] == 'PASS' for row in search.rows),
                              selected=dict(key=best['key'], metrics={name: best['metrics'][name]
                                            for name in ('RMSE', 'MAE', 'count', 'objective') if name in best['metrics']}),
                              baseline=dict(key=baseline_key, RMSE=baseline['metrics']['RMSE']) if baseline else None)
    save(folder/'selection_freeze.json',dict(key=best['key'],baseline_key=baseline_key, development_scores=development_scores,
        graph=search.records,review_axes=search.review_axes,confirmation_read=False,station_control=station_control,bounded_control=bounded_control,
        reference_frontier=frontier,structure_key=structure_key,intermediate_key=intermediate_key))
    out,trace=search.product(best['key']);path=folder/'product.nc';out.to_netcdf(path,engine='h5netcdf')
    candidate_background_fallback = json.loads(out.attrs.get('background_fallback', 'null'))
    delivered_background_fallback = candidate_background_fallback
    with xr.open_dataset(path,engine='h5netcdf') as readback:xr.testing.assert_equal(out,readback.load())
    recommended_keys=list(dict.fromkeys(key for receipt in search.recommendation_receipts if receipt.get('status')=='PASS' for key in receipt.get('keys',[])))
    assessment=search.post_selection_assessment(dict(selected=best['key'],
        single_source_baseline=comparison['families']['SINGLE_SOURCE']['best_key'],
        multisource_candidate=comparison['families']['MULTISOURCE']['best_key'],
        structure_preferred=structure_key,station_control=station_control,bounded_control=bounded_control,
        **{'ds_recommendation_'+str(i):key for i,key in enumerate(recommended_keys[:2])}))
    confirmation=[]
    # Independent date-block confirmation is post-selection only; no promotion.
    if len(search.confirm_times):
        try:
            for fold in search.folds:
                cohort=task.cohort(fold['train'],task.query_grid(fold['query']),search.confirm_times)
                executor=search.executor(cohort,'validation_audit')
                executed=executor.run(search.nodes(best['key']),best['key']);a=executed['outputs']['field'].value[:,:len(fold['held'])]
                if request.get('nonnegative'):a=np.maximum(a,0.)
                if task.reference_grid is not None:
                    fine=executed['outputs']['field'].value[:,:cohort['query_count']]
                    if request.get('nonnegative'):fine=np.maximum(fine,0.)
                    a=task.observe_grid(fine,fold['query'])
                ref=task.observations.pivot(index='time',columns='station_id',values='value').reindex(index=search.confirm_times,columns=fold['held']).to_numpy(float)
                mask=np.isfinite(ref)
                if not np.isfinite(a[mask]).all():raise ValueError('Incomplete confirmation support')
                confirmation.extend((a[mask]-ref[mask]).tolist())
            confirm=dict(RMSE=float(np.sqrt(np.mean(np.square(confirmation)))),count=len(confirmation),used_for_selection=False)
        except (SearchBudgetExceeded,DAGError) as exc:
            if isinstance(exc,SearchBudgetExceeded) or getattr(exc,'details',{}).get('budget_exhausted'):
                confirm=dict(status='NOT_EVALUATED_RESOURCE_LIMIT',used_for_selection=False)
            else:confirm=dict(status='FAILED',error=str(exc),used_for_selection=False)
    else:confirm=dict(status='NO_SEPARATE_DATE_BLOCK',used_for_selection=False)
    from ecodata.evaluation.blocked_confirmation import apply_recommendation_isolation, review_spatial
    review=review_spatial(search,comparison,assessment,best)
    if station_control and station_control!=best['key']:
        control_comparison=dict(comparison,families=dict(comparison['families'],
            SINGLE_SOURCE=dict(best_key=station_control)))
        control_assessment=dict(assessment,schemes=dict(assessment.get('schemes',{}),
            single_source_baseline=assessment.get('schemes',{}).get('station_control',{})))
        audit_review=review_spatial(search,control_comparison,control_assessment,best)
        apply_recommendation_isolation(audit_review,request.get('recommendation_isolation'))
        comparison['fixed_station_control']=audit_review
    apply_recommendation_isolation(review, request.get('recommendation_isolation'))
    baseline_family=comparison['families']['SINGLE_SOURCE']
    baseline_key=baseline_family['best_key']
    isolation=request.get('recommendation_isolation') or {}
    missing_days=isolation.get('confirmation_days_shortfall',0)
    if (request.get('accept_declared_block_risk') is True and missing_days > 0 and baseline_key
            and best.get('source_family')=='MULTISOURCE' and best['metrics']['objective'] < baseline_family['metrics']['objective']
            and review['status'] in {'EVIDENCE_INSUFFICIENT', 'TRIAL_AVAILABLE'}):
        review.update(status='TRIAL_AVAILABLE', decision='TRIAL', candidate_trial_available=True,
                      confirmation_days_shortfall=missing_days,
                      reason=f'Candidate improved common selection error; independent confirmation needs {missing_days} more complete day(s)')
    # On one-sided station extrapolation the family winner is its own
    # comparator. It cannot establish a gain against an independent method.
    # Keep the existing approval untouched; only constrain unsafe fallback.
    if (bounded_control and station_control!=best['key'] and not review['recommended']):
        audit_review=comparison['fixed_station_control']
        review['station_extrapolation_guard']=dict(control_key=station_control,
            status=audit_review['status'],used_for_search=False)
        if baseline_key!=best['key'] or not audit_review['recommended']:
            from .spatial_selection_protocol import confirmed_distance_control
            verified=confirmed_distance_control(assessment.get('schemes',{}))
            baseline_key=bounded_control if verified else station_control
            review['station_extrapolation_guard'].update(fallback_key=baseline_key,
                bounded_control_verified=verified,original_family_key=baseline_family['best_key'])
    delivered_graph=dict(key=best['key']);candidate_product=None;delivery_status='ENHANCEMENT_RECOMMENDED' if review['recommended'] else 'EXPLORATORY_ONLY'
    if not review['recommended'] and baseline_key:
        if baseline_key==best['key']:delivery_status='BASELINE_RETAINED'
        else:
            candidate_product=folder/'exploratory-candidate.nc';candidate_product.write_bytes(path.read_bytes())
            try:
                fallback,fallback_trace=search.product(baseline_key)
                fallback.to_netcdf(path,engine='h5netcdf')
                with xr.open_dataset(path) as restored:xr.testing.assert_allclose(fallback,restored.load())
                delivered_graph=dict(key=baseline_key);trace=fallback_trace;delivery_status='BASELINE_RETAINED'
                delivered_background_fallback = json.loads(fallback.attrs.get('background_fallback', 'null'))
            except (SearchBudgetExceeded,DAGError,ValueError) as exc:
                path.write_bytes(candidate_product.read_bytes())
                review['delivery_error']=str(exc);delivery_status='EXPLORATORY_ONLY_NO_SAFE_BASELINE'
    save(folder/'recommendation_review.json',review)
    delivered_key=delivered_graph['key']
    delivered_graph['records']={n.id:search.records[n.id] for n in search.nodes(delivered_key)}
    retained_products=[];exported={delivered_key:str(path)}
    alternatives=[('baseline',baseline_key),('structure_preferred',structure_key)]
    if bounded_control and bounded_control!=baseline_key:
        alternatives.append(('bounded_control',bounded_control))
    if request.get('aligned_joint_support'):
        alternatives.insert(1,('multisource_candidate',comparison['families']['MULTISOURCE']['best_key']))
    alternatives.extend(('ds_recommendation_'+str(i),key) for i,key in enumerate(recommended_keys[:2]))
    alternatives.append(('intermediate_preferred',intermediate_key))
    for label,key in alternatives:
        if key is None:continue
        try:
            if key not in exported:
                product,product_trace=search.product(key)
                alternative=folder/(label+'.nc');product.to_netcdf(alternative,engine='h5netcdf')
                with xr.open_dataset(alternative) as restored:xr.testing.assert_allclose(product,restored.load())
                exported[key]=str(alternative)
            retained_products.append(dict(role=label,key=key,status='QUALITY_VALID',product=exported[key],
                default=key==delivered_key,enhancement_confirmed=False,selection_scope='search_validation_only',
                confirmation=assessment.get('schemes',{}).get(label,{}).get('metrics')))
        except (SearchBudgetExceeded,DAGError,ValueError) as exc:
            retained_products.append(dict(role=label,key=key,status='NOT_EXPORTED',reason=str(exc)))
    groups=[dict(held_station_ids=f['held'],training_station_ids=f['train'],reference_sha256=sha256(f['reference'].tobytes()).hexdigest()) for f in search.folds]
    result=dict(status='PASS',version=VERSION,product=str(path),best=best,initial_key=initial_key,search_coverage=search_coverage,
        recommendation_review=review,delivery_status=delivery_status,delivered_graph=delivered_graph,retained_products=retained_products,
        delivered_best=next(r for r in search.rows if r['key']==delivered_key),
        candidate_product=str(candidate_product) if candidate_product else None,
        recommendation_validation=search.recommendation_receipts,
        confirmed_initial=seed_receipt,optimizer=optimizer,counts=dict(evaluated=len(search.rows),proposals=search.attempts),
        spatial_mutation_discovery=dict(direct=sorted(search.compatible_field_operations),
            registered_bridge_candidates=sorted(search.bridge_field_candidates),
            excluded_on_development_cohort=search.bridge_field_rejections,
            untested=sorted(set(search.bridge_field_candidates)-{op for row in search.rows for op in row.get('bridge_field_candidates',())})),
        stop_reason=search.stopper.reason or ('BUDGET_OR_PROPOSAL_LIMIT' if backend=='random' else 'NO_MUTATION_CONTROL'),
        selected_graph=dict(key=best['key'],records={n.id:search.records[n.id] for n in search.nodes(best['key'])}),
        deployment_trace=trace,current_input_deployment=dict(status='PASS',
            candidate_background_fallback=candidate_background_fallback,
            delivered_background_fallback=delivered_background_fallback),total_cost=search.account.receipt(),
        selection_comparison=comparison,post_selection_assessment=assessment,
        self_validation_protocol=dict(tasks=['spatial_block_selection','untouched_location_assessment','date_block_confirmation'],folds=groups,
            search_start=str(search.search_times.min()),search_end=str(search.search_times.max()),
            confirmation_start=str(search.confirm_times.min()) if len(search.confirm_times) else None,
            self_gridded_reference=task.self_reference,
            external_test_used=bool(task.evaluation_observations is not None and not task.evaluation_observations.empty and assessment['status']=='PASS'),
            location_split=search.location_protocol,
            screened_station_operations=sorted(set(search.registry_operations)-search.compatible_station_operations),
            explicit_test_used=bool(task.evaluation_observations is not None and not task.evaluation_observations.empty),
            test_used_for_selection=False,
            deployment_refit='Frozen winning graph refitted on all declared training locations; explicit test remains excluded',
            reference_scope='held visible grid estimates' if task.self_reference else 'held visible station observations',
            statistical_independence='UNKNOWN: upstream gridded products may include the target stations'),
        confirmation=confirm,task_acceptance=dict(status='MECHANISM_AND_OUTPUT_PASS',task_quality_achieved=None),
        final_validation_best_delivered=delivered_key==best['key'],evolution_used=any(t['actual_execution'] for t in search.transitions),
        limitations=['No certified global optimum','No downstream native model run','Unknown uncertainty and model sensitivity remain unknown',
                    'Sparse station cross-validation is not independent product truth','Point estimates are not conservative cell averages'],
        portrait_scope='Experimental existing three-portrait exploration heuristic; final selection by held-location RMSE' if search.portraits else 'Hard quantity/unit/support/model contracts active; no invented soft benefit ranking for new spatial ports',
        soft_guidance=dict(enabled=search.portraits is not None,candidate_pool=search.candidate_pool,
            changed_choices=sum(t['guidance_changed_choice'] for t in search.transitions)))
    if search.portraits is not None:
        state=model['state_policy']
        result['portrait_strategy']=dict(version=state['policy_version'],scenario=state['scenario']['id'],
            candidate_order=leaves,portrait_proposals=sum(t['strategy']=='portrait' for t in search.transitions),
            changed_choices=sum(t['guidance_changed_choice'] for t in search.transitions))
    result['component_catalog']=COMPONENTS
    result['evaluation_protocol']=search.evaluation_plan
    result['reference_frontier']=frontier
    result['structure_parent_keys']=sorted(getattr(search,'structure_parents_used',set()))
    result['choice_scope']='ERROR_STRUCTURE_TRADEOFF_NO_UNIVERSAL_WINNER' if frontier.get('tradeoff') else 'ERROR_INCUMBENT_WITH_STRUCTURE_CHECK' if frontier.get('keys') else 'STRUCTURE_NOT_RANKABLE'
    result['overall_optimum_claim']=False
    result['evaluation_protocol']['date_partition']=search.date_protocol
    result['evaluation_cost']=dict(preparation_seconds=search.evaluation_plan.get('cost_seconds',0.),
        numerical_calls='Included in total_cost search ledger; coarse diagnostic and reduced scale run separately')
    if search.reconstruction is not None:
        result['self_validation_protocol'].update(tasks=['reduced_scale_product_selection','frozen_reduced_scale_outer_blocks','coarse_primary_diagnostic'],
            coarse_diagnostic_folds=groups,folds=[],location_split=search.reconstruction['split'],
            selection_protocol_file='evaluation_protocol.json',
            reference_scope='Withheld native finer product at reduced scale, not independent observations')
    result['input_relationships']=task.relationships
    if task.reference_grid is not None:
        from ecodata.spatial.regridding import require_target_grid
        result['target_grid_contract']=dict(requirement=request['target_grid'],lat=task.template.lat.values.tolist(),lon=task.template.lon.values.tolist(),
            output=require_target_grid(out,task.template,request['variable']),preparation=task.target_alignment,
            preparation_seconds=sum(r['record']['elapsed_seconds'] for r in task.target_alignment),
            reference_shape=dict(task.reference_grid.sizes),reference_role='Original native cell means; no interpolated target truth',
            area_operator_shape=list(task.reference_operator.shape),candidate_checks=[dict(key=r['key'],status=r['status'],check=r.get('target_grid_check')) for r in search.rows])
    if hasattr(search, 'agent_audit'):
        attach_agent_audit(result, search.agent_audit, folder)
    save(folder/'selection_comparison.json',comparison);save(folder/'post_selection_assessment.json',assessment)
    save(folder/'graphs.json',search.records);save(folder/'candidate_results.json',search.rows);save(folder/'transitions.json',search.transitions)
    if search.portraits is not None:save(folder/'portraits.json',dict(profiles=search.portraits.profiles,scores=search.portraits.cache))
    save(folder/'validation_protocol.json',result['self_validation_protocol']);save(folder/'total_cost.json',result['total_cost']);save(folder/'summary.json',result)
    return result


def attach_agent_audit(result, audit, folder):
    """Join development decisions with final local scoring after search has frozen."""
    assessment = result['post_selection_assessment']
    roles = ('single_source_baseline', 'multisource_candidate')
    compared = assessment.get('schemes', {})
    single, fusion = (compared.get(role, {}).get('metrics') for role in roles)
    decision = 'INSUFFICIENT_EVIDENCE'
    if single and fusion and single['count'] == fusion['count']:
        if fusion['RMSE'] > single['RMSE']:
            decision = 'SINGLE_LOWER_RMSE_ON_REFERENCE'
        elif fusion['RMSE'] < single['RMSE']:
            decision = 'FUSION_LOWER_RMSE_ON_REFERENCE'
        else:
            decision = 'TIED_ON_REFERENCE'
    final = dict(selection=result['best']['key'], delivered=result['delivered_graph']['key'],
                 decision=decision, verification=result['recommendation_review']['status'],
                 reference_basis=assessment.get('reference_basis'),
                 schemes={role: {k: v for k, v in compared[role].items() if k in {'key', 'status', 'metrics', 'error'}}
                          for role in roles if role in compared})
    result['fusion_agent_audit'] = dict(audit, final=final)
    save(Path(folder)/'fusion_agent_audit.json', result['fusion_agent_audit'])


@threadpool_limits.wrap(limits=1)
def execute_graph(parsed,request,audit,graph,folder):
    """Fixed reference/deployment through the same ports; never used to seed search."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'deployment.json').exists():raise ValueError('Immutable spatial deployment exists')
    if request.get('model_profile') or request.get('application_contract'):
        from ecodata.algorithms.profile_matching import prepare_model_request
        request,model=prepare_model_request(request)
        if set(model['matching_requirements']['hard'])-{'nonnegative'}:
            raise ValueError('Unsupported hard model requirement for spatial-estimation adapter')
        if 'nonnegative' in model['matching_requirements']['hard']:request=dict(request,nonnegative=True)
    task=SpatialTask.build(parsed,request,audit)
    budget=dict(objective_limit=1000,total_call_limit=1000,wall_seconds=300,proposal_limit=1)
    engine=SpatialSearch(task,folder,budget,11);key=engine.bind_graph(graph)
    graph=dict(key=key,records={n.id:engine.records[n.id] for n in engine.nodes(key)})
    for node in engine.nodes(key):
        if node.operation=='spatial.source' and not 0<=node.parameters['index']<len(task.fields):
            raise ValueError('Fixed graph source binding differs')
        if node.operation in {'spatial.affine','spatial.ratio','spatial.aux_affine','spatial.smooth_ratio'} and not request.get('allow_training'):
            raise ValueError('Fixed fitting requires authorized training')
    out,trace=engine.product(key);path=folder/'product.nc';out.to_netcdf(path,engine='h5netcdf')
    with xr.open_dataset(path) as saved:xr.testing.assert_equal(out,saved.load())
    receipt=dict(status='PASS',product=str(path),graph=graph,trace=trace,cost=engine.account.receipt(),
        selection_performed=False,reference_used=False,inputs=audit)
    save(folder/'deployment.json',receipt)
    return receipt


@threadpool_limits.wrap(limits=1)
def evaluate_bank(parsed,request,audit,graphs,folder,*,budget,seed):
    """Matched validation of fixed controls only; cannot replace live search."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    task=SpatialTask.build(parsed,request,audit);engine=SpatialSearch(task,folder,budget,seed);engine.budget=budget
    keys={}
    for name,graph in graphs.items():
        key=engine.bind_graph(graph);keys[name]=key;engine.execute(key,'fixed_control_audit')
    result=dict(selection_performed=False,product=None,control_keys=keys,
        controls={name:next((r for r in engine.rows if r['key']==key),dict(status='NOT_EVALUATED_RESOURCE_LIMIT')) for name,key in keys.items()},
        total_cost=engine.account.receipt(),external_test_used=False)
    result['evaluation_protocol']=engine.evaluation_plan
    result['post_selection_assessment']=engine.post_selection_assessment(keys)
    result['fixed_graphs']=graphs
    result['per_date']=[]
    result['counts']=dict(evaluated=len(engine.rows),proposals=engine.attempts)
    result['full_domain_controls']={}
    if engine.reconstruction is not None:
        from ecodata.algorithms.spatial_selection_protocol import error_metrics
        r=engine.reconstruction
        for name,key in keys.items():
            if key not in engine.reconstruction_predictions:continue
            prediction=engine.reconstruction_predictions[key]
            result['full_domain_controls'][name]=dict(key=key,used_for_selection=False,
                metrics=error_metrics(prediction,r['reference']))
            for date,time in enumerate(engine.search_times):
                for split,index in [('selection_region',r['selected']),('frozen_outer_region',r['test']),
                                    ('all_target_cells',np.arange(r['reference'].shape[1]))]:
                    if not len(index):continue
                    result['per_date'].append(dict(control=name,key=key,date=str(time),region=split,
                        used_for_selection=False,metrics=error_metrics(prediction[date:date+1,index],r['reference'][date:date+1,index])))
    save(folder/'summary.json',result)
    return result
