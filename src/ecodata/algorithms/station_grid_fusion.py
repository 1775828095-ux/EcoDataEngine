"""Prior-trained grid-to-station estimates, then observed-value-preserving fusion.

Sampling a gridded estimate does not turn it into a point observation. The explicit
paired-data model estimates a point value; unmeasured uncertainty stays unknown.
All numeric components already exist in xarray and the series calibration API.
"""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.contracts import AlgorithmSpec,AlgorithmResult,Compatibility
from ecodata.algorithms.quality_aware import fit_affine_source
from ecodata.algorithms.series_fusion import PriorSeriesCalibration,SeriesMissingFallback

GRID_SUPPORTS={'cell_mean','grid_estimate'}
# Internal capability issued only after checking actual current and historical
# native medians over the same complete modeled cells.
_VERIFIED_MEDIAN_COVARIATE = object()
_MEDIAN_STATION_CONSUMERS = frozenset({"fusion.station_grid_affine","fusion.station_grid_monthly_ratio"})
# Issued only inside the specific registered replay, after verifying both
# active and historic modeled cell bins. Public graph metadata cannot mint it.
_VERIFIED_EXTREMA_COVARIATES = {("monthly_ratio","cell_min"): object(),
                              ("monthly_ratio","cell_max"): object(),
                              ("affine","cell_max"): object(),
                              ("affine","cell_min"): object()}


def _verified_extremum(method,params):
    token=params.get('_station_extrema_covariate')
    return next((support for (consumer,support),scope in _VERIFIED_EXTREMA_COVARIATES.items()
                 if consumer==method and token is scope),None)
STATION_GRID_ALGORITHMS=frozenset('fusion.station_grid_'+method for method in ('ratio','monthly_ratio','affine'))
_MEASURED={'measured', 'observation', 'observations', 'station_observations'}
_RESERVED={'test','final_test','external_test','holdout','heldout','formal','validation','independent_validation',
           'truth','reference','validation_reference'}


def canonical_daily_bounds(ds):
    """Use only the actual declared CF interval, never construct it from a label."""
    bounds = ds.time.attrs.get('bounds', 'time_bounds') if 'time' in ds.coords else 'time_bounds'
    if bounds == 'time_bounds':
        return ds
    if bounds not in ds or ('time_bounds' in ds and not ds['time_bounds'].equals(ds[bounds])):
        raise ValueError('Declared daily time bounds missing or conflict with another interval variable')
    return ds.assign(time_bounds=ds[bounds]).assign_coords(time=ds.time.assign_attrs(bounds='time_bounds'))


def declared_utc_day(ds, variable):
    values={str(attrs['time_basis']).strip().casefold() for attrs in
            (ds.attrs,ds.time.attrs,ds[variable].attrs) if attrs.get('time_basis')}
    if not values or not values<={'utc','etc/utc','utc+00:00'}:
        raise ValueError('Daily station-grid matching needs the same verified UTC day basis')


def check_daily_station_parent(ds, variable, *, prior=False):
    """Certify a real station (not a spatial statistic or sampled model value)."""
    ds=canonical_daily_bounds(ds)
    _daily(ds,variable)
    declared_utc_day(ds,variable)
    a=ds[variable]
    if a.attrs.get('spatial_semantics')!='point' or a.sizes['lat']!=1 or a.sizes['lon']!=1:
        raise ValueError('Single measured station with one explicit point position required')
    if not ds.attrs.get('source_id'):
        raise ValueError('Original measured station requires a stable source_id')
    declared_role=ds.attrs.get('ecodata_resource_role')
    if declared_role not in ({None,'training_reference'} if prior else {None,'observations'}):
        raise ValueError('Current measured station and earlier reference must be separate declared roles')

    if not all(np.isfinite(float(ds[axis].values[0])) and abs(float(ds[axis].values[0]))<=limit
               for axis,limit in [('lat',90),('lon',180)]):
        raise ValueError('Original station requires finite WGS84 coordinates')
    origin={str(attrs[key]).strip().casefold() for attrs in (ds.attrs,a.attrs) for key in
            ('ecodata_resource_provenance','source_role','resource_provenance') if attrs.get(key)}
    if not origin or not origin<=_MEASURED:
        raise ValueError('Original station field requires declared measured provenance from the local file')
    if any(str(attrs.get('split','')).strip().casefold() in _RESERVED for attrs in
           (ds.attrs,*(field.attrs for field in ds.variables.values()))) or any(
               str(attrs.get(key,'')).strip().casefold() in _RESERVED for attrs in (ds.attrs,a.attrs)
               for key in ('source_role','role')):
        raise ValueError('Protected independent evaluation observations cannot be station input')
    if 'split' in ds and not set(np.asarray(ds['split'].values).astype(str).ravel())<={
            'train','training','development','application'}:
        raise ValueError('Separate held rows from application/training station input')
    if 'qc_flag' in ds:
        qc=ds['qc_flag']
        if not set(qc.dims)<=set(a.dims):
            raise ValueError('Station QC flags do not identify the measured daily values')
        labels=np.char.upper(np.char.strip(np.asarray(qc.broadcast_like(a).values).astype(str)))
        if np.any(a.notnull().values & (labels!='VALID')):
            raise ValueError('Daily input contains finite station values not marked VALID by its declared QC')
    if any(ds.attrs.get(key) for key in ('calibration_signature','bias_adjustment_applied','fusion_method')) or any(
            a.attrs.get(key) for key in ('estimate_kind','recovery_mask','support_mapping','output_kind')):
        raise ValueError('Processed point estimates are not original retained station observations')
    if a.attrs.get('units')!='mm/day' or a.attrs.get('physical_variable')!='precipitation_amount' or (
            a.attrs.get('temporal_semantics')!='accumulation' or not a.attrs.get('physical_definition')):
        raise ValueError('Station must be explicitly measured daily precipitation amount (mm/day)')
    if prior and str(ds.attrs.get('split',a.attrs.get('split',''))).casefold() not in {'train','training','development'}:
        raise ValueError('Historical station reference requires an explicit training split')
    return ds


def station_identity(ds):
    for name in ('station_id','site_id','entity_id'):
        value=ds.attrs.get(name)
        if value is not None and str(value).strip():
            return str(value)
        if name in ds and ds[name].size==1 and str(ds[name].item()).strip():
            return str(ds[name].item())
    return ds.attrs.get('source_id')

def sample_grid(grid,variable,latitude,longitude,method, *, median_covariate=False, extrema_covariate=None):
    """Sample a covariate, retaining its declared grid support and provenance."""
    # The registered 2-D option is named bilinear; xarray's linear
    # interpolation over both rectilinear axes implements that stencil.
    if method == 'bilinear':
        method = 'linear'
    a=grid[variable]
    supports = GRID_SUPPORTS | ({'cell_median'} if median_covariate else set()) | ({extrema_covariate} if extrema_covariate else set())
    if a.dims!=('time','lat','lon') or a.attrs.get('spatial_semantics') not in supports:
        raise ValueError('Timed gridded estimates/declared cell means required; no guessed point/grid semantics')
    if grid.attrs.get('geometry_kind')=='extracted_cell_series':
        if method!='extracted':raise ValueError('An extracted pixel is not a new rectilinear grid')
        if not (a.sizes['lat']==a.sizes['lon']==1):raise ValueError('One documented extracted cell required')
        if grid.attrs.get('pixel_selection') not in {'nearest_native_cell','verified_grid_to_points'} or not grid.attrs.get('extraction_evidence'):
            raise ValueError('Extracted cell needs documented selection operator')
        query=[grid.attrs.get('extraction_latitude'),grid.attrs.get('extraction_longitude')]
        if None in query or not np.allclose(query,[latitude,longitude],rtol=0,atol=1e-8):
            raise ValueError('Extracted grid query does not match the target station')
        if not np.allclose([float(a.lat[0]),float(a.lon[0])],query,rtol=0,atol=1e-8):
            raise ValueError('Extracted cell coordinates must identify their documented query')
        result=grid.copy(deep=True)
        operator='documented nearest-native-cell extraction'
        if grid.attrs['pixel_selection']=='verified_grid_to_points':
            actual=grid.attrs.get('grid_to_points_method')
            if actual not in {'nearest','linear'}:
                raise ValueError('Documented grid-to-points method is missing')
            operator='actual grid_to_points '+actual+' model sampling'
        report=dict(operator=operator, query=query, evidence=grid.attrs['extraction_evidence'],
                    coordinates_are='query location, not inferred native cell centre')
    else:
        if method not in {'linear','nearest'} or min(a.sizes['lat'],a.sizes['lon'])<2:
            raise ValueError('Linear/nearest sampling needs a real rectilinear grid')
        for axis,value in [('lat',latitude),('lon',longitude)]:
            v=np.asarray(a[axis],float)
            if not np.isfinite(v).all() or not (np.all(np.diff(v)>0) or np.all(np.diff(v)<0)) or not min(v)<=value<=max(v):
                raise ValueError('Station outside known grid centres or invalid geometry; no extrapolation')
        result=grid.interp(lat=[latitude],lon=[longitude],method=method)
        result[variable].attrs=dict(a.attrs)
        report=dict(operator='xarray '+method+' grid covariate sampling',query=[latitude,longitude],extrapolation=False)
    return result,report


def _daily(ds,variable, *, before_model_projection=False, projected_model=False):
    a=ds[variable]
    axes = ('time','y','x') if projected_model else ('time','lat','lon')
    if (a.dims!=axes or 'time' not in ds.coords or len(ds.time)<2 or
            ds.time.dtype.kind!='M' or np.isnat(ds.time.values).any() or
            not np.all(np.diff(ds.time.values)==np.timedelta64(1,'D'))):
        raise ValueError('Explicit regular daily time/y/x support required' if projected_model
                         else 'Explicit regular daily time/lat/lon support required')
    if ('time_bounds' not in ds or ds.time_bounds.shape!=(len(ds.time),2) or ds.time_bounds.dims[0]!='time'):
        raise ValueError('Daily interval bounds required')
    bounds=ds.time_bounds.values
    if (bounds.dtype.kind!='M' or np.isnat(bounds).any() or
            not any(np.array_equal(bounds[:,i],ds.time.values) for i in (0,1)) or
            not np.all(bounds[:,1]-bounds[:,0]==np.timedelta64(1,'D'))):
        raise ValueError('Daily accumulation intervals must match labels; no calendar guessing')
    if not projected_model and (not ds.attrs.get('crs') or not CRS.from_user_input(ds.attrs['crs']).equals(CRS.from_epsg(4326))):
        raise ValueError('Reviewed station/grid sampler requires EPSG:4326')
    if np.isinf(a).any() or (not before_model_projection and bool((a<0).any())):
        raise ValueError('Invalid daily precipitation input')


class StationGridFusion:
    def __init__(self,method):
        if method not in {'affine','ratio','monthly_ratio'}:raise ValueError('Unknown prior point-estimation model')
        self.method=method
        self.spec=AlgorithmSpec('fusion.station_grid_'+method,'Prior grid-to-station '+method+' estimate and missing fallback','1',
            'multi_source_fusion','available',('point_series','gridded_precipitation'),('continuous',),requires_training=True,
            input_contract=dict(source_arity=2,parameter_domains={'sampling':['nearest','bilinear','linear','extracted']}),capabilities=('multi_source_fusion','temporal_missing_recovery',
                'station_grid_support_estimation','retained_observation_protection'),
            output_contract=dict(fixed_unit='mm/day'),
            backend='xarray sampling + existing fit_affine_source/PriorSeriesCalibration + SeriesMissingFallback',
            notes=('Daily precipitation amounts in mm/day only. Bind the current grid and current station point series '
                   'as the two parents. Provide prior station training_reference and matching historical_simulation '
                   'as task resources. Fits strictly on prior paired dates; does not establish exact support equivalence.'))

    @staticmethod
    def ordered_roots(roots, states, context):
        # An unrelated grid listed first must not spend the entire first round.
        # Order by declared identities and geometry only. Keep every permutation
        # eligible for normal compatibility checks, including derived inputs.
        prior=context.parameters.get('prior_resources',{})
        target=prior.get('training_reference')
        history=prior.get('historical_simulation')
        if target is None or history is None or len(roots)<=2:
            return roots

        def matches(key,resource):
            ds=states[key]
            variable=context.variable
            return (ds.attrs.get('source_id') and ds.attrs.get('source_id')==resource.attrs.get('source_id')
                    and variable in ds and variable in resource
                    and ds[variable].attrs.get('spatial_semantics')==resource[variable].attrs.get('spatial_semantics')
                    and all(axis in ds.coords and axis in resource.coords and
                            np.array_equal(ds[axis].values,resource[axis].values) for axis in ('lat','lon')))

        station=next((key for key in roots if matches(key,target)),None)
        grid=next((key for key in roots if key!=station and matches(key,history)),None)
        if station is None or grid is None:
            return roots
        return [station,grid]+[key for key in roots if key not in (station,grid)]

    def parameter_proposals(self,context,rng):
        if any(context.variable not in source.dataset for source in context.sources):
            return []
        grids=[s.dataset for s in context.sources if s.dataset[context.variable].attrs.get('spatial_semantics') in GRID_SUPPORTS]
        if len(grids)!=1:return []
        return [dict(sampling=m) for m in (['extracted'] if grids[0].attrs.get('geometry_kind')=='extracted_cell_series' else ['nearest','bilinear'])]

    def inputs(self,context):
        if len(context.sources)!=2 or context.parameters.get('allow_training') is not True:
            raise ValueError('Two sources and explicitly authorized prior fitting required')
        if not context.model_constraints.get('nonnegative'):raise ValueError('Explicit nonnegative precipitation requirement needed')
        variable=context.variable;datasets=[s.dataset for s in context.sources]
        missing=[i for i, dataset in enumerate(datasets) if variable not in dataset]
        if missing:raise ValueError(f'Station/grid inputs {missing} are missing requested field {variable}')
        points=[d for d in datasets if d[variable].attrs.get('spatial_semantics')=='point']
        median = ((self.method == 'ratio' or self.spec.id in _MEDIAN_STATION_CONSUMERS) and
                  context.parameters.get('_station_median_covariate') is _VERIFIED_MEDIAN_COVARIATE)
        extremum = _verified_extremum(self.method,context.parameters)
        if extremum and context.parameters.get('sampling') != 'nearest':
            raise ValueError('Modeled cell extrema require verified nearest station sampling')
        supports = GRID_SUPPORTS | ({'cell_median'} if median else set()) | ({extremum} if extremum else set())
        grids=[d for d in datasets if d[variable].attrs.get('spatial_semantics') in supports]
        if len(points)!=1 or len(grids)!=1:raise ValueError('Exactly one point source and one explicitly gridded source required')
        point,grid=map(canonical_daily_bounds,(points[0],grids[0]));resources=context.parameters.get('prior_resources',{})
        if not {'training_reference','historical_simulation'}<=set(resources):raise ValueError('Prior paired station and grid resources required')
        target,history=map(canonical_daily_bounds,(resources['training_reference'],resources['historical_simulation']))
        for d in [point,grid,target,history]:_daily(d,variable)
        if point.sizes['lat']!=1 or point.sizes['lon']!=1 or target.sizes['lat']!=1 or target.sizes['lon']!=1:
            raise ValueError('One real target station required')
        if not point.attrs.get('source_id') or target.attrs.get('source_id')!=point.attrs['source_id']:
            raise ValueError('Historical station identity does not bind target')
        if not grid.attrs.get('source_id') or history.attrs.get('source_id')!=grid.attrs['source_id']:
            raise ValueError('Historical grid identity does not bind this source')
        for name in ['lat','lon']:
            if not np.array_equal(point[name],target[name]) or not np.array_equal(grid[name],history[name]):
                raise ValueError('Historical/current source geometry differs')
        replay=context.parameters.get('_checked_station_grid_replay')
        if any(grid.attrs.get(key) for key in ('calibration_signature','fusion_method','bias_adjustment_applied')) and not replay:
            raise ValueError('Already modified grid has no matching prior fitting distribution')
        if replay and any(grid.attrs.get(key)!=history.attrs.get(key)
                          for key in ('calibration_signature','fusion_method','bias_adjustment_applied')):
            raise ValueError('Current and replayed grid distributions have different processing stamps')
        for key in ['units','physical_variable','physical_definition','temporal_semantics']:
            values=[d[variable].attrs.get(key) for d in [point,grid,target,history]]
            if None in values or len(set(values))!=1:raise ValueError('Unknown/different physical contract: '+key)
        if point[variable].attrs['units']!='mm/day' or point[variable].attrs['physical_variable']!='precipitation_amount' or point[variable].attrs['temporal_semantics']!='accumulation':
            raise ValueError('This prior transfer supports explicitly daily precipitation amounts only')
        if target[variable].attrs.get('spatial_semantics')!='point' or history[variable].attrs.get('spatial_semantics')!=grid[variable].attrs['spatial_semantics']:
            raise ValueError('Prior pair must preserve the station and actual declared grid support')
        # Crop extra background dates by exact labels, never interpolate daily
        # totals or use an unknown date's station target in the prior fit.
        if not pd.DatetimeIndex(point.time.values).isin(grid.time.values).all():
            raise ValueError('Grid must provide explicit records for every target date')
        grid=grid.sel(time=point.time)
        for a,b in [(point,grid),(target,history)]:
            if not np.array_equal(a.time,b.time) or not np.array_equal(a.time_bounds,b.time_bounds):
                raise ValueError('Source daily intervals differ; align using an explicit temporal operator')
        from .resource_preparation import is_training_history
        for d in [target,history]:
            if ('split' in d and not is_training_history(d,d[variable])) or any(
                    str(v.attrs.get('split','')).strip().casefold() in _RESERVED for v in [d,*d.variables.values()]):
                raise ValueError('Fitting resources cannot be validation/test labels')
            end=d.attrs.get('training_end')
            if (end is None or pd.Timestamp(end)<pd.Timestamp(d.time_bounds.values[-1,0]) or
                    pd.Timestamp(end)>=pd.Timestamp(point.time_bounds.values[0,0]) or
                    pd.Timestamp(d.time_bounds.values[-1,1])>pd.Timestamp(point.time_bounds.values[0,0])):
                raise ValueError('Fitting period must precede application; no overlapping or misleading training provenance')
        if not bool(point[variable].isnull().any()):raise ValueError('No missing target values; preserve observations without redundant fusion')
        lat,lon=float(point.lat[0]),float(point.lon[0])
        if context.target_lat is None or context.target_lon is None or not np.allclose(context.target_lat,[lat],rtol=0,atol=1e-8) or not np.allclose(context.target_lon,[lon],rtol=0,atol=1e-8):
            raise ValueError('Target station differs from requested support')
        sampling=context.parameters.get('sampling')
        sampled,operator=sample_grid(grid,variable,lat,lon,sampling,median_covariate=median,extrema_covariate=extremum)
        prior,prior_operator=sample_grid(history,variable,lat,lon,sampling,median_covariate=median,extrema_covariate=extremum)
        if operator['operator']!=prior_operator['operator'] or operator['query']!=prior_operator['query']:
            raise ValueError('Historical and current sampling operators differ')
        return point,grid,target,prior,sampled,operator

    def no_operation(self,context):
        if (reason:=context.parameters.get('_station_grid_no_new_information')) is not None:
            return dict(status='SKIPPED_NO_NEW_INFORMATION', reason=reason,
                        preserved_source_index=1, executed=False, filled=0)
        return None

    def compatibility(self,context):
        if context.parameters.get('_station_grid_no_new_information') is not None:
            return Compatibility(True,())
        try:self.inputs(context)
        except (ValueError,KeyError,TypeError,IndexError) as exc:return Compatibility(False,(str(exc),))
        return Compatibility(True,())

    def run(self,context):
        if (skipped:=context.parameters.get('_station_grid_no_new_information')) is not None:
            point=context.sources[1]
            return AlgorithmResult(point,self.spec.id,dict(status='NO_NEW_INFORMATION',executed=False,
                reason=skipped,filled=0,retained_values_unchanged=True,reference_used=False))
        point,grid,target,prior,sampled,operator=self.inputs(context);v=context.variable
        x=prior[v].values[:,0,0];y=target[v].values[:,0,0];valid=np.isfinite(x)&np.isfinite(y)
        if valid.sum()<3:raise ValueError('At least 3 finite historical pairs required')
        fields={};months=pd.DatetimeIndex(prior.time_bounds.values[:,0]).month
        if self.method=='affine':
            slope,intercept=fit_affine_source(x[valid],y[valid]);fields=dict(affine_slope=slope,affine_intercept=intercept)
        elif self.method=='ratio':
            if x[valid].sum()<=0:raise ValueError('Historical rainfall ratio is unidentifiable')
            fields=dict(mean_ratio=float(y[valid].sum()/x[valid].sum()))
        else:
            ratios=[]
            for month in range(1,13):
                selected=valid&(months==month)
                if selected.sum()<3 or x[selected].sum()<=0:raise ValueError('Monthly rainfall ratio lacks identifiable training pairs')
                ratios.append(float(y[selected].sum()/x[selected].sum()))
            fields=dict(monthly_ratio=('month',ratios))
        coords={'month':np.arange(1,13)} if self.method=='monthly_ratio' else {}
        state=xr.Dataset(fields,coords=coords,attrs=dict(training_end=target.attrs['training_end'],calibration_source_id=grid.attrs['source_id']))
        # The month belongs to the interval start even for right-labelled CF days.
        model_grid=sampled.assign_coords(time=sampled.time_bounds.values[:,0])
        # Refit was done against the processed distribution, not unrelated old state.
        model_grid.attrs={key:value for key,value in model_grid.attrs.items()
                          if key not in {'calibration_signature','fusion_method','bias_adjustment_applied'}}
        local_parameters = dict(context.parameters, fitted_state=state)
        if model_grid[v].attrs.get('series_nonnegative_projected'):
            from .series_fusion import _VERIFIED_STATION_GRID_PROJECTION_STATE

            evidence = (context.parameters.get('_checked_station_grid_replay') or {}).get('identical_nonnegative_projection')
            signature = model_grid[v].attrs.get('distribution_transform')
            if not evidence or not signature or prior[v].attrs.get('distribution_transform') != signature:
                raise ValueError('Station-grid calibration requires an actual identical earlier nonnegative projection')
            state.attrs['distribution_transform'] = signature
            local_parameters['_internal_projection_state'] = _VERIFIED_STATION_GRID_PROJECTION_STATE
        local=replace(context,sources=(EcoDataBundle(model_grid),),parameters=local_parameters)
        prediction=PriorSeriesCalibration(self.method).run(local).data.dataset.assign_coords(time=point.time)
        # Only the fitted predictive model changes the output support claim.
        prediction[v].attrs=dict(point[v].attrs,estimate_kind='prior-trained point estimate, not an observed station value',
            support_mapping='Empirical paired-data prediction; not exact cell-to-point support equivalence')
        result=SeriesMissingFallback().run(replace(context,sources=(EcoDataBundle(point),EcoDataBundle(prediction)),
            parameters=dict(context.parameters,primary_index=0)))
        ds=result.data.dataset;ds.attrs.update(fusion_method='station_grid_prior_'+self.method,
            calibration_signature='station_grid_prior_'+self.method,point_source_id=point.attrs['source_id'],grid_source_id=grid.attrs['source_id'],
            derived_from=json.dumps([point.attrs['source_id'],grid.attrs['source_id']]),
            uncertainty_scope='UNKNOWN representativeness and fitted-parameter uncertainty; no invented uncertainty weights')
        if context.parameters.get('_checked_station_grid_replay') and not result.report['filled']:
            raise ValueError('No actual missing station day has a finite independent grid-based estimate')
        ds[v].attrs['output_kind']='Mixed station observations and grid-informed point estimates; never raw cell values relabelled as observations'
        proof = context.parameters.get('_checked_station_grid_replay') or {}
        verified_extrema = _verified_extremum(self.method,context.parameters) is not None
        observed_fallback=proof.get('verified_native_observed_station_fallback')
        areal_monthly = (self.method == 'monthly_ratio' and
                         (proof.get('verified_independent_areal_affine_precalibration') or {}).get('monthly_missing_station_fit') is True)
        from .legacy_daily_conservative_station import RECEIPT as CONSERVATIVE
        area_affine = self.method == 'affine' and bool(proof.get(CONSERVATIVE))
        from .station_grid_native_cubic import RECEIPT as CUBIC_CENTRES
        cubic_model = self.method in {'ratio','affine','monthly_ratio'} and bool(proof.get(CUBIC_CENTRES))
        from .station_grid_areal_quantile import RECEIPT as AREAL_QUANTILE

        quantile_model=bool(proof.get(AREAL_QUANTILE))
        median_model = self.spec.id in _MEDIAN_STATION_CONSUMERS and bool(proof.get('verified_native_median_station'))
        if (proof.get('actual_earlier_detail_replay') is True or verified_extrema or observed_fallback
                or areal_monthly or area_affine or cubic_model or median_model or quantile_model):
            # The persisted per-day recovery mask distinguishes the original
            # surveyed observations and model estimates. Never tag the mixed
            # product or its estimated days as an independently measured field.
            ds.attrs['source_role']='mixed_station_observations_and_model_estimates'
            ds[v].attrs['source_role']='mixed_station_observations_and_model_estimates'
        if verified_extrema or observed_fallback or areal_monthly or area_affine or cubic_model or median_model or quantile_model:
            # Persisted mixed products cannot auto-bind as a new original
            # gauge on the next scan. Source IDs and masks still identify
            # the contributors and exactly which days were reconstructed.
            for attrs in (ds.attrs, ds[v].attrs):
                for key in ('ecodata_resource_role', 'ecodata_resource_for', 'ecodata_resource_variable',
                            'workflow_resource_role', 'resource_provenance'):
                    attrs.pop(key, None)
                attrs['ecodata_resource_provenance'] = 'mixed_station_observations_and_model_estimates'
        filled=point[v].isnull() & ds[v].notnull()
        if (marker:=point[v].attrs.get('recovery_mask')) and marker in point:
            filled=filled | point[marker].astype(bool)
        if self.method == 'monthly_ratio' or context.parameters.get('_checked_station_grid_replay'):
            marker=v+'__recovered'
            ds[marker]=filled.astype('uint8')
            ds[v].attrs['recovery_mask']=marker
        from .station_ratio_primary import AFFINE_SCOPE, attest

        history=()
        if self.method=="ratio" or self.method in {"affine","monthly_ratio"} and context.parameters.get(AFFINE_SCOPE) is True:
            history=attest(point,grid,ds,v,filled,producer=self.spec.id)
        return AlgorithmResult(EcoDataBundle(ds,history),self.spec.id,dict(method=self.method,sampling=operator,
            historical_replay=context.parameters.get('_checked_station_grid_replay'),
            training_start=str(target.time.values[0]),training_end=target.attrs['training_end'],training_pairs=int(valid.sum()),
            excluded_nonfinite_training_pairs=int((~valid).sum()),coefficients={k:np.asarray(val[1] if isinstance(val,tuple) else val).tolist() for k,val in fields.items()},
            point_source=point.attrs['source_id'],grid_source=grid.attrs['source_id'],reference_used=False,
            stages=['sample gridded covariate','fit prior paired point-estimation model','apply existing prior calibration','existing missing fallback'],
            original_grid_semantics_preserved=True,**result.report))
