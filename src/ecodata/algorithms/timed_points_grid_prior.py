"""Replay the same fixed point grid before quantitative earlier calibration."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
from pyproj import CRS
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, QhullError
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

OPERATION = 'bridge.points_to_grid'
AFFINE = 'bias.prior_series_affine'
EQM = 'bias.xsdba_eqm'
DQM = 'bias.xsdba_dqm'
QUANTILE_METHODS = {'bias.xsdba_qdm', EQM, DQM}
CONSUMERS = {'bias.xsdba_scaling', AFFINE, *QUANTILE_METHODS}
KEY = '_verified_timed_points_grid_prior'
RECEIPT = object()


def guard(context, method):
    if method not in CONSUMERS or context.parameters.get(KEY) is RECEIPT:
        return
    if any(r.method==OPERATION for r in context.sources[0].history):
        raise ValueError('Timed points-to-grid calibration requires same-prefix earlier point-network replay, not a raw or pre-bound grid fit')


def _instant(dataset, variable, dims, support):
    from .resource_preparation import _clock
    from .raster_reconstruction_task import _utc_declared

    field=dataset[variable]
    if (field.dims!=dims or field.attrs.get('spatial_semantics')!=support
            or field.attrs.get('physical_variable')!='air_temperature'
            or field.attrs.get('units')!='K' or field.attrs.get('temporal_semantics')!='instantaneous'
            or not _utc_declared(dataset,field) or field.size>2_000_000 or not np.isfinite(field).all()
            or 'time_bounds' in dataset or field.time.attrs.get('bounds') or field.time.encoding.get('bounds')
            or not dataset.attrs.get('crs') or CRS.from_user_input(dataset.attrs['crs'])!=CRS.from_epsg(4326)
            or field.attrs.get('recovery_mask') or field.attrs.get('distribution_transform')):
        raise ValueError('Timed point-grid calibration requires original complete instantaneous UTC Kelvin air-temperature support in EPSG:4326; no interval means, recovered values or inferred geometry')
    clock=_clock(field)
    if (len(clock)<2 or not np.all(np.diff(clock.values)==np.timedelta64(1,'h'))
            or not np.array_equal(clock.values,clock.values.astype('datetime64[h]'))):
        raise ValueError('Use actual complete increasing native UTC hourly instants for both independent priors and application')
    return field,clock


def bind(context, executor, prefix, raw, history, reference, application):
    from .autonomous_decision import Executor
    from .prior_graph_replay import _same_support

    variable=context.variable;p=context.parameters
    stage=prefix['records'][prefix['sink']]
    if (stage['parameters']!={'method':'linear'} or p.get('adjustment_kind','+')!='+'
            or p.get('fitted_state') is not None or p.get('observation_state_update')):
        raise ValueError('Only one declared linear points-to-grid step and additive calibration are reviewed')
    raw_field, raw_time=_instant(raw,variable,('time','point'),'point_estimate')
    old_field, old_time=_instant(history,variable,('time','point'),'point_estimate')
    obs_field, obs_time=_instant(reference,variable,('time','lat','lon'),'point')
    app_field, app_time=_instant(application,variable,('time','lat','lon'),'grid_estimate')
    _same_support(raw,history,variable)
    _same_support(application,reference,variable,confirmed_station_point_pair=True)
    if (not old_time.equals(obs_time) or not raw_time.equals(app_time) or old_time[-1]>=raw_time[0]
            or application.attrs.get('source_id')!=raw.attrs.get('source_id')
            or not all(ds.attrs.get('source_role') in {'simulation','forecast','model_estimate'} for ds in (raw,history))
            or len(old_time)<max(20,2*int(p.get('nquantiles',10)) if prefix['algorithm'] in QUANTILE_METHODS else 20)):
        raise ValueError('Earlier point-network forecast and independently measured centres need exact aligned times/roles and strict separation from the full application')
    # Use the actual destination produced by the live current A. A declared
    # bounding/template field is not an earlier observation or training array.
    target=executor.context.parameters.get('target_grid')
    axis={key:np.asarray(app_field[key].values,dtype=float) for key in ('lat','lon')}
    if (target is not None and (not isinstance(target,xr.Dataset) or 'time' in target.coords
                or not target.attrs.get('crs') or CRS.from_user_input(target.attrs['crs'])!=CRS.from_epsg(4326)
                or any(key not in target.coords or not np.array_equal(axis[key],target[key].values) for key in axis))):
        raise ValueError('Point-grid prior needs the actual separately checked fixed destination geometry')
    locations=[]
    for key in ('lon','lat'):
        if key not in raw_field.coords or raw_field[key].dims!=('point',):
            raise ValueError('Earlier and current must use a real fixed native point network with labelled positions')
        locations.append(np.asarray(raw_field[key].values,dtype=float))
    points=np.column_stack(locations)
    if (len(points)<4 or len(points)>128 or len(np.unique(points,axis=0))!=len(points)
            or not np.isfinite(points).all() or any(not np.isfinite(v).all() or len(v)<2 for v in axis.values())
            or abs(points[:,0]).max()>180 or abs(points[:,1]).max()>85
            or np.ptp(points[:,0])>8 or np.ptp(points[:,1])>8):
        raise ValueError('Point-grid prior requires a small unique real in-domain stable network and 2D destination')
    queries=np.column_stack([d.ravel() for d in np.meshgrid(axis['lon'],axis['lat'])])
    try:
        hull=Delaunay(points)
    except QhullError as exc:
        raise ValueError('Point-grid initial geometry cannot define a real covered triangulation') from exc
    if (hull.find_simplex(queries)<0).any():
        raise ValueError('Point-grid history will not extrapolate outside the actual common native point hull')
    # Inputs for the replay deliberately contain no application values, times,
    # fit roles, observations table, validation values or target field values.
    replay_context=replace(executor.context,sources=(EcoDataBundle(history[[variable]]),),
          parameters={},target_lon=tuple(axis['lon']),target_lat=tuple(axis['lat']),
          observations=None,auxiliaries=(),validation_reference=None,validation_role=None,input_quality=None)
    runner=Executor(replay_context,executor.registry,account=executor.account,phase=executor.phase,
                    defer_resource_preparation=True)
    earlier,trace=runner.execute(prefix['records'],prefix['sink'])
    executor.calls+=runner.calls
    earlier_field,earlier_time=_instant(earlier,variable,('time','lat','lon'),'grid_estimate')
    if (not earlier_time.equals(old_time) or earlier.attrs.get('source_id')!=history.attrs.get('source_id')
            or trace[-1]['operation']!=OPERATION or trace[-1]['outputs']['field']['metadata']['report'].get('method')!='linear'):
        raise ValueError('The same live linear grid bridge must run on the entire earlier fixed native point network')
    _same_support(earlier,application,variable)
    for incoming,out in ((raw_field,app_field),(old_field,earlier_field)):
        expected=LinearNDInterpolator(hull,incoming.values.T)(queries).T.reshape(out.shape)
        if not np.allclose(expected,out.values,rtol=0,atol=1e-10):
            raise ValueError('Actual linear raster values must agree with the same fixed native triangulation')
    if (prefix['algorithm'] in QUANTILE_METHODS or prefix['algorithm']==AFFINE) and (np.any(np.ptp(earlier_field.values,axis=0)<.01)
                                                or np.any(np.ptp(obs_field.values,axis=0)<.01)):
        raise ValueError('Point-grid calibration requires genuine varied earlier samples at every matched ground measurement position')
    fingerprint=sha256(json.dumps((prefix['records'],points.tolist(),queries.tolist()),sort_keys=True,default=str).encode()).hexdigest()
    proof=dict(status='REFITTED_ON_REPLAYED_HISTORY',operations=[OPERATION],prefix_sha256=fingerprint,
               historical_source_id=history.attrs['source_id'],observed_source_id=reference.attrs['source_id'],
               training_records=len(old_time),training_start=str(old_time[0]),training_end=str(old_time[-1]),
               used_application_values_for_fitting=False,native_point_count=len(points),
               actual_target_shape=[len(axis['lat']),len(axis['lon'])],verified_independent_centre_measurements=True,
               source_cells_or_areas_not_imputed=True)
    if prefix['algorithm'] in {EQM, DQM}:
        proof['verified_centre_calibration'] = prefix['algorithm']
    if prefix['algorithm'] == AFFINE:
        from .quality_aware import fit_affine_source

        slope, intercept = fit_affine_source(earlier_field.values.ravel(),obs_field.values.ravel())
        if not np.isfinite([slope,intercept]).all() or slope <= 0:
            raise ValueError('Single scoped affine model needs a positive identifiable relation on the paired earlier temperatures')
        state=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
            attrs=dict(calibration_source_id=raw.attrs['source_id'],training_end=str(old_time[-1]),
            unit='K',replay_fit_method='affine',replay_prefix_sha256=fingerprint,training_count=obs_field.size))
        proof.update(affine_scope='single_pooled_fit_on_verified_matching_centre_estimates_and_measurements',
                     matched_earlier_sample_pairs=int(obs_field.size),affine_slope=slope,affine_intercept=intercept)
        return replace(context,parameters=dict(p,**{KEY:RECEIPT},fitted_state=state,
            resource_preparation=dict(p.get('resource_preparation',{}),prior_graph_replay=proof)))
    return replace(context,parameters=dict(p,**{KEY:RECEIPT},calibration_source_id=raw.attrs['source_id'],
        historical_simulation=earlier_field.assign_attrs(split='train'),training_reference=obs_field.assign_attrs(split='train'),
        resource_preparation=dict(p.get('resource_preparation',{}),prior_graph_replay=proof)))
