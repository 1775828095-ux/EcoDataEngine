"""Same surveyed UTC station, two complete half-day depths per ratio fit day."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Day
import xarray as xr

from ecodata.core.schemas import EcoDataBundle

AFFINE = 'bias.prior_series_affine'
SCOPES = {
    'temporal.semantic_resample': frozenset({'bias.prior_series_ratio','bias.prior_series_monthly_ratio',AFFINE}),
    'temporal.semantic': frozenset({'bias.prior_series_ratio','bias.prior_series_monthly_ratio',AFFINE}),
}


def _original(dataset, variable, *, measured=False):
    from .station_series import _intervals, _regular_times, _station_location

    field = dataset[variable]
    if (field.dims != ('time',) or field.attrs.get('spatial_semantics') != ('point' if measured else 'point_estimate')
            or field.attrs.get('physical_variable') != 'precipitation_amount'
            or field.attrs.get('temporal_semantics') != 'accumulation' or field.attrs.get('units') != 'mm'
            or not np.isfinite(field).all() or np.any(field.values < 0)
            or field.attrs.get('distribution_transform') or field.attrs.get('recovery_mask')
            or dataset.attrs.get('processing_stage') == 'time_resampled'
            or (not measured and dataset.attrs.get('source_role') not in {'simulation','forecast','model_estimate'})):
        raise ValueError('Daily ratio replay requires original same-site finite nonnegative precipitation depths in mm, not a rate, gap or renamed support')
    location = _station_location(dataset, variable, measured=measured)
    period = np.timedelta64(12,'h')
    labels = _regular_times(dataset, field, period)
    _, bounds, position = _intervals(dataset,labels,period,required=True)
    edges=bounds.values
    if (len(labels)%2 or len(labels)<2 or position not in (0,1)
            or edges[0,0] != edges[0,0].astype('datetime64[D]')):
        raise ValueError('Daily ratio replay requires complete pairs of 12h native intervals aligned to UTC midnight')
    return location,edges,position


def _verify(original, outcome, variable, proof):
    from .prior_graph_replay import _bounds

    site, half_days, anchor = proof
    target=np.column_stack([half_days[::2,0],half_days[1::2,1]])
    field=outcome[variable]
    if (field.dims!=('time',) or outcome.attrs.get('source_id')!=site['source_id']
            or outcome.attrs.get('time_resampling_action')!='overlap_weighted'
            or not np.array_equal(target,_bounds(outcome,variable))
            or not np.array_equal(outcome.time.values,target[:,anchor])
            or not np.allclose(field.values,original[variable].values.reshape(-1,2).sum(1),
                               rtol=0,atol=1e-9)):
        raise ValueError('Daily ratio requires actual same A summation of both original half-day precipitation depths')
    # The one surveyed geometry is retained from trusted, collocated source
    # metadata; the scientific product is still forecast, not a measurement.
    for axis in ('lat','lon'):
        if axis in outcome and (outcome[axis].size!=1 or outcome[axis].item()!=site[axis]):
            raise ValueError('Semantic output would move the verified station')
    out=outcome.assign_coords(lat=original.lat,lon=original.lon)
    out[variable].attrs=dict(out[variable].attrs,
        physical_definition="Precipitation depth over one complete UTC calendar day at the verified station",
        cell_methods="time: sum")
    # Retain the decoder's shared units rather than emitting two independent
    # clocks in a legitimate new boundary representation.
    for key in ('units','calendar'):
        if key in original.time.encoding:
            out.time.encoding[key]=out.time_bounds.encoding[key]=original.time.encoding[key]
    return out


def bind(context, executor, prefix, raw, historical, reference, application, cutoff):
    from .autonomous_decision import Executor
    from .prior_graph_replay import _VERIFIED_STATION_GRID_SERIES_REPLAY, _confirmed_monthly_point_year
    from .station_series import _same_station

    variable=context.variable
    node=prefix['records'][prefix['sink']]
    operation=node['operation']
    monthly=prefix['algorithm']=='bias.prior_series_monthly_ratio'
    affine=prefix['algorithm']==AFFINE
    root=node['parameters']
    frequency=root.get('target_time_frequency')
    if (set(root)!={'target_time_frequency'} or not isinstance(frequency,str) or to_offset(frequency)!=Day(1)
            or context.parameters.get('fitted_state') is not None or context.parameters.get('observation_state_update')):
        raise ValueError('Station interval ratio supports only an explicit daily semantic amount and a new prior fit')
    current, model, gauge=(_original(raw,variable), _original(historical,variable),
                          _original(reference,variable,measured=True))
    _same_station(current[0],model[0])
    _same_station(current[0],gauge[0])
    if (any(item[2]!=current[2] for item in (model,gauge)) or not np.array_equal(model[1],gauge[1])
            or model[1][-1,1]>current[1][0,0] or len(model[1])<60):
        raise ValueError('Earlier ratio inputs need at least 30 complete native matched UTC days at the same station, strictly disjoint from the application intervals')
    application=_verify(raw,application,variable,current)

    def replay(dataset, proof):
        ctx=replace(executor.context,sources=(EcoDataBundle(dataset[[variable,'time_bounds']]),),
                    parameters={},observations=None,auxiliaries=(),validation_reference=None,
                    validation_role=None,input_quality=None,target_lat=None,target_lon=None)
        prior_executor=Executor(ctx,executor.registry,account=executor.account,phase=executor.phase,
                                defer_resource_preparation=True)
        field,trace=prior_executor.execute(prefix['records'],prefix['sink'])
        executor.calls+=prior_executor.calls
        if [event['operation'] for event in trace if event['operation']!='source']!=[operation]:
            raise ValueError('Both earlier independent inputs must execute the exact semantic resample')
        return _verify(dataset,field,variable,proof)

    transformed, observed=replay(historical,model),replay(reference,gauge)
    calendar = _confirmed_monthly_point_year(transformed, observed, application, variable) if monthly else {}
    if affine:
        from .quality_aware import fit_affine_source

        modeled = transformed[variable].values
        measured = observed[variable].values
        # An unconstrained intercept could invent rain on dry days or
        # leave negative depths. This review is only for a wet-series
        # affine fit. A dry or nonpositive day needs a separate model.
        if (np.any(modeled <= 0) or np.any(measured <= 0)
                or np.any(application[variable].values <= 0)
                or np.ptp(modeled) < .01 or np.ptp(measured) < .01):
            raise ValueError('Daily station affine replay needs positive wet days and varied actual earlier paired model and measured depths; no dry-day substitutions')
        slope, intercept = fit_affine_source(modeled, measured)
        if not np.isfinite([slope, intercept]).all() or slope <= 0 or intercept < 0:
            raise ValueError('Wet-day affine replay needs positive slope and nonnegative intercept; unconstrained negative depths are not silently clipped')
        coefficients = dict(affine_slope=xr.DataArray(slope), affine_intercept=xr.DataArray(intercept))
        report_coefficients = dict(affine_slope=slope, affine_intercept=intercept,
                                   verified_wet_day_affine=True)
        fit_method = 'affine'
        fitted_count = transformed.sizes['time']
    else:
        if monthly:
            # Use complete prior months only. An extra partial month outside a
            # complete training year must not silently alter that month's factor.
            select = np.isin(transformed.time.dt.year, calendar['complete_earlier_utc_calendar_years'])
            numerator = observed[variable].isel(time=select).groupby('time.month').sum()
            denominator = transformed[variable].isel(time=select).groupby('time.month').sum()
            fit_method = 'monthly_ratio'
            fitted_count = int(select.sum())
        else:
            numerator,denominator = map(float,(observed[variable].sum(),transformed[variable].sum()))
            fit_method = 'ratio'
            fitted_count = transformed.sizes['time']
        ratio = numerator / denominator if np.all(np.asarray(denominator)>0) else np.nan
        if not np.all(np.asarray(numerator)>0) or not np.isfinite(ratio).all():
            raise ValueError('Earlier paired precipitation needs positive finite observed and forecast totals in every fitted period')
        coefficients = {'monthly_ratio': ratio} if monthly else {'mean_ratio': xr.DataArray(ratio)}
        report_coefficients = {'monthly_ratio': ratio.values.tolist()} if monthly else {'mean_ratio': ratio}
    fingerprint=sha256(json.dumps(prefix['records'],sort_keys=True,default=str).encode()).hexdigest()
    state=xr.Dataset(coefficients,attrs=dict(
        training_end=str(transformed.time.values[-1]),calibration_source_id=current[0]['source_id'],
        retained_entity_id=current[0]['entity_id'],unit='mm',replay_fit_method=fit_method,replay_prefix_sha256=fingerprint))
    receipts=dict(context.parameters.get('resource_preparation',{}),prior_graph_replay=dict(
        status='REFITTED_ON_REPLAYED_HISTORY',operations=[operation],prefix_sha256=fingerprint,
        historical_source_id=model[0]['source_id'],observed_source_id=gauge[0]['source_id'],
        verified_station_id=current[0]['entity_id'],native_interval_hours=12,product_interval_hours=24,unit='mm',
        historical_input_records=len(model[1]),training_records=fitted_count,used_application_values_for_fitting=False,
        replayed_both_independent_inputs=True,original_application_start=str(cutoff),**calendar,**report_coefficients))
    return replace(context,sources=(EcoDataBundle(application,context.sources[0].history),),parameters=dict(
        context.parameters,fitted_state=state,resource_preparation=receipts,
        _verified_station_grid_series_replay=_VERIFIED_STATION_GRID_SERIES_REPLAY))
