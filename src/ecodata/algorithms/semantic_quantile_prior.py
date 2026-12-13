"""Exact six-hour UTC temperature support for reviewed semantic→xsdba routes."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Hour

from ecodata.core.schemas import EcoDataBundle

SCOPES = {
    'temporal.semantic_resample': frozenset({'bias.xsdba_qdm','bias.xsdba_dqm','bias.xsdba_eqm','bias.xsdba_scaling'}),
    'temporal.semantic': frozenset({'bias.xsdba_qdm','bias.xsdba_scaling','bias.xsdba_dqm','bias.xsdba_eqm'}),
}
VERIFIED_KEY = '_verified_semantic_six_hour_quantile'
VERIFIED = object()
SCOPE_PARAMETER = 'target_time_frequency'


def require_aggregate_replay(context, method):
    if context.parameters.get(VERIFIED_KEY) is VERIFIED:
        return
    from ecodata.temporal.semantic import SemanticTimeResampler

    parent = context.sources[0]
    if (any(method in consumers for consumers in SCOPES.values())
            and parent.dataset.attrs.get('time_resampling_action') == 'overlap_weighted'
            and any(event.method == SemanticTimeResampler.name for event in parent.history)):
        raise ValueError('Semantic interval bias adjustment requires actual same-prefix aggregate replay for separate earlier simulation and independent measured samples; raw or pre-bound arrays are not interval evidence')


def _native_hours(dataset, variable, *, independent=False):
    from .prior_graph_replay import _bounds, _meta
    from .raster_reconstruction_task import _utc_declared

    field = dataset[variable]
    bounds = _bounds(dataset, variable)
    if (field.dims != ('time', 'lat', 'lon') or field.size > 2_000_000
            or field.attrs.get('physical_variable') != 'air_temperature'
            or _meta(dataset, variable, 'units') != 'K'
            or _meta(dataset, variable, 'temporal_semantics') not in {'interval_mean', 'mean'}
            or _meta(dataset, variable, 'data_kind') != 'continuous'
            or _meta(dataset, variable, 'spatial_semantics') not in (
                {'point', 'grid_estimate'} if independent else {'grid_estimate'})
            or not _utc_declared(dataset, field)
            or (field.time.attrs.get('bounds') or field.time.encoding.get('bounds')) != 'time_bounds'
            or bounds is None or not len(bounds) or len(bounds) % 6
            or not np.isfinite(field).all()
            or dataset.attrs.get('processing_stage') == 'time_resampled'
            or field.attrs.get('distribution_transform') or field.attrs.get('recovery_mask')):
        raise ValueError('Semantic quantile replay needs complete native UTC hourly finite kelvin grid-centre temperature means with real CF bounds')
    starts, stops = bounds.astype('datetime64[ns]').T
    stamps = field.time.values.astype('datetime64[ns]')
    hour_ns = int(np.timedelta64(1, 'h').astype('timedelta64[ns]').astype('int64'))
    if (not np.all(stops - starts == np.timedelta64(1, 'h'))
            or not np.array_equal(stops[:-1], starts[1:])
            or starts[0].astype('int64') % (6 * hour_ns)
            or not (np.array_equal(stamps, starts) or np.array_equal(stamps, stops))):
        raise ValueError('Semantic quantile replay requires full aligned 6-hour UTC bins of equal contiguous native hours, not partial, shifted, or gapped intervals')
    return bounds


def _actual_aggregates(source, output, variable, bounds):
    from .prior_graph_replay import _bounds, _same_support

    _same_support(source, output, variable)
    edges = _bounds(output, variable)
    expected = np.column_stack([bounds[::6, 0], bounds[5::6, 1]])
    original = source[variable]
    field = output[variable]
    native_anchor = 0 if np.array_equal(original.time.values, bounds[:, 0]) else 1
    if (edges is None or not np.array_equal(edges, expected)
            or not np.array_equal(field.time.values, expected[:, native_anchor])
            or output.attrs.get('source_id') != source.attrs.get('source_id')
            or output.attrs.get('time_resampling_action') != 'overlap_weighted'
            or not np.allclose(field.values, original.values.reshape((-1, 6, *original.shape[1:])).mean(axis=1),
                               rtol=1e-11, atol=1e-9)):
        raise ValueError('Real semantic output must be the matched six-hour overlap mean of all original UTC hourly values')
    return edges


def bind(context, executor, prefix, raw, historical, reference, application, cutoff):
    from .autonomous_decision import Executor
    from .prior_graph_replay import _same_support

    params, variable = context.parameters, context.variable
    stage = prefix['records'][prefix['sink']]
    frequency = stage['parameters'].get(SCOPE_PARAMETER)
    if (not isinstance(frequency, str) or to_offset(frequency) != Hour(6)
            or set(stage['parameters']) != {SCOPE_PARAMETER}
            or params.get('adjustment_kind', '+') != '+'
            or params.get('observation_state_update') or params.get('fitted_state') is not None):
        raise ValueError('Semantic quantile replay is verified only for an explicitly declared 6h mean then additive adjustment; no pre-fitted coefficients or extra parameters')
    raw_edges = _native_hours(raw, variable)
    model_edges = _native_hours(historical, variable)
    observed_edges = _native_hours(reference, variable, independent=True)
    # Every measured point is at the same real represented mesh center.
    # Neither point measurements nor grid-centre estimates are labelled area data.
    independent_points = reference[variable].attrs.get('spatial_semantics') == 'point'
    _same_support(historical, reference, variable, confirmed_station_point_pair=independent_points)
    _same_support(raw, historical, variable)
    if (not np.array_equal(model_edges, observed_edges)
            or not np.array_equal(historical.time.values, reference.time.values)
            or model_edges[-1, 1] > raw_edges[0, 0]
            or application.attrs.get('source_id') != raw.attrs['source_id']
            or any(dataset.attrs.get('source_role') not in {'simulation','forecast','model_estimate'}
                   for dataset in (raw, historical))):
        raise ValueError('Earlier matched hourly model and independent measurements need identical actual clocks and bounds strictly before the application intervals')
    app_edges = _actual_aggregates(raw, application, variable, raw_edges)
    if len(app_edges) < 2:
        raise ValueError('At least two complete application intervals are required for six-hour semantic quantile adjustment')

    def replay(prior):
        # Keep only the original reviewed data and CF bounds. In particular
        # neither the application dates/values nor the other fit role and no
        # locked scores can enter either independent aggregation.
        replay_context = replace(executor.context, sources=(EcoDataBundle(prior[[variable, 'time_bounds']]),),
            parameters={}, observations=None, auxiliaries=(), validation_reference=None, validation_role=None,
            input_quality=None, target_lat=None, target_lon=None)
        runner = Executor(replay_context, executor.registry, account=executor.account, phase=executor.phase,
                          defer_resource_preparation=True)
        field, trace = runner.execute(prefix['records'], prefix['sink'])
        executor.calls += runner.calls
        if [event['operation'] for event in trace if event['operation'] != 'source'] != [stage['operation']]:
            raise ValueError('The exact resolved semantic node must execute independently on each earlier source')
        return field

    model, observed = replay(historical), replay(reference)
    model_out, observed_out = (_actual_aggregates(src, res, variable, model_edges)
                               for src, res in ((historical, model), (reference, observed)))
    minimum = 20 if prefix['algorithm'] == 'bias.xsdba_scaling' else max(20, 2 * int(params.get('nquantiles', 20)))
    if (not np.array_equal(model_out, observed_out) or not model.time.equals(observed.time)
            or model_out[-1, 1] > app_edges[0, 0]
            or len(model.time) < minimum):
        raise ValueError('Insufficient or unmatched strictly earlier genuine six-hour training intervals for the requested adjustment')
    receipts = dict(params.get('resource_preparation', {}), prior_graph_replay=dict(
        status='REFITTED_ON_REPLAYED_HISTORY', operations=[stage['operation']], replayed_both_independent_inputs=True,
        historical_source_id=historical.attrs['source_id'], observed_source_id=reference.attrs['source_id'],
        prefix_sha256=sha256(json.dumps(prefix['records'], sort_keys=True, default=str).encode()).hexdigest(),
        source_interval_hours=1, fitted_interval_hours=6, reducer='complete_overlap_weighted_mean',
        historical_input_records=historical.sizes['time'], training_records=model.sizes['time'],
        training_start=str(model_out[0,0]),training_end=str(model_out[-1,1]),
        original_application_start=str(cutoff), used_application_values_for_fitting=False,
        spatial_support='grid_estimate', independent_reference_support=reference[variable].attrs.get('spatial_semantics'),
        all_measurement_positions_match_model_centres=independent_points))
    return replace(context, parameters=dict(params, **{VERIFIED_KEY: VERIFIED},
        training_reference=observed[variable].assign_attrs(split='train'),
        historical_simulation=model[variable].assign_attrs(split='train'),
        calibration_source_id=raw.attrs['source_id'], resource_preparation=receipts))
