"""Fit a calibration against retained history after replaying its actual upstream graph."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS

from .resource_preparation import _clock, _entity, _metadata
from . import grid_gap_quantile_prior as grid_gap_qdm
from . import spike_ratio_replay as spike_ratio
from . import timed_points_grid_prior as timed_point_grid
from . import monthly_xclim_station_affine
from . import station_interval_ratio_replay as station_interval_ratio
from . import spatial_quantile_prior
from . import fallback_quantile_prior
from . import native_preprocessed_ratio
from . import inverse_variance_extreme_prior
from . import fixed_rain_extreme_prior
from . import primary_dynamic_prior
from .semantic_quantile_prior import SCOPES as SEMANTIC_QUANTILE_SCOPES
from .station_spatial_prior_support import MEAN as STATION_SAMPLE_MEAN, MEDIAN as STATION_SAMPLE_MEDIAN, WARP as STATION_PROJECTED_WARP
from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import EcoDataError


BIAS_ALGORITHM = 'bias.xsdba_scaling'
STATION_AFFINE = 'bias.prior_series_affine'
STATION_RATIO = 'bias.prior_series_ratio'
STATION_MONTHLY_RATIO = 'bias.prior_series_monthly_ratio'
STATION_AFFINE_GRID_STEPS = frozenset({'spatial.regrid.bilinear', 'spatial.bilinear', 'spatial.regrid.nearest', 'spatial.nearest'})
STATION_SERIES_BRIDGE = 'bridge.station_series'
_VERIFIED_STATION_GRID_SERIES_REPLAY = object()
SERIES_BIAS_ALGORITHMS = frozenset({
    'bias.prior_series_affine', 'bias.prior_series_ratio', 'bias.prior_series_monthly_ratio',
})
CALENDAR_REPLAY_ALGORITHMS = frozenset({'bias.xsdba_dqm', 'bias.xsdba_eqm'})
UNIT_REPLAY_ALGORITHMS = CALENDAR_REPLAY_ALGORITHMS | {'bias.xsdba_qdm'}
BILINEAR_QUANTILE_REPLAY_METHODS = frozenset({'bias.xsdba_dqm', 'bias.xsdba_qdm'})
BILINEAR_QUANTILE_REPLAY_STEPS = frozenset({'spatial.bilinear', 'spatial.regrid.bilinear'})
CUBIC_SCALING_REPLAY_STEP = 'spatial.xarray_cubic'
EXTREME_DAILY = 'bias.xsdba_extreme'
BIAS_ALGORITHMS = SERIES_BIAS_ALGORITHMS | {BIAS_ALGORITHM, EXTREME_DAILY} | UNIT_REPLAY_ALGORITHMS
OPT_IN = 'replay_training_prefix'
DOUBLE_CORRECTION = ("This graph would apply a second bias correction to a calibrated product; "
                     "compare the two alternatives on the same independent locked acceptance samples instead")
ROLES = ('training_reference', 'historical_simulation')
SELECTION_POLICY = 'same_confirmed_utc_calendar_subset'
MIN_SELECTED_STATION_AFFINE_DAYS = 30
NONNEGATIVE_SERIES_PROJECTION = 'constraint.series_nonnegative'
NONNEGATIVE_STATION_SERIES_BIAS = frozenset({
    'bias.prior_series_ratio', 'bias.prior_series_affine', 'bias.prior_series_monthly_ratio',
})
# An in-process receipt from the just-validated exact prior, never parsed from public
# node parameters, uploaded state metadata, or persisted dataset attributes.
_VERIFIED_NONNEGATIVE_AFFINE_REPLAY = object()
_VERIFIED_NONNEGATIVE_MONTHLY_REPLAY = object()
_PROJECTED_DQM = 'bias.xsdba_dqm'
# Scoped precipitation fitting: Scaling changes only the mean, not quantiles.
PROJECTED_QUANTILE_METHODS = frozenset({_PROJECTED_DQM,'bias.xsdba_eqm','bias.xsdba_qdm',BIAS_ALGORITHM})
DAILY_LINEAR_QUANTILE_PREFIX = 'reconstruction.daily_linear'
_VERIFIED_DAILY_LINEAR_DQM = object()
_VERIFIED_DAILY_LINEAR_DQM_KEY = '_verified_daily_linear_dqm'
_DAILY_LINEAR_EQM = 'bias.xsdba_eqm'
_VERIFIED_DAILY_LINEAR_EQM = object()
_VERIFIED_DAILY_LINEAR_EQM_KEY = '_verified_daily_linear_eqm'
_DAILY_QDM = 'bias.xsdba_qdm'
DAILY_LINEAR_QUANTILE_RECEIPTS = {
    _DAILY_QDM: ('_verified_daily_linear_qdm', object(), 'daily_linear_qdm'),
    _PROJECTED_DQM: (_VERIFIED_DAILY_LINEAR_DQM_KEY, _VERIFIED_DAILY_LINEAR_DQM, 'daily_linear_dqm'),
    _DAILY_LINEAR_EQM: (_VERIFIED_DAILY_LINEAR_EQM_KEY, _VERIFIED_DAILY_LINEAR_EQM, 'daily_linear_eqm'),
}
DAILY_FFILL_QUANTILE_PREFIX = 'reconstruction.daily_ffill'
DAILY_FFILL_QUANTILE_RECEIPTS = {
    'bias.xsdba_' + name: ('_verified_daily_ffill_' + name, object(), 'daily_ffill_' + name)
    for name in ('eqm','dqm','qdm')
}
DAILY_NEAREST_QUANTILE_PREFIX = 'reconstruction.daily_nearest'
_VERIFIED_DAILY_NEAREST_DQM = object()
EXTREME_NATIVE_LINEAR = 'baseline.temporal_linear'
EXTREME_NATIVE_FFILL = 'baseline.temporal_ffill'
_NATIVE_FFILL_SCALING = ('_verified_native_ffill_scaling',object(),'native_ffill_scaling')
EXTREME_DAILY_STEPS = frozenset({DAILY_FFILL_QUANTILE_PREFIX, DAILY_NEAREST_QUANTILE_PREFIX,
                                EXTREME_NATIVE_LINEAR, EXTREME_NATIVE_FFILL})
DAILY_QUANTILE_RECEIPTS_BY_PREFIX = {
    EXTREME_NATIVE_FFILL: {EXTREME_DAILY: ('_verified_baseline_ffill_extreme', object(), 'baseline_ffill_extreme')},
    EXTREME_NATIVE_LINEAR: {EXTREME_DAILY: ('_verified_baseline_linear_extreme', object(), 'baseline_linear_extreme')},
    DAILY_LINEAR_QUANTILE_PREFIX: DAILY_LINEAR_QUANTILE_RECEIPTS,
    DAILY_FFILL_QUANTILE_PREFIX: {**DAILY_FFILL_QUANTILE_RECEIPTS,
        EXTREME_DAILY: ('_verified_daily_ffill_extreme', object(), 'daily_ffill_extreme')},
    DAILY_NEAREST_QUANTILE_PREFIX: {
        EXTREME_DAILY: ('_verified_daily_nearest_extreme', object(), 'daily_nearest_extreme'),
        _DAILY_QDM: ('_verified_daily_nearest_qdm', object(), 'daily_nearest_qdm'),
        _DAILY_LINEAR_EQM: ('_verified_daily_nearest_eqm', object(), 'daily_nearest_eqm'),
        _PROJECTED_DQM: ('_verified_daily_nearest_dqm', _VERIFIED_DAILY_NEAREST_DQM, 'daily_nearest_dqm'),
    },
}
_VERIFIED_PROJECTED_DQM_REPLAY = object()
_VERIFIED_PROJECTED_DQM_KEY = '_verified_projected_dqm_replay'
# Only deterministic single-input, non-training operations supported by this protocol.
_ALLOWED = {'units.harmonize', 'spatial.regrid.bilinear', 'spatial.regrid.nearest',
            'spatial.bilinear', 'spatial.nearest', 'spatial.xarray_mean',
            'baseline.temporal_linear', 'baseline.temporal_nearest', 'baseline.temporal_ffill',
            'reconstruction.daily_linear', 'reconstruction.daily_nearest', 'reconstruction.daily_ffill',
            'constraint.declared_range_projection', 'spatial.regrid.conservative', 'bridge.select_time',
            *SEMANTIC_QUANTILE_SCOPES, *spatial_quantile_prior.SCOPES,
            *grid_gap_qdm.REVIEWED_RECIPES, timed_point_grid.OPERATION,
            NONNEGATIVE_SERIES_PROJECTION, CUBIC_SCALING_REPLAY_STEP, STATION_SERIES_BRIDGE, STATION_PROJECTED_WARP,
            monthly_xclim_station_affine.A}
_MEASURED = {'measured', 'observation', 'observations', 'station_observations'}
_RESERVED = {'test', 'final_test', 'holdout', 'heldout', 'formal', 'validation', 'independent_validation',
             'reference', 'truth', 'validation_reference'}
_MAX_SAMPLES = 2_000_000


def station_series_grid_replay_steps(consumer):
    if consumer == STATION_AFFINE:
        return STATION_AFFINE_GRID_STEPS | {CUBIC_SCALING_REPLAY_STEP, STATION_PROJECTED_WARP}
    if consumer == STATION_RATIO:
        return frozenset({'spatial.nearest','spatial.regrid.nearest','spatial.regrid.bilinear',CUBIC_SCALING_REPLAY_STEP,STATION_PROJECTED_WARP})
    if consumer == STATION_MONTHLY_RATIO:
        return frozenset({'spatial.nearest','spatial.regrid.nearest','spatial.bilinear','spatial.regrid.bilinear',STATION_SAMPLE_MEAN,STATION_SAMPLE_MEDIAN,CUBIC_SCALING_REPLAY_STEP})
    return frozenset()


def bounded_nearest_eqm_graph(graph):
    if len(graph["nodes"])!=2:
        return False
    a,b=graph["nodes"]
    return (a["algorithm"]==DAILY_NEAREST_QUANTILE_PREFIX and a["parameters"]=={"max_gap_days":1}
            and len(a["parents"])==1 and a["parents"][0].startswith("source:")
            and b["algorithm"]==_DAILY_LINEAR_EQM and b["parents"]==[a["id"]] and b["id"]==graph["output"]
            and b["parameters"].get(OPT_IN) is not False)


def enabled_graph(graph):
    from . import native_extreme_bilinear,native_metpy_daily,native_range_eqm,native_monthly_minimum

    from . import native_grid_station_prior

    if (native_grid_station_prior.public(graph) or bounded_nearest_eqm_graph(graph)
            or native_extreme_bilinear.public(graph) or native_monthly_minimum.public(graph)):
        return True
    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if ((a["algorithm"],b["algorithm"]) in native_metpy_daily.PAIRS and b["algorithm"] in native_metpy_daily.FIT_METHODS
                and b["parents"]==[a["id"]] and len(a["parents"])==1 and not a["parameters"]):
            return True
    return any((node['algorithm'] in BIAS_ALGORITHMS and node.get('parameters', {}).get(OPT_IN) is True)
               or spike_ratio.public_prefix(graph,node) or native_preprocessed_ratio.public(graph,node)
               or native_range_eqm.public(graph,node)
               for node in graph['nodes'])


def selected_station_affine_graph(graph):
    """One direct selector on original daily rainfall, not arbitrary clock replay."""
    if len(graph['nodes']) != 2:
        return False
    a,b=graph['nodes']
    return (a['algorithm']=='bridge.select_time' and b['algorithm']==STATION_AFFINE
            and b['parents']==[a['id']] and graph['output']==b['id'])


def _field(dataset, variable):
    if not isinstance(dataset, xr.Dataset) or variable not in dataset:
        raise ValueError('Each calibration resource must contain the requested physical field')
    field = dataset[variable]
    if field.dtype.kind not in 'fiu':
        raise ValueError('Calibration requires a numeric physical variable')
    _clock(field)
    return field


def _meta(dataset, variable, key):
    return _metadata(dataset, dataset[variable], key)


def _same_metadata(left, right, variable, keys):
    for key in keys:
        value = _meta(left, variable, key)
        if value in (None, '', 'UNKNOWN') or value != _meta(right, variable, key):
            raise ValueError(f'Calibration requires explicitly matching {key}')


def _same_support(left, right, variable, *, confirmed_station_point_pair=False):
    a, b = _field(left, variable), _field(right, variable)
    keys = ('units', 'physical_variable', 'temporal_semantics', 'time_basis')
    if not confirmed_station_point_pair:
        keys += ('spatial_semantics',)
    _same_metadata(left, right, variable, keys)
    for key in ('physical_definition', 'data_kind'):
        va, vb = _meta(left, variable, key), _meta(right, variable, key)
        if (va is not None or vb is not None) and va != vb:
            raise ValueError(f'Calibration source and reference differ in {key}')
    if tuple(d for d in a.dims if d != 'time') != tuple(d for d in b.dims if d != 'time'):
        raise ValueError('Calibration spatial support dimensions differ')
    coords = lambda f: {key: c for key, c in f.coords.items() if 'time' not in c.dims}
    ca, cb = coords(a), coords(b)
    if ca.keys() != cb.keys() or any(not ca[name].equals(cb[name]) for name in ca):
        raise ValueError('Calibration spatial support coordinates differ')
    if any(d != 'time' and d not in a.coords for d in a.dims):
        raise ValueError('Calibration requires explicit non-temporal coordinate axes')
    crs_a, crs_b = left.attrs.get('crs'), right.attrs.get('crs')
    located = bool(set(a.dims) & {'lat', 'lon', 'latitude', 'longitude', 'x', 'y'}) or bool(
        set(a.coords) & {'lat', 'lon', 'latitude', 'longitude', 'x', 'y'})
    if (located and not (crs_a and crs_b)) or bool(crs_a) != bool(crs_b) or (
            crs_a and not CRS.from_user_input(crs_a).equals(CRS.from_user_input(crs_b))):
        raise ValueError('Calibration requires matching declared spatial CRS')
    if (_entity(left) or _entity(right)) and _entity(left) != _entity(right):
        raise ValueError('Calibration station/entity identities differ')


def _bounds(dataset, variable):
    clock = _clock(dataset[variable])
    if 'time_bounds' not in dataset:
        return None
    field = dataset.time_bounds
    if field.ndim != 2 or field.dims[0] != 'time' or field.shape != (len(clock), 2) or field.dtype.kind != 'M':
        raise ValueError('Calibration time bounds must have two dated endpoints per sample')
    values = np.asarray(field.values)
    if np.isnat(values).any() or (values[:, 0] >= values[:, 1]).any():
        raise ValueError('Calibration time bounds must be complete increasing intervals')
    if (values[:-1, 1] > values[1:, 0]).any():
        raise ValueError('Calibration time bounds overlap within a period')
    if ((clock.values < values[:, 0]) | (clock.values > values[:, 1])).any():
        raise ValueError('Calibration labels fall outside their own intervals')
    return values


def _window(dataset, variable, cutoff):
    field = _field(dataset, variable)
    clock = _clock(field)
    if cutoff is None or pd.isna(cutoff):
        raise ValueError('Original application period must be known before historical resources can be paired')
    if not clock[-1] < cutoff:
        raise ValueError('Calibration resources must end before the original application period')
    bounds = _bounds(dataset, variable)
    if bounds is not None and pd.Timestamp(bounds[-1, 1]) > cutoff:
        raise ValueError('Calibration interval overlaps the original application period')
    if dataset.attrs.get('training_end') is not None:
        declared = pd.Timestamp(dataset.attrs['training_end'])
        if pd.isna(declared) or not clock[-1] <= declared < cutoff:
            raise ValueError('Declared training end conflicts with the retained historical clock')
    return clock


def _training_only(dataset, variable, role):
    field = _field(dataset, variable)
    definitions = [dataset.attrs, field.attrs]
    labels = {str(attrs['split']).strip().casefold() for attrs in definitions if attrs.get('split') is not None}
    if labels != {'train'}:
        raise ValueError('Calibration resources must be explicitly and exclusively split=train')
    if any(str(attrs.get(key, '')).strip().casefold() in _RESERVED for attrs in definitions
           for key in ('role', 'source_role', 'ecodata_resource_role', 'ecodata_resource_provenance')):
        raise ValueError('An independent validation or test field cannot be used for calibration')
    if any(str(attrs.get('protected', '')).strip().casefold() in {'true', '1'} for attrs in definitions):
        raise ValueError('Protected reference fields cannot be used for calibration')
    if 'split' in dataset and not np.all(np.char.lower(np.char.strip(np.asarray(dataset.split.values).astype(str))) == 'train'):
        raise ValueError('Calibration resource contains rows not declared as training')
    if field.size > _MAX_SAMPLES:
        raise ValueError('Explicitly scope earlier calibration resources before replaying a larger field')
    declared_role = dataset.attrs.get('ecodata_resource_role')
    if declared_role not in (None, role):
        raise ValueError('Historical resource declares a different role')
    if not dataset.attrs.get('source_id'):
        raise ValueError('Each retained calibration resource needs a declared source_id')
    if role == 'training_reference':
        provenance = str(dataset.attrs.get('ecodata_resource_provenance') or dataset.attrs.get('source_role') or '').casefold()
        if provenance not in _MEASURED:
            raise ValueError('The earlier training reference must be independent measured data')
        marker = field.attrs.get('recovery_mask')
        masks = {marker, variable + '__recovered', 'grid_gap_recovered'} - {None, ''}
        if any(name in dataset and bool(dataset[name].any()) for name in masks):
            raise ValueError('Recovered values cannot serve as independent calibration observations')


def validate_replay_binding(role, dataset, original, variable, cutoff):
    """Early input check; observed shape may only be checked against the *actual* A output."""
    if role not in ROLES:
        raise ValueError('Unexpected history replay resource role')
    _training_only(dataset, variable, role)
    _window(dataset, variable, cutoff)
    raw_id = original.attrs.get('source_id')
    if not raw_id or dataset.attrs.get('ecodata_resource_for') not in (None, raw_id):
        raise ValueError('Calibration resource does not identify the original application source')
    if dataset.attrs.get('ecodata_resource_variable') not in (None, variable):
        raise ValueError('Calibration resource does not identify the requested variable')
    if role == 'historical_simulation':
        if dataset.attrs['source_id'] != raw_id:
            raise ValueError('Earlier simulation must have the original application source_id')
        if (any(dataset.attrs.get(key) for key in ('calibration_signature', 'bias_adjustment_applied', 'fusion_method'))
                or _meta(dataset, variable, 'distribution_transform') != _meta(original, variable, 'distribution_transform')):
            raise ValueError('Earlier simulation must begin with the same uncalibrated distribution as the original application')
        _same_support(dataset, original, variable)
    elif dataset.attrs['source_id'] == raw_id:
        raise ValueError('Measured training reference must have an independent source_id')


def is_bias_correction(identifier):
    return (identifier.startswith(('bias.xsdba_', 'bias.prior_series_', 'fusion.station_grid_'))
            or identifier in {'bias.station_affine', 'bias.dynamic_regime'})


def guard_no_double_correction(records, key):
    if not is_bias_correction(records[key]['operation']):
        return
    pending = list(records[key]['parents'])
    visited = set()
    while pending:
        parent = pending.pop()
        if parent in visited:
            continue
        visited.add(parent)
        row = records[parent]
        if is_bias_correction(row['operation']):
            raise ValueError(DOUBLE_CORRECTION)
        pending.extend(row['parents'])


def compile_prefix(records, key, *, paired_station=False):
    """Keep just B's actual unary application ancestry, as resolved on this attempt."""
    row = records[key]
    from . import native_metpy_daily
    if (station_prior := native_metpy_daily.prior_recipe(records,row)) is not None:
        return {'actual_daily_station_prior':station_prior}
    if row['operation'] == primary_dynamic_prior.B:
        matched = primary_dynamic_prior.compile_exact(records,key)
        return {'actual_primary_dynamic':matched} if matched is not None else None
    if row['operation'] not in BIAS_ALGORITHMS:
        return None
    from . import native_grid_station_prior,primary_area_eqm_prior

    if (primary_eqm:=primary_area_eqm_prior.find(records,key)) is not None:
        return {'verified_primary_area_eqm':primary_eqm}
    if (station_grid:=native_grid_station_prior.compile_exact(records,key)) is not None:
        return {native_grid_station_prior.ROUTE:station_grid}
    if (fallback := fallback_quantile_prior.compile_exact(records,key)) is not None:
        return {'actual_paired_fallback':fallback}
    if (weighting := inverse_variance_extreme_prior.compile_exact(records,key)) is not None:
        return {'actual_weighted_extreme':weighting}
    if (rain_total := fixed_rain_extreme_prior.compile_exact(records,key)) is not None:
        return {'actual_fixed_rain_extreme':rain_total}
    from . import selected_native_extreme_prior

    if (dates := selected_native_extreme_prior.compile_exact(records,key)) is not None:
        return {'actual_selected_native_extreme':dates}
    from .fallback_ratio_replay import recipe as model_fallback_ratio

    if (fallback := model_fallback_ratio(records,key)) is not None:
        return fallback
    from . import native_selected_ratio,two_original_station_affine

    if (dual := two_original_station_affine.compile_exact(records,row)) is not None:
        return {'actual_two_original_station_affine':dual}
    if (selected := native_selected_ratio.compile_exact(records,row)) is not None:
        return {'actual_native_selected_ratio':selected}
    actual_xclim_affine=(row["operation"]==STATION_AFFINE and len(row["parents"])==1
                         and records[row["parents"][0]]["operation"]==monthly_xclim_station_affine.A)
    if actual_xclim_affine and row["parameters"].get(OPT_IN) is False:
        raise ValueError("Monthly station affine may not skip its same earlier xclim replay")
    affine_clock = False
    if row['operation']==STATION_AFFINE and len(row['parents'])==1:
        a=records[row['parents'][0]]
        if a['operation']=='bridge.select_time':
            if (len(a['parents'])!=1 or records[a['parents'][0]]['operation']!='source'
                    or set(a['parameters'])!={'timestamps'} or row['parameters'].get(OPT_IN) is False):
                raise ValueError('Selected station affine requires same-prefix replay of one exact original UTC selector')
            affine_clock=True
    from . import native_range_eqm

    range_eqm=native_range_eqm.checked(records,row)
    if range_eqm and row['parameters'].get(OPT_IN) is False:
        raise ValueError('Declared physical range EQM cannot skip its actual earlier same-range replay')
    checked_native_ratio = native_preprocessed_ratio.internal(records,row)
    if checked_native_ratio and row['parameters'].get(OPT_IN) is False:
        raise ValueError('Native preprocessed station ratio cannot skip its required same-prefix earlier replay')
    checked_spike_ratio = spike_ratio.internal_prefix(records,key)
    if checked_spike_ratio and row['parameters'].get(OPT_IN) is False:
        raise ValueError('MAD station ratio cannot skip its required same-prefix earlier replay')
    if (paired_station and row['operation'] in {STATION_MONTHLY_RATIO, STATION_AFFINE, BIAS_ALGORITHM,
                                               _DAILY_LINEAR_EQM, _DAILY_QDM}
            and len(row['parents']) == 1 and (mad := records[row['parents'][0]])['operation'] == spike_ratio.A
            and len(mad['parents']) == 1 and (root := records[mad['parents'][0]])['operation'] == 'source'
            and root['parameters'].get('source') == 'source0'):
        if row['parameters'].get(OPT_IN) is False:
            raise ValueError('Paired station calibration cannot skip actual earlier MAD replay')
        return dict(records={row['parents'][0]: mad, mad['parents'][0]: root},
                    root_index=0, sink=row['parents'][0], algorithm=row['operation'], paired_station_mad=True)
    if not checked_spike_ratio and spike_ratio.has_ancestor(records, row['parents'], operation_key="operation"):
        raise ValueError('History replay needs a supported deterministic single-source upstream chain; '
                         'MAD ratio needs the actual reviewed same-prefix earlier replacement and independent measured rain')
    native_nearest_eqm=(row["operation"]==_DAILY_LINEAR_EQM and len(row["parents"])==1
        and (near_stage:=records[row["parents"][0]])["operation"]==DAILY_NEAREST_QUANTILE_PREFIX
        and near_stage["parameters"]=={"max_gap_days":1} and len(near_stage["parents"])==1
        and records[near_stage["parents"][0]]["operation"]=="source")
    if native_nearest_eqm and row["parameters"].get(OPT_IN) is False:
        raise ValueError("Bounded daily nearest EQM cannot skip actual earlier same-prefix replay")
    native_ffill_extreme = (row['operation']==EXTREME_DAILY and len(row['parents'])==1
                           and records[row['parents'][0]]['operation']==EXTREME_NATIVE_FFILL)
    if native_ffill_extreme and row['parameters'].get(OPT_IN) is False:
        raise ValueError('Native baseline forward fill before Extreme needs actual earlier same-prefix replay')
    if not (row['parameters'].get(OPT_IN) is True or checked_spike_ratio or affine_clock or checked_native_ratio or range_eqm or native_ffill_extreme or actual_xclim_affine or native_nearest_eqm):
        ancestors = [records[parent]["operation"] for parent in row["parents"]]
        if row['operation'] in PROJECTED_QUANTILE_METHODS and NONNEGATIVE_SERIES_PROJECTION in ancestors:
            raise ValueError('This projected precipitation fit requires actual same-operator earlier replay, not a stale or preclipped array')
        if any(row["operation"] in spatial_quantile_prior.SCOPES.get(op,())
               and (op,row["operation"]) != (spatial_quantile_prior.AREA,_DAILY_LINEAR_EQM) for op in ancestors):
            # A legacy regrid's underlying TransformRecord may not use the
            # graph alias. Trust the actual graph dependency, not a detached
            # field or direct compatibility check on opaque arrays.
            raise ValueError("This spatial quantile fit requires actual same-operator earlier replay, not a stale or pre-binned array")
        return None
    if len(row['parents']) != 1:
        raise ValueError('Historical replay requires a bias node with one application parent')
    from .point_scaling_replay import compile_point_prefix

    if (point_prefix := compile_point_prefix(records, key)) is not None:
        return point_prefix
    parent, prefix = row['parents'][0], {}
    key = parent
    while records[key]['operation'] != 'source':
        current = records[key]
        operation = current['operation']
        same_mad = checked_spike_ratio and not prefix and operation == spike_ratio.A
        if ((operation not in _ALLOWED and not same_mad)
                or len(current['parents']) != 1 or len(prefix) >= 6):
            raise ValueError('History replay needs a supported deterministic single-source upstream chain')
        prefix[key] = current
        key, = current['parents']
    if not prefix:
        raise ValueError('Historical prefix replay requires at least one upstream processing step')
    operations = [step['operation'] for step in prefix.values()]
    if monthly_xclim_station_affine.A in operations and not (
            actual_xclim_affine and operations==[monthly_xclim_station_affine.A]
            and monthly_xclim_station_affine.recipe(prefix[parent]["parameters"])):
        raise ValueError("Only complete monthly total xclim with the original daily model and independent earlier measured history supports this station affine")
    station_series = STATION_SERIES_BRIDGE in operations
    if station_series and not (
            len(operations) == 2 and operations[0] == STATION_SERIES_BRIDGE
            and operations[1] in station_series_grid_replay_steps(row['operation'])
            and prefix[parent]['parameters'] == {'series_kind': 'daily_precipitation'}):
        raise ValueError('Station historical replay is restricted to one reviewed grid step, one daily precipitation bridge, and its approved affine or ratio correction')
    if STATION_PROJECTED_WARP in operations:
        op = next(stage for stage in prefix.values() if stage['operation'] == STATION_PROJECTED_WARP)
        station_warp = (row['operation'] in {STATION_AFFINE,STATION_RATIO}
                        and operations == [STATION_SERIES_BRIDGE,STATION_PROJECTED_WARP])
        grid_warp = row['operation'] in spatial_quantile_prior.SCOPES[STATION_PROJECTED_WARP] and operations == [STATION_PROJECTED_WARP]
        if (not (station_warp or grid_warp) or op['parameters'] != {'target_crs':'EPSG:4326','resampling':'nearest'}):
            raise ValueError('Calibration history replay requires one explicit projected-to-EPSG:4326 nearest warp')
    if CUBIC_SCALING_REPLAY_STEP in operations and not (
            (row['operation'] in {BIAS_ALGORITHM,'bias.xsdba_qdm','bias.xsdba_eqm'} and operations == [CUBIC_SCALING_REPLAY_STEP]
             and not prefix[parent]['parameters'])
            or (row['operation'] == STATION_AFFINE and operations == [STATION_SERIES_BRIDGE, CUBIC_SCALING_REPLAY_STEP])
           or (row['operation'] in {STATION_RATIO, STATION_MONTHLY_RATIO} and operations == [STATION_SERIES_BRIDGE, CUBIC_SCALING_REPLAY_STEP]
               and not next(stage['parameters'] for stage in prefix.values()
                            if stage['operation']==CUBIC_SCALING_REPLAY_STEP))):
        raise ValueError('Cubic historical replay is verified only for one ordinary finite xarray cubic stage before Scaling or QDM, or one cubic then the verified daily station affine bridge; the exact daily station-series bridge also permits fixed ratio, and EQM requires the same independently measured centers')
    supports_projected_quantile = row['operation'] in PROJECTED_QUANTILE_METHODS and operations == [NONNEGATIVE_SERIES_PROJECTION]
    if NONNEGATIVE_SERIES_PROJECTION in operations and not supports_projected_quantile and (
            row['operation'] not in NONNEGATIVE_STATION_SERIES_BIAS
            or operations != [NONNEGATIVE_SERIES_PROJECTION]):
        raise ValueError('Historical replay of clipping is verified only as a single station ratio, monthly ratio or affine prefix, or the exact DQM precipitation projection and its reviewed EQM/QDM/Scaling siblings')
    semantic = (len(operations) == 1 and row['operation'] in SEMANTIC_QUANTILE_SCOPES.get(operations[0], ()))
    station_aggregate = (len(operations) == 1 and
                         row['operation'] in station_interval_ratio.SCOPES.get(operations[0], ()))
    if set(operations) & SEMANTIC_QUANTILE_SCOPES.keys() and not (semantic or station_aggregate):
        raise ValueError('Semantic aggregated prior replay is restricted to the reviewed single-stage interval quantile routes')
    gap_qdm = (len(operations) == 1 and row['operation'] in grid_gap_qdm.REVIEWED_RECIPES.get(operations[0], {})
               and prefix[parent]['parameters'] == grid_gap_qdm.PARAMETERS)
    if set(operations) & grid_gap_qdm.REVIEWED_RECIPES.keys() and not gap_qdm:
        raise ValueError('Grid gap history replay requires one reviewed explicit bounded repair and its approved correction method')
    point_grid = (operations == [timed_point_grid.OPERATION] and row['operation'] in timed_point_grid.CONSUMERS)
    if timed_point_grid.OPERATION in operations and not point_grid:
        raise ValueError('Timed point-grid history is only verified for one linear point gridding before Scaling, QDM, EQM or scoped affine')
    scoped_spatial_quantile = (len(operations) == 1 and
                              row['operation'] in spatial_quantile_prior.SCOPES.get(operations[0],()))
    exact_station_median=(row['operation']==STATION_MONTHLY_RATIO and operations==[STATION_SERIES_BRIDGE,STATION_SAMPLE_MEDIAN]
                          and all(not stage['parameters'] for stage in prefix.values()
                                  if stage['operation']==STATION_SAMPLE_MEDIAN))
    strict_tiles = set(spatial_quantile_prior.TILE_STATISTICS) - {STATION_SAMPLE_MEAN}
    if ((set(operations)&strict_tiles or (STATION_SAMPLE_MEAN in operations and row['operation']==_PROJECTED_DQM))
            and not (scoped_spatial_quantile or exact_station_median)):
        raise ValueError('Native tile statistics require their exact reviewed one-step quantile route')
    if row['operation'] in UNIT_REPLAY_ALGORITHMS:
        supports_unit = operations == ['units.harmonize']
        supports_daily_recovery = (len(operations) == 1 and row['operation'] in
                                   DAILY_QUANTILE_RECEIPTS_BY_PREFIX.get(operations[0], {}))
        if (row['operation']==_DAILY_LINEAR_EQM and operations==[DAILY_NEAREST_QUANTILE_PREFIX]
                and prefix[parent]['parameters']!={'max_gap_days':1}):
            raise ValueError("Nearest EQM requires the approved isolated replay of one bounded isolated day and actual same-prefix history")
        supports_clock = (row['operation'] in CALENDAR_REPLAY_ALGORITHMS
                          and operations == ['bridge.select_time'])
        supports_bilinear = (row['operation'] in BILINEAR_QUANTILE_REPLAY_METHODS
                             and len(operations) == 1 and operations[0] in BILINEAR_QUANTILE_REPLAY_STEPS)
        if not (supports_unit or supports_clock or supports_projected_quantile or supports_bilinear or supports_daily_recovery or semantic or gap_qdm or point_grid or scoped_spatial_quantile or (range_eqm and operations==[native_range_eqm.A])):
            raise ValueError('Quantile history replay is verified only for one explicit unit conversion, approved UTC selector, verified bilinear grid prefix, or an approved exact precipitation preprocessing prefix (declared DQM projection or the reviewed daily recovery)')
    from .native_median_extreme import PRODUCERS as SPATIAL_EXTREME_PRODUCERS

    if row['operation'] == EXTREME_DAILY and (len(operations) != 1 or (operations[0] not in EXTREME_DAILY_STEPS
            and not (scoped_spatial_quantile and operations[0] in SPATIAL_EXTREME_PRODUCERS
                     and not prefix[parent]['parameters']))):
        raise ValueError('ExtremeValues needs one reviewed native daily recovery or one exact native-centre sample statistic or in-domain nearest with earlier independent measured support')
    if (row['operation']==EXTREME_DAILY and operations in ([EXTREME_NATIVE_LINEAR],[EXTREME_NATIVE_FFILL])
            and prefix[parent]['parameters']):
        raise ValueError('ExtremeValues native baseline recovery needs unchanged original UTC dates without alternate targets')
    if row['operation'] not in CALENDAR_REPLAY_ALGORITHMS and 'bridge.select_time' in operations and not affine_clock:
        raise ValueError('Absolute calendar selection replay is restricted to the reviewed DQM/EQM policy')
    root = records[key]
    name = root['parameters']['source']
    if not name.startswith('source') or not name[6:].isdigit():
        raise ValueError('Historical replay cannot identify the actual original application source')
    # Original node keys/parameters are retained; only the input file is switched.
    prefix[key] = dict(root, parameters={**root['parameters'], 'source': 'source0'})
    return dict(records=prefix, root_index=int(name[6:]), sink=parent, algorithm=row['operation'], station_series=station_series, semantic_aggregate=semantic, bounded_grid_gap_quantile=gap_qdm, station_aggregate_ratio=station_aggregate, timed_point_grid=point_grid, checked_spike_ratio=checked_spike_ratio,
                scoped_spatial_quantile=scoped_spatial_quantile,selected_station_affine=affine_clock,
                native_preprocessed_ratio=checked_native_ratio,actual_xclim_affine=actual_xclim_affine,range_eqm=range_eqm)



def _preserve_time_bounds(raw, actual, variable):
    """Keep real original CF interval bounds only for a numerically time-preserving prefix."""
    original, derived = _bounds(raw, variable), _bounds(actual, variable)
    if original is None:
        if derived is not None:
            raise ValueError('Upstream replay cannot introduce previously unverified time bounds')
        return actual
    if derived is not None:
        if not np.array_equal(original, derived):
            raise ValueError('Upstream replay changed the original time interval bounds')
        return actual
    # Both full clocks are checked for exact equality by the caller.
    result = actual.assign(time_bounds=raw.time_bounds)
    result.time.attrs = {**result.time.attrs, 'bounds': 'time_bounds'}
    return result


def _fit_series_state(algorithm, historical, reference, application, variable, clock, lineage, *,
                      confirmed_station_point_pair=False):
    """Fit the requested kernel anew from paired, earlier values on exactly the final support."""
    a, b = historical[variable], reference[variable]
    left, right = xr.align(a, b, join='exact')
    left, right = left.transpose('time', ...), right.transpose('time', ...)
    if len(clock) < 2 or not np.isfinite(left.values).all() or not np.isfinite(right.values).all():
        raise ValueError('This history replay requires complete finite paired historical observations')
    method = algorithm.removeprefix('bias.prior_series_')
    required_spatial = 'point_estimate' if confirmed_station_point_pair else 'point'
    one_station = (_entity(application) is not None
                   and application[variable].attrs.get('spatial_semantics') == required_spatial
                   and all(s == 1 for dim, s in left.sizes.items() if dim != 'time'))
    grid_monthly = (method == 'monthly_ratio' and
        bool({'lat', 'lon'} <= set(left.dims) or {'y', 'x'} <= set(left.dims)) and
        application[variable].attrs.get('spatial_semantics') in {'cell_mean', 'cell_total', 'flux', 'grid_estimate'})
    if not (one_station or grid_monthly):
        raise ValueError('Prior affine/ratio replay needs a named single station; grid monthly replay needs matching verified grid cells')
    state = xr.Dataset(attrs=dict(calibration_source_id=application.attrs['source_id'], unit=application[variable].attrs['units'],
        training_end=str(clock[-1]), training_count=len(clock), split='train',
        replay_fit_method=method, replay_prefix_sha256=lineage))
    if one_station:
        state.attrs['retained_entity_id'] = str(_entity(application))
    if method == 'affine':
        projected = application[variable].attrs.get('series_nonnegative_projected')
        if projected:
            from ecodata.engines.units import UnitEngine

            field = application[variable]
            unit = field.attrs.get('units')
            if (field.attrs.get('physical_variable') not in {'precipitation_amount', 'rainfall_amount'}
                    or field.attrs.get('temporal_semantics') != 'accumulation'
                    or not any(_unit_has_zero_origin(UnitEngine(), unit, target) for target in ('mm','mm/day'))):
                raise ValueError('Projected affine replay needs confirmed daily precipitation with a compatible zero-origin unit')
            if any(np.any(dataset[variable].values < 0) for dataset in (historical, reference, application)):
                raise ValueError('Projected affine replay cannot learn from negative rain observations or unrestored forecasts')
            for dataset in (historical, reference, application):
                bounds = _bounds(dataset, variable)
                clock_basis = {str(attrs['time_basis']).strip().upper() for attrs in (
                    dataset.attrs, dataset[variable].attrs, dataset.time.attrs) if attrs.get('time_basis')}
                if (clock_basis != {'UTC'} or bounds is None
                        or not np.all(np.diff(bounds, axis=1) == np.timedelta64(1,'D'))):
                    raise ValueError('Projected affine replay requires verified UTC intervals of one day')
            if any(dataset.attrs.get('source_role') not in {'model_estimate','forecast','simulation'}
                   for dataset in (historical, application)):
                raise ValueError('Projected affine replay is for modeled forecasts, not gauge values')
            if not np.isfinite(field.values).all():
                raise ValueError('Projected affine replay requires finite projected application values')
        x, y = left.values.reshape(-1), right.values.reshape(-1)
        if np.ptp(x) <= 1e-10 * max(1., float(np.max(np.abs(x)))):
            raise ValueError('Prior affine replay cannot fit slope on constant historical simulations')
        centered = x - x.mean()
        slope = float(np.dot(centered, y - y.mean()) / np.dot(centered, centered))
        intercept = float(y.mean() - slope * x.mean())
        if not np.isfinite([slope, intercept]).all() or slope <= 0:
            raise ValueError('Prior affine replay cannot verify a positive finite slope on the paired samples')
        if (projected or confirmed_station_point_pair) and intercept < 0:
            raise ValueError('Precipitation affine replay cannot produce negative precipitation at the zero boundary')
        state['affine_slope'] = xr.DataArray(slope)
        state['affine_intercept'] = xr.DataArray(intercept)
        return state
    from ecodata.engines.units import UnitEngine
    # Multiplication is meaningful for a zero-origin unit and an actually nonnegative
    # declared physical quantity. This first path is limited to precipitation.
    if application[variable].attrs.get('physical_variable') not in ('precipitation_amount', 'precipitation_flux',
                                                                   'rainfall_amount', 'rainfall_flux'):
        raise ValueError('Replayed multiplicative correction is limited to a confirmed nonnegative precipitation quantity')
    unit = application[variable].attrs['units']
    if not any(_unit_has_zero_origin(UnitEngine(), unit, target) for target in ('mm', 'mm/day', 'kg/m^2', 'kg/(m^2 s)')):
        raise ValueError('Multiplicative precipitation correction requires confirmed compatible zero-origin units')
    if (left.values < 0).any() or (right.values < 0).any():
        raise ValueError('Multiplicative precipitation correction requires nonnegative paired records')
    if method == 'ratio':
        denominator, numerator = float(left.sum()), float(right.sum())
        if not np.isfinite((denominator, numerator)).all() or not denominator > 0:
            raise ValueError('Historical precipitation sums must be finite and simulation totals positive to fit a ratio')
        ratio = numerator / denominator
        if confirmed_station_point_pair and (not np.isfinite(ratio) or ratio <= 0):
            raise ValueError('Station ratio replay requires a finite positive measured/simulated ratio; zero would erase the upstream signal')
        state['mean_ratio'] = xr.DataArray(ratio)
        return state
    ratios = []
    for month in range(1, 13):
        idx = np.flatnonzero(clock.month == month)
        if len(idx) < 2:
            raise ValueError('Monthly ratio needs at least two matched dates in every calendar month')
        total = left.isel(time=idx).sum('time')
        measured = right.isel(time=idx).sum('time')
        if not bool((np.isfinite(total) & np.isfinite(measured) & (total > 0)).all()):
            raise ValueError('Monthly ratio requires finite historical sums and positive simulation totals in every month and target cell')
        ratio = measured / total
        if confirmed_station_point_pair and (not bool(np.isfinite(ratio).all()) or not bool((ratio > 0).all())):
            raise ValueError('Surveyed station monthly ratios require positive independent measured/simulated totals in every month')
        ratios.append(xr.DataArray(float(ratio.item())) if one_station else ratio)
    state['monthly_ratio'] = xr.concat(ratios, dim=xr.IndexVariable('month', np.arange(1, 13)))
    if grid_monthly:
        state.attrs['replay_grid_support'] = 'exact_post_transform'
    return state


def _unit_has_zero_origin(engine, unit, target):
    try:
        factor, offset = engine.affine(unit, target)
        return factor > 0 and offset == 0
    except (EcoDataError, ValueError, TypeError):
        return False



def _center_bounds(dataset, name, *, generated=False):
    coord = dataset[name]
    values = np.asarray(coord.values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Conservative history replay requires valid rectilinear cell centers')
    order = np.argsort(values)
    values = values[order]
    differences = np.diff(values)
    if np.any(differences <= 0) or not np.allclose(differences, differences[0], rtol=1e-9, atol=1e-10):
        raise ValueError('Conservative history replay currently requires regular, unique cell centers')
    width = differences[0]
    cells = np.column_stack((values - width / 2, values + width / 2))
    declaration = coord.attrs.get('bounds') or coord.encoding.get('bounds')
    if declaration and not (generated and declaration not in dataset):
        if declaration not in dataset or dataset[declaration].ndim != 2 or name not in dataset[declaration].dims:
            raise ValueError('Conservative history replay cannot verify the declared spatial bounds')
        bounds = np.asarray(dataset[declaration].transpose(name, ...).values, dtype=float)
        if bounds.shape != cells.shape or not np.allclose(np.sort(bounds[order], axis=1), cells, atol=1e-9, rtol=0):
            raise ValueError('Declared spatial bounds disagree with the registered conservative grid geometry')
    return cells


def _covered_conservative_grid(raw, transformed, historical, reference):
    """Require a complete, overlapping conservative footprint; no inferred outside cells."""
    for name in ('lat', 'lon'):
        if any(name not in data.coords for data in (raw, transformed, historical, reference)):
            raise ValueError('Conservative history replay needs explicit horizontal source and target cell centers')
        source, target = _center_bounds(raw, name), _center_bounds(transformed, name, generated=True)
        prior, measured = (_center_bounds(data, name) for data in (historical, reference))
        if not np.allclose(source, prior, atol=1e-9, rtol=0) or not np.allclose(target, measured, atol=1e-9, rtol=0):
            raise ValueError('Conservative calibration resources must describe the exact source and target cell footprints')
        if target[0, 0] < source[0, 0] - 1e-9 or target[-1, 1] > source[-1, 1] + 1e-9:
            raise ValueError('Conservative monthly ratio replay cannot extrapolate outside the original cell footprint')


def _calendar_replay(prefix, raw, application, historical, reference, variable, nquantiles, *,
                     phase_window=None, checked_whole_clock=None):
    """One deliberately narrow, value-agnostic policy; never copy application dates."""
    selectors = [key for key, node in prefix['records'].items() if node['operation'] == 'bridge.select_time']
    if not selectors:
        return prefix['records'], raw, historical, reference, None
    affine=prefix.get('selected_station_affine')
    if (prefix['algorithm'] not in CALENDAR_REPLAY_ALGORITHMS and not affine) or len(selectors) != 1:
        raise ValueError('Absolute time replay is only verified for one preset DQM/EQM calendar selector')
    if any(dataset.attrs.get('ecodata_training_window_policy') != SELECTION_POLICY for dataset in (historical, reference)):
        raise ValueError('Historical simulation and independent measurements need the same declared UTC calendar subset policy')
    if any(str(_meta(dataset,variable,'time_basis')).upper() != 'UTC' for dataset in (raw, application, historical, reference)):
        raise ValueError('Calendar replay requires confirmed UTC on all training and application fields')
    application_time, retained_application, full_history = (_clock(dataset[variable]) for dataset in (application, raw, historical))
    full_application = retained_application
    if phase_window is not None:
        if checked_whole_clock is None:
            raise ValueError('Phased calendar replay requires the checked full application coordinate axis')
        full_application = pd.DatetimeIndex(checked_whole_clock)
        if not retained_application.isin(full_application).all():
            raise ValueError('Phase contains dates outside the checked original application clock')
    for clock in (full_application, full_history):
        if (len(np.unique(clock.year)) != 1 or (clock[0].month, clock[0].day) != (1,1)
                or (clock[-1].month, clock[-1].day) != (12,31)
                or not np.all(np.diff(clock.values) == np.timedelta64(1,'D'))):
            raise ValueError('Calendar selection replay requires a complete regular prior/application calendar year')
    selector, = selectors
    node = prefix['records'][selector]
    requested = pd.DatetimeIndex(pd.to_datetime(node['parameters'].get('timestamps', []), errors='raise'))
    if not requested.isin(full_application).all():
        raise ValueError('Explicit selector contains a date missing from the checked original application clock')
    if phase_window is not None:
        start, stop, members = phase_window
        days = requested.normalize()
        valid = (days >= pd.Timestamp(start)) & (days < pd.Timestamp(stop))
        if members:
            valid &= days.isin(pd.DatetimeIndex(members))
        requested = requested[valid]
    if not requested.equals(application_time):
        raise ValueError('Actual application timestamps differ from the explicit exact selector in this phase')
    clock_key = lambda stamp: (stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second, stamp.microsecond, stamp.nanosecond)
    ready = {clock_key(time): time for time in full_history}
    try:
        training_time = pd.DatetimeIndex([ready[clock_key(time)] for time in application_time])
    except KeyError as exc:
        raise ValueError('Earlier training has no matching actual calendar label; no leap-day or date filling') from exc
    if (len(training_time) < (MIN_SELECTED_STATION_AFFINE_DAYS if affine else max(20,2*nquantiles))
            or not training_time.is_unique or not training_time.is_monotonic_increasing
            or not np.all(np.diff(training_time.values) == np.diff(application_time.values))
            or not np.all(np.diff(training_time.values) == (training_time[1] - training_time[0]).to_timedelta64())):
        raise ValueError('Insufficient calendar samples or unequal cadence: replay needs adequate paired dates from this phase')
    if affine:
        _check_affine_calendar_station(raw,application,historical,reference,variable)
    replay_records = {**prefix['records'], selector: dict(node, parameters={
        **node['parameters'], 'timestamps':[stamp.isoformat() for stamp in training_time]})}
    selection = dict(policy=SELECTION_POLICY, application_dates=len(application_time), training_dates=len(training_time),
                     training_positions_sha256=sha256(training_time.values.tobytes()).hexdigest(),
                     application_timestamps_reused=False,
                     applications_verified_by_header_only=phase_window is not None,
                     phase_only_history=phase_window is not None)
    return replay_records, raw.sel(time=application_time), historical.sel(time=training_time), reference.sel(time=training_time), selection


def _check_affine_calendar_station(raw, application, old, gauge, variable):
    from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
    from .station_grid_fusion import check_daily_station_parent, declared_utc_day, _daily
    from .station_series import _same_station, _station_location, station_target_from_dataset

    model={"model", "model_estimate", "forecast", "simulation"}
    # The checked earlier gauge is independent, never a saved result over a
    # different station or same file with a differently spelled model label.
    gauge=check_daily_station_parent(gauge,variable,prior=True)
    target=station_target_from_dataset(gauge,variable)
    if not _identity(gauge) or _identity(gauge)==_identity(raw):
        raise ValueError('Selected station affine needs an independent original measured reference')
    if not np.array_equal(gauge.time.values,gauge.time_bounds.values[:,0]):
        raise ValueError('Selected station affine uses original daily UTC interval start labels')
    if any(_protected(ds.attrs,ds[variable].attrs) or any(np.isin(
            np.char.lower(np.char.strip(ds[key].values.astype(str))),list(_PROTECTED)).any()
            for key in _ROLE_LABELS if key in ds) for ds in (raw,application,old,gauge)):
        raise ValueError('Locked or protected daily rows cannot participate in selected station affine replay')
    for item in (raw,application,old):
        _daily(item,variable)
        declared_utc_day(item,variable)
        _same_station(_station_location(item,variable),target)
        field=item[variable]
        if (field.shape[1:]!=(1,1) or field.attrs.get('spatial_semantics')!='point'
                or field.attrs.get('temporal_semantics')!='accumulation' or field.attrs.get('units')!='mm/day'
                or field.attrs.get('physical_variable')!='precipitation_amount'
                or not _identity(item) or _identity(item)!=_identity(raw)
                or item.attrs.get('source_role') not in model or field.attrs.get('source_role',item.attrs['source_role']) not in model
                or not np.isfinite(field).all() or not np.array_equal(item.time.values,item.time_bounds.values[:,0])
                or np.any(item.time_bounds.values[:,0] != item.time_bounds.values[:,0].astype('datetime64[D]'))):
            raise ValueError('Selected station affine needs actual matched native daily UTC same-site modeled rain')


def _daily_projected_dqm_inputs(original, historical, reference, variable, *, consumer="DQM"):
    """Narrow actual precipitation station support, before either A or its measurement pair can be reused."""
    from ecodata.engines.units import UnitEngine

    clock_signatures = []
    for index, ds in enumerate((original, historical, reference)):
        f = _field(ds, variable)
        calendar = _clock(f)
        scalar_station = f.dims == ('time',) and all(
            axis in f.coords and f.coords[axis].ndim == 0 for axis in ('lat', 'lon'))
        singleton_daily_station = consumer == "monthly ratio" and f.dims == ('time', 'lat', 'lon') and all(
            axis in f.coords and f.sizes[axis] == 1 for axis in ('lat', 'lon'))
        if (not (scalar_station or singleton_daily_station) or not _entity(ds) or f.attrs.get('spatial_semantics') != 'point'
                or not ds.attrs.get('crs') or not CRS.from_user_input(ds.attrs['crs']).is_geographic):
            raise ValueError(f'Projected {consumer} needs one located 1D station, not a cell/grid or non-geographic point')
        lat, lon = (float(f.coords[axis].item()) for axis in ('lat', 'lon'))
        if not np.isfinite([lat, lon]).all() or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f'Projected {consumer} station coordinates are invalid')
        if (f.attrs.get('physical_variable') not in {'precipitation_amount', 'rainfall_amount'}
                or f.attrs.get('temporal_semantics') != 'accumulation'
                or not any(_unit_has_zero_origin(UnitEngine(), f.attrs.get('units'), target) for target in ('mm', 'mm/day'))):
            raise ValueError(f'Projected {consumer} needs actual daily precipitation accumulations with confirmed zero-origin units')
        if index < 2 and ds.attrs.get('source_role') not in {'model_estimate', 'simulation', 'forecast'}:
            raise ValueError('Only identified original forecast/simulation may receive the nonnegative projection')
        clocks = {str(attrs['time_basis']).strip().upper() for attrs in (ds.attrs, f.attrs, f.time.attrs)
                  if attrs.get('time_basis')}
        bounds = _bounds(ds, variable)
        if (clocks != {'UTC'} or bounds is None or len(calendar) < 2
                or not np.all(np.diff(calendar.values) == np.timedelta64(1, 'D'))
                or not np.all(np.diff(bounds, axis=1) == np.timedelta64(1, 'D'))):
            raise ValueError(f'Projected {consumer} requires finite paired samples on contiguous explicit 24-hour UTC intervals')
        anchors = [side for side in (0, 1) if np.array_equal(bounds[:, side], calendar.values)]
        if len(anchors) != 1:
            raise ValueError(f'Projected {consumer} time labels must be at a confirmed actual interval endpoint')
        clock_signatures.append((anchors[0], calendar[0] - calendar[0].normalize()))
        if (f.attrs.get('distribution_transform') or f.attrs.get('series_nonnegative_projected')
                or any(ds.attrs.get(tag) for tag in ('bias_adjustment_applied', 'calibration_signature', 'fusion_method'))):
            raise ValueError(f'Projected {consumer} requires untouched source history and measurements, never prior shifted or clipped artifacts')
        if not np.isfinite(f.values).all():
            raise ValueError(f'Projected {consumer} requires complete finite application and independent prior support')
        if index == 2 and np.any(f.values < 0):
            raise ValueError('Measured precipitation must be physically nonnegative; do not clip independent observations')
    if len(set(clock_signatures)) != 1:
        raise ValueError(f'Projected {consumer} earlier and application clocks/interval labels do not match')


def _daily_recovery_quantile_inputs(raw, historical, reference, variable, step_method, *,
                                    native_extreme=False, allow_complete_phase=False):
    """Reviewed single gauge site, complete daily support, isolated short model gaps."""
    from .daily_reconstruction import gap_lengths
    from .station_series import _intervals, _regular_times, _station_location

    step = np.timedelta64(1, 'D')
    counts = []
    for model, dataset in ((True, raw), (True, historical), (False, reference)):
        field = _field(dataset, variable)
        site = _station_location(dataset, variable, measured=not model)
        native_point = (field.dims == ('time',) and all(
            axis in field.coords and field[axis].ndim == 0 for axis in ('lat', 'lon')))
        singleton_grid = field.dims == ('time', 'lat', 'lon') and field.shape[1:] == (1, 1)
        if (not (native_point if native_extreme else singleton_grid)
                or not CRS.from_user_input(site['crs']).is_geographic
                or _meta(dataset, variable, 'spatial_semantics') != 'point'
                or _meta(dataset, variable, 'units') != 'mm/day'
                or _meta(dataset, variable, 'physical_variable') != 'precipitation_amount'
                or _meta(dataset, variable, 'temporal_semantics') != 'accumulation'):
            raise ValueError('Daily recovery quantile correction needs documented daily rain at one named station in mm/day, never a grid or a rate with unverified support')
        times = _regular_times(dataset, field, step)
        _, intervals, position = _intervals(dataset, times, step, required=True)
        if position != 0 or not np.array_equal(times, times.astype('datetime64[D]')):
            raise ValueError('Daily recovery quantile correction needs explicit UTC midnight start labels and contiguous 24-hour bounds')
        if model and dataset.attrs.get('source_role') not in {'forecast','simulation','model_estimate'}:
            raise ValueError('Daily recovery quantile correction requires identified modeled station history and application, not gauge values')
        if (field.attrs.get('distribution_transform') or field.attrs.get('recovery_mask')
                or field.attrs.get('series_nonnegative_projected') or variable + '__recovered' in dataset
                or any(dataset.attrs.get(tag) for tag in ('bias_adjustment_applied','calibration_signature','fusion_method'))):
            raise ValueError('Daily recovery quantile correction requires original unprocessed values; no stale fitted or previously filled products')
        values = np.asarray(field.values).ravel()
        if np.isinf(values).any() or np.any(values[np.isfinite(values)] < 0):
            raise ValueError('Daily recovery quantile correction cannot consume negative or infinite precipitation')
        gaps = gap_lengths(values)
        if model:
            if allow_complete_phase and dataset is raw and np.isfinite(values).all():
                counts.append(0)
                continue
            cap = 1 if step_method in {DAILY_FFILL_QUANTILE_PREFIX,EXTREME_NATIVE_LINEAR,EXTREME_NATIVE_FFILL} else 2
            if not len(gaps) or gaps.max() > cap or not (np.isfinite(values[0]) and np.isfinite(values[-1])):
                raise ValueError(f'Daily recovery quantile correction is limited to short interior gaps of at most {cap} day(s) with real neighbors in both model phases')
            missing = int(np.isnan(values).sum())
            ceiling = .05 if dataset is historical else .2
            if missing / len(values) > ceiling:
                raise ValueError('Daily recovery quantile correction would rely on too large a reconstructed fraction of the original support')
            counts.append(missing)
        elif not np.isfinite(values).all():
            raise ValueError('Independent gauge observations must be complete, never reconstructed')
        if dataset is historical:
            years = pd.DatetimeIndex(times).year
            begin = pd.Timestamp(intervals.values[0,0])
            end = pd.Timestamp(intervals.values[-1,1])
            if not any(begin <= pd.Timestamp(int(year),1,1) and end >= pd.Timestamp(int(year)+1,1,1)
                       for year in np.unique(years)):
                raise ValueError('Daily recovery quantile correction needs at least one complete earlier year of paired support')
    return counts


def _verify_previous_original_model_day(raw, recovered, variable):
    """Prove true forward-only one-day substitution and unchanged original model values."""
    original = raw[variable].values.ravel()
    actual = recovered[variable].values.ravel()
    mask = ~np.isfinite(original)
    idx = np.flatnonzero(mask)
    mask_name = recovered[variable].attrs.get('recovery_mask')
    if (not len(idx) or idx[0] < 1 or not np.isfinite(original[idx - 1]).all()
            or mask_name not in recovered or recovered[mask_name].dims != recovered[variable].dims
            or not np.array_equal(recovered[mask_name].values.ravel(), mask)
            or not np.array_equal(actual[~mask], original[~mask])
            or not np.array_equal(actual[mask], original[idx - 1])):
        raise ValueError('Forward-fill quantile replay did not preserve original model values and copy only the actual previous day')


def _verify_nearest_original_model_day(raw, recovered, variable):
    """Verify the observed original donor at each of the actual one- or two-day holes."""
    original = raw[variable].values.ravel()
    actual = recovered[variable].values.ravel()
    missing = ~np.isfinite(original)
    absent = np.flatnonzero(missing)
    retained = np.flatnonzero(~missing)
    idx = np.searchsorted(retained, absent)
    if not len(absent) or np.any(idx < 1) or np.any(idx >= len(retained)):
        raise ValueError('Nearest replay requires actual retained original days on both sides of each hole')
    left, right = retained[idx-1], retained[idx]
    donor = np.where(absent-left <= right-absent,left,right)
    mask_name = recovered[variable].attrs.get('recovery_mask')
    if (mask_name not in recovered or recovered[mask_name].dims != recovered[variable].dims
            or not np.array_equal(recovered[mask_name].values.ravel(), missing)
            or not np.array_equal(actual[~missing], original[~missing])
            or not np.array_equal(actual[missing], original[donor])):
        raise ValueError('Nearest quantile replay must preserve original values and copy the nearest original day, earlier only on actual ties')


def _extreme_recovered_away_from_clusters(raw, recovered, variable, threshold):
    """The recovered model days cannot add/bridge wet clusters for this exact recipe."""
    import re

    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s+mm/day", str(threshold).strip())
    if not match or not 0 < float(match[1]) < np.inf:
        raise ValueError('Daily ExtremeValues requires positive cluster_thresh explicitly in native mm/day')
    limit = float(match[1])
    original, actual = (item[variable].values.ravel() for item in (raw, recovered))
    holes = np.flatnonzero(~np.isfinite(original))
    retained = np.flatnonzero(np.isfinite(original))
    if not len(holes):
        raise ValueError('ExtremeValues same-prefix history needs verified short actual modeled gaps')
    adjacent = np.searchsorted(retained, holes)
    if (np.any(adjacent < 1) or np.any(adjacent >= len(retained))
            or np.any(original[retained[adjacent-1]] >= limit)
            or np.any(original[retained[adjacent]] >= limit)
            or np.any(actual[holes] >= limit)):
        raise ValueError('Do not fit ExtremeValues on reconstructed days that may create or bridge wet clusters')
    return limit


def _verify_linearly_interpolated_model_day(raw, recovered, variable, *, label="Linear QDM"):
    """Preserve both real donor days rather than quietly using a nearest or forward fill."""
    original = raw[variable].values.ravel()
    actual = recovered[variable].values.ravel()
    missing = ~np.isfinite(original)
    hole, donor = np.flatnonzero(missing), np.flatnonzero(~missing)
    mask_name = recovered[variable].attrs.get('recovery_mask')
    if (not len(hole) or hole[0] <= donor[0] or hole[-1] >= donor[-1]
            or mask_name not in recovered or recovered[mask_name].dims != recovered[variable].dims
            or not np.array_equal(recovered[mask_name].values.ravel(), missing)
            or not np.array_equal(actual[~missing], original[~missing])
            # The original daily adapter stores its computed values in the
            # forecast's numeric dtype (often float32 in an uploaded NetCDF).
            or not np.allclose(actual[missing], np.interp(hole, donor, original[donor]),
                               rtol=max(1e-12, 4 * np.finfo(actual.dtype).eps), atol=0)):
        raise ValueError(f'{label} replay needs the actual interpolation between original neighbors with unmodified original dates')


def _verified_center_replay_target(context, raw, application, variable, label='Quantile bilinear'):
    """The reviewed aliases use actual in-domain centers, not remapping footprints or CRS."""
    geometry = context.parameters.get('target_grid')
    if (not isinstance(geometry, xr.Dataset) or geometry.data_vars or 'time' in geometry.coords
            or not geometry.attrs.get('crs') or not raw.attrs.get('crs')
            or not CRS.from_user_input(raw.attrs['crs']).is_geographic
            or not CRS.from_user_input(raw.attrs['crs']).equals(CRS.from_user_input(geometry.attrs['crs']))):
        raise ValueError(f'{label} replay needs an explicit geometry-only target in the same declared geographic CRS')
    for dataset in (raw, application) if application is not None else (raw,):
        field = _field(dataset, variable)
        if (field.dims != ('time', 'lat', 'lon')
                or _meta(dataset, variable, 'spatial_semantics') != 'grid_estimate'
                or _meta(dataset, variable, 'data_kind') != 'continuous'):
            raise ValueError(f'{label} replay is limited to continuous estimates at rectilinear grid centers')
    if application is not None and (not application.attrs.get('crs')
            or not CRS.from_user_input(raw.attrs['crs']).equals(CRS.from_user_input(application.attrs['crs']))):
        raise ValueError(f'{label} replay cannot change the actual application CRS')
    axes = {}
    for name, requested in (('lat', context.target_lat), ('lon', context.target_lon)):
        if (requested is None or name not in geometry.coords or geometry[name].dims != (name,)
                or name not in raw.coords or raw[name].dims != (name,)
                or (application is not None and (name not in application.coords or application[name].dims != (name,)))):
            raise ValueError(f'{label} replay needs explicit one-dimensional target and source coordinates')
        original, verified = (np.asarray(ds[name].values, dtype=float) for ds in (raw, geometry))
        if (len(original) < 2 or len(verified) < 2 or not np.isfinite(original).all()
                or not np.isfinite(verified).all() or len(np.unique(original)) != len(original)
                or not np.all(np.diff(verified) > 0) or not np.array_equal(verified, requested)
                or (application is not None and not np.array_equal(verified, application[name].values))):
            raise ValueError(f'Actual {label} grid differs from the declared checked target coordinates')
        if verified.min() < original.min() or verified.max() > original.max():
            raise ValueError(f'{label} replay may not extrapolate outside original coordinate centers')
        axes[name] = verified.tolist()
    return dict(crs=geometry.attrs['crs'], output_shape=[len(axes['lat']), len(axes['lon'])],
                target_coordinates_sha256=sha256(json.dumps(axes,sort_keys=True).encode()).hexdigest(),
                no_extrapolation=True)


def _station_series_inputs(context, raw, historical, reference, variable, *, warp=False):
    from .station_series import _same_station, _utc, station_target_from_dataset, verified_station_estimate

    target = context.parameters.get('verified_station_target')
    if not isinstance(target, dict) or not target.get('source_id'):
        raise ValueError('Station replay needs one checked single-station geometry')
    measured = station_target_from_dataset(reference, variable)
    _same_station(measured, target)
    field = _field(reference, variable)
    _utc(reference, field)
    support_crs = context.sources[0].dataset.attrs.get('crs') if warp else raw.attrs.get('crs')
    if (not support_crs or _meta(reference, variable, 'spatial_semantics') != 'point'
            or field.dims != ('time', 'lat', 'lon') or field.shape[1:] != (1, 1)
            or not CRS.from_user_input(measured['crs']).equals(CRS.from_user_input(support_crs))
            or not CRS.from_user_input(target['crs']).equals(CRS.from_user_input(measured['crs']))):
        raise ValueError('Station replay needs an independent measured daily point in the same declared geographic CRS')
    if not verified_station_estimate(context.sources[0], variable, 'daily_precipitation'):
        raise ValueError('Station replay needs the verified live station model estimate')
    for source in (raw, historical, reference, context.sources[0].dataset):
        values = _field(source, variable).values
        metadata = _meta(source, variable, 'temporal_semantics')
        if (not np.isfinite(values).all() or np.any(values < 0)
                or _meta(source, variable, 'physical_variable') not in {'precipitation_amount','rainfall_amount'}
                or metadata not in {'accumulation','interval_total','total'}):
            raise ValueError('Station replay requires complete finite nonnegative daily precipitation on all supports')
    records = [step.parameters for step in context.sources[0].history if step.method == STATION_SERIES_BRIDGE]
    receipt, = records
    pixel = receipt.get('selected_parent_grid_coordinate')
    if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
        raise ValueError('Station replay requires the actual selected upstream grid coordinate')
    return measured, receipt


def _confirmed_monthly_point_year(earlier, reference, application, variable):
    from .station_series import _ERRORS, _intervals, _regular_times

    window = {}
    day = np.timedelta64(1, 'D')
    for role, dataset in (('earlier', earlier), ('measured', reference), ('application', application)):
        try:
            times = _regular_times(dataset, dataset[variable], day)
            _, bounds, position = _intervals(dataset, times, day, required=True)
        except _ERRORS as exc:
            raise ValueError('Monthly station replay needs a complete earlier UTC calendar year and exact daily intervals in every period') from exc
        if position != 0 or not np.array_equal(times, times.astype('datetime64[D]')):
            raise ValueError('Monthly station ratios require UTC midnight-start 24-hour intervals; no misassigned monthly boundary day')
        if role == 'earlier':
            start, end = map(pd.Timestamp, (bounds.values[0,0], bounds.values[-1,1]))
            years = list(np.unique(pd.DatetimeIndex(times).year))
            window = dict(complete_earlier_utc_calendar_years=[
                int(year) for year in years
                if start <= pd.Timestamp(int(year),1,1) and end >= pd.Timestamp(int(year)+1,1,1)],
                monthly_boundary_policy='UTC midnight-start 24-hour accumulation')
            if not window['complete_earlier_utc_calendar_years']:
                raise ValueError('Monthly station ratios need at least one complete earlier UTC calendar year')
    return window


def bind_replayed_prior(context, executor, prefix):
    """Replay resolved operations without app stores, training observations or holdout access."""
    from .autonomous_decision import Executor

    from . import native_grid_station_prior,primary_area_eqm_prior
    from ecodata.core.exceptions import SchemaError

    if 'verified_primary_area_eqm' in prefix:
        try:
            return primary_area_eqm_prior.bind(context,executor,prefix['verified_primary_area_eqm'])
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc
    if native_grid_station_prior.ROUTE in prefix:
        try:
            return native_grid_station_prior.bind(context,executor,prefix[native_grid_station_prior.ROUTE])
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc
    if 'actual_single_affine_then_measured_fallback' in prefix:
        from . import station_affine_measured_fallback

        return station_affine_measured_fallback.bind(context,executor,prefix['actual_single_affine_then_measured_fallback'])
    if 'actual_two_original_station_affine' in prefix:
        from . import two_original_station_affine

        return two_original_station_affine.bind(context,executor,prefix['actual_two_original_station_affine'])
    if 'actual_native_selected_ratio' in prefix:
        from . import native_selected_ratio

        return native_selected_ratio.bind(context,executor,prefix['actual_native_selected_ratio'])
    if 'actual_paired_fallback' in prefix:
        return fallback_quantile_prior.bind(context,executor,prefix['actual_paired_fallback'])
    if 'actual_weighted_extreme' in prefix:
        return inverse_variance_extreme_prior.bind(context,executor,prefix['actual_weighted_extreme'])
    if 'actual_fixed_rain_extreme' in prefix:
        return fixed_rain_extreme_prior.bind(context,executor,prefix['actual_fixed_rain_extreme'])
    if 'actual_daily_station_prior' in prefix:
        from .native_metpy_daily import bind_prior

        return bind_prior(context,executor,prefix['actual_daily_station_prior'])
    if 'actual_selected_native_extreme' in prefix:
        from . import selected_native_extreme_prior

        return selected_native_extreme_prior.bind(context,executor,prefix['actual_selected_native_extreme'])
    if 'actual_primary_dynamic' in prefix:
        return primary_dynamic_prior.bind(context,executor,prefix['actual_primary_dynamic'])
    params = context.parameters
    if prefix.get('model_fallback_ratio'):
        from .fallback_ratio_replay import bind as bind_fallback_ratio
        from ecodata.core.exceptions import SchemaError

        try:
            return bind_fallback_ratio(context,executor,prefix)
        except SchemaError as exc:
            raise ValueError(str(exc)) from exc
    prior = params.get('prior_resources')
    if not isinstance(prior, dict) or any(role not in prior for role in ROLES):
        if 'geometry_index' in prefix:
            raise ValueError('Historical same-survey replay requires separate earlier raw simulation and independent measured training_reference')
        raise ValueError('Historical replay requires separate declared training_reference and historical_simulation')
    reference, historical = (prior[role] for role in ROLES)
    raw = executor.context.sources[prefix['root_index']].dataset
    application = context.sources[0].dataset
    variable = context.variable
    if (prefix["algorithm"]==_DAILY_LINEAR_EQM
            and prefix["records"][prefix["sink"]]["operation"]==DAILY_NEAREST_QUANTILE_PREFIX):
        from .station_grid_areal_quantile import reject_role

        for original in (raw,historical,reference):
            reject_role(original,variable)
    cutoff = pd.Timestamp(params.get('prior_replay_application_start', _clock(_field(raw, variable))[0]))
    cutoff = min(cutoff, _clock(_field(raw, variable))[0])
    for role, dataset in zip(ROLES, (reference, historical)):
        validate_replay_binding(role, dataset, raw, variable, cutoff)
    if prefix.get('paired_station_mad'):
        station = raw.attrs.get('paired_station_id')
        if (not station or not str(raw.attrs['source_id']).startswith('paired-background:')
                or reference.attrs.get('ecodata_resource_for') != raw.attrs['source_id']
                or not str(reference.attrs['source_id']).startswith('paired-observed:')
                or any(ds.attrs.get('paired_station_id') != station or ds.attrs.get('time_basis') != 'paired_grid_time'
                       or ds[variable].attrs.get('spatial_semantics') != 'point'
                       or any(size != 1 for dim, size in ds[variable].sizes.items() if dim != 'time')
                       for ds in (raw, application, historical, reference))):
            raise ValueError('Paired MAD replay requires the original matched training columns for the same station')
        # The original state came from unfiltered training. Never pass it
        # through this path, even when MAD leaves application values intact.
        params = {key: value for key, value in params.items() if key != 'fitted_state'}
    if prefix.get('checked_spike_ratio'):
        from .station_series import _same_station

        app_site,past_site,ref_site = [spike_ratio.checked_daily(ds,variable,measured=(index==2),application=(index==0))
            for index,ds in enumerate((raw,historical,reference))]
        _same_station(app_site,past_site)
        _same_station(app_site,ref_site)
        if raw.attrs["source_id"].strip().casefold() == reference.attrs["source_id"].strip().casefold():
            raise ValueError('MAD ratio measured reference must identify an independent source_id')
    if prefix.get('timed_point_grid'):
        return timed_point_grid.bind(context, executor, prefix, raw, historical, reference, application)
    if prefix.get('actual_xclim_affine'):
        return monthly_xclim_station_affine.bind(context,executor,prefix,raw,historical,reference,application,cutoff)
    if prefix.get('station_aggregate_ratio'):
        return station_interval_ratio.bind(context, executor, prefix, raw, historical, reference, application, cutoff)
    if prefix.get('semantic_aggregate'):
        from .semantic_quantile_prior import bind

        return bind(context, executor, prefix, raw, historical, reference, application, cutoff)
    station_pair = None
    scoped_station_cubic = None
    sample_windows = verify_sampled_statistic = None
    station_warp = False
    if prefix.get('station_series'):
        station_ops = {stage['operation'] for stage in prefix['records'].values()}
        station_warp = STATION_PROJECTED_WARP in station_ops
        station, app_receipt = _station_series_inputs(context, raw, historical, reference, variable, warp=station_warp)
        station_context = executor.context
        if any(stage['operation'] == CUBIC_SCALING_REPLAY_STEP for stage in prefix['records'].values()):
            from .open_source_spatial import cubic_geometry_context

            scoped_station_cubic = executor.context.parameters.get('cubic_target_grid')
            station_context = cubic_geometry_context(executor.context)
            geometry = station_context.parameters.get('target_grid')
            if isinstance(geometry, xr.Dataset) and {'lat','lon'} <= set(geometry.coords):
                station_context = replace(station_context,target_lat=tuple(geometry.lat.values),target_lon=tuple(geometry.lon.values))
        if station_warp:
            from .station_spatial_prior_support import warp_geometry

            axes, station_pair = warp_geometry(raw,historical,context,variable)
        else:
            station_pair = _verified_center_replay_target(station_context, raw, None, variable, label='Station replay')
            axes = (station_context.target_lat, station_context.target_lon)
        target = context.parameters['verified_station_target']
        locations = [target['lat'], target['lon']]
        expected_pixel = []
        for axis, location in zip(axes, locations):
            coordinates = np.asarray(axis, dtype=float)
            if not coordinates[0] <= location <= coordinates[-1]:
                raise ValueError('Station replay site is outside the stated grid centers')
            expected_pixel.append(float(coordinates[np.argmin(abs(coordinates - location))]))
        if list(app_receipt['selected_parent_grid_coordinate']) != expected_pixel:
            raise ValueError('Station replay must use the nearest actual point on the checked geometry')
        station_pair.update(entity_id=station['entity_id'], independent_measured_source=station['source_id'],
                            selected_parent_grid_coordinate=list(app_receipt['selected_parent_grid_coordinate']),
                            created_measurements=False)
        if station_ops & {STATION_SAMPLE_MEAN,STATION_SAMPLE_MEDIAN}:
            from .station_spatial_prior_support import mean_sample_windows, verify_sampled_mean, verify_sampled_median

            is_median=STATION_SAMPLE_MEDIAN in station_ops
            verify_sampled_statistic=verify_sampled_median if is_median else verify_sampled_mean
            sample_windows = mean_sample_windows(raw,historical,station_context.parameters['target_grid'],
                                                 variable,expected_pixel)
            verify_sampled_statistic(raw,application,variable,sample_windows)
            description="sample_medians_not_area_integrals" if is_median else "sample_means_not_area_integrals"
            station_pair.update({description:True},center_samples_per_axis={name:len(idx) for name,idx in sample_windows.items()})
    recovery_step = prefix['records'][prefix['sink']]['operation']
    native_ratio=prefix.get('native_preprocessed_ratio')
    range_eqm=prefix.get('range_eqm')
    native_ratio_phase=executor.context.parameters.get('_workflow_calendar_window') is not None
    if native_ratio is not None or range_eqm is not None:
        native_preprocessed_ratio.verify_inputs(native_ratio or range_eqm,raw,historical,reference,variable,phase=native_ratio_phase)
    daily_quantile_receipt = DAILY_QUANTILE_RECEIPTS_BY_PREFIX.get(recovery_step, {}).get(prefix['algorithm'])
    native_forward_scaling = (prefix['algorithm']==BIAS_ALGORITHM and recovery_step==EXTREME_NATIVE_FFILL
                              and len(prefix['records'])==2
                              and application[variable].attrs.get('native_baseline_ffill_rainfill'))
    if native_forward_scaling:
        daily_quantile_receipt=_NATIVE_FFILL_SCALING
    daily_quantile = daily_quantile_receipt is not None and len(prefix['records']) == 2
    if (daily_quantile and (prefix['algorithm'] == _DAILY_QDM
            or recovery_step in {DAILY_FFILL_QUANTILE_PREFIX, DAILY_NEAREST_QUANTILE_PREFIX, EXTREME_NATIVE_LINEAR, EXTREME_NATIVE_FFILL})
            and params.get('adjustment_kind','+') != '+'):
        raise ValueError('This exact daily fill history replay is verified only for additive quantile adjustment')
    native_extreme = daily_quantile and prefix['algorithm'] == EXTREME_DAILY
    expected_recoveries = (_daily_recovery_quantile_inputs(
        raw, historical, reference, variable, recovery_step, native_extreme=(native_extreme or native_forward_scaling),
        allow_complete_phase=((native_extreme or native_forward_scaling) and recovery_step==EXTREME_NATIVE_FFILL
                               and params.get('_workflow_calendar_window') is not None))
        if daily_quantile else None)
    survey = None
    survey_station_fit = False
    if 'geometry_index' in prefix:
        from .point_scaling_replay import (POINT_QDM, POINT_SERIES_CONSUMERS, attach_survey_id, prepare_surveyed_points,
                                           verify_qdm_temperature_scope, verify_prior_rain_site_scope)

        if any(executor.context.parameters.get(key) is not None
               for key in ('points_lat', 'points_lon', 'observation_crs')):
            raise ValueError('Point Scaling surveyed replay may not override the checked surveyed geometry')
        geometry_bundle = executor.context.sources[prefix['geometry_index']]
        method = prefix['records'][prefix['sink']]['parameters'].get('method', 'linear')
        survey = prepare_surveyed_points(raw, historical, reference, geometry_bundle.dataset, application,
                                        context.sources[0], variable, method)
        if prefix['algorithm'] == POINT_QDM:
            verify_qdm_temperature_scope(raw, historical, reference, variable, context, survey[2]['site_count'])
        if prefix['algorithm'] in POINT_SERIES_CONSUMERS:
            verify_prior_rain_site_scope(raw,historical,reference,variable,survey[2]['site_count'])
            survey_station_fit = True
    projected_quantile = (prefix['algorithm'] in PROJECTED_QUANTILE_METHODS and len(prefix['records']) == 2
                     and prefix['records'][prefix['sink']]['operation'] == NONNEGATIVE_SERIES_PROJECTION)
    if projected_quantile:
        if prefix['algorithm']!=_PROJECTED_DQM and params.get('adjustment_kind','+')!='+':
            raise ValueError('Projected EQM/QDM/Scaling only supports additive correction of actual daily precipitation')
        _daily_projected_dqm_inputs(raw, historical, reference, variable,
                                   consumer=prefix['algorithm'].rsplit('_',1)[1].upper())
    monthly_point_window = (_confirmed_monthly_point_year(historical, reference, application, variable)
                            if (station_pair is not None or survey_station_fit)
                            and prefix['algorithm'] == STATION_MONTHLY_RATIO else None)
    projected_monthly = (prefix['algorithm'] == 'bias.prior_series_monthly_ratio' and len(prefix['records']) == 2
                         and prefix['records'][prefix['sink']]['operation'] == NONNEGATIVE_SERIES_PROJECTION)
    if projected_monthly:
        _daily_projected_dqm_inputs(raw, historical, reference, variable, consumer="monthly ratio")
    bilinear_target = None
    if (prefix['algorithm'] in BILINEAR_QUANTILE_REPLAY_METHODS and len(prefix['records']) == 2
            and prefix['records'][prefix['sink']]['operation'] in BILINEAR_QUANTILE_REPLAY_STEPS):
        bilinear_target = _verified_center_replay_target(executor.context, raw, application, variable)
    cubic_target = None
    cubic_grid = None
    if (prefix['algorithm'] == BIAS_ALGORITHM and len(prefix['records']) == 2
            and prefix['records'][prefix['sink']]['operation'] == CUBIC_SCALING_REPLAY_STEP):
        from .open_source_spatial import cubic_geometry_context

        # Only run the finite-grid exact cubic route in this calibration replay.
        if (not np.isfinite(raw[variable].values).all()
                or not np.isfinite(historical[variable].values).all()
                or not np.isfinite(reference[variable].values).all()):
            raise ValueError('Cubic Scaling requires complete finite application and independent prior grids')
        cubic_grid = executor.context.parameters.get('cubic_target_grid')
        if cubic_grid is None:
            cubic_grid = executor.context.parameters.get('target_grid')
        local = cubic_geometry_context(executor.context)
        local = replace(local, parameters={**local.parameters, 'target_grid': cubic_grid})
        if isinstance(cubic_grid, xr.Dataset) and {'lat', 'lon'} <= set(cubic_grid.coords):
            local = replace(local, target_lat=tuple(cubic_grid.lat.values), target_lon=tuple(cubic_grid.lon.values))
        cubic_target = _verified_center_replay_target(local, raw, application, variable, label='Cubic Scaling')
    measured_time, historical_time = (_clock(item[variable]) for item in (reference, historical))
    if not measured_time.equals(historical_time):
        raise ValueError('Historical simulation and observations need identical actual training times')
    if _clock(_field(application, variable))[0] < cutoff:
        raise ValueError('Upstream application extends before its original approved period')
    if (application.attrs.get('source_id') != raw.attrs['source_id']
            or any(application.attrs.get(key) for key in ('calibration_signature', 'bias_adjustment_applied', 'fusion_method'))):
        raise ValueError('Application must still describe the identified uncalibrated simulation source')
    if (params.get('observation_state_update') or params.get('fitted_state') is not None
            or (prefix.get('scoped_spatial_quantile') and
                (executor.context.parameters.get('fitted_state') is not None
                 or executor.context.parameters.get('observation_state_update')))):
        raise ValueError('A pre-fitted state or contemporary observation update cannot substitute independent prior replay')

    # Same public global settings + same explicit per-node settings. The raw
    # historical replay cannot read any application data/labels or prior resources.
    inherited = {key: value for key, value in executor.context.parameters.items()
                 if (key not in executor.context_resources or key == 'target_grid')
                 and key not in {'training_reference', 'historical_simulation',
                     'prior_resources', 'allow_training', 'fitted_state', 'calibration_source_id',
                     'resource_preparation', 'observation_state_update', '_workflow_calendar_window',
                     '_workflow_prior_calendar_labels', OPT_IN}}
    if cubic_target is not None and executor.context.parameters.get('cubic_target_grid') is not None:
        # This is the checked scoped geometry actually consumed by the cubic
        # node, not another plan's globally declared target.
        inherited['cubic_target_grid'] = cubic_grid
    if scoped_station_cubic is not None:
        inherited['cubic_target_grid'] = scoped_station_cubic
    geometry = inherited.get('target_grid')
    ratio_units_only = (prefix['algorithm'] == STATION_MONTHLY_RATIO and len(prefix['records']) == 2
                        and recovery_step == 'units.harmonize')
    separate_verified_footprint = False
    if (ratio_units_only and isinstance(geometry, xr.Dataset) and geometry.data_vars
            and set(geometry.coords) == {'lat', 'lon'} and 'time' not in geometry.dims
            and _meta(raw, variable, 'spatial_semantics') in {'cell_mean', 'flux'}):
        declared = {geometry[axis].attrs.get('bounds') or geometry[axis].encoding.get('bounds')
                    for axis in ('lat', 'lon')}
        if len(declared) == 2 and set(geometry.data_vars) == declared:
            # The bounded target is used by a later spatial consumer, never
            # by this unit-only replay. Admit only actual centre-derived area
            # bounds and remove geometry from the older numerical context.
            if (not geometry.attrs.get('crs') or not raw.attrs.get('crs')
                    or not CRS.from_user_input(geometry.attrs['crs']).equals(CRS.from_user_input(raw.attrs['crs']))):
                raise ValueError('Separate conservative target needs the same verified source CRS')
            for axis in ('lat', 'lon'):
                _center_bounds(geometry, axis)
                datasets = (raw, historical, reference)
                if any(axis not in d.coords or (d[axis].attrs.get('bounds') or d[axis].encoding.get('bounds')) not in d
                       for d in datasets):
                    raise ValueError('Areal monthly prior fitting requires actual native bounds on all three paired fields')
                native, earlier, measured = (_center_bounds(d,axis) for d in datasets)
                if (native.shape != earlier.shape or native.shape != measured.shape
                        or not np.allclose(native,earlier,rtol=0,atol=1e-9)
                        or not np.allclose(native,measured,rtol=0,atol=1e-9)):
                    raise ValueError('Earlier areal monthly prior requires the exact same source cell footprints')
            inherited.pop('target_grid')
            geometry = None
            separate_verified_footprint = True
    if any(inherited.get(key) is not None for key in ('raster_target_times', 'target_times', 'timestamps')) or (
            geometry is not None and (not isinstance(geometry, xr.Dataset) or 'time' in geometry.coords
                                      or bool(geometry.data_vars))):
        raise ValueError('History replay requires geometry-only targets without application values or dates')
    replay_records, raw_window, history_window, reference_window, selection = _calendar_replay(
        prefix, raw, application, historical, reference, variable, int(params.get("nquantiles",20)),
        phase_window=executor.context.parameters.get('_workflow_calendar_window'),
        checked_whole_clock=executor.context.parameters.get('_workflow_prior_calendar_labels'))
    training_time = _clock(history_window[variable])
    prior_names = [variable] + (['time_bounds'] if 'time_bounds' in historical else [])
    history_sources = (EcoDataBundle(historical[prior_names]),)
    if survey is not None:
        history_sources += (EcoDataBundle(survey[0]),)
    history_context = replace(executor.context, sources=history_sources,
                              parameters=inherited, observations=None, auxiliaries=(), validation_reference=None,
                              validation_role=None, input_quality=None)
    if separate_verified_footprint:
        history_context = replace(history_context,target_lat=None,target_lon=None)
    prior_executor = Executor(history_context, executor.registry, account=executor.account,
                              phase=executor.phase, defer_resource_preparation=True)
    transformed, trace = prior_executor.execute(replay_records, prefix['sink'])
    executor.calls += prior_executor.calls
    if transformed.attrs.get('source_id') != raw.attrs['source_id']:
        raise ValueError('Historical replay lost original simulation source identity')
    if not _clock(_field(transformed, variable)).equals(training_time):
        raise ValueError('Historical replay must preserve the exact retained training clock')
    if not _clock(_field(application, variable)).equals(_clock(raw_window[variable])):
        raise ValueError('Historical replay currently requires a time-preserving application prefix')
    gap_receipt = None
    if prefix.get('bounded_grid_gap_quantile'):
        if params.get('adjustment_kind','+') != '+':
            raise ValueError('Grid-gap quantile replay is verified only for additive quantile adjustment')
        gap_receipt = dict(application_recovered_cells=grid_gap_qdm.check_modeled_route(raw_window, application, variable, recipe=recovery_step, consumer=prefix['algorithm']),
            earlier_recovered_cells=grid_gap_qdm.check_modeled_route(history_window, transformed, variable, recipe=recovery_step, consumer=prefix['algorithm']),
            original_visible_fields_unchanged=True, independent_measured_values_unmodified=True)
        if prefix['algorithm'] == grid_gap_qdm.MONTHLY:
            gap_receipt.update(grid_gap_qdm.verify_complete_earlier_rain_year(transformed, reference_window, variable))
        else:
            grid_gap_qdm.verify_earlier_variation(transformed[variable], reference_window[variable],
                cutoff.to_datetime64(), int(params.get('nquantiles',20)))
    if survey is not None:
        earlier_sampler = trace[-1]['outputs']['field']['metadata']['report']
        if (earlier_sampler.get('method') != survey[2]['sampling_method']
                or earlier_sampler.get('point_count') != survey[2]['site_count']):
            raise ValueError('Point Scaling must run the same actual sampling kernel on the earlier forecast')
        transformed = attach_survey_id(transformed, survey[0], survey[1], variable)
        application = attach_survey_id(application, survey[0], survey[1], variable)
        if survey_station_fit:
            identity = str(survey[1][0])
            reference_window = reference_window.assign_coords(station_id=('point', survey[1])).assign_attrs(entity_id=identity)
            reference = reference_window
            for ds in (application,transformed):
                ds.attrs.update(entity_id=identity,source_role='model_estimate')
                ds[variable].attrs = dict(ds[variable].attrs,spatial_semantics='point_estimate')
        if prefix['algorithm'] == POINT_QDM:
            from .point_scaling_replay import verify_qdm_paired_variation

            verify_qdm_paired_variation(transformed, reference_window, variable, int(params.get('nquantiles',20)))
    spatial_quantile_receipt = None
    if prefix.get('scoped_spatial_quantile'):
        if params.get('adjustment_kind','+') != '+':
            raise ValueError('Native spatial temperature quantile replay requires additive correction')
        if recovery_step==spatial_quantile_prior.WARP:
            application, transformed, reference_window, spatial_quantile_receipt = spatial_quantile_prior.checked_warp_replay(
                geometry, raw_window, history_window, reference_window, application, transformed, variable)
        else:
            application, transformed, reference_window, spatial_quantile_receipt = spatial_quantile_prior.checked_replay(
                geometry, raw_window, history_window, reference_window, application, transformed, variable, recovery_step,
                consumer=prefix['algorithm'])
    _same_support(transformed, application, variable)
    _same_support(reference_window, application, variable, confirmed_station_point_pair=station_pair is not None or survey_station_fit)
    if station_pair is not None:
        if sample_windows is not None:
            verify_sampled_statistic(history_window,transformed,variable,sample_windows)
        if station_warp:
            warps = [event['outputs']['field']['metadata']['report'] for event in trace
                     if event['operation'] == STATION_PROJECTED_WARP]
            if len(warps)!=1 or any(warps[0].get(name)!=expected for name,expected in (
                    ('from_crs','EPSG:3857'),('to_crs','EPSG:4326'),('method','nearest'))):
                raise ValueError('Historical forecast must be transformed by the same real nearest CRS warp')
        prior_receipt = trace[-1]['outputs']['field']['metadata']['report']
        if (trace[-1]['operation'] != STATION_SERIES_BRIDGE or not prior_receipt.get('time_bounds_verified')
                or prior_receipt.get('entity_id') != station_pair['entity_id']
                or prior_receipt.get('source_id') != historical.attrs['source_id']
                or prior_receipt.get('spatial_semantics') != 'point_estimate'
                or list(prior_receipt.get('selected_parent_grid_coordinate') or ()) != station_pair['selected_parent_grid_coordinate']):
            raise ValueError('Earlier replay and application must estimate the same actual station from the same target grid coordinate')
    transformed = _preserve_time_bounds(history_window, transformed, variable)
    application = _preserve_time_bounds(raw_window, application, variable)
    if _meta(application, variable, 'temporal_semantics') != 'instantaneous':
        rb, hb, ab = (_bounds(item, variable) for item in (reference_window, transformed, application))
        # Some tested unary operators preserve exact labels but omit their raw
        # CF bounds. Never infer new bounds; reject the resulting calibration.
        if any(item is None for item in (rb, hb, ab)) or not np.array_equal(rb, hb) or hb[-1, 1] > ab[0, 0]:
            raise ValueError('Retained training and application require explicit, nonoverlapping interval bounds')
        widths = np.unique(np.concatenate([np.diff(hb, axis=1).ravel(), np.diff(ab, axis=1).ravel()]))
        if len(widths) != 1:
            raise ValueError('Historical and application intervals must have the same duration')
    operations = [item['operation'] for item in trace if item['node'] in prefix['records']
                  and item['operation'] != 'source']
    expected = [row['operation'] for row in reversed(prefix['records'].values()) if row['operation'] != 'source']
    if not operations or operations != expected:
        raise ValueError('The complete upstream branch was not numerically replayed on the historical source')
    if 'spatial.regrid.conservative' in operations:
        _covered_conservative_grid(raw, application, historical, reference)
    trace_records = prefix['records'] if selection is None else (prefix['records'], replay_records)
    if station_pair is not None:
        trace_records = (trace_records, station_pair)
    if survey is not None:
        trace_records = (trace_records, survey[2], survey[0].lat.values.tolist(), survey[0].lon.values.tolist())
    lineage = sha256(json.dumps(trace_records, sort_keys=True, default=str).encode()).hexdigest()
    hist = transformed[variable].assign_attrs(**{**transformed[variable].attrs, 'split': 'train'})
    obs = reference_window[variable].assign_attrs(**{**reference_window[variable].attrs, 'split': 'train'})
    if prefix['algorithm'] in UNIT_REPLAY_ALGORITHMS and not all(
            np.isfinite(field.values).all() for field in (hist,obs,application[variable])):
        raise ValueError('Quantile replay requires complete numeric paired historical and application samples')
    receipts = {**params.get('resource_preparation', {})}
    receipts['prior_graph_replay'] = dict(status='REFITTED_ON_REPLAYED_HISTORY',
        operations=operations, prefix_sha256=lineage,
        historical_source_id=historical.attrs['source_id'], observed_source_id=reference.attrs['source_id'],
        training_records=len(training_time), training_start=str(training_time[0]), training_end=str(training_time[-1]),
        original_application_start=str(cutoff), used_application_values_for_fitting=False)
    if separate_verified_footprint:
        receipts['prior_graph_replay']['native_calibration_footprint_verified'] = True
        receipts['prior_graph_replay']['downstream_geometry_used_for_fitting'] = False
    if survey is not None:
        receipts['prior_graph_replay']['verified_survey_geometry'] = survey[2]
    if selection is not None:
        receipts['prior_graph_replay']['time_selection'] = selection
    if bilinear_target is not None:
        receipts['prior_graph_replay']['bilinear_geometry'] = bilinear_target
    if cubic_target is not None:
        receipts['prior_graph_replay']['cubic_geometry'] = cubic_target
    bindings = {key: val for key, val in params.items() if key not in ('fitted_state', 'entity_history')}
    if spatial_quantile_receipt is not None:
        bindings[spatial_quantile_prior._KEY] = spatial_quantile_prior._TOKEN
        receipts['prior_graph_replay']['verified_native_spatial_quantile'] = spatial_quantile_receipt
    if prefix.get('checked_spike_ratio'):
        actual_a = context.sources[0].history[-1]
        prior_report = trace[-1]['outputs']['field']['metadata']['report']
        k = float(prefix['records'][prefix['sink']]['parameters'].get('k_sigma',8.5))
        if (actual_a.method != spike_ratio.A or trace[-1]['operation'] != spike_ratio.A
                or actual_a.parameters.get('uncertainty_recipe_fingerprint') != prior_report.get('uncertainty_recipe_fingerprint')):
            raise ValueError('MAD ratio needs the same actually executed earlier and application recipe')
        app_n = spike_ratio.numeric_proof(raw_window,application,variable,actual_a.parameters,k,application=True)
        hist_n = spike_ratio.numeric_proof(history_window,transformed,variable,prior_report,k)
        bindings[spike_ratio.KEY] = spike_ratio.TOKEN
        receipts['prior_graph_replay']['native_spike_ratio'] = dict(application_replaced=app_n,
            earlier_simulation_replaced=hist_n,k_sigma=k,independent_measured_values_unmodified=True)
    if native_ratio is not None:
        bindings[native_preprocessed_ratio.KEY]=native_preprocessed_ratio.TOKEN
        receipts['prior_graph_replay']['native_preprocessed_ratio']=native_preprocessed_ratio.attest(
            native_ratio,raw_window,application,history_window,transformed,variable,phase=native_ratio_phase)
    if range_eqm is not None:
        from . import native_range_eqm

        if obs.attrs.get('distribution_transform') or not np.array_equal(obs,reference_window[variable]):
            raise ValueError('Declared physical range EQM needs intact measured history, not a clipped acceptance sample')
        proof=native_preprocessed_ratio.attest(range_eqm,raw_window,application,history_window,transformed,variable)
        if proof['actual_prior_model_count']==0:
            raise ValueError('Declared physical range EQM needs demonstrated earlier model projection, not a redundant transformed copy')
        bindings[native_range_eqm.KEY]=native_range_eqm.TOKEN
        receipts['prior_graph_replay']['native_range_eqm']={**proof,'unlabeled_application_distribution_used_for_fit':False,
                         'used_acceptance_labels_for_fitting':False,'output_is_not_clipped_after_eqm':True}
    if gap_receipt is not None:
        key, token, report_key = grid_gap_qdm.REVIEWED_RECIPES[recovery_step][prefix['algorithm']]
        bindings[key] = token
        receipts['prior_graph_replay'][report_key] = gap_receipt
    if survey is not None and prefix['algorithm'] == POINT_QDM:
        from .point_scaling_replay import _VERIFIED_SURVEY_QDM, _VERIFIED_SURVEY_QDM_KEY

        bindings[_VERIFIED_SURVEY_QDM_KEY] = _VERIFIED_SURVEY_QDM
    if daily_quantile:
        app_receipts = [event.parameters for event in context.sources[0].history if event.method == recovery_step]
        hist_proof = trace[-1]['outputs']['field']['metadata']['report']
        app_count, hist_count = expected_recoveries
        if (len(app_receipts) != 1 or app_receipts[0].get('filled') != app_count
                or trace[-1]['operation'] != recovery_step or hist_proof.get('filled') != hist_count):
            raise ValueError('Quantile correction requires actual same-prefix daily gap recovery covering all original short gaps')
        proof_key, token, evidence_key = daily_quantile_receipt
        bindings[proof_key] = token
        receipts['prior_graph_replay'][evidence_key] = dict(historical_recovered_count=hist_count,
            application_recovered_count=app_count, independent_measurements_unmodified=True)
        if recovery_step in {DAILY_FFILL_QUANTILE_PREFIX,EXTREME_NATIVE_FFILL}:
            if app_count:
                _verify_previous_original_model_day(raw_window, application, variable)
            elif not np.array_equal(raw_window[variable],application[variable]):
                raise ValueError('Baseline forward fill may not rewrite an already complete application phase')
            _verify_previous_original_model_day(history_window, transformed, variable)
            receipts['prior_graph_replay'][evidence_key]['previous_original_model_day_verified'] = True
        if recovery_step == DAILY_NEAREST_QUANTILE_PREFIX:
            _verify_nearest_original_model_day(raw_window, application, variable)
            _verify_nearest_original_model_day(history_window, transformed, variable)
            receipts['prior_graph_replay'][evidence_key]['nearest_original_model_day_verified'] = True
        if native_extreme:
            for original, healed in ((raw_window, application), (history_window, transformed)):
                if recovery_step==EXTREME_NATIVE_FFILL and original is raw_window and app_count==0:
                    continue  # The verified locked phase retains complete original model values.
                if recovery_step==EXTREME_NATIVE_LINEAR:
                    _verify_linearly_interpolated_model_day(original,healed,variable,label="Baseline Linear ExtremeValues")
                limit = _extreme_recovered_away_from_clusters(
                    original, healed, variable, params.get('cluster_thresh'))
            receipts['prior_graph_replay'][evidence_key].update(
                modeled_not_observed=True, reconstructed_days_do_not_bridge_wet_clusters=True,
                cluster_threshold_mm_per_day=limit)
        if recovery_step == DAILY_LINEAR_QUANTILE_PREFIX and prefix['algorithm'] == _DAILY_QDM:
            _verify_linearly_interpolated_model_day(raw_window, application, variable)
            _verify_linearly_interpolated_model_day(history_window, transformed, variable)
            receipts['prior_graph_replay'][evidence_key]['linear_original_bracketing_days_verified'] = True
    if projected_quantile:
        signature = application[variable].attrs.get('distribution_transform')
        if (not signature or hist.attrs.get('distribution_transform') != signature
                or not hist.attrs.get('series_nonnegative_projected')
                or not application[variable].attrs.get('series_nonnegative_projected')):
            raise ValueError('Quantile fit requires matching actual nonnegative projection of earlier and application simulations')
        if any(not np.array_equal(where[variable].values,np.maximum(native[variable].values,0.))
               for native,where in ((raw_window,application),(history_window,transformed))):
            raise ValueError('Quantile fit requires actual nonnegative numerical projection, not a relabeled prior or a dry-day template')
        bindings[_VERIFIED_PROJECTED_DQM_KEY] = _VERIFIED_PROJECTED_DQM_REPLAY
        receipts['prior_graph_replay'].update(
            distribution_transform=signature,
            actual_projection_verified_from_raw_values=True,calibration_method=prefix['algorithm'],
            used_application_values_for_historical_model_gauge_fit=False,
            uses_unlabeled_application_distribution_for_adjustment=prefix['algorithm'] in {_PROJECTED_DQM,'bias.xsdba_qdm'},
            used_acceptance_labels_for_fitting=False,
            clipped_historical_values=int((history_window[variable].values < 0).sum()),
            clipped_application_values=int((raw_window[variable].values < 0).sum()),
            measured_reference_unmodified=True)
    if prefix.get('paired_station_mad'):
        # The identical registered MAD kernel ran on each period in isolation.
        # No application value is used to decide which training pairs to keep.
        from .paired_station_search import fitted_prior

        earlier = trace[-1]['outputs']['field']['metadata']['report']
        current = context.sources[0].history[-1]
        if (current.method != spike_ratio.A or not earlier.get('uncertainty_recipe_fingerprint')
                or earlier['uncertainty_recipe_fingerprint'] != current.parameters.get('uncertainty_recipe_fingerprint')):
            raise ValueError('Paired station history must replay the same MAD parameters')
        if not np.isfinite(hist.values).all() or not np.isfinite(obs.values).all():
            raise ValueError('Paired MAD calibration requires complete retained training pairs after screening')
        receipts['prior_graph_replay'].update(paired_station_id=station,
            historical_quarantined=int(earlier['quarantined']), application_quarantined=int(current.parameters['quarantined']))
        if prefix['algorithm'] in SERIES_BIAS_ALGORITHMS:
            pairs = pd.DataFrame(dict(grid_time=training_time, background=hist.values.reshape(-1),
                                      observed=obs.values.reshape(-1)))
            if prefix['algorithm'] == STATION_MONTHLY_RATIO:
                if len(training_time) < 24 or np.bincount(training_time.month, minlength=13)[1:].min() < 2:
                    raise ValueError('Monthly ratio needs at least two matched dates in every calendar month')
                if (pairs[['background','observed']] < 0).any().any():
                    raise ValueError('Monthly ratio requires nonnegative historical pairs')
            state = fitted_prior(pairs, source_id=raw.attrs['source_id'], unit=hist.attrs['units'], station=station)
            state.attrs.update(replay_prefix_sha256=lineage, split='train')
            bindings['fitted_state'] = state
            receipts['prior_graph_replay']['new_coefficients'] = sorted(state.data_vars)
    elif prefix['algorithm'] in SERIES_BIAS_ALGORITHMS:
        selected_station=prefix.get('selected_station_affine')
        state = _fit_series_state(prefix['algorithm'], transformed, reference_window if selected_station else reference,
                                  application, variable, training_time if selected_station else historical_time, lineage,
                                  confirmed_station_point_pair=station_pair is not None or survey_station_fit)
        if native_ratio is not None:
            if native_ratio.get('monthly'):
                ratio=state.monthly_ratio.values
                factor=ratio[application.time.dt.month.values-1].reshape((-1,)+(1,)*(application[variable].ndim-1))
            else:
                ratio=factor=float(state.mean_ratio)
            if not np.isfinite(ratio).all() or np.any(np.asarray(ratio)<=0):
                raise ValueError('Native preprocessed ratio needs positive independent retained precipitation, not a no-signal fit')
            if ('range' in native_ratio
                    and np.any(application[variable].values*factor>native_ratio['range'][1]+1e-10)):
                raise ValueError('Prior ratio would violate the confirmed physical instrument range; no automatic re-clipping')
        if selected_station and float(state.affine_intercept)<0.:
            raise ValueError('Selected daily precipitation affine may not predict negative rain at the zero boundary')
        if station_pair is not None:
            receipts['prior_graph_replay']['station_point_pair'] = station_pair
            bindings['_verified_station_grid_series_replay'] = _VERIFIED_STATION_GRID_SERIES_REPLAY
        if survey_station_fit:
            receipts['prior_graph_replay']['verified_survey_geometry'].update(
                measured_source_id=reference.attrs['source_id'], paired_single_site=True, created_measurements=False)
            bindings['_verified_station_grid_series_replay'] = _VERIFIED_STATION_GRID_SERIES_REPLAY
        if monthly_point_window is not None:
            receipts['prior_graph_replay'].update(monthly_point_window,
                confirmed_calendar_months=state.month.values.tolist(), independent_measurements_unmodified=True)
        if NONNEGATIVE_SERIES_PROJECTION in operations:
            # The same earlier numerical kernel must have applied the identical
            # distribution transform, not an opaque upload with older parameters.
            signature = application[variable].attrs.get('distribution_transform')
            if (not signature or transformed[variable].attrs.get('distribution_transform') != signature
                    or not application[variable].attrs.get('series_nonnegative_projected')):
                raise ValueError('Prior and application need the same verified nonnegative projection')
            state.attrs['distribution_transform'] = signature
            receipts['prior_graph_replay']['distribution_transform'] = signature
            receipts['prior_graph_replay']['clipped_historical_values'] = int((history_window[variable].values < 0).sum())
            receipts['prior_graph_replay']['clipped_application_values'] = int((raw_window[variable].values < 0).sum())
            if projected_monthly:
                bindings['_verified_nonnegative_monthly_replay'] = _VERIFIED_NONNEGATIVE_MONTHLY_REPLAY
                receipts['prior_graph_replay']['confirmed_calendar_months'] = state.month.values.tolist()
                receipts['prior_graph_replay']['measured_reference_unmodified'] = True
            if prefix['algorithm'] == 'bias.prior_series_affine':
                bindings['_verified_nonnegative_affine_replay'] = _VERIFIED_NONNEGATIVE_AFFINE_REPLAY
                receipts['prior_graph_replay']['affine_coefficients'] = dict(
                    slope=float(state.affine_slope), intercept=float(state.affine_intercept))
                receipts['prior_graph_replay']['output_boundary'] = 'nonnegative on the projected support including zero'

        receipts['prior_graph_replay']['new_coefficients'] = sorted(state.data_vars)
        bindings['fitted_state'] = state
    return replace(context, sources=(EcoDataBundle(application, context.sources[0].history),),
                   parameters=dict(bindings, training_reference=obs, historical_simulation=hist,
                   calibration_source_id=application.attrs['source_id'], resource_preparation=receipts))
