"""Allow one checked UTC rain accumulation before station-only earlier fitting."""
import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.exceptions import CRSError

from .station_grid_fusion import canonical_daily_bounds, declared_utc_day

SEMANTIC_DAY = 'temporal.semantic'
MONTHLY_SEMANTIC_DAY = 'temporal.semantic_resample'
_APPROVED = {(SEMANTIC_DAY, 'fusion.station_grid_ratio'),
             (SEMANTIC_DAY, 'fusion.station_grid_monthly_ratio'),
             (SEMANTIC_DAY, 'fusion.station_grid_affine'),
             (MONTHLY_SEMANTIC_DAY, 'fusion.station_grid_ratio'),
             (MONTHLY_SEMANTIC_DAY, 'fusion.station_grid_monthly_ratio'),
             (MONTHLY_SEMANTIC_DAY, 'fusion.station_grid_affine')}


def approved_edge(parent, consumer):
    return (parent, consumer) in _APPROVED

_AMOUNT = 'precipitation_amount'
_HALF = np.timedelta64(12, 'h')
_MODEL = {'simulation', 'historical_simulation', 'model', 'model_estimate', 'forecast'}
_TRAIN = {'train', 'training', 'development'}
_MAX_INTERVALS = 1536
_MAX_CELLS = 2_000_000


def check_budget(field):
    # The native overlap matrix scales with the square of the time extent.
    if field.sizes.get('time', 0) > _MAX_INTERVALS or field.size > _MAX_CELLS:
        raise ValueError('The local native 12-hour semantic aggregation budget was exceeded before replay')



def check_route(prefix, operators):
    if len(operators) != 1 or not approved_edge(operators[0], prefix['consumer']):
        return False
    from ecodata.temporal.semantic import normalize_frequency
    parameters = prefix['records'][prefix['sink']]['parameters']
    if (len(prefix['historical_indices']) != 1
            or normalize_frequency(parameters.get('target_time_frequency', '')) != '1D'
            or set(parameters) - {'target_time_frequency'}):
        raise ValueError('Checked semantic replay requires one original model and explicit 1D rain aggregation into station ratio')
    return True


def check_original(ds, v):
    ds = canonical_daily_bounds(ds)
    f = ds[v]
    check_budget(f)
    if (f.dims != ('time', 'lat', 'lon') or f.sizes['time'] < 4
            or f.sizes['time'] % 2
            or f.attrs.get('physical_variable') != _AMOUNT or f.attrs.get('units') != 'mm'
            or f.attrs.get('temporal_semantics') != 'accumulation'
            or f.attrs.get('spatial_semantics') != 'grid_estimate'
            or f.attrs.get('physical_definition') not in {
                'UTC 12-hour accumulated precipitation depth', '12-hour water-equivalent depth'}):
        raise ValueError('Semantic station-grid training requires bounded complete native 12-hour model depth (mm), not a rate, area or point')
    declared_utc_day(ds, v)
    try:
        wgs84 = CRS.from_user_input(ds.attrs.get('crs')).equals(CRS.from_epsg(4326))
    except CRSError as error:
        raise ValueError('Native 12-hour model requires explicit latitude/longitude CRS') from error
    if not wgs84:
        raise ValueError('Native 12-hour model requires verified EPSG:4326 coordinates')
    for axis, limit in [('lat', 90), ('lon', 180)]:
        a = f[axis]
        if (a.dims != (axis,) or a.size < 2 or not np.isfinite(a.values).all()
                or np.any(np.abs(a.values) > limit) or not np.all(np.diff(a.values) > 0)):
            raise ValueError('Native 12-hour model requires distinct increasing coordinate axes')
    claims = {str(attrs[key]).strip().casefold() for attrs in (ds.attrs, f.attrs)
              for key in ('source_role', 'ecodata_resource_provenance') if attrs.get(key)}
    if (not claims or not claims <= _MODEL or not ds.attrs.get('source_id')
            or any(ds.attrs.get(k) for k in ('calibration_signature', 'bias_adjustment_applied', 'fusion_method'))
            or any(f.attrs.get(k) for k in ('recovery_mask', 'estimate_kind', 'support_mapping'))):
        raise ValueError('The 12-hour input must be original modeled precipitation, never measured or already calibrated')
    clock = ds.time.values
    edges = ds.get('time_bounds')
    if (clock.dtype.kind != 'M' or np.isnat(clock).any() or edges is None
            or edges.shape != (len(clock), 2) or edges.dims[0] != 'time' or edges.dtype.kind != 'M'):
        raise ValueError('Actual decoded UTC 12-hour interval bounds are required')
    start, stop = edges.values.T
    if (np.isnat(edges.values).any() or start[0] != start[0].astype('datetime64[D]')
            or not np.all(stop - start == _HALF) or not np.array_equal(start[1:], stop[:-1])
            or not np.array_equal(clock, stop)):
        raise ValueError('Two contiguous complete UTC 12-hour intervals must tile each day, not a partial day or mismatched interval-end label')
    values = f.values
    if not np.isfinite(values).all() or (values < 0.).any():
        raise ValueError('Native half-day rain amounts must be complete, finite and nonnegative')
    return ds


def check_history(raw, old, v, cutoff, *, monthly=False):
    raw, old = check_original(raw, v), check_original(old, v)
    if (old.attrs.get('source_id') != raw.attrs['source_id']
            or old.attrs.get('ecodata_resource_for') != raw.attrs['source_id']
            or old.attrs.get('ecodata_resource_variable') not in (None, v)
            or str(old.attrs.get('split', '')).casefold() not in _TRAIN
            or ('split' in old and not set(np.asarray(old.split.values).astype(str).ravel()) <= _TRAIN)
            or any(not np.array_equal(raw[k], old[k]) for k in ('lat', 'lon'))
            or any(raw[v].attrs[k] != old[v].attrs[k] for k in
                   ('units', 'physical_variable', 'physical_definition', 'temporal_semantics', 'spatial_semantics'))):
        raise ValueError('Historical half-day model must match the same native role, axes and physical support, in training only')
    if monthly:
        bounds = old.time_bounds.values
        starts = pd.DatetimeIndex(bounds[::2, 0])
        stop = pd.Timestamp(bounds[-1, 1])
        if starts[0].day != 1 or stop.day != 1 or set(starts.month) != set(range(1, 13)):
            raise ValueError('Monthly station ratio needs complete earlier UTC model months across all 12 seasons')
    if pd.Timestamp(old.time_bounds.values[-1, 1]) > cutoff:
        raise ValueError('Historical half-day model overlaps application')
    if end := old.attrs.get('training_end'):
        published = pd.to_datetime(end, errors='coerce')
        if pd.isna(published) or pd.Timestamp(old.time_bounds.values[-1, 0]).normalize() > published or published >= cutoff:
            raise ValueError('Reported historical model training end conflicts with the actual half-day intervals')
    return old


def checked_output(raw, result, v, station):
    """Keep actual A sums. Numerically mm over an exact day is mm per that day."""
    result = canonical_daily_bounds(result)
    f = result[v]
    raw_edges = raw.time_bounds.values
    edges = np.column_stack((raw_edges[::2, 0], raw_edges[1::2, 1]))
    expected = raw[v].values[::2] + raw[v].values[1::2]
    if (f.dims != ('time', 'lat', 'lon') or f.shape != expected.shape
            or f.attrs.get('units') != 'mm' or f.attrs.get('temporal_semantics') != 'accumulation'
            or f.attrs.get('physical_variable') != _AMOUNT or f.attrs.get('spatial_semantics') != 'grid_estimate'
            or result.attrs.get('source_id') != raw.attrs['source_id']
            or result.attrs.get('crs') != raw.attrs['crs']
            or any(not np.array_equal(raw[k], f[k]) for k in ('lat','lon'))
            or 'time_bounds' not in result or not np.array_equal(result.time_bounds, edges)
            or not np.array_equal(f.time, edges[:, 1])
            or not np.array_equal(f.values, expected)):
        raise ValueError('Actual semantic output must be exactly the sum of both native intervals on the same physical UTC day')
    if (station[v].attrs.get('physical_definition') not in
            {'daily water-equivalent depth', 'UTC daily accumulated precipitation depth'}
            or not np.all(np.isin(station.time.values, f.time.values))
            or not np.array_equal(result.sel(time=station.time).time_bounds, station.time_bounds)):
        raise ValueError('Measured station must give same UTC day bounds and right labels as the actual semantic output')
    result = result.copy(deep=False)
    result[v].attrs = dict(f.attrs, units='mm/day', physical_definition=station[v].attrs['physical_definition'])
    return result
