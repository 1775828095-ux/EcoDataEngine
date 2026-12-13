"""Exact selection of complete native UTC model days before a scoped station affine fit."""
import numpy as np
import pandas as pd

from .station_grid_fusion import _daily, canonical_daily_bounds

OPERATION = 'temporal.raster_nearest'
CONSUMER = 'fusion.station_grid_affine'
MAX_CELLS = 2_000_000


def original(ds, variable):
    from .station_grid_workflow import check_projection_grid

    if ds[variable].size > MAX_CELLS:
        raise ValueError('Daily nearest station replay exceeds bounded model volume')
    ds = check_projection_grid(ds, variable)
    _daily(ds, variable)
    f = ds[variable]
    starts = ds.time_bounds.values[:,0]
    if (f.attrs.get('spatial_semantics') != 'grid_estimate'
            or f.attrs.get('recovery_mask') or f.attrs.get('estimate_kind')
            or not np.array_equal(starts, starts.astype('datetime64[D]'))
            or not np.isfinite(f).all()):
        raise ValueError('Daily nearest station replay needs finite original modeled estimates on complete UTC days')
    return ds


def selected(raw, gauge, variable, *, requested=None):
    desired = gauge.time.values
    if requested is not None:
        try:
            q = pd.DatetimeIndex(requested)
        except (TypeError, ValueError) as exc:
            raise ValueError('Daily nearest needs the explicit original station UTC labels, not replacement dates') from exc
        if q.tz is not None or not np.array_equal(q.values, desired):
            raise ValueError('Daily nearest needs the explicit original station UTC labels, not replacement dates')
    ix = raw.indexes['time'].get_indexer(desired)
    if (len(ix) < 2 or (ix < 0).any() or len(ix) >= raw.sizes['time']
            or not np.all(np.diff(ix) == 1)
            or not np.array_equal(raw.time_bounds.values[ix], gauge.time_bounds)):
        raise ValueError('Daily nearest needs an actual contiguous proper subset of matching original station/model day boundaries')
    return raw.isel(time=ix)


def checked_result(result, expected, variable):
    actual = canonical_daily_bounds(result)
    f, x = actual[variable], expected[variable]
    semantic = ('units', 'physical_variable', 'physical_definition', 'temporal_semantics', 'spatial_semantics')
    if (f.dims != x.dims or actual.attrs.get('source_id') != expected.attrs.get('source_id')
            or actual.attrs.get('crs') != expected.attrs.get('crs') or 'time_bounds' not in actual
            or not np.array_equal(actual.time_bounds, expected.time_bounds)
            or any(f.attrs.get(k) != x.attrs.get(k) for k in semantic)
            or any(not np.array_equal(f[axis], x[axis]) for axis in x.dims)
            or not np.array_equal(f.values, x.values)):
        raise ValueError('Actual nearest result must preserve original daily model values, identity, and UTC endpoints')
    return actual
