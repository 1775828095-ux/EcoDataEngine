"""Bounded same-grid earlier repairs before reviewed quantile consumers."""
import numpy as np
from pyproj import CRS

import xarray as xr

OPERATION = 'reconstruction.grid_gap_linear'
CONSUMERS = {
    'bias.xsdba_scaling': ('_verified_grid_gap_linear_scaling', object(), 'bounded_grid_gap_scaling'),
    'bias.xsdba_qdm': ('_verified_grid_gap_linear_qdm', object(), 'bounded_grid_gap_qdm'),
    'bias.xsdba_eqm': ('_verified_grid_gap_linear_eqm', object(), 'bounded_grid_gap_eqm'),
    'bias.xsdba_dqm': ('_verified_grid_gap_linear_dqm', object(), 'bounded_grid_gap_dqm'),
}
NEAREST = 'reconstruction.grid_gap_nearest'
MONTHLY='bias.prior_series_monthly_ratio'
NEAREST_CONSUMERS = {
    'bias.xsdba_eqm': ('_verified_grid_gap_nearest_eqm', object(), 'bounded_grid_gap_nearest_eqm'),
    'bias.xsdba_dqm': ('_verified_grid_gap_nearest_dqm', object(), 'bounded_grid_gap_nearest_dqm'),
    MONTHLY: ('_verified_grid_gap_nearest_monthly_rain', object(), 'bounded_grid_gap_nearest_monthly_rain'),
}
CUBIC = 'reconstruction.grid_gap_cubic'
CUBIC_CONSUMERS = {
    'bias.xsdba_scaling': ('_verified_grid_gap_cubic_scaling', object(), 'bounded_grid_gap_cubic_scaling'),
    'bias.xsdba_qdm': ('_verified_grid_gap_cubic_qdm', object(), 'bounded_grid_gap_cubic_qdm'),
    'bias.xsdba_dqm': ('_verified_grid_gap_cubic_dqm', object(), 'bounded_grid_gap_cubic_dqm'),
}
REVIEWED_RECIPES = {OPERATION: CONSUMERS, CUBIC: CUBIC_CONSUMERS, NEAREST: NEAREST_CONSUMERS}

PARAMETERS = {'grid_gap_recovery': True, 'grid_gap_interior_only': True}


def check_modeled_route(raw, repaired, variable, *, recipe=OPERATION, consumer=None):
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared

    field = raw[variable]
    if recipe == CUBIC or (recipe == NEAREST and consumer == MONTHLY):
        from .station_grid_cubic_gap import check_native

        check_native(raw, variable, method=recipe.rsplit('_',1)[-1])
        meaning = ('precipitation_amount', 'accumulation', 'mm/day')
    else:
        meaning = ('air_temperature', 'interval_mean', 'K')
    if (field.attrs.get('spatial_semantics') != 'grid_estimate'
            or tuple(field.attrs.get(k) for k in ('physical_variable', 'temporal_semantics', 'units')) != meaning
            or raw.attrs.get('source_role') not in {'simulation','forecast','model_estimate'}
            or not raw.attrs.get('crs') or CRS.from_user_input(raw.attrs['crs']) != CRS.from_epsg(4326)
            or not _utc_declared(raw, field) or not isolated_interior_grid_gaps(raw,variable)
            or field.attrs.get('recovery_mask') or 'grid_gap_recovered' in raw):
        raise ValueError('Grid-gap quantile adjustment requires original same-support physical centre estimates with verified UTC and actual isolated interior model gaps')
    intervals = raw.get('time_bounds')
    edges = intervals.values if intervals is not None else None
    if ((field.time.attrs.get('bounds') or field.time.encoding.get('bounds')) != 'time_bounds'
            or intervals is None or intervals.ndim != 2 or edges.dtype.kind != 'M'
            or edges.shape != (field.sizes['time'],2)
            or np.isnat(edges).any() or not np.all(edges[:,1] - edges[:,0] == np.timedelta64(1,'D'))
            or not np.array_equal(edges[1:,0],edges[:-1,1])
            or not np.array_equal(edges[:,0],field.time.values)
            or not np.array_equal(edges[:,0],edges[:,0].astype('datetime64[D]'))):
        raise ValueError('Grid-gap quantile adjustment requires complete identical-duration UTC daily intervals, not mixed or missing days')
    result = repaired[variable]
    missing = ~np.isfinite(field.values)
    mask = repaired.get('grid_gap_recovered')
    if (not field.coords.equals(result.coords) or not np.array_equal(edges,repaired.time_bounds.values)
            or mask is None or mask.dims != field.dims or not np.array_equal(mask.values,missing)
            or not np.array_equal(field.values[~missing],result.values[~missing])
            or not np.isfinite(result.values).all()
            or raw.attrs.get('source_id') != repaired.attrs.get('source_id')
            or repaired.attrs.get('interior_gap_cells_estimated') != int(missing.sum())):
        raise ValueError('Actual grid-gap repair must cover only original isolated gaps and preserve all visible samples and bounds')
    return int(missing.sum())


def require_replay(context, method):
    for event in context.sources[0].history:
        scope = REVIEWED_RECIPES.get(event.method, {}).get(method)
        if scope is not None and context.parameters.get(scope[0]) is not scope[1]:
            raise ValueError('Grid-gap quantile adjustment needs the actual same-prefix earlier bounded repair, not a raw or pre-bound fit')


def verify_earlier_variation(earlier, observed, cutoff, quantiles):
    # Application values are not used when validating a paired fit.
    if (not isinstance(observed, xr.DataArray) or earlier.sizes['time'] < max(20, 2 * quantiles)
            or earlier.time.values[-1] >= cutoff or not np.isfinite(observed).all()
            or np.any(np.ptp(earlier.values,axis=0) < .01) or np.any(np.ptp(observed.values,axis=0) < .01)):
        raise ValueError('Grid-gap quantile adjustment needs enough varying genuine matched earlier observations at every grid centre')


def verify_complete_earlier_rain_year(estimated, measured, variable):
    """Validate true supporting calendar days and observed nonnegative rain, not invented widths."""
    import pandas as pd
    from .prior_graph_replay import _bounds

    edges = _bounds(estimated, variable)
    actual = _bounds(measured, variable)
    values = measured[variable]
    first, last = (pd.Timestamp(t) for t in (edges[0, 0], edges[-1, 1]))
    if (actual is None or not np.array_equal(edges, actual) or first.month != 1 or first.day != 1
            or last.month != 1 or last.day != 1 or not 1 <= last.year-first.year <= 3
            or not np.isfinite(values).all() or bool((values < 0).any())):
        raise ValueError('Nearest monthly prior needs one to three complete earlier UTC calendar years on the actual independent nonnegative rain supports')
    total = values.groupby('time.month').sum('time')
    if not bool((total > 0).all()):
        raise ValueError('Nearest monthly prior needs positive independent measured precipitation across each fitted month/centre')
    return dict(complete_historical_calendar_years=last.year-first.year, actual_historical_utc_days=len(edges))
