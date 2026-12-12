"""Checked non-imputing model-spike screening before prior station fitting."""
import numpy as np

from .station_grid_fusion import _daily

OPERATION = 'quality.robust_spike_mask'
CONSUMERS = frozenset({'fusion.station_grid_ratio', 'fusion.station_grid_affine'})
VETTED = (6., 8.5, 10., 12.)


def checked_settings(parameters, sampling):
    k = parameters.get('k_sigma', 8.5)
    if (set(parameters) - {'k_sigma', 'clip_mode'} or type(k) not in (int, float) or k not in VETTED
            or parameters.get('clip_mode', 'nan') != 'nan' or sampling != 'nearest'):
        raise ValueError('Station prior may replay spike quarantine only (NaN), not replacement, on original model centres')
    return float(k)


def validate_native(raw, variable):
    from .station_grid_workflow import check_projection_grid

    field = raw[variable]
    if field.size > 2_000_000:
        raise ValueError('Native station spike-screening exceeds the bounded model volume')
    raw = check_projection_grid(raw, variable)
    field = raw[variable]
    _daily(raw, variable)
    edge = raw.time_bounds.values[:, 0]
    if (field.attrs.get('spatial_semantics') != 'grid_estimate'
            or field.attrs.get('recovery_mask') or field.attrs.get('estimate_kind')
            or not np.array_equal(edge, edge.astype('datetime64[D]'))
            or not np.isfinite(field).all()):
        raise ValueError('Spike screening needs original finite uncalibrated model-centre precipitation on complete UTC days')
    return raw


def prove_screen(raw, actual, target, variable, k, *, application):
    field, screened = raw[variable], actual[variable]
    stamp = ('units', 'physical_variable', 'physical_definition', 'temporal_semantics', 'spatial_semantics')
    if (field.dims != screened.dims or not np.array_equal(raw.time_bounds, actual.time_bounds)
            or any(not field.indexes[key].equals(screened.indexes[key]) for key in field.dims)
            or any(field.attrs.get(key) != screened.attrs.get(key) for key in stamp)
            or raw.attrs.get('source_id') != actual.attrs.get('source_id')):
        raise ValueError('Spike screening cannot alter original model support, source, daily clock or units')
    x, y = field.values, screened.values
    q25, centre, q75 = np.percentile(x, (25, 50, 75))
    scale = max(1.4826 * np.median(np.abs(x - centre)), 0.7413 * (q75 - q25), 1e-9)
    quarantine = np.abs(x - centre) > k*scale
    if not np.array_equal(np.isnan(y), quarantine) or not np.array_equal(x[~quarantine], y[~quarantine]):
        raise ValueError('Actual spike output must quarantine only the checked model cells and not replace others')
    pos = [np.flatnonzero(np.isclose(raw[axis], float(target[axis].item()), atol=1e-8, rtol=0))
           for axis in ('lat', 'lon')]
    if any(len(p) != 1 for p in pos):
        raise ValueError('Replay spike screening needs the verified gauge at an actual original model centre')
    row, col = (int(p[0]) for p in pos)
    selected = raw.indexes['time'].get_indexer(target.time.values)
    if ((selected < 0).any() or not np.array_equal(raw.time_bounds.values[selected], target.time_bounds)):
        raise ValueError('Spike screening needs actual station/model daily endpoints and labels to agree')
    available = np.isfinite(target[variable].values[:, 0, 0])
    excluded = quarantine[selected, row, col]
    if application and np.any(excluded & ~available):
        raise ValueError('A screened model spike cannot fill a missing measured station day; independent background required')
    return dict(model_cells_quarantined=int(quarantine.sum()),
                matched_station_days_with_screened_model=int(excluded.sum()),
                median_imputation=False, measured_values_never_changed=True)
