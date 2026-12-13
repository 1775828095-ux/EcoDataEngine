"""Registered station/grid edges with chronological, branch-specific historical replay."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .station_grid_fusion import (GRID_SUPPORTS, STATION_GRID_ALGORITHMS, _daily,
                                  canonical_daily_bounds, check_daily_station_parent, declared_utc_day, station_identity,
                                  _VERIFIED_MEDIAN_COVARIATE, _VERIFIED_EXTREMA_COVARIATES, _MEDIAN_STATION_CONSUMERS)
from .station_grid_weighted_replay import (
    WEIGHTED_BACKGROUND, prove_native_weighted_result, review_native_weighted_pair, validate_weighted_prefix,
)

SCOPE = '_station_grid_workflow'
PREFIX = '_station_grid_prefix'
_DAILY_MEASURED_FILL = {'reconstruction.daily_nearest', 'reconstruction.daily_ffill',
                        'reconstruction.daily_linear'}
NONNEGATIVE_PROJECTION = 'constraint.series_nonnegative'
RASTER_NONNEGATIVE_PROJECTION = 'raster_task.nonnegative'
MEDIAN_COVARIATE = 'spatial.xarray_median'
MEAN_COVARIATE = 'spatial.xarray_mean'
_EXTREMA_PAIRS = {('spatial.xarray_min', 'fusion.station_grid_monthly_ratio'): 'min',
                  ('spatial.xarray_min', 'fusion.station_grid_affine'): 'min',
                  ('spatial.xarray_max', 'fusion.station_grid_affine'): 'max',
                  ('spatial.xarray_max', 'fusion.station_grid_monthly_ratio'): 'max'}
LEGACY_CONSERVATIVE = 'spatial.conservative'
PROJECT_COVARIATE = 'bridge.reproject_crs'
_MODEL_PROVENANCE = {'model', 'simulation', 'historical_simulation', 'forecast', 'model_estimate'}
_DERIVED_POINT = STATION_GRID_ALGORITHMS | {'fusion.series_missing_fallback'} | _DAILY_MEASURED_FILL
_FIXED_PRECALIBRATIONS = {'bias.prior_series_ratio', 'bias.prior_series_monthly_ratio'}
_CENTRE_REGRID = {'spatial.nearest', 'spatial.bilinear', 'spatial.regrid.nearest', 'spatial.regrid.bilinear'}
_REPLAYABLE = _CENTRE_REGRID | {'spatial.regrid.conservative', 'fusion.primary_weighted_mean',
                              'bridge.grid_to_points', 'units.harmonize', WEIGHTED_BACKGROUND} | _FIXED_PRECALIBRATIONS
_METADATA = ('units', 'physical_variable', 'physical_definition', 'temporal_semantics', 'spatial_semantics')


def native_geometry_path(graph):
    """Only route-specific auto-binding; no geometric resources guessed elsewhere."""
    from .station_grid_native_cubic import A as CUBIC, B as CUBIC_CONSUMERS

    nodes=graph['nodes']
    if len(nodes)!=2:
        return None
    a,b=nodes
    pair=(a['algorithm'],b['algorithm'])
    if (b['id']!=graph['output'] or len(a['parents'])!=1 or not a['parents'][0].startswith('source:')
            or a['parameters'] or len(b['parents'])!=2 or b['parents'][0]!=a['id']
            or not b['parents'][1].startswith('source:') or b['parents'][1]==a['parents'][0]
            or b['parameters'].get('sampling','nearest')!='nearest'):
        return None
    if ((pair[0]==CUBIC and pair[1] in CUBIC_CONSUMERS)
            or (pair[0]==MEDIAN_COVARIATE and pair[1] in _MEDIAN_STATION_CONSUMERS)
            or pair in {(MEAN_COVARIATE,'fusion.station_grid_ratio'),
                        (MEAN_COVARIATE,'fusion.station_grid_affine'),
                        ('spatial.xarray_min','fusion.station_grid_affine'),
                        ('spatial.xarray_max','fusion.station_grid_monthly_ratio')}):
        return pair[0]
    return None


def _point_parent(algorithm, params):
    if algorithm in STATION_GRID_ALGORITHMS:
        return 1
    if algorithm in _DAILY_MEASURED_FILL:
        # The caller still checks the original measured source, exact day
        # intervals and every retained value before B may use the point result.
        return 0
    if algorithm == 'fusion.series_missing_fallback':
        i = params.get('primary_index')
        if type(i) is int and i in (0, 1):
            return i
    raise ValueError('Station-grid point input must be the original measured gauge or verified missing-only point output')


def _point_root(ref, nodes, *, algorithm, parents, parameters, source):
    seen = set()
    while ref in nodes and not source(ref):
        if ref in seen or algorithm(ref) not in _DERIVED_POINT:
            raise ValueError('Sampled grid, spatial extrema and corrected model values cannot be the measured station parent')
        seen.add(ref)
        ref = parents(ref)[_point_parent(algorithm(ref), parameters(ref))]
    if not source(ref):
        raise ValueError('Missing original measured station source')
    return ref


def public_station_grid_roles(graph):
    nodes = {n['id']: n for n in graph['nodes']}
    result = {}
    for n in graph['nodes']:
        if n['algorithm'] not in STATION_GRID_ALGORITHMS:
            continue
        if len(n['parents']) != 2:
            raise ValueError('Station-grid fusion needs background first, station or verified point product second')
        background, point = n['parents']
        gauge = _point_root(point, nodes, algorithm=lambda key: nodes[key]['algorithm'],
                            parents=lambda key: nodes[key]['parents'], parameters=lambda key: nodes[key]['parameters'],
                            source=lambda key: key.startswith('source:'))
        result[n['id']] = (background, point, gauge)
    return result


def _source_index(row):
    name = row['parameters']['source']
    if not name.startswith('source') or not name[6:].isdigit():
        raise ValueError('Invalid actual application source index for station-grid replay')
    return int(name[6:])


def compile_station_grid_prefix(records, key):
    """Retain the actual resolved A branch (including approved conversion steps)."""
    background, point = records[key]['parents']
    gauge = _point_root(point, records, algorithm=lambda k: records[k]['operation'],
                        parents=lambda k: records[k]['parents'], parameters=lambda k: records[k]['parameters'],
                        source=lambda k: k in records and records[k]['operation'] == 'source')
    measured_fallback_index=None
    point_row=records[point]
    if (records[key]['operation'] in {'fusion.station_grid_monthly_ratio','fusion.station_grid_affine'}
            and point_row['operation']=='fusion.series_missing_fallback' and len(point_row['parents'])==2):
        fallback=records[point_row['parents'][1-_point_parent(point_row['operation'],point_row['parameters'])]]
        if fallback['operation']=='source':
            measured_fallback_index=_source_index(fallback)
    verify_derived_station = False
    cursor = point
    while cursor != gauge:
        part = records[cursor]
        verify_derived_station |= part['operation'] in _DAILY_MEASURED_FILL
        cursor = part['parents'][_point_parent(part['operation'], part['parameters'])]
    branch, values, query = {}, set(), set()
    visiting = set()
    def take(ref):
        if ref in branch:
            return
        if ref in visiting:
            raise ValueError('Invalid cycle in historical background replay')
        visiting.add(ref)
        row = records[ref]
        parents = row['parents']
        if row['operation'] == 'source':
            values.add(ref)
        elif row['operation'] == 'bridge.grid_to_points':
            take(parents[0])
            if len(parents) == 2:
                target = parents[1]
                if target != gauge:
                    raise ValueError('Grid-to-points query must be the actual checked station, not another estimate')
                query.add(target)
                branch[target] = records[target]
            if len(parents) > 2:
                raise ValueError('Only a checked single-station query is supported')
        else:
            for parent in parents:
                take(parent)
        branch[ref] = row
        visiting.remove(ref)
    take(background)
    if not values or gauge in values or len(branch) > 12:
        raise ValueError('Grid training needs a bounded background branch independent of the measured gauge')
    return dict(records=branch, sink=background, gauge=_source_index(records[gauge]),
                derived=point != gauge, verify_derived_station=verify_derived_station,
                measured_fallback=measured_fallback_index,
                consumer=records[key]['operation'],
                historical_indices=sorted(_source_index(records[r]) for r in values),
                geometry_indices=sorted(_source_index(records[r]) for r in query))


def _original_point(actual, raw, variable, derived):
    raw = check_daily_station_parent(raw, variable)
    if not derived:
        return raw
    actual = canonical_daily_bounds(actual)
    _daily(actual, variable)
    a, b = actual[variable], raw[variable]
    if (actual.attrs.get('source_id') != raw.attrs['source_id'] or
            station_identity(actual) != station_identity(raw) or any(a.attrs.get(k) != b.attrs.get(k) for k in _METADATA)
            or any(not a.indexes[k].equals(b.indexes[k]) for k in ('time', 'lat', 'lon'))
            or not np.array_equal(actual.time_bounds, raw.time_bounds)):
        raise ValueError('Actual upstream station point no longer preserves the original station and its daily support')
    present = b.notnull()
    if not np.array_equal(a.where(present).values, b.where(present).values, equal_nan=True):
        raise ValueError('Upstream point changed retained measured observations; cannot claim observation-preserving fill')
    actual = actual.copy()
    marker = variable + '__recovered'
    actual[marker] = (a.notnull() & b.isnull()).astype('uint8')
    actual[variable].attrs = dict(a.attrs, recovery_mask=marker)
    return actual


def check_projection_grid(dataset, variable):
    """Allow negatives only before explicitly requested clipping of original model-grid precipitation."""
    ds = canonical_daily_bounds(dataset)
    _daily(ds, variable, before_model_projection=True)
    declared_utc_day(ds, variable)
    field = ds[variable]
    if (field.attrs.get('spatial_semantics') not in GRID_SUPPORTS or
            min(field.sizes['lat'], field.sizes['lon']) < 2):
        raise ValueError('Nonnegative projection requires an actual rectilinear model grid, not a modeled station point')
    if any(ds[axis].dims != (axis,) or not np.isfinite(ds[axis].values).all() or
           not (np.all(np.diff(ds[axis].values) > 0) or np.all(np.diff(ds[axis].values) < 0))
           for axis in ('lat','lon')):
        raise ValueError('Nonnegative projection requires explicit unique monotonic model grid axes')
    provenance = {str(attrs[key]).strip().casefold() for attrs in (ds.attrs, field.attrs)
                  for key in ('source_role', 'ecodata_resource_provenance') if attrs.get(key)}
    if not provenance or not provenance <= _MODEL_PROVENANCE:
        raise ValueError('Nonnegative projection requires declared original model provenance; it never clips measured values')
    if (field.attrs.get('physical_variable') != 'precipitation_amount' or field.attrs.get('units') != 'mm/day'
            or field.attrs.get('temporal_semantics') != 'accumulation' or not field.attrs.get('physical_definition')):
        raise ValueError('Projection on a station-grid background requires declared daily precipitation amount in mm/day')
    if any(ds.attrs.get(key) for key in ('calibration_signature', 'bias_adjustment_applied', 'fusion_method')):
        raise ValueError('Nonnegative projection must start from the original uncalibrated model grid')
    return ds


def projection_binding(dataset):
    return (dataset.attrs.get('source_id'), dataset.attrs.get('workflow_member_token'),
            dataset.attrs.get('workflow_field_name'))


def is_scoped_station_grid_projection(context, *, raster=False):
    """The desktop bound one raw model member to the requested A, not a global flag."""
    if len(context.sources) != 1:
        return False
    scope = context.parameters.get(SCOPE) or {}
    key = 'reviewed_raster_model_projection' if raster else 'reviewed_model_projection'
    return projection_binding(context.sources[0].dataset) in scope.get(key, ())


def check_daily_raster_projection(dataset, variable):
    ds = check_projection_grid(dataset, variable)
    da = ds[variable]
    if (da.size > 2_000_000 or da.attrs.get('spatial_semantics') != 'grid_estimate'
            or da.attrs.get('recovery_mask') or 'grid_gap_recovered' in ds):
        raise ValueError('Daily raster clipping requires bounded original model-centre precipitation, not measured, areal or recovered data')
    return ds


def _projected_native_site(raw, gauge, variable, *, application):
    field = raw[variable]
    site = [np.flatnonzero(np.isclose(raw[axis].values, float(gauge[axis].item()), rtol=0, atol=1e-8))
            for axis in ('lat', 'lon')]
    if any(len(indexes) != 1 for indexes in site):
        raise ValueError('Daily raster clipping requires the verified gauge at an actual native model centre')
    row, col = (int(pos[0]) for pos in site)
    picks = raw.indexes['time'].get_indexer(gauge.time.values)
    if (picks < 0).any() or not np.array_equal(raw.time_bounds.values[picks], gauge.time_bounds):
        raise ValueError('Daily raster projection and observed gauge need identical actual UTC intervals')
    modified = field.values[picks, row, col] < 0.
    if application:
        modified &= np.isnan(gauge[variable].values[:, 0, 0])
    if not modified.any():
        raise ValueError('This daily raster projection does not correct an actual scoped gauge-centre background day')
    return int(modified.sum())


def _proof_of_projection(raw, result, variable):
    a, b = raw[variable], result[variable]
    if (a.dims != b.dims or any(not a.indexes[key].equals(b.indexes[key]) for key in a.dims) or
            any(a.attrs.get(k) != b.attrs.get(k) for k in _METADATA) or
            not np.array_equal(raw.time_bounds, result.time_bounds)):
        raise ValueError('Model clipping cannot change the declared daily or spatial support')
    count = 0
    for start in range(0, a.sizes['time'], 64):
        block = slice(start, start + 64)
        before, projected = a.isel(time=block).values, b.isel(time=block).values
        if not np.array_equal(np.maximum(before, 0), projected, equal_nan=True):
            raise ValueError('Actual current or historic A output is not the exact nonnegative clipping of that model')
        count += int(np.count_nonzero(before < 0))
    return count


def _checked_history(original, history, variable, cutoff, *, projection=False, reproject=False):
    original, history = map(canonical_daily_bounds, (original, history))
    for ds in (original, history):
        if projection:
            check_projection_grid(ds, variable)
        elif reproject:
            _checked_projected_model_grid(ds, variable)
        else:
            _daily(ds, variable)
            declared_utc_day(ds, variable)
        if ds[variable].attrs.get('spatial_semantics') not in GRID_SUPPORTS:
            raise ValueError('Background replay requires actual declared cell means or supported gridded estimates')
    identity = original.attrs.get('source_id')
    if (not identity or history.attrs.get('source_id') != identity or
            history.attrs.get('ecodata_resource_for') != identity or
            history.attrs.get('ecodata_resource_variable') not in (None, variable) or
            str(history.attrs.get('split', '')).casefold() not in {'train', 'training', 'development'}):
        raise ValueError('Historical background is not a declared earlier training file of this actual source')
    if any(history.attrs.get(k) for k in ('calibration_signature', 'fusion_method', 'bias_adjustment_applied')):
        raise ValueError('Historical simulation must begin before the same processing, not with a pre-corrected substitute')
    axes = ('y','x') if reproject else ('lat','lon')
    if any(original[variable].attrs.get(k) != history[variable].attrs.get(k) for k in _METADATA) or any(
            not np.array_equal(original[k], history[k]) for k in axes):
        raise ValueError('Original and earlier grid files disagree in physical support, units or coordinates')
    if reproject:
        from pyproj import CRS

        if not CRS.from_user_input(original.attrs['crs']).equals(CRS.from_user_input(history.attrs['crs'])):
            raise ValueError('Original and earlier projected model grids must use the same explicit CRS')
    if 'split' in history and not set(np.asarray(history.split.values).astype(str).ravel()) <= {
            'train', 'training', 'development'}:
        raise ValueError('Earlier grid history contains non-training rows')
    if pd.Timestamp(history.time_bounds.values[-1, 1]) > cutoff:
        raise ValueError('Earlier grid history overlaps the original application period')
    if end := history.attrs.get('training_end'):
        published = pd.to_datetime(end, errors='coerce')
        if pd.isna(published) or not pd.Timestamp(history.time_bounds.values[-1, 0]) <= published < cutoff:
            raise ValueError('Reported earlier grid training end conflicts with the original intervals')
    return history


def _checked_projected_model_grid(ds, variable):
    """Only original intensive centre estimates on explicit regular projected metre axes."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError
    from ecodata.spatial.regridding import requires_total_conservation
    from .prior_graph_replay import _center_bounds

    _daily(ds, variable, projected_model=True)
    declared_utc_day(ds, variable)
    try:
        crs = CRS.from_user_input(ds.attrs.get('crs'))
    except (TypeError, ValueError, CRSError) as error:
        raise ValueError('Station-grid CRS replay needs the explicit projected model CRS') from error
    if not crs.is_projected or not all(axis.unit_conversion_factor == 1 for axis in crs.axis_info):
        raise ValueError('Station-grid CRS replay needs actual projected metre axes, not relabelled degrees')
    field = ds[variable]
    claims = {str(attrs[key]).strip().casefold() for attrs in (ds.attrs, field.attrs)
              for key in ('source_role', 'ecodata_resource_provenance') if attrs.get(key)}
    if (not claims or not claims <= _MODEL_PROVENANCE or field.attrs.get('spatial_semantics') != 'grid_estimate'
            or requires_total_conservation(ds, variable)):
        raise ValueError('Nearest CRS replay is only verified on original intensive model estimates, not area means, totals or observations')
    for axis in ('y', 'x'):
        if (axis not in ds.coords or ds[axis].dims != (axis,)
                or ds[axis].attrs.get('standard_name') != f'projection_{axis}_coordinate'
                or ds[axis].attrs.get('units') not in ('m','metre','meter')
                or not np.all(np.diff(ds[axis].values) > 0)):
            raise ValueError('Station-grid CRS replay requires declared increasing x/y projection coordinates in metres')
        _center_bounds(ds, axis)
    return crs


def _checked_warped_model(raw, actual, gauge, variable):
    """Check the actual registered output geometry against the native metric envelope."""
    from pyproj import CRS, Transformer
    from rasterio.warp import calculate_default_transform
    from .prior_graph_replay import _center_bounds

    native = _checked_projected_model_grid(raw, variable)
    _daily(actual, variable)
    declared_utc_day(actual, variable)
    if actual[variable].attrs.get('spatial_semantics') != 'grid_estimate':
        raise ValueError('Warped station background must remain an intensive model estimate')
    y, x = (_center_bounds(raw, axis) for axis in ('y','x'))
    x0, x1, y0, y1 = x[0,0], x[-1,1], y[0,0], y[-1,1]
    wgs84 = CRS.from_epsg(4326)
    transform, w, h = calculate_default_transform(native, wgs84, len(x), len(y), x0, y0, x1, y1)
    expected = {
        'lon': transform.c + (np.arange(w) + .5) * transform.a,
        'lat': (transform.f + (np.arange(h) + .5) * transform.e)[::-1],
    }
    if any(actual[axis].shape != centers.shape or not np.allclose(actual[axis].values, centers, rtol=0, atol=1e-9)
           for axis, centers in expected.items()):
        raise ValueError('Actual station background does not match the checked metric-to-WGS84 warped geometry')
    estimator = Transformer.from_crs(wgs84, native, always_xy=True)
    station_lon, station_lat = float(gauge.lon.item()), float(gauge.lat.item())
    xx, yy = estimator.transform(station_lon, station_lat)
    if not (x0 <= xx <= x1 and y0 <= yy <= y1):
        raise ValueError('Measured station is outside the verified native projected model coverage')


def _checked_centre_target(raw, regridded, target):
    """Nearest/bilinear transfer requires actual target axes in the native geographic CRS."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        source_crs = CRS.from_user_input(raw.attrs.get('crs'))
        target_crs = CRS.from_user_input(target.attrs.get('crs'))
        actual_crs = CRS.from_user_input(regridded.attrs.get('crs'))
    except (TypeError, ValueError, CRSError) as error:
        raise ValueError('Station-grid centre replay requires a declared checked target CRS') from error
    if not (source_crs == target_crs == actual_crs):
        raise ValueError('Station-grid centre replay target CRS differs; nearest/bilinear does not reproject')
    if any(axis not in regridded.coords or axis not in target.coords
           or not np.array_equal(regridded[axis].values, target[axis].values) for axis in ('lat', 'lon')):
        raise ValueError('Actual station-grid background does not match the checked target geometry')


def _checked_modeled_samples(raw, result, geometry, variable, *, center_mean=False, extremum=None, gauge=None):
    """Check exact complete modeled sample bins; no sensor values or spherical area claims."""
    from .prior_graph_replay import _center_bounds

    src, dst = raw[variable], result[variable]
    claims = {str(attrs[key]).strip().casefold() for attrs in (raw.attrs, src.attrs)
              for key in ('source_role', 'ecodata_resource_provenance') if attrs.get(key)}
    if center_mean:
        if (not claims or not claims <= _MODEL_PROVENANCE
                or src.attrs.get('spatial_semantics') != 'grid_estimate'
                or dst.attrs.get('spatial_semantics') != 'grid_estimate'
                or src.attrs.get('spatial_statistic') or dst.attrs.get('spatial_statistic')
                or result.attrs.get('algorithm_id') != MEAN_COVARIATE):
            raise ValueError('Station sample mean must average original model centre estimates, not cell means or observations')
    elif extremum is not None:
        if (extremum not in ('min','max') or gauge is None or not claims or not claims <= _MODEL_PROVENANCE
                or src.attrs.get('spatial_semantics') != 'cell_mean'
                or src.attrs.get('spatial_statistic') not in (None,'mean')
                or dst.attrs.get('spatial_semantics') != 'cell_' + extremum
                or dst.attrs.get('spatial_statistic') != extremum
                or result.attrs.get('algorithm_id') != 'spatial.xarray_' + extremum
                or src.attrs.get('recovery_mask')
                or any(raw.attrs.get(k) for k in ('calibration_signature','fusion_method','bias_adjustment_applied'))):
            raise ValueError('Station predictor must be the actual extremum of original modeled cell means, not a measurement or newly inferred area value')
    elif (src.attrs.get('spatial_semantics') != 'cell_mean' or not claims or not claims <= _MODEL_PROVENANCE
            or dst.attrs.get('spatial_semantics') != 'cell_median'
            or dst.attrs.get('spatial_statistic') != 'median'
            or result.attrs.get('algorithm_id') != MEDIAN_COVARIATE):
        raise ValueError('Station ratio median covariate must be an actual median of original model-cell means')
    statistic = extremum or ('sample mean' if center_mean else 'median')
    if geometry is None:
        raise ValueError(f'Station {statistic} covariate requires explicitly checked nested target geometry')
    _checked_centre_target(raw, result, geometry)
    windows, factors = {}, {}
    for axis in ('lat', 'lon'):
        for obj in (raw, geometry):
            decl = obj[axis].attrs.get('bounds') or obj[axis].encoding.get('bounds')
            if decl not in obj or not np.all(np.diff(obj[axis].values) > 0):
                raise ValueError(f'Model {statistic} replay requires explicit increasing native and target cell boundaries')
        prior, target = _center_bounds(raw, axis), _center_bounds(geometry, axis)
        fine_edges = np.r_[prior[:, 0], prior[-1, 1]]
        coarse_edges = np.r_[target[:, 0], target[-1, 1]]
        indices = np.searchsorted(fine_edges, coarse_edges - 1e-9)
        if (np.any(indices >= len(fine_edges)) or
                not np.allclose(fine_edges[indices], coarse_edges, rtol=0, atol=1e-9)
                or np.any(np.diff(indices) != indices[1] - indices[0]) or indices[1] - indices[0] < 2):
            raise ValueError(f'Model {statistic} replay requires complete nested target cells without padding or extrapolation')
        windows[axis] = slice(indices[0], indices[-1])
        factors[axis] = indices[1] - indices[0]
        if gauge is not None:
            loc=float(gauge[axis].item())
            centers=np.asarray(geometry[axis].values)
            inside=np.flatnonzero((target[:,0] + 1e-9 < loc) & (loc < target[:,1] - 1e-9))
            if (loc < centers[0] or loc > centers[-1]):
                raise ValueError(f'Station outside known grid centres; no {statistic} extrapolation')
            distances=abs(centers-loc)
            nearest=np.flatnonzero(np.isclose(distances,distances.min(),rtol=0,atol=1e-9))
            if not np.array_equal(nearest,inside) or len(inside) != 1:
                raise ValueError(f'{statistic.capitalize()} station predictor needs an unambiguous inside one native-derived target cell')
    for first in range(0, src.sizes['time'], 64):
        time = slice(first, first + 64)
        fine = src.isel(time=time, **windows).values
        shape = (fine.shape[0], dst.sizes['lat'], factors['lat'], dst.sizes['lon'], factors['lon'])
        reducer = {'min':np.min,'max':np.max}[extremum] if extremum else (np.mean if center_mean else np.median)
        expected = reducer(fine.reshape(shape), axis=(2, 4))
        actual = dst.isel(time=time).values
        if not np.isfinite(expected).all() or not np.allclose(expected, actual, rtol=1e-9, atol=1e-10):
            raise ValueError(f'Actual modeled {statistic} must be the exact complete-cell {statistic} before station fitting')


def _checked_conservative_footprint(raw, previous, product, target, variable):
    """Check true area support against the registered regular-cell conservative operator."""
    from pyproj import CRS
    from .prior_graph_replay import _center_bounds

    if target is None or not target.attrs.get('crs') or CRS.from_user_input(target.attrs['crs']) != CRS.from_epsg(4326):
        raise ValueError('Conservative station-grid replay requires explicit checked geographic target geometry')
    if any(ds[variable].attrs.get('spatial_semantics') != 'cell_mean' for ds in (raw, previous, product)):
        raise ValueError('Conservative station-grid replay requires actual declared area means, never station points')
    for axis in ('lat', 'lon'):
        if any(axis not in ds.coords for ds in (raw, previous, product, target)):
            raise ValueError('Conservative station-grid replay needs all actual rectilinear axes')
        current, historical, desired = (_center_bounds(ds, axis) for ds in (raw, previous, target))
        final = _center_bounds(product, axis, generated=True)
        if (not np.array_equal(target[axis].values, product[axis].values)
                or not np.allclose(final, desired, rtol=0, atol=1e-9)
                or not np.allclose(current, historical, rtol=0, atol=1e-9)):
            raise ValueError('Conservative station-grid replay needs the actual same earlier and current cell footprints')
        if desired[0, 0] < current[0, 0] - 1e-9 or desired[-1, 1] > current[-1, 1] + 1e-9:
            raise ValueError('Conservative station-grid replay cannot create areal support outside the source envelope')


def _keep_bounds(artifact, anchor):
    """Restore bounds only where an allowlisted operator left the actual clock exactly unchanged."""
    anchor = canonical_daily_bounds(anchor)
    if 'time' not in artifact.coords or not np.array_equal(artifact.time.values, anchor.time.values):
        raise ValueError('Station/grid background replay changed the daily clock')
    declared = artifact.time.attrs.get('bounds', 'time_bounds')
    if declared in artifact:
        artifact = canonical_daily_bounds(artifact)
    if 'time_bounds' in artifact:
        if not np.array_equal(artifact.time_bounds, anchor.time_bounds):
            raise ValueError('Station/grid background changed the declared day intervals')
        return artifact
    return artifact.assign(time_bounds=anchor.time_bounds).assign_coords(time=artifact.time.assign_attrs(bounds='time_bounds'))


def _sampled_grid(ds, raw, point, variable, method):
    """Accept bridge output only at its actual checked query, explicitly model-side."""
    a = ds[variable]
    if a.dims not in (('time', 'point'), ('point', 'time')) or ds.sizes['point'] != 1:
        raise ValueError('The actual grid_to_points result must contain exactly one model query')
    query = [float(ds.lat.item()), float(ds.lon.item())]
    if not np.allclose(query, [float(point.lat.item()), float(point.lon.item())], atol=1e-8, rtol=0):
        raise ValueError('The actual grid_to_points query differs from the original measured station')
    support = raw[variable].attrs.get('spatial_semantics')
    sampled_support = a.attrs.get('spatial_semantics')
    if support not in GRID_SUPPORTS:
        raise ValueError('The sampled model value has no supported original grid semantics')
    if sampled_support == 'point_estimate':
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        # Only the replay-verified GridToPoints result can act as an empirical
        # prior model covariate. A singleton layout does not restore areal
        # support or turn the sampled value into a station measurement.
        if support != 'cell_mean' or any(
                meta.get('point_sampling_original_areal_support') != support
                or meta.get('areal_support_status') != UNVERIFIED_CENTRE_SUPPORT
                or meta.get('source_role') != 'model_estimate' for meta in (ds.attrs, a.attrs)):
            raise ValueError('The sampled point estimate lacks its verified native area and model provenance')
        support = 'grid_estimate'
    elif sampled_support not in {*GRID_SUPPORTS, 'point'}:
        raise ValueError('The sampled model value has no supported original grid semantics')
    values = a.transpose('time', 'point').values[:, :, None]
    sampled = xr.Dataset({variable: (('time', 'lat', 'lon'), values, dict(a.attrs, spatial_semantics=support))},
                         coords={'time': ds.time, 'lat': [query[0]], 'lon': [query[1]]},
                         attrs=dict(ds.attrs, spatial_semantics=support) if sampled_support == 'point_estimate' else ds.attrs)
    sampled['time_bounds'] = ds.time_bounds
    sampled.attrs.update(geometry_kind='extracted_cell_series', pixel_selection='verified_grid_to_points',
                         extraction_evidence='Actual grid_to_points parent replayed on earlier same-source grid',
                         grid_to_points_method=method, extraction_latitude=query[0], extraction_longitude=query[1])
    return sampled


def bind_station_grid_parent(context, executor, prefix):
    """Resolve B's scientific input from its real application parents, never from scoring labels."""
    from .autonomous_decision import Executor

    scope = executor.context.parameters[SCOPE]
    v = context.variable
    raw_sources = tuple(s.dataset for s in executor.context.sources)
    gauge = prefix['gauge']
    raw_point = raw_sources[gauge]
    point = _original_point(context.sources[1].dataset, raw_point, v, prefix['derived'])
    observed_fallback_proof=None
    if isinstance(fallback_index:=prefix.get('measured_fallback'),int):
        from .station_fallback import observed_continuation

        point,observed_fallback_proof=observed_continuation(point,raw_point,raw_sources[fallback_index],v)

    if prefix['verify_derived_station']:
        from .station_series import station_target_from_dataset

        station_target_from_dataset(raw_point, v)
    if prefix['derived'] and not bool(point[v].isnull().any()):
        params = dict(context.parameters, _station_grid_no_new_information=
                      'Actual upstream point already has no missing values; no new station estimate applied')
        return replace(context, sources=(context.sources[0], EcoDataBundle(point, context.sources[1].history)),
                       parameters=params)
    grid = context.sources[0].dataset
    actual_records = prefix['records']
    operators = [row['operation'] for row in actual_records.values() if row['operation'] != 'source']
    from . import station_grid_range_replay as declared_range
    from . import station_grid_areal_quantile as area_quantile

    joint_quantile=(operators[0] if len(operators)==1 and area_quantile.accepts(operators[0],prefix['consumer'])
                    and scope.get(area_quantile.STORAGE) else None)
    if joint_quantile:
        expected_sampling='bilinear' if joint_quantile==area_quantile.DYNAMIC else 'nearest'
        if (len(prefix['historical_indices'])!=1 or prefix['derived']
                or context.parameters.get('sampling','nearest')!=expected_sampling
                or executor.context.parameters.get('target_grid') is not None):
            raise ValueError('Areal quantile needs one original native area model and distinct exact original gauge')
        area_fit,area_proof=area_quantile.inputs(executor.context,prefix['historical_indices'][0],gauge,joint_quantile,prefix['consumer'])

    range_projection=(operators==[declared_range.OPERATION] and prefix['consumer'] in declared_range.CONSUMERS)
    range_monthly=range_projection and prefix['consumer']=='fusion.station_grid_monthly_ratio'
    if range_projection:
        range_bounds=declared_range.settings(actual_records[prefix['sink']]['parameters'])
        if (len(prefix['historical_indices'])!=1 or context.parameters.get('sampling','nearest')!='nearest'
                or executor.context.parameters.get('target_grid') is not None):
            raise ValueError('Daily declared station range requires one original model and native nearest site, never a changed geometry')
    from . import station_grid_exact_selection as exact_selection

    label_selection=operators==[exact_selection.OPERATION] and prefix['consumer'] in exact_selection.CONSUMERS
    if label_selection and (len(prefix['historical_indices'])!=1
            or set(actual_records[prefix['sink']]['parameters'])!={'timestamps'}
            or context.parameters.get('sampling','nearest')!='nearest'
            or executor.context.parameters.get('target_grid') is not None):
        raise ValueError('Exact model day selection for station fitting requires one original native grid and a fixed actual clock')
    raster_projection = (operators == [RASTER_NONNEGATIVE_PROJECTION]
                         and prefix['consumer'] in {'fusion.station_grid_ratio', 'fusion.station_grid_affine',
                                                    'fusion.station_grid_monthly_ratio'}
                         and context.parameters.get('sampling', 'nearest') == 'nearest')
    monthly_raster_projection = raster_projection and prefix['consumer'] == 'fusion.station_grid_monthly_ratio'
    projection = operators == [NONNEGATIVE_PROJECTION] or raster_projection
    from .station_grid_area_affine import (A as AREA_AFFINE, B as STATION_AFFINE, CONSUMERS as AREA_CONSUMERS,
                                          MONTHLY_CONSUMER as AREA_MONTHLY, verify_fixed_area_affine,
                                          verify_live_affine_field)

    areal_affine = operators == [AREA_AFFINE] and prefix['consumer'] in AREA_CONSUMERS
    areal_monthly = areal_affine and prefix['consumer'] == AREA_MONTHLY
    areal_ratio = areal_affine and prefix['consumer'] != STATION_AFFINE
    median_covariate = operators == [MEDIAN_COVARIATE]
    mean_covariate = operators == [MEAN_COVARIATE]
    legacy_conservative = operators == [LEGACY_CONSERVATIVE]
    from . import legacy_daily_conservative_station as exact_native_area

    verified_legacy_conservative=(legacy_conservative and
        executor.context.parameters.get(exact_native_area.KEY) is exact_native_area.TOKEN)
    reproject_covariate = operators == [PROJECT_COVARIATE]
    from .station_grid_nearest_gap import check_route, gap_proof

    sampling = context.parameters.get('sampling', 'nearest')
    scoped_median = median_covariate and prefix['consumer'] in _MEDIAN_STATION_CONSUMERS
    if scoped_median and (sampling!='nearest' or len(prefix['historical_indices'])!=1 or
                          actual_records[prefix['sink']]['parameters']):
        raise ValueError('Native median station needs one original grid, exact nested median and nearest station sampling')
    median_monthly = scoped_median and prefix['consumer']=='fusion.station_grid_monthly_ratio'
    extremum = _EXTREMA_PAIRS.get((operators[0],prefix['consumer'])) if len(operators) == 1 else None
    if extremum is not None and (sampling != 'nearest' or len(prefix['historical_indices']) != 1 or
                                 actual_records[prefix['sink']]['parameters']):
        raise ValueError('Station model extrema need one original grid, exact reducer and nearest station sampling')
    extrema_monthly = extremum is not None and prefix['consumer']=='fusion.station_grid_monthly_ratio'
    from . import station_grid_native_cubic as native_cubic

    centre_cubic=(operators==[native_cubic.A] and prefix['consumer'] in native_cubic.B)
    centre_cubic_monthly=centre_cubic and prefix['consumer']=='fusion.station_grid_monthly_ratio'
    if centre_cubic and (sampling!='nearest' or len(prefix['historical_indices'])!=1 or
                         actual_records[prefix['sink']]['parameters']):
        raise ValueError('Native cubic station route needs one unchanged finite kernel, one original grid and the actual station centre')
    nearest_gap = check_route(prefix, operators, sampling)
    from . import station_grid_cubic_gap as cubic

    cubic_gap = cubic.check_route(prefix, operators, sampling)
    cubic_monthly = cubic_gap and prefix['consumer'] == 'fusion.station_grid_monthly_ratio'
    linear_gap = cubic.check_route(prefix, operators, sampling, method='linear')
    linear_monthly = linear_gap and prefix['consumer'] == 'fusion.station_grid_monthly_ratio'
    nearest_monthly = nearest_gap and prefix['consumer'] == 'fusion.station_grid_monthly_ratio'
    bounded_nearest = nearest_gap and prefix['consumer'] in {
        'fusion.station_grid_affine', 'fusion.station_grid_monthly_ratio'}

    from . import station_grid_semantic_day as semantic_day

    daily_aggregation = semantic_day.check_route(prefix, operators)
    from . import station_grid_spike_replay as spike

    spike_screen = operators == [spike.OPERATION] and prefix['consumer'] in spike.CONSUMERS
    if spike_screen:
        spike_k = spike.checked_settings(actual_records[prefix['sink']]['parameters'], sampling)
    from . import station_grid_nearest_day as nearest_day

    daily_selection = operators == [nearest_day.OPERATION] and prefix['consumer'] == nearest_day.CONSUMER
    if daily_selection and (len(prefix['historical_indices']) != 1 or sampling != 'nearest'
                            or actual_records[prefix['sink']]['parameters']):
        raise ValueError('Daily nearest station replay needs one original model, exact UTC labels and a native nearest station sample')
    unsupported = set(operators) - _REPLAYABLE
    if unsupported and not (projection or range_projection or label_selection or areal_affine or median_covariate or mean_covariate or extremum or reproject_covariate
                            or legacy_conservative or centre_cubic or joint_quantile or nearest_gap or cubic_gap or linear_gap or daily_aggregation or spike_screen or daily_selection):
        raise ValueError('No scientifically verified same-support history replay for: ' + ', '.join(sorted(unsupported)))
    if 'bridge.grid_to_points' in operators and actual_records[prefix['sink']]['operation'] != 'bridge.grid_to_points':
        raise ValueError('A sampled grid can enter station fusion only as the explicit model covariate')
    indexes = prefix['historical_indices']
    weighted = validate_weighted_prefix(actual_records, prefix['sink'], operators, indexes)
    if len({raw_sources[i].attrs.get('source_id') for i in indexes + [gauge]}) != len(indexes) + 1:
        raise ValueError('Numerical backgrounds and measured station must have distinct original source identities')
    if (claimed_grid := raw_point.attrs.get('ecodata_resource_for')) and claimed_grid not in {
            raw_sources[i].attrs.get('source_id') for i in indexes}:
        raise ValueError('The application gauge is explicitly associated with a different background source')

    station_record = scope['station'].get(gauge)
    missing = [i for i in indexes if i not in scope['historical']]
    for i in indexes + [gauge]:
        if issue := scope.get('issues', {}).get(i):
            raise ValueError(issue)
    if not station_record or missing:
        raise ValueError('Missing checked earlier station/grid files: ' +
                         ', '.join(([f'station source:{gauge}'] if not station_record else []) +
                                   [f'grid source:{i}' for i in missing]))
    target = check_daily_station_parent(station_record['dataset'], v, prior=True)
    if prefix['verify_derived_station']:
        station_target_from_dataset(target, v)
    if station_identity(target) != station_identity(raw_point):
        raise ValueError('Earlier measured reference is from a different physical station')
    if any(scope['start'].get(i) is None for i in indexes + [gauge]):
        raise ValueError('Cannot prove earlier resources precede the original daily application')
    start = min(scope['start'][i] for i in indexes + [gauge])
    projection_role = 'reviewed_raster_model_projection' if raster_projection else 'reviewed_model_projection'
    if projection and (len(indexes) != 1 or projection_binding(raw_sources[indexes[0]]) not in
                       scope.get(projection_role, ())):
        raise ValueError('Same-prefix clipping must be one reviewed deterministic operator on one original model grid')
    if range_projection and (projection_binding(raw_sources[indexes[0]]),range_bounds) not in scope.get(declared_range.BINDING,()):
        raise ValueError('Declaring a range is not approval of an unrelated or previously processed model member')
    if reproject_covariate:
        p = actual_records[prefix['sink']]['parameters']
        if (len(indexes) != 1 or p.get('target_crs') != 'EPSG:4326' or p.get('resampling') != 'nearest'
                or executor.context.parameters.get('target_grid') is not None or context.parameters.get('sampling','nearest') != 'nearest'):
            raise ValueError('Use one explicit metre-to-EPSG:4326 nearest CRS warp and nearest station sampling on its actual target grid')
    if (centre_cubic or scoped_median or extremum is not None or mean_covariate
            or weighted and prefix['consumer']=='fusion.station_grid_affine'):
        # Before _checked_history inspects numeric arrays, retain any
        # protected-clock veto even when arriving via a registered context.
        for i in indexes:
            clock_method=('Cubic' if centre_cubic else 'Median' if scoped_median else
                          'Modeled statistic' if extremum is not None or mean_covariate else 'Weighted')
            native_cubic.reject_protected_clock(raw_sources[i],method=clock_method)
            native_cubic.reject_protected_clock(scope['historical'][i]['dataset'],method=clock_method)
    if daily_aggregation:
        first, = indexes
        original_12h = semantic_day.check_original(raw_sources[first], v)
        hs = {first: semantic_day.check_history(original_12h, scope['historical'][first]['dataset'], v, start,
                   monthly=prefix['consumer'] == 'fusion.station_grid_monthly_ratio')}
    else:
        hs = {i: _checked_history(raw_sources[i], scope['historical'][i]['dataset'], v, start,
                             projection=projection or range_projection, reproject=reproject_covariate)
          for i in indexes}
    if pd.Timestamp(target.time_bounds.values[-1, 1]) > start:
        raise ValueError('Earlier measured station reference overlaps original application')
    if not (daily_aggregation or daily_selection or label_selection) and any(not np.array_equal(h.time_bounds, target.time_bounds) or not np.array_equal(h.time, target.time)
           for h in hs.values()):
        raise ValueError('Earlier station and all matched backgrounds must have identical day bounds and labels')
    first, = indexes[:1]
    if any(not np.array_equal(raw_sources[i].time, raw_sources[first].time) or
           not np.array_equal(canonical_daily_bounds(raw_sources[i]).time_bounds,
                              canonical_daily_bounds(raw_sources[first]).time_bounds) for i in indexes):
        raise ValueError('Application grid inputs have different daily intervals')
    if label_selection:
        app_origin=exact_selection.native(raw_sources[first],v)
        past_origin=exact_selection.native(hs[first],v)
        selected_app=exact_selection.selected_grid(app_origin,point,v,requested=actual_records[prefix['sink']]['parameters']['timestamps'])
        selected_past=exact_selection.selected_grid(past_origin,target,v)
        if len(selected_past.time)<30:
            raise ValueError('Station selection needs at least thirty verified earlier paired UTC days')
        grid=exact_selection.actual(grid,selected_app,v)
    elif daily_selection:
        native_current = nearest_day.original(raw_sources[first], v)
        native_earlier = nearest_day.original(hs[first], v)
        requested = executor.context.parameters.get('raster_target_times')
        if requested is None:
            raise ValueError('Daily nearest station replay requires an explicit actual target UTC clock')
        current_day_set = nearest_day.selected(native_current, point, v, requested=requested)
        earlier_day_set = nearest_day.selected(native_earlier, target, v)
        grid = nearest_day.checked_result(grid, current_day_set, v)
    else:
        grid = (semantic_day.checked_output(original_12h, grid, v, point)
                if daily_aggregation else _keep_bounds(grid, raw_sources[first]))
    if spike_screen:
        spike_origin = spike.validate_native(raw_sources[first], v)
        spike_train = spike.validate_native(hs[first], v)
        spike_current = spike.prove_screen(spike_origin, grid, point, v, spike_k, application=True)
    if reproject_covariate:
        _checked_warped_model(raw_sources[first], grid, point, v)
    if range_projection:
        range_current=declared_range.proof(declared_range.verified_original(raw_sources[first],v,range_bounds),
                                            grid,point,v,range_bounds,current=True)
        range_old=declared_range.verified_original(hs[first],v,range_bounds)
        if (raw_sources[first][v].attrs['model_projection_basis']!=range_old[v].attrs['model_projection_basis']):
            raise ValueError('Earlier and application model do not declare the same physical validity basis')
    if raster_projection:
        raster_current_site = _projected_native_site(canonical_daily_bounds(raw_sources[first]), point, v, application=True)
        checked_earlier_raster = check_daily_raster_projection(hs[first], v)
        raster_earlier_site = _projected_native_site(checked_earlier_raster, target, v, application=False)
    if nearest_gap:
        current_gap = gap_proof(canonical_daily_bounds(raw_sources[first]), grid, v, point, application=True)
    if cubic_gap:
        current_cubic = cubic.gap_proof(raw_sources[first], grid, v, point, application=True)
    if linear_gap:
        current_linear = cubic.gap_proof(raw_sources[first], grid, v, point, application=True, method='linear')
        cubic.check_native(hs[first], v, method='linear')
    if bounded_nearest:
        cubic.check_native(hs[first], v, method='nearest')
    if median_monthly or nearest_monthly or (label_selection and prefix['consumer']=='fusion.station_grid_monthly_ratio') or range_monthly or monthly_raster_projection or cubic_monthly or centre_cubic_monthly or linear_monthly or extrema_monthly:
        prior_days = selected_past.time_bounds.values if label_selection else hs[first].time_bounds.values
        day_begins = pd.DatetimeIndex(prior_days[:,0])
        app_days = selected_app.time_bounds.values if label_selection else canonical_daily_bounds(raw_sources[first]).time_bounds.values
        if (not np.array_equal(prior_days[:,0], prior_days[:,0].astype('datetime64[D]'))
                or not np.array_equal(app_days[:,0], app_days[:,0].astype('datetime64[D]'))
                or day_begins[0].day != 1 or pd.Timestamp(prior_days[-1,1]).day != 1
                or set(day_begins.month) != set(range(1,13))):
            label = 'Raster projection' if monthly_raster_projection or range_monthly else ('Cubic' if cubic_monthly or centre_cubic_monthly else ('Linear' if linear_monthly else ('Extremum' if extrema_monthly else ('Median' if median_monthly else 'Nearest'))))
            raise ValueError(label + ' station monthly ratio needs complete earlier UTC calendar months and whole UTC application days')
    if weighted:
        current_pair = review_native_weighted_pair(context, tuple(canonical_daily_bounds(raw_sources[i]) for i in indexes),
            tuple(scope['start'][i] for i in indexes), phase="application")
        weighted_current = prove_native_weighted_result(grid, v, current_pair, phase="application")
        pair = tuple(hs[i] for i in indexes)
        reviewed_history = review_native_weighted_pair(context, pair,
            tuple(ds.time_bounds.values[0, 0] for ds in pair), phase="historical")
    if not operators:
        earlier = hs[first]
    else:
        inherited = {k: params for k, params in executor.context.parameters.items() if k in {
            'target_grid', 'observation_crs', 'points_lat', 'points_lon', 'method'} and params is not None}
        geometry = inherited.get('target_grid')
        conservative = legacy_conservative or operators == ['spatial.regrid.conservative']
        centre_regrid = len(operators) == 1 and operators[0] in _CENTRE_REGRID and geometry is not None
        geometry_bounds = ({geometry[axis].attrs.get('bounds') or geometry[axis].encoding.get('bounds')
                            for axis in ('lat', 'lon') if axis in geometry.coords}
                           if (conservative or median_covariate or mean_covariate or extremum) and geometry is not None else set())
        if daily_selection:
            if geometry is not None and (set(geometry.coords) != {'time'} or geometry.data_vars):
                raise ValueError('Daily nearest station replay accepts only the verified one-dimensional application UTC clock')
            inherited.pop('target_grid', None)
            inherited['raster_target_times'] = [pd.Timestamp(t).isoformat() for t in earlier_day_set.time.values]
        elif geometry is not None and ('time' in geometry.coords or set(geometry.data_vars) - geometry_bounds):
            raise ValueError('Prior station-grid replay permits an explicit grid geometry, not application values or dates')
        if conservative:
            _checked_conservative_footprint(raw_sources[first], hs[first], grid, geometry, v)
        if verified_legacy_conservative:
            if len(indexes)!=1 or sampling!='nearest':
                raise ValueError('Exact conservative station affine needs one original area model and a true nearest station')
            site = exact_native_area.site_proof(grid, point, v)
            inherited[exact_native_area.KEY] = exact_native_area.TOKEN
        if centre_cubic:
            native_cubic.checked_geometry(hs[first],geometry,v)
            raw_cubic=native_cubic.checked_geometry(raw_sources[first],geometry,v)
            current_cubic_centres=native_cubic.checked_output(raw_cubic,grid,point,geometry,v,application=True)
        if centre_regrid:
            _checked_centre_target(raw_sources[first], grid, geometry)
        if median_covariate or mean_covariate or extremum:
            _checked_modeled_samples(raw_sources[first], grid, geometry, v, center_mean=mean_covariate,
                                     extremum=extremum, gauge=point if scoped_median or extremum else None)
        fixed = [operator for operator in operators if operator in _FIXED_PRECALIBRATIONS]
        if fixed:
            state = executor.context.parameters.get('fitted_state')
            if (not isinstance(state, xr.Dataset) or len(indexes) != 1 or len(fixed) != 1 or
                    state.attrs.get('calibration_source_id') != raw_sources[first].attrs.get('source_id') or
                    executor.context.parameters.get('observation_state_update') or
                    state.attrs.get('state_update_mode')):
                raise ValueError('Replaying prior ratio on earlier grid requires its separate strictly earlier fixed state')
            state_end = pd.to_datetime(state.attrs.get('training_end'), errors='coerce')
            if pd.isna(state_end) or state_end >= pd.Timestamp(hs[first].time_bounds.values[0, 0]):
                raise ValueError('A fixed ratio state must predate both training and current accumulation intervals')
            if fixed[0] == 'bias.prior_series_monthly_ratio':
                weight = state.get('monthly_ratio')
                if (weight is None or weight.dims != ('month',) or
                        not np.array_equal(weight.month.values, np.arange(1,13)) or
                        not np.isfinite(weight.values).all() or (weight.values <= 0).any()):
                    raise ValueError('Earlier fixed A state must have 12 positive, ordered retained months')
                # A's declared kernel assigns by the label month. Exact
                # period starts are required so that replay never borrows the
                # factor of the next month for a right-labelled prior day.
                if any(not np.array_equal(ds.time.values, ds.time_bounds.values[:,0])
                       for ds in (canonical_daily_bounds(raw_sources[first]), hs[first])):
                    raise ValueError('Fixed monthly replay of A requires actual left-labelled daily interval starts')
            inherited['fitted_state'] = state
        if joint_quantile:
            grid=area_quantile.output(canonical_daily_bounds(raw_sources[first]),grid,v,joint_quantile)
            inherited.update(area_fit)
        if areal_affine:
            if len(indexes)!=1 or geometry is not None or actual_records[prefix['sink']]['parameters'] or (
                    context.parameters.get('sampling','nearest')!='nearest'):
                raise ValueError('Areally trained station affine needs exact native A geometry and independent nearest gauges')
            areal_state = executor.context.parameters.get('fitted_state')
            checked_areal_affine = verify_fixed_area_affine(areal_state, raw_sources[first], hs[first],
                                                           point, target, v)
            if areal_monthly and any(not bool((a[v] >= 0.).all()) for a in (raw_sources[first], hs[first])):
                raise ValueError('Monthly station replay needs physically nonnegative original daily rain in both model windows')
            areal_dry_constraint = executor.context.model_constraints.get("nonnegative") is True
            checked_areal_affine["application_dry_model_cell_projections"] = verify_live_affine_field(
                canonical_daily_bounds(raw_sources[first]), grid, v, areal_state, nonnegative=areal_dry_constraint)
            if areal_ratio:
                if not areal_dry_constraint or float(areal_state.affine_intercept)>=0.:
                    raise ValueError('Areal affine before station ratio needs verified physical dry projection, not redundant positive bias stacking')
                from . import station_grid_range_replay as range_checks

                checked_areal_affine["affected_missing_station_days"] = range_checks.station_changes(
                    canonical_daily_bounds(raw_sources[first]), grid, point, v, current=True, dry_only=True)
            inherited['fitted_state'] = areal_state
        def source(i):
            if i in hs:
                return EcoDataBundle(hs[i])
            if i in prefix['geometry_indices']:
                return EcoDataBundle(raw_point.coords.to_dataset()[['lat', 'lon']].assign_attrs(crs=raw_point.attrs['crs']))
            return EcoDataBundle(xr.Dataset())
        if raster_projection:
            inherited[SCOPE] = {projection_role: (projection_binding(checked_earlier_raster),)}
        history_context = replace(executor.context, sources=tuple(source(i) for i in range(len(raw_sources))),
                                  parameters=inherited, observations=None, auxiliaries=(), validation_reference=None,
                                  validation_role=None, input_quality=None)
        if projection:
            history_context = replace(history_context,
                model_constraints=dict(history_context.model_constraints, nonnegative=True))
        if joint_quantile:
            history_context=area_quantile.actual_earlier_application(history_context,area_fit,joint_quantile)
        replay = Executor(history_context, executor.registry, account=executor.account, phase=executor.phase,
                          defer_resource_preparation=True)
        historical_records=actual_records
        if label_selection:
            sink=prefix['sink']
            historical_records={**actual_records,sink:{**actual_records[sink], 'parameters': {
                'timestamps':[pd.Timestamp(t).isoformat() for t in selected_past.time.values]}}}
        earlier, trace = replay.execute(historical_records, prefix['sink'])
        executor.calls += replay.calls
        completed = [item['operation'] for item in trace if item['node'] in actual_records and item['operation'] != 'source']
        if completed != operators:
            raise ValueError('The actual full background branch could not be replayed on the historical sources')
        if label_selection:
            earlier=exact_selection.actual(earlier,selected_past,v)
        elif daily_selection:
            earlier = nearest_day.checked_result(earlier, earlier_day_set, v)
        else:
            earlier = (semantic_day.checked_output(hs[first], earlier, v, target)
                       if daily_aggregation else _keep_bounds(earlier, hs[first]))
        if joint_quantile:
            earlier=area_quantile.output(hs[first],earlier,v,joint_quantile)
        if range_projection:
            range_prior=declared_range.proof(range_old,earlier,target,v,range_bounds,current=False)
        if areal_affine:
            checked_areal_affine["earlier_dry_model_cell_projections"] = verify_live_affine_field(
                    hs[first], earlier, v, areal_state, nonnegative=areal_dry_constraint)
            if areal_ratio:
                checked_areal_affine["affected_training_station_days"] = range_checks.station_changes(
                    hs[first], earlier, target, v, current=False, dry_only=True)
                if not checked_areal_affine["earlier_dry_model_cell_projections"] or not checked_areal_affine["application_dry_model_cell_projections"]:
                    raise ValueError('Areal affine before station ratio needs actual earlier and current modeled dry projections')
                if areal_monthly:
                    checked_areal_affine['monthly_missing_station_fit'] = True
        if spike_screen:
            spike_prior = spike.prove_screen(spike_train, earlier, target, v, spike_k, application=False)
        if reproject_covariate:
            _checked_warped_model(hs[first], earlier, target, v)
        if nearest_gap:
            earlier_gap = gap_proof(hs[first], earlier, v, target, application=False)
        if cubic_gap:
            earlier_cubic = cubic.gap_proof(hs[first], earlier, v, target, application=False)
        if linear_gap:
            earlier_linear = cubic.gap_proof(hs[first], earlier, v, target, application=False, method='linear')
        if weighted:
            weighted_earlier = prove_native_weighted_result(earlier, v, reviewed_history, phase="historical")
        if conservative:
            _checked_conservative_footprint(raw_sources[first], hs[first], earlier, geometry, v)
        if verified_legacy_conservative and exact_native_area.site_proof(earlier,target,v)!=site:
            raise ValueError('Earlier and current same-support model must place station inside the identical target cell')
        if centre_cubic:
            earlier_cubic_centres=native_cubic.checked_output(hs[first],earlier,target,geometry,v,application=False)
        if centre_regrid:
            _checked_centre_target(hs[first], earlier, geometry)
        if median_covariate or mean_covariate or extremum:
            _checked_modeled_samples(hs[first], earlier, geometry, v, center_mean=mean_covariate,
                                     extremum=extremum, gauge=target if scoped_median or extremum else None)
    projection_proof = None
    if projection:
        projection_proof = dict(
            current_cells_projected=_proof_of_projection(canonical_daily_bounds(raw_sources[first]), grid, v),
            earlier_cells_projected=_proof_of_projection(hs[first], earlier, v))
    if actual_records[prefix['sink']]['operation'] == 'bridge.grid_to_points':
        if context.parameters.get('sampling', 'extracted') != 'extracted':
            raise ValueError('Documented grid_to_points already determined the actual numerical sampling; use extracted support')
        method = actual_records[prefix['sink']]['parameters'].get('method') or inherited.get('method') or 'linear'
        grid = _sampled_grid(grid, raw_sources[first], point, v, method)
        earlier = _sampled_grid(earlier, hs[first], target, v, method)
        sampling = 'extracted'
    else:
        sampling = context.parameters.get('sampling', 'nearest')
    supports = (GRID_SUPPORTS | ({'cell_median'} if median_covariate else set())
                | ({'cell_' + extremum} if extremum else set()))
    for dataset in (grid, earlier):
        _daily(dataset, v)
        if dataset[v].attrs.get('spatial_semantics') not in supports:
            raise ValueError('Extrema or unsupported spatial statistics are not daily station backgrounds')
    # Same real retained station/measurement and final grid identity; graph
    # operations never invent a new measured field or carry application labels into fitting.
    if grid.attrs.get('source_id') != earlier.attrs.get('source_id'):
        raise ValueError('Historical replay does not produce the same background source identity')
    training_end = target.attrs.get('training_end') or str(pd.Timestamp(target.time_bounds.values[-1, 0]))
    earlier = earlier.assign_attrs(training_end=training_end)
    target = target.assign_attrs(training_end=training_end)
    receipts = dict(context.parameters.get('resource_preparation', {}),
                    station_grid_prior=dict(status="BOUND", operations=operators,
                                            station_history_field=station_record['field_id'],
                                            grid_history_fields=[scope['historical'][i]['field_id'] for i in indexes],
                                            interval_matching="exact original daily labels and bounds",
                                            application_labels_used_for_fitting=False))
    if joint_quantile:
        receipts['station_grid_prior'][area_quantile.RECEIPT]=dict(area_proof,earlier_actual_A_replayed=True)
    if areal_affine:
        receipts['station_grid_prior']['verified_independent_areal_affine_precalibration'] = checked_areal_affine
    if centre_cubic:
        receipts['station_grid_prior'][native_cubic.RECEIPT] = dict(
            current=current_cubic_centres,earlier=earlier_cubic_centres,station_labels_only_from_independent_old_days=True,
            no_area_or_measurement_claim=True,complete_calendar_months=centre_cubic_monthly)
    if verified_legacy_conservative:
        receipts['station_grid_prior'][exact_native_area.RECEIPT] = dict(
            earlier_days=earlier.sizes["time"],model_site_indices=site, original_gauge_not_area=True
        )
    if daily_aggregation:
        if not np.array_equal(earlier.time, target.time):
            raise ValueError('Earlier measured station and aggregated background need identical UTC day coverage')
        receipts['station_grid_prior']['native_half_day_rain_aggregation'] = {
            'raw_rain_amount': 'mm over each actual 12 h interval',
            'daily_numeric_convention': 'mm over each exact UTC day -> mm/day',
            'application_native_intervals': original_12h.sizes['time'],
            'earlier_native_intervals': hs[first].sizes['time'],
        }
    if label_selection:
        receipts['station_grid_prior'][exact_selection.RECEIPT]=dict(
            application_native_days=app_origin.sizes['time'],application_selected_days=grid.sizes['time'],
            earlier_native_days=past_origin.sizes['time'],earlier_selected_days=earlier.sizes['time'],
            unchanged_selected_values_and_UTC_bounds=True,application_clock_not_reused_for_training=True)
    if daily_selection:
        receipts['station_grid_prior']['exact_nearest_daily_selection'] = {
            'application_source_days': native_current.sizes['time'], 'application_used_model_days': grid.sizes['time'],
            'earlier_source_days': native_earlier.sizes['time'], 'earlier_used_model_days': earlier.sizes['time'],
            'application_clock_not_reused_for_history': True, 'shifted_or_interpolated_daily_totals': False}
    if spike_screen:
        receipts['station_grid_prior']['checked_model_spike_quarantine'] = {
            'application': spike_current, 'earlier': spike_prior, 'k_sigma': spike_k}
    if projection_proof is not None:
        receipts['station_grid_prior']['identical_nonnegative_projection'] = projection_proof
        if monthly_raster_projection:
            receipts['station_grid_prior']['complete_earlier_utc_projection_months'] = True
        if raster_projection:
            receipts['station_grid_prior']['native_daily_raster_clipping'] = {
                'actual_missing_station_days_using_clipped_model': raster_current_site,
                'earlier_station_days_using_clipped_model': raster_earlier_site,
                'not_measured_or_areal': True}

    if observed_fallback_proof:
        receipts['station_grid_prior']['verified_native_observed_station_fallback']=observed_fallback_proof
    if range_projection:
        receipts['station_grid_prior'][declared_range.RECEIPT]=dict(
            declared_range_mm_day=list(range_bounds),application=range_current,earlier=range_prior,
            complete_earlier_utc_calendar_months=range_monthly,
            projection_applies_only_to_original_model=True)
    if nearest_gap:
        receipts['station_grid_prior']['checked_nearest_grid_gap'] = dict(
            application=current_gap, earlier=earlier_gap, no_app_data_used_in_history=True)
        if nearest_monthly:
            receipts['station_grid_prior']['checked_nearest_grid_gap']['complete_earlier_utc_calendar_months'] = True
    if cubic_gap:
        receipts['station_grid_prior']['checked_cubic_grid_gap'] = dict(
            application=current_cubic, earlier=earlier_cubic, no_app_data_used_in_history=True)
        if cubic_monthly:
            receipts['station_grid_prior']['checked_cubic_grid_gap']['complete_earlier_utc_calendar_months'] = True
    if linear_gap:
        receipts['station_grid_prior']['checked_linear_grid_gap'] = dict(
            application=current_linear, earlier=earlier_linear, no_app_data_used_in_history=True)
        if linear_monthly:
            receipts['station_grid_prior']['checked_linear_grid_gap']['complete_earlier_utc_calendar_months'] = True
    if weighted:
        receipts['station_grid_prior']['native_inverse_variance'] = {
            "application": weighted_current, "earlier": weighted_earlier, "application_sigma_reused": False}
    parameters = dict(context.parameters, allow_training=True, sampling=sampling,
                      prior_resources=dict(training_reference=target, historical_simulation=earlier),
                      _checked_station_grid_replay=receipts['station_grid_prior'], resource_preparation=receipts)
    if reproject_covariate:
        receipts['station_grid_prior']['verified_projected_support'] = {
            'native_crs': raw_sources[first].attrs['crs'], 'target_crs': 'EPSG:4326',
            'kernel': 'nearest intensive model estimate; not an area transfer or observation'}
    if mean_covariate:
        receipts['station_grid_prior']['modeled_sample_mean_support'] = (
            'Arithmetic mean of complete native model centre samples; not a spherical area mean or a measured point')
    if median_covariate:
        receipts['station_grid_prior']['modeled_median_support'] = (
            'Numeric medians of complete native model-cell estimates; still a modeled covariate, not a station observation')
        if scoped_median:
            receipts['station_grid_prior']['verified_native_median_station'] = dict(
                source_statistic='median of original model cell means, not destination area mean or measurement',
                same_true_nested_geometry=True, actual_station_strictly_inside_unique_model_cell=True,
                complete_calendar_months=median_monthly)
        parameters['_station_median_covariate'] = _VERIFIED_MEDIAN_COVARIATE
    if extremum:
        method = prefix['consumer'].removeprefix('fusion.station_grid_')
        support = 'cell_'+extremum
        token = _VERIFIED_EXTREMA_COVARIATES[method,support]
        receipts['station_grid_prior']['verified_modeled_extremum'] = dict(
            statistic=extremum, support=support, complete_original_modeled_cell_bins=True,
            verified_historical_and_application_bins=True, nearest_unique_station_cell=True,
            original_observations_unchanged=True, not_measured_or_area_mean=True)
        parameters['_station_extrema_covariate'] = token
    return replace(context, sources=(EcoDataBundle(grid, context.sources[0].history),
                                     EcoDataBundle(point, context.sources[1].history)),
                   target_lat=(float(point.lat.item()),), target_lon=(float(point.lon.item()),),
                   model_constraints=dict(context.model_constraints, nonnegative=True), parameters=parameters)
