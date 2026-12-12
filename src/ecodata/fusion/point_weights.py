"""Metric IDW weights for paired positions, not a Cartesian target grid."""
import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


# Limit the largest distances or weights array to eight MiB of float64.
_MAX_WEIGHT_ENTRIES = 1 << 20


def coincident_positions(positions, reference, *, tolerance=1e-9):
    """Match both axes within the original absolute tolerance without a Cartesian product."""
    if not len(reference):
        return np.zeros(len(positions), dtype=bool)
    # Chebyshev distance implements the same two independent axis comparisons.
    _, nearest = cKDTree(reference).query(positions, k=1, p=np.inf)
    return np.isclose(positions, reference[nearest], atol=tolerance, rtol=0).all(axis=1)


def inverse_distance_weights(distances, power):
    return 1. / np.maximum(distances, 1e-8) ** power


def _project_pairs(source, target, power):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.ndim != 2 or target.ndim != 2 or source.shape[1] != 2 or target.shape[1] != 2
            or not len(source) or not np.isfinite(source).all() or not np.isfinite(target).all()
            or not np.isfinite(power) or power <= 0):
        raise ValueError('Finite longitude/latitude pairs and positive IDW power required')
    crs = CRS.from_proj4(f'+proj=aeqd +lat_0={target[:,1].mean()} +lon_0={target[:,0].mean()} +datum=WGS84 +units=m')
    transform = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
    s = np.column_stack(transform.transform(source[:,0], source[:,1]))
    t = np.column_stack(transform.transform(target[:,0], target[:,1]))
    return s, t


def distance_weights(source, target, power=2.):
    s, t = _project_pairs(source, target, power)
    return inverse_distance_weights(cdist(t, s), power)


def weighted_values(values, weights):
    """Time x source -> time x target; missing inputs have zero weight."""
    valid = np.isfinite(values)
    numerator = np.where(valid, values, 0.) @ weights.T
    denominator = valid.astype(float) @ weights.T
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def interpolate_weighted_values(values, source, target, power=2.):
    """Keep the same projection and full IDW support with bounded weight blocks."""
    source, target = _project_pairs(source, target, power)
    return interpolate_metric_values(values, source, target, power)


def interpolate_metric_values(values, source, target, power, *, mask_missing=True):
    """Apply bounded weights to locations already projected in the same metric CRS."""
    if len(source) * len(target) <= _MAX_WEIGHT_ENTRIES:
        weights = inverse_distance_weights(cdist(target, source), power)
        if mask_missing:
            return weighted_values(values, weights)
        return (weights @ values.T).T / weights.sum(axis=1)

    if mask_missing:
        valid = np.isfinite(values)
        available = valid.astype(float)
        measured = np.where(valid, values, 0.)
    else:
        measured = values
    result = np.empty((len(values), len(target)), dtype=float)
    source_width = min(len(source), _MAX_WEIGHT_ENTRIES)
    target_width = max(1, _MAX_WEIGHT_ENTRIES // source_width)
    for first_target in range(0, len(target), target_width):
        last_target = min(first_target + target_width, len(target))
        targets = target[first_target:last_target]
        shape = (len(values), len(targets))
        numerator = np.zeros(shape)
        denominator = np.zeros(shape)
        for first_source in range(0, len(source), source_width):
            last_source = min(first_source + source_width, len(source))
            columns = slice(first_source, last_source)
            weights = inverse_distance_weights(cdist(targets, source[columns]), power)
            numerator += measured[:, columns] @ weights.T
            if mask_missing:
                denominator += available[:, columns] @ weights.T
            else:
                denominator += weights.sum(axis=1)
        block = result[:, first_target:last_target]
        block.fill(np.nan)
        np.divide(numerator, denominator, out=block, where=denominator > 0)
    return result
