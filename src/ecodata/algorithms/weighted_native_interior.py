"""Scope cubic interpolation to live, jointly missing cells of aligned native models."""
import numpy as np


def receipt(sources, output, variable, uncertainty, bindings):
    """Derived from executed calibration bindings and actual masks, never file attrs alone."""
    if len(sources) != 2 or len(bindings) != 2:
        return {}
    field = output[variable]
    if (field.dims != ("time", "lat", "lon") or field.size > 180_000
            or field.attrs.get("physical_variable") != "pm2p5_mass_concentration"
            or field.attrs.get("units") != "ug m-3"
            or field.attrs.get("spatial_semantics") != "grid_estimate"
            or field.attrs.get("temporal_semantics") != "instantaneous"):
        return {}
    jointly_absent = np.logical_and.reduce([
        np.isnan(s.dataset[variable].transpose(*field.dims).values) for s in sources])
    if not jointly_absent.any() or not np.array_equal(jointly_absent, np.isnan(field.values)):
        return {}
    if not all(s.dataset.attrs.get("source_role") in {"model", "model_estimate", "forecast", "simulation"}
               and s.dataset[variable].attrs.get("spatial_semantics") == "grid_estimate"
               for s in sources):
        return {}
    return dict(native_calibrated_model_joint_gap_cells=int(jointly_absent.sum()),
                native_joint_gap_sigma_missing=bool(np.isnan(output[uncertainty].values[jointly_absent]).all()))


def interior(context, dataset):
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared

    history = context.sources[0].history
    if not history or history[-1].method != "fusion.uncertainty_weighted":
        return False
    report = history[-1].parameters
    if "native_calibrated_model_joint_gap_cells" not in report:
        return False
    identities = report.get("direct_weighted_source_identities", ())
    n = report["native_calibrated_model_joint_gap_cells"]
    sigma_name = report.get("direct_weighted_uncertainty_variable")
    sigma = dataset.get(sigma_name)
    field = dataset[context.variable]
    clock = field.coords.get("time")
    values = field.values
    if (len(identities) != 2 or len({x.strip().casefold() for x in identities}) != 2
            or field.dims != ("time", "lat", "lon") or set(field.coords) != set(field.dims)
            or field.attrs.get("spatial_semantics") != "grid_estimate"
            or field.attrs.get("temporal_semantics") != "instantaneous"
            or field.attrs.get("physical_variable") != "pm2p5_mass_concentration"
            or field.attrs.get("units") != "ug m-3"
            or dataset.attrs.get("crs") != "EPSG:4326"
            or clock is None or clock.dtype.kind != "M" or not _utc_declared(dataset, field)
            or clock.attrs.get("bounds") or clock.encoding.get("bounds") or "time_bounds" in dataset
            or len(clock) < 2 or np.isnat(clock.values).any()
            or not np.all(np.diff(clock.values) == np.timedelta64(1, "h"))
            or field.size > 180_000 or not isolated_interior_grid_gaps(dataset, context.variable)
            or n != int(np.isnan(values).sum()) or report.get("native_joint_gap_sigma_missing") is not True
            or sigma is None or sigma.dims != field.dims
            or sigma.attrs.get("uncertainty_kind") != "standard_deviation"
            or not np.array_equal(np.isnan(values), np.isnan(sigma.values))
            or (values[np.isfinite(values)] < 0).any()):
        raise ValueError("Bounded cubic fusion recovery needs actual jointly missing interior PM cells and aligned calibrated native UTC models")
    y, x = field.lat.values, field.lon.values
    if (y.min() < -80 or y.max() > 84 or y.min() < 0 <= y.max()
            or x.min() < -180 or x.max() >= 180 or len(set(np.floor((x+180.)/6.))) != 1):
        raise ValueError("Bounded cubic fusion recovery needs actual regional support in one projection zone")
    g = np.isnan(values)
    diag = g[:, :-2, :-2] | g[:, 2:, :-2] | g[:, :-2, 2:] | g[:, 2:, 2:]
    if (g[:, 1:-1, 1:-1] & diag).any():
        raise ValueError("Bounded cubic fusion recovery requires genuinely isolated interior cells")
    return True
