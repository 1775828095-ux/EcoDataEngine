"""Typed bounded area/centre handoff from an actual live prior affine product."""
import numpy as np
import xarray as xr
from pyproj import CRS
from pyproj.exceptions import CRSError

from ecodata.core.exceptions import SchemaError


def actual_prior_affine(bundle):
    """Dataset labels alone do not identify an executed prior transform."""
    return (bool(bundle.history) and bundle.history[-1].method == "bias.prior_series_affine"
            and bundle.dataset.attrs.get("calibration_signature") == "prior_series_affine")


def live_station_model_area(bundle):
    from .spatial_affine_exact import VERIFY

    return bool(bundle.history and bundle.history[-1].method=="bias.station_affine"
                and bundle.history[-1].parameters.get(VERIFY)
                and bundle.dataset.attrs.get("modelled_cell_mean_under_uniform_station_affine")=="verified_live")


def affine_conservative_geometry(context, *, verify_values=False):
    """Check declared regular CF footprints that the conservative kernel actually uses."""
    from .prior_graph_replay import _center_bounds

    if len(context.sources) != 1:
        return None
    bundle = context.sources[0]
    source = bundle.dataset
    station_modeled = live_station_model_area(bundle)
    field=source[context.variable]
    if (source.attrs.get("algorithm_id")=="bias.station_affine"
            and field.attrs.get("physical_variable")=="air_temperature" and field.attrs.get("spatial_semantics")=="cell_mean"
            and not station_modeled):
        raise SchemaError("Conservative station affine needs live certified modeled area, not an unreviewed detached product")
    if not actual_prior_affine(bundle) and not station_modeled:
        return None
    target = context.parameters.get("target_grid")
    if not isinstance(target, xr.Dataset) or "time" in target.coords or "time" in target.dims:
        raise SchemaError("Affine conservative requires explicit, timeless source and target cell footprint declarations")
    field = source[context.variable]
    if (field.attrs.get("spatial_semantics") not in {"cell_mean", "flux"} or
            (verify_values and not bool(np.isfinite(field).all()))):
        raise SchemaError("Affine conservative requires complete actual cell_mean or flux area support, not point estimates")
    try:
        source_crs, target_crs = (CRS.from_user_input(ds.attrs.get("crs")) for ds in (source,target))
        if not source_crs.is_geographic or not source_crs.equals(target_crs):
            raise SchemaError("Affine conservative source and target require the same geographic CRS")
    except (CRSError, ValueError, TypeError) as exc:
        raise SchemaError("Affine conservative source and target require the same geographic CRS") from exc

    names = {}
    for dim, configured in (("lat",context.target_lat),("lon",context.target_lon)):
        metadata = []
        for ds in (source, target):
            if dim not in ds.coords or ds[dim].dims != (dim,):
                raise SchemaError("Affine conservative requires explicit rectilinear spatial footprint axes")
            coord = ds[dim]
            name = coord.attrs.get("bounds") or coord.encoding.get("bounds")
            if not name or name not in ds or not ds[name].dims or ds[name].dims[0] != dim:
                raise SchemaError("Affine conservative requires explicit CF source and target spatial bounds")
            metadata.append(name)
        if not np.array_equal(target[dim].values, np.asarray(configured)):
            raise SchemaError("Affine conservative target axes differ from the actual verified target footprint")
        try:
            native, requested = (_center_bounds(ds,dim) for ds in (source,target))
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"Affine conservative spatial bounds do not describe the actual grid footprint: {exc}") from exc
        limit = 90 if dim == "lat" else 180
        if (native.min() < -limit or native.max() > limit
                or requested.min() < native.min() - 1e-9 or requested.max() > native.max() + 1e-9):
            raise SchemaError("Affine conservative target footprint extends outside the original physical cells")
        names[dim] = metadata[-1]
    if station_modeled:
        from .native_nearest_edk import _protected

        if (_protected(target.attrs, *(target[name].attrs for name in names.values()))
                or set(target.data_vars)-set(names.values())):
            raise SchemaError("Live station affine target must be unprotected geometry only, not another data field")
    return target, names


def preserve_verified_affine_area(dataset, geometry):
    """Publish only the already-checked target bounds, never inherit changed source bounds."""
    target, names = geometry
    for axis, name in names.items():
        if not np.array_equal(dataset[axis], target[axis]):
            raise SchemaError("Affine conservative changed the checked target footprint coordinates")
        dataset[name] = target[name]
        dataset[axis].encoding.pop("bounds", None)
        dataset[axis].attrs["bounds"] = name
    return dataset


def remap_verified_legacy_station_area(context, geometry, identifier, started):
    """Use exact spherical intersection measures, including partially overlapping cells."""
    from time import perf_counter
    from ecodata.algorithms.contracts import AlgorithmResult
    from ecodata.core.schemas import EcoDataBundle, TransformRecord
    from .raster_reconstruction_task import grid_edges, overlap_weights

    target,_=geometry
    bundle=context.sources[0]
    source=bundle.dataset
    field=source[context.variable]
    if field.dims!=("lat","lon") or target.sizes["lat"]*target.sizes["lon"]>65_536:
        raise SchemaError("Legacy station-affine conservative needs a bounded scalar-UTC model raster")
    matrices=[overlap_weights(grid_edges(source,axis),grid_edges(target,axis),latitude=axis=="lat")
              for axis in ("lat","lon")]
    # Compute both sparse products without building a full 4-D weight tensor.
    values=(matrices[1]@(matrices[0]@field.values).T).T
    if not np.isfinite(values).all():
        raise SchemaError("Exact legacy station-affine area produced a nonfinite target")
    coords=dict(lat=target.lat,lon=target.lon,time=source.time)
    data=xr.Dataset({context.variable:(field.dims,values,dict(field.attrs))},coords=coords,attrs=dict(source.attrs))
    data=preserve_verified_affine_area(data,geometry)
    for attrs in (data.attrs,data[context.variable].attrs):
        attrs.pop("modelled_cell_mean_under_uniform_station_affine",None)
        attrs.update(source_role="model_estimate",areal_support_status="exact_spherical_overlap_of_modeled_cell_means")
    data.attrs.update(algorithm_id=identifier,spatial_regridding_method="conservative")
    receipt=dict(backend="exact spherical area overlap",verified_calibrated_area_footprint=True,
                 exact_legacy_station_affine_spherical_overlap=True,
                 original_native_mean_was_modeled_not_observed=True)
    record=TransformRecord(identifier,receipt,int(field.size),int(values.size),perf_counter()-started)
    return AlgorithmResult(EcoDataBundle(data,bundle.history+(record,)),identifier,receipt)
