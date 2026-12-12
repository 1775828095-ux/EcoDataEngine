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


def affine_conservative_geometry(context, *, verify_values=False):
    """Check declared regular CF footprints that the conservative kernel actually uses."""
    from .prior_graph_replay import _center_bounds

    if len(context.sources) != 1 or not actual_prior_affine(context.sources[0]):
        return None
    source = context.sources[0].dataset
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
