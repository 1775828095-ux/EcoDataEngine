"""Bind a distinct approved area-refinement grid to QP, not to live Detail."""
from dataclasses import replace

import numpy as np
import xarray as xr
from scipy import sparse

from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights
from .spatiotemporal_detail import Reconstruction

KEY = "_live_detail_qp_native_area"
RAW = "_raw_native_qp_before_detail"
CERT = "actual_raw_area_qp_used_before_detail"
A = "fusion.spatiotemporal_detail"
B = "downscale.qp"


def native_detail_context(context):
    recipe = context.parameters.get("reconstruction")
    if not isinstance(recipe, Reconstruction):
        raise ValueError("Detail-to-QP needs the live Detail native area recipe")
    return replace(context, target_lat=recipe.request["target_lat"], target_lon=recipe.request["target_lon"])


def verified_area(context, origin_ids, *, raw=False):
    """Use the spherical rectilinear area convention already used by Detail."""
    source = context.sources[0]
    grid = source.dataset
    field = grid.get(context.variable)
    target = context.parameters.get("target_grid")
    observations = context.observations
    from ecodata.spatial.regridding import uses_unverified_centre_support

    direct=(bool(source.history) and source.history[-1].method==A
            and grid.attrs.get("data_role")=="spatiotemporal_reconstruction")
    if raw:
        direct=(not source.history and _identity(grid) and grid.attrs.get("source_role")
                in {"model_estimate","simulation","forecast","measured","observation"})
    if (field is None or field.dims != ("time", "lat", "lon") or not direct or field.size>131072
            or uses_unverified_centre_support(grid,context.variable)
            or field.attrs.get("spatial_semantics") != "cell_mean" or not _utc_declared(grid,field)
            or grid.attrs.get("crs") != "EPSG:4326" or not np.isfinite(field).all()
            or _protected(grid.attrs, field.attrs)):
        raise ValueError("QP refinement needs a live, bounded UTC Detail area result")
    if (not isinstance(target, xr.Dataset) or target.attrs.get("crs") != "EPSG:4326"
            or not _identity(target) or _identity(target) in origin_ids or _protected(target.attrs)
            or set(target.coords)-{"lat", "lon"}):
        raise ValueError("QP refinement needs a distinct approved, geometry-only WGS84 grid")
    side = observations.attrs if observations is not None else {}
    ident = str(side.get("source_id","")).strip().casefold()
    if (not ident or ident in {*origin_ids, _identity(grid), _identity(target)}
            or side.get("source_role") != "measured" or side.get("crs") != "EPSG:4326" or _protected(side)
            or str(side.get("time_basis","")).casefold() != "utc"):
        raise ValueError("QP refinement needs distinct original measured training observations in UTC")
    axes, names, factors = [], {}, []
    for axis, expected, limit in (("lat", context.target_lat, 90), ("lon", context.target_lon, 180)):
        if axis not in target.coords or target[axis].dims != (axis,) or not np.array_equal(target[axis], expected):
            raise ValueError("QP refinement target must match the approved physical target axes")
        a = grid[axis].attrs.get("bounds") or grid[axis].encoding.get("bounds")
        b = target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds")
        if not a or a not in grid or not b or b not in target:
            raise ValueError("QP refinement requires explicit native and approved child cell bounds")
        parent, child = grid_edges(grid, axis), grid_edges(target, axis)
        factor, extra = divmod(child.size-1, parent.size-1)
        if (extra or not 2 <= factor <= 4 or max(abs(child).max(),abs(parent).max()) > limit
                or not np.allclose(child[::factor], parent, rtol=0, atol=1e-9)):
            raise ValueError("QP approved child cells must fully and exactly partition the native area footprint")
        # Align numerically identical edges before building the sparse operators.
        child[::factor] = parent
        weights = overlap_weights(child, parent, latitude=axis == "lat")
        if np.any(np.diff(weights.indptr) != factor) or not np.allclose(weights.sum(1),1,rtol=0,atol=1e-12):
            raise ValueError("QP refinement has incomplete declared area")
        names[axis] = b
        factors.append(factor)
        axes.append(weights)
    if (len(set(factors)) != 1 or set(target.data_vars) != set(names.values()) or len(set(names.values())) != 2
            or (raw and field.sizes["time"]*target.sizes["lat"]*target.sizes["lon"]>131072)):
        raise ValueError("QP approved geometry must only describe the same whole-cell factor in both axes")
    return sparse.kron(*axes, format="csr"), target, names


def check_qp_input(context):
    """Do not quietly give a legacy equal-count QP product areal authority."""
    from .raster_reconstruction_task import edges
    from ecodata.spatial.regridding import uses_unverified_centre_support

    active=[(i,b) for i,b in enumerate(context.sources) if b.history and b.history[-1].method in
            {"downscale.constrained_baseline","downscale.peak_aware","downscale.adaptive_smoothing","downscale.adaptive_peak_constraint"}]
    if not active:
        return False
    msg="Detail needs an actual native spherical area QP and independent original coarse observations at the same UTC"
    if len(active)!=1 or active[0][0]!=context.parameters.get("fine_index"):
        raise ValueError(msg)
    j,bundle=active[0]
    out=bundle.dataset
    peer=context.sources[1-j].dataset
    recipe=context.parameters["reconstruction"]
    cert=bundle.history[-1].parameters.get(CERT)
    ids=[_identity(x) for x in (out,peer,recipe.fine,recipe.coarse)]
    if (not all(ids) or len(set(ids))!=4 or not isinstance(cert,dict)
            or set(cert.get("original_area_roles",()))!=set(ids)
            or not cert.get("independent_training_station") or cert.get("independent_training_station") in ids
            or out.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
            or out.attrs.get("source_role")!="model_estimate"
            or recipe.coarse.attrs.get("source_role") not in {"measured","observation","original_measurement"}):
        raise ValueError(msg)
    v=context.variable
    actual=out[v]
    for ds in (out,peer,recipe.fine,recipe.coarse):
        field=ds.get(v)
        if (field is None or field.dims!=("time","lat","lon") or ds.attrs.get("crs")!="EPSG:4326"
                or _protected(ds.attrs,field.attrs) or uses_unverified_centre_support(ds,v)
                or field.attrs.get("spatial_semantics")!="cell_mean" or not _utc_declared(ds,field)
                or field.time.dtype.kind!="M" or np.isnat(field.time.values).any()
                or field.attrs.get("temporal_semantics")!="instantaneous"
                or field.time.attrs.get("bounds") or "time_bounds" in ds
                or not all(field.attrs.get(k) and field.attrs[k]==actual.attrs.get(k) for k in ("units","physical_variable"))):
            raise ValueError(msg)
        for axis in ("lat","lon"):
            name=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
            if not name or name not in ds or not np.allclose(grid_edges(ds,axis),edges(ds[axis]),rtol=0,atol=1e-10):
                raise ValueError(msg)
    if (not np.array_equal(out.time,peer.time) or not np.array_equal(out.time,recipe.request["target_times"])
            or not np.isin(out.time,recipe.coarse.time).all()
            or not all(np.array_equal(out[axis],ds[axis]) for axis in ("lat","lon") for ds in (peer,recipe.fine))):
        raise ValueError(msg)
    return True
