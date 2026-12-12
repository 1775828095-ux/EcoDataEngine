"""Exact visible-anchor fine lattice before a distinct verified MetPy raster target."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.algorithms.raster_reconstruction_task import _utc_declared

KEY = "_visible_native_before_scoped_raster_metpy"
A = "fusion.visible_anchor_residual"
B = "raster_task.station.metpy_linear"
BILINEAR = "raster_task.spatial.bilinear"
BILINEAR_KEY = "_visible_native_before_scoped_raster_bilinear"


def native_visible_context(context):
    """With the exact live A→B edge, A's geometry is the original fine model."""
    is_bilinear = context.parameters.get(BILINEAR_KEY) is True
    if context.parameters.get(KEY) is not True and not is_bilinear:
        return context, None
    destination = "raster bilinear" if is_bilinear else "MetPy"
    params = context.parameters
    v = context.variable
    if len(context.sources) != 2 or params.get("fine_index") not in (0, 1):
        raise ValueError(f"Scoped visible-to-{destination} requires original fine and separate coarse inputs")
    f = params["fine_index"]
    fine,coarse = (context.sources[k].dataset for k in (f, 1-f))
    grid = params.get("target_grid")
    if (not isinstance(grid,xr.Dataset) or grid.data_vars or set(grid.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or grid.attrs.get("crs")!="EPSG:4326" or context.target_lat is None or context.target_lon is None):
        raise ValueError(f"Scoped visible-to-{destination} requires a distinct explicit WGS84 target geometry, not another numerical raster")
    if any(str(grid.attrs.get(role,"")).strip().casefold() in {
            "test","final_test","validation","independent_validation","holdout","acceptance","scoring","truth"}
           for role in ("split","source_role","data_role","validation_role")):
        raise ValueError(f"Scoped visible-to-{destination} cannot use protected scoring geometry")
    ids = [ds.attrs.get("source_id") for ds in (fine,coarse)]
    if (not all(isinstance(s,str) and s.strip() for s in ids) or len({s.strip().casefold() for s in ids})!=2
            or grid.attrs.get("source_id") in ids):
        raise ValueError(f"Scoped visible-to-{destination} requires distinguishable independent original fine, coarse and target roles")
    try: target=np.asarray(pd.DatetimeIndex(params["raster_target_times"]),dtype="datetime64[ns]")
    except (TypeError,KeyError,ValueError) as exc:
        raise ValueError(f"Scoped visible-to-{destination} requires one explicit actual requested UTC instant") from exc
    if isinstance(params["raster_target_times"],str) or len(target)!=1 or np.isnat(target).any():
        raise ValueError(f"Scoped visible-to-{destination} requires one explicit actual requested UTC instant")
    for ds in (fine,coarse):
        field=ds.get(v)
        if (ds.attrs.get("crs")!="EPSG:4326" or field is None or field.dims!=("time","lat","lon")
                or not 2<=ds.sizes["time"]<=512 or field.size>2_000_000
                or field.attrs.get("temporal_semantics")!="instantaneous"
                or field.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate","cell_mean"}
                or not field.attrs.get("physical_variable") or not field.attrs.get("units")
                or not field.attrs.get("physical_definition")
                or set(field.coords)!=set(field.dims)
                or "time_bounds" in ds or "time_bnds" in ds
                or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
                or not _utc_declared(ds,field)):
            raise ValueError(f"Scoped visible-to-{destination} requires finite bounded original instantaneous fields and verified UTC")
        if any(str(meta.get(role,"")).strip().casefold() in {
                "test","final_test","validation","independent_validation","holdout","acceptance","scoring","truth"}
                for meta in (field.attrs,ds.attrs) for role in ("split","source_role","data_role","validation_role")):
            raise ValueError(f"Scoped visible-to-{destination} cannot use protected scoring data")
        clock=ds.time.values
        if (clock.dtype.kind!="M" or np.isnat(clock).any() or not np.all(np.diff(clock)>np.timedelta64(0,"ns"))
                or not clock[0]<target[0]<clock[-1] or not np.isfinite(field).all()):
            raise ValueError(f"Scoped visible-to-{destination} needs actual finite native times bracketing the requested UTC instant")
    for attr in ("physical_variable","units","physical_definition"):
        if fine[v].attrs[attr]!=coarse[v].attrs[attr]:
            raise ValueError(f"Scoped visible-to-{destination} requires identical physical quantity, unit and definition")
    if "time" in grid and (grid.time.dims or grid.time.dtype.kind!="M" or not _utc_declared(grid,grid.time)
                            or grid.time.values!=target[0]):
        raise ValueError(f"Scoped visible-to-{destination} target geometry gives a different verified UTC instant")
    if all(np.array_equal(np.asarray(final),fine[axis]) and np.array_equal(grid[axis],fine[axis])
           for axis,final in (("lat",context.target_lat),("lon",context.target_lon))):
        # No geometry change requested: leave the existing centre-identity
        # no-op/refusal policy in charge.
        return context, None
    for axis,final in (("lat",context.target_lat),("lon",context.target_lon)):
        native=np.asarray(fine[axis],dtype=float);low=np.asarray(coarse[axis],dtype=float)
        x=np.asarray(final,dtype=float)
        if (min(len(native),len(low),len(x))<2 or grid[axis].dims!=(axis,)
                or not np.array_equal(x,grid[axis]) or not all(np.isfinite(v).all() and np.all(np.diff(v)>0)
                    for v in (native,low,x))
                or not low[0]<=native[0]<x[0]<=x[-1]<native[-1]<=low[-1]):
            raise ValueError(f"Scoped visible-to-{destination} needs distinct covered targets strictly inside actual fine centres, no extrapolation")
    if grid.sizes["lat"]*grid.sizes["lon"]>2_000_000:
        raise ValueError(f"Scoped visible-to-{destination} target exceeds the bounded working volume")
    axes = dict(lat=fine.lat.reset_coords(drop=True),lon=fine.lon.reset_coords(drop=True))
    native_grid = xr.Dataset(coords=axes,attrs={"crs":fine.attrs["crs"]})
    scoped = replace(context,target_lat=tuple(fine.lat.values),target_lon=tuple(fine.lon.values),
                     parameters={**params,"target_grid":native_grid})
    return scoped, {"A_kept_original_fine_centres":True,"B_target_is_distinct_finite_and_covered":True,
                    "native_a_target_utc":str(target[0]),
                    **({"visible_checked_bilinear_distinct_destination":True} if is_bilinear else {})}
