"""Retain an original modeled PM2.5 UTC singleton before area Detail."""
import numpy as np

KEY="_detail_original_model_pm25_singleton_projection"
MARKER="verified_original_area_pm25_utc_singleton"
A="raster_task.nonnegative"
B="fusion.spatiotemporal_detail"
PM="mass_concentration_of_pm2p5_ambient_aerosol_in_air"


def _verified_area_pm25(dataset,variable):
    from .native_nearest_edk import _identity, _protected
    from .raster_reconstruction_task import _utc_declared, edges, grid_edges
    from ecodata.engines.units import UnitEngine
    from ecodata.spatial.regridding import uses_unverified_centre_support

    f=dataset.get(variable)
    attributes=(dataset.attrs, f.attrs) if f is not None else (dataset.attrs,)
    if (f is None or f.dims!=("time","lat","lon") or not len(f.time)
            or set(f.coords)!={"time","lat","lon"} or f.size>131072
            or dataset.attrs.get("crs")!="EPSG:4326" or not _identity(dataset) or _protected(*attributes)
            or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(dataset,variable)
            or f.attrs.get("physical_variable")!=PM or f.attrs.get("temporal_semantics")!="instantaneous"
            or not f.attrs.get("units") or not UnitEngine().equivalent(f.attrs["units"],"ug/m3")
            or f.time.dtype.kind!="M" or np.isnat(f.time.values).any()
            or not np.all(np.diff(f.time.values)>np.timedelta64(0,"ns"))
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or "time_bounds" in dataset
            or not _utc_declared(dataset, f) or not np.isfinite(f.values).all()
            or any(k in f.attrs for k in ("uncertainty_variable","recovery_mask","ancillary_variables"))):
        raise ValueError("Detail projection needs native bounded areal PM2.5 with actual original unprotected UTC instant values")
    variables={variable}
    for axis,limit in (("lat",90.),("lon",180.)):
        name=f[axis].attrs.get("bounds") or f[axis].encoding.get("bounds")
        if not name or name not in dataset:
            raise ValueError("Detail projection requires original latitude and longitude area bounds")
        edge=grid_edges(dataset,axis)
        if (abs(edge).max()>limit or not np.allclose(edge,edges(f[axis]),rtol=0,atol=1e-10)):
            raise ValueError("Detail projection must preserve the declared original area footprints")
        variables.add(name)
    if set(dataset.data_vars)!=variables:
        raise ValueError("Detail projection cannot reinterpret extra channels or uncertainty")
    return f


def ready_to_project(context):
    if context.parameters.get(KEY) is not True:
        return None
    if (len(context.sources)!=1 or context.sources[0].history
            or context.semantic_type!="continuous" or context.model_constraints.get("nonnegative") is not True):
        raise ValueError("Timed area projection before Detail needs one untouched native model and explicit nonnegative consent")
    ds=context.sources[0].dataset
    f=_verified_area_pm25(ds,context.variable)
    if (ds.attrs.get("source_role") not in {"simulation","forecast"}
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in {"simulation","forecast"}
            or f.sizes["time"]!=1
            or any(expected is None or not np.array_equal(f[axis],expected)
                   for axis,expected in (("lat",context.target_lat),("lon",context.target_lon)))):
        raise ValueError("Detail projection is limited to one original modeled PM2.5 instant and the identical native grid")
    return ds


def validate_detail(context):
    from .native_nearest_edk import _identity

    chosen=[(i,s.history[-1]) for i,s in enumerate(context.sources)
            if s.history and s.history[-1].method==A and s.history[-1].parameters.get(MARKER) is True]
    if not chosen:
        return
    idx,record=chosen[0]
    if len(chosen)!=1 or idx!=context.parameters.get("fine_index"):
        raise ValueError("The projected native area must be the single actual Detail fine data edge")
    model,peer=(context.sources[i].dataset for i in (idx,1-idx))
    recipe=context.parameters["reconstruction"]
    datasets=(model,peer,recipe.fine,recipe.coarse)
    ff=[_verified_area_pm25(ds,context.variable) for ds in datasets]
    src,comparison,fine,coarse=ff
    t=src.time.values
    if (len(t)!=1 or record.parameters.get("verified_original_UTC")!=str(t[0])
            or not np.array_equal(t,comparison.time) or not np.isin(t,fine.time).all()
            or not np.isin(t,coarse.time).all() or not np.array_equal(recipe.request["target_times"],t)
            or not all(f.attrs["units"]==src.attrs["units"] for f in ff)
            or not all(np.array_equal(src[axis],f[axis])
                       for f in (comparison,fine) for axis in ("lat","lon"))
            or len({_identity(d) for d in datasets})!=4
            or recipe.coarse.attrs.get("source_role")!="measured"
            or bool((src<0).any()) or bool((comparison<0).any()) or bool((coarse<0).any())):
        raise ValueError("Detail needs the same original UTC and physical unit, matched fine footprints and independent original measured coarse cells")
