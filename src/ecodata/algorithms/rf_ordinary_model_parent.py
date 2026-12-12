"""Live raster ordinary centre estimates as one RF predictor, never station data."""
import numpy as np
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity,_protected,_PROTECTED,_ROLE_LABELS
from .raster_reconstruction_task import _utc_declared

A="raster_task.station.pykrige_ordinary"
B="fusion.station_rf_background"
KEY="_verified_live_raster_ordinary_before_background_RF"


def raw_scope(context):
    bundle,=context.sources; ds=bundle.dataset
    f=ds.get(context.variable)
    if (bundle.history or f is None or not _identity(ds) or _protected(ds.attrs,f.attrs)
            or ds.attrs.get("crs")!="EPSG:4326" or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or not f.attrs.get("physical_variable") or not f.attrs.get("units")
            or f.dims!=("lat","lon") or min(f.shape)<3 or f.size>64 or set(f.coords)!={"lat","lon","time"}
            or f.time.ndim!=0 or f.time.dtype.kind!="M" or np.isnat(f.time.values) or not _utc_declared(ds,f)
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(ds.variables)):
        raise SchemaError("Background RF ordinary predictor needs a bounded originally modeled instantaneous WGS84 grid, no protected or derived field")
    for k in _ROLE_LABELS:
        if k in ds and (ds[k].size>64 or np.isin(np.char.lower(np.char.strip(ds[k].values.astype(str))),list(_PROTECTED)).any()):
            raise SchemaError("Background RF ordinary predictor cannot use protected model rows")
    if not np.isfinite(f.values).all():
        raise SchemaError("Background RF ordinary requires actual original finite modelling grid")
    target=context.parameters.get("target_grid")
    if (target is None or not _identity(target) or _identity(target)==_identity(ds)
            or target.data_vars or _protected(target.attrs) or target.attrs.get("crs")!="EPSG:4326"
            or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or ("time" in target.coords and (target.time.ndim!=0 or not _utc_declared(target,target.time) or target.time.values!=f.time.values))):
        raise SchemaError("Background RF ordinary needs independent approved same-UTC geometry only")
    if not all(want is not None and np.array_equal(target[k].values,want)
          and len(want)>=3 and np.all(np.diff(want)>0) and np.min(want)>=f[k].values[0] and np.max(want)<=f[k].values[-1]
          for k,want in (("lat",context.target_lat),("lon",context.target_lon))):
        raise SchemaError("Background RF ordinary must remain within actual modeled footprint, no boundary extrapolation")
    if all(np.array_equal(f[k],target[k]) for k in ("lat","lon")):
        raise SchemaError("Background RF ordinary target needs genuinely new distinct centre coordinates")
    return str(f.time.values)


def checked(context,report):
    bundle,=context.sources; ds=bundle.dataset; f=ds.get(context.variable)
    e=bundle.history[-1] if bundle.history else None
    if (not e or e.method!=A or f is None or report.get("upstream")!="station.pykrige_ordinary"
            or report.get("boundary_extended_pixels")!=0 or report.get("selected_height_m") is not None
            or report.get("selected_pressure") is not None
            or report.get("verified_Rf_original_ordinary_utc")!=str(f.time.values)
            or e.parameters.get("verified_Rf_original_ordinary_utc")!=str(f.time.values)
            or "not true point observations" not in report.get("support_approximation","")):
        raise SchemaError("Background RF needs live in-domain modeled ordinary centres, not measured stations or detached product")
