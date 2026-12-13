"""Discover the live recorded metre axis without treating an elevation as pressure."""
import numpy as np
from .native_nearest_edk import _protected,_PROTECTED
from .pressure_plane import _utc_snapshot


def verified_height_axis(bundle,field):
    if not bundle.history or bundle.history[-1].method!="station.pykrige_ordinary3d":
        return None
    ds=bundle.dataset
    event=bundle.history[-1].parameters
    actual=field.coords.get("z")
    datum=actual.attrs.get("vertical_datum") if actual is not None else None
    if (actual is None or field.dims!=("z","lat","lon") or actual.dims!=("z",) or actual.size<2
            or ds.attrs.get("station_interpolation_origin")!="station.pykrige_ordinary3d"
            or not isinstance(datum,str) or not datum.strip()
            or event.get("verified_metre_vertical_datum")!=datum or actual.attrs.get("units")!="m"
            or actual.attrs.get("standard_name") not in {None,"height","altitude"}
            or actual.dtype.kind not in "fiu" or not np.isfinite(actual).all()
            or not (np.diff(actual)>0).all() or actual.attrs.get("bounds") or actual.encoding.get("bounds")
            or not np.array_equal(actual,event.get("target_elevations_m",()))
            or "time" not in ds.coords or ds.time.ndim or ds.time.dtype.kind!="M"
            or event.get("verified_observation_epoch")!=str(ds.time.values)
            or _protected(ds.attrs,field.attrs,actual.attrs)
            or any(str(a.get("dataset_split","")).strip().casefold() in _PROTECTED or
                   str(a.get("protected","")).strip().casefold() in {"1","true","yes"}
                   for a in (ds.attrs,field.attrs,actual.attrs))):
        return None
    _utc_snapshot(ds,field)
    return "z"
