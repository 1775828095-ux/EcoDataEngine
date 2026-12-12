"""Retain a genuinely selected Kriging3D metre plane in a physical feature stack."""
import numpy as np
from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared
from .native_nearest_edk import _identity, _protected

ORIGINS=frozenset({"station.pykrige_ordinary3d","station.pykrige_universal3d"})
MAPPER="raster_task.spatial.xarray_cubic"
UNKNOWN={"","unknown","none","nan","未声明","未知"}


def _level(dataset, field):
    z=field.coords.get("z")
    unit=z.attrs.get("units") if z is not None else None
    datum=z.attrs.get("vertical_datum") if z is not None else None
    if (z is None or not z.ndim==0 or z.dtype.kind not in "fiu" or not np.isfinite(z.values)
            or unit!="m" or not isinstance(datum,str) or datum.strip().casefold() in UNKNOWN
            or z.attrs.get("positive","up")!="up"
            or dataset.attrs.get("vertical_datum",datum)!=datum):
        raise SchemaError("Selected Kriging3D feature stack needs explicit scalar metre height and actual matching vertical datum")
    return float(z.values),datum.strip()


def _clock(dataset, field):
    t=field.coords.get("time")
    if (t is None or t.ndim or t.dtype.kind!="M" or np.isnat(t.values)
            or field.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(dataset,field)
            or t.attrs.get("bounds") or t.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(dataset)):
        raise SchemaError("Selected Kriging3D feature peers need actual same instantaneous UTC rather than an unlabeled or bounded field")
    return t.values


def verified_height_scope(context, datasets):
    # A live one-level Ordinary3D/Universal3D plane remapped after a
    # verified explicit height selection. No implicit slicing of raw z.
    origins=[(bundle, f) for bundle in context.sources
             if bundle.dataset.attrs.get("station_interpolation_origin") in ORIGINS
             for f in bundle.dataset.data_vars.values()
             if f.dims==("lat","lon") and "z" in f.coords and not f.z.ndim]
    if not origins:
        return None
    if len(origins)!=1:
        raise SchemaError("Selected Kriging3D feature stack needs one unambiguous actual selected physical field")
    bundle, field=origins[0]
    parent=bundle.dataset
    level,datum=_level(parent,field)
    epoch=_clock(parent,field)
    origin=parent.attrs.get("station_interpolation_origin")
    methods=[item.method for item in bundle.history]
    expected=methods in ([origin],[origin,MAPPER])
    live=bundle.history[0].parameters if expected else None
    if (live is None or live.get("target_elevations_m")!=[level]
            or live.get("verified_metre_vertical_datum")!=datum
            or live.get("verified_observation_epoch")!=str(epoch) or not _identity(parent)
            or _protected(parent.attrs,field.attrs)):
        raise SchemaError("Selected Kriging3D feature stack needs live one-height station interpolation provenance")
    peers=0
    identities={_identity(parent)}
    for index,other in enumerate(datasets):
        if index<len(context.sources) and context.sources[index] is bundle:
            continue
        physical=[candidate for candidate in other.data_vars.values() if {"lat","lon"}<=set(candidate.dims)]
        if not physical:
            continue
        oid=_identity(other)
        if not oid or oid in identities:
            raise SchemaError("Selected Kriging3D feature peers need a distinct identified source")
        identities.add(oid)
        for candidate in physical:
            if _protected(other.attrs,candidate.attrs):
                raise SchemaError("Locked or protected records cannot supply this physical-height feature")
            if _level(other,candidate)!=(level,datum) or _clock(other,candidate)!=epoch:
                raise SchemaError("Selected Kriging3D feature peers need the same actual height, vertical datum and UTC from a distinct source")
            peers+=1
    if peers<1:
        raise SchemaError("Selected Kriging3D feature stack needs an independent verified peer at the same actual height and UTC")
    return dict(height_m=level,vertical_datum=datum,utc=str(epoch),independent_matched_features=peers)
