"""Use live Ordinary3D at one actual height as soft prior for true measured areas."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .live_raster_measured_coarse import LIVE,RECEIPT,_scope,_same_support
from .native_nearest_edk import _identity,_protected
from .workflow_station_ports import MEASURED

A="station.pykrige_ordinary3d"
B="raster_task.coarse_consistency"
KEY="_compiled_native_ordinary3d_measured_coarse"


def check(context,metadata,source,*,method=A):
    bundle,=context.sources
    ds=bundle.dataset
    v=context.variable
    field=ds.get(v)
    fgeom,coarse,anchor=_scope(context)
    event=bundle.history[-1] if bundle.history else None
    audit=metadata.get("report") or {}
    target=anchor.coords.get("z")
    site=context.observations
    z=field.coords.get("z") if field is not None else None
    if (source.history or not _identity(source.dataset) or _identity(source.dataset)!=_identity(ds)
            or metadata.get("algorithm")!=method or event is None or event.method!=method or event.parameters!=audit
            or not audit.get("training_station_keys") or audit.get("test_used_for_fitting") is not False
            or audit.get("parent_numeric_values_used",False) is not False
            or field is None or field.dims!=("z","lat","lon") or field.size>16500
            or field.attrs.get("spatial_semantics")!="point_estimate" or field.attrs.get("source_role")!="model_estimate"
            or ds.attrs.get("station_interpolation_origin")!=method or _protected(ds.attrs,field.attrs)
            or z is None or z.dims!=("z",) or z.attrs.get("units")!="m" or not np.isfinite(z).all()
            or not np.array_equal(z,audit.get("target_elevations_m",()))
            or target is None or target.dims or target.attrs.get("units")!="m" or not np.isfinite(target).all()
            or not z.attrs.get("vertical_datum") or z.attrs.get("vertical_datum")!=target.attrs.get("vertical_datum")
            or audit.get("verified_metre_vertical_datum")!=z.attrs.get("vertical_datum")
            or target.item() not in z.values
            or not isinstance(site,pd.DataFrame) or not _identity(site) or _protected(site.attrs)
            or site.attrs.get("source_role") not in MEASURED or site.attrs.get("vertical_datum")!=z.attrs["vertical_datum"]
            or site.attrs.get("temporal_semantics")!="instantaneous"
            or not {"station_id","variable","split","qc_flag","source_role"}<=set(site)
            or not site.station_id.is_unique or set(site.split)!={"train"} or set(site.qc_flag)!={"VALID"}
            or not set(site.source_role)<=MEASURED
            or set(site.variable)!={anchor.attrs["physical_variable"]}
            or any(_protected({"split":str(x)}) for k in ("partition","dataset_split") if k in site for x in site[k])
            or len({_identity(site),_identity(ds),_identity(coarse),_identity(fgeom)})!=4
            or any(not np.array_equal(field[k],fgeom[k]) for k in ("lat","lon"))):
        raise SchemaError("Coarse areas require actual Ordinary3D at the identical authorized physical height and datum, real independent area measurements, and original development station observations")
    chosen=ds.sel(z=target.values)
    f=chosen[v]
    _same_support(chosen,f,anchor)
    if (audit.get("verified_observation_epoch")!=str(f.time.values)
            or not np.isfinite(f).all() or bool((f<0).any())):
        raise SchemaError("Ordinary3D measured coarse solve needs the actual finite nonnegative same-UTC height")
    proof=dict(method=method, origin=_identity(ds),coarse=_identity(coarse),geometry=_identity(fgeom),
               epoch=str(f.time.values),actual_height_m=float(target.item()),vertical_datum=target.attrs["vertical_datum"],
               originating_observations=sha256(_identity(site).encode()).hexdigest())
    old=replace(event,parameters={**event.parameters,RECEIPT:proof})
    # Conditional point Kriging variance is not uncertainty of the constrained areas.
    return replace(context,sources=(replace(bundle,dataset=chosen.drop_vars("kriging_variance",errors="ignore"),
                          history=(*bundle.history[:-1],old)),),
                   parameters={**context.parameters,LIVE:proof})
