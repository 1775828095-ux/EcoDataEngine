"""Reject protected or misidentified original station fitting rows before computation."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .gp_observation_interpolation_parent import attest
from .native_nearest_edk import _PROTECTED
from .open_source_stations import verified_station_epoch

NATURAL="station.metpy_natural_neighbor"


def validate(context):
    raw=context.observations
    source=context.sources[0].dataset
    f=source.get(context.variable)
    msg="Scoped Natural Neighbor must actually fit independent same-UTC measured observations, not protected or unsituated rows"
    if (not isinstance(raw,pd.DataFrame) or not 4<=len(raw)<=250 or f is None or "time" not in f.coords
            or f.time.ndim or f.time.dtype.kind!="M"
            or not {"latitude","longitude","value"}<=set(raw)
            or any(not pd.api.types.is_numeric_dtype(raw[k]) for k in ("latitude","longitude","value"))):
        raise SchemaError(msg)
    for key in ("dataset_split","protected"):
        blocked=_PROTECTED if key=="dataset_split" else {"true","1","yes"}
        if (str(raw.attrs.get(key,"")).strip().casefold() in blocked
                or key in raw and raw[key].astype(str).str.strip().str.casefold().isin(blocked).any()):
            raise SchemaError(msg)
    for obj in (source,context.parameters.get("target_grid"),context.parameters.get("station_interpolation_target_grid")):
        if obj is None or not hasattr(obj,"attrs"):
            continue
        for key,claimed in (("dataset_split",_PROTECTED),("protected",{"true","1","yes"})):
            if (str(obj.attrs.get(key,"")).strip().casefold() in claimed
                    or key in obj and (obj[key].size>65_536 or
                       np.isin(np.char.lower(np.char.strip(np.asarray(obj[key]).astype(str))),list(claimed)).any())):
                raise SchemaError(msg)
    epoch=verified_station_epoch(raw,context)
    if (epoch is None or epoch!=f.time.values
            or not attest(context,source,NATURAL,raw,epoch,dropped=0,axes=("lat","lon"))
            or not np.isfinite(raw[["latitude","longitude","value"]]).all().all()
            or not raw.latitude.between(-90,90).all() or not raw.longitude.between(-180,180).all()
            or raw.duplicated(["latitude","longitude"]).any()):
        raise SchemaError(msg)
