"""Deterministic scope identity for independently evaluated joint station RF error."""
from hashlib import sha256
import json

import numpy as np

from .native_nearest_edk import _identity
from .open_source_stations import training_station_keys
from .station_rf_native_roles import CLOCK

JOINT_RF = "fusion.station_rf_joint"
CONTRIBUTORS = "verified_joint_rf_uncertainty_contributors"


def recipe(context, source, train, cov, out, fields, proof):
    if not proof.get(CLOCK) or proof.get("verified_distinct_same_utc_model_covariates") is not True:
        return {}
    actors=[_identity(s) for s in (source,context.observations,cov)]
    channels=[(name,cov[name].attrs.get("units"),cov[name].attrs.get("physical_variable")) for name in fields]
    if not all(actors) or len(set(actors))!=3 or not all(unit and kind for _,unit,kind in channels):
        return {}
    contract=dict(recipe="same-UTC joint station forest, fixed v1 shared Forest kernel",
                channels=channels,contributors=actors,station_keys=training_station_keys(train,context),
                physical=source[context.variable].attrs["physical_variable"],units=source[context.variable].attrs["units"],
                crs=out.attrs["crs"],axes=[])
    for dataset in (source,cov,out):
        for axis in ("lat","lon"):
            xy=dataset[axis]
            if xy.dims!=(axis,) or xy.dtype.kind not in "fiu" or not np.isfinite(xy).all():
                return {}
            contract["axes"].append(np.asarray(xy,dtype="<f8").tobytes().hex())
    digest=sha256(json.dumps(contract,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return dict(uncertainty_recipe_fingerprint=digest,**{CONTRIBUTORS:actors})
