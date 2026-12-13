"""Exact native area QP output uncertainty, not uncertainty of input cells/stations."""
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from ecodata.core.exceptions import SchemaError

from .native_nearest_edk import _identity, _protected
from .qp_original_for_selected_joint import prepare_original_area
from .raster_reconstruction_task import _utc_declared, grid_edges

QP="downscale.qp"
KEY="_executor_spherical_QP_for_weighted"
RECEIPT="_verified_spherical_qp_contributors"
FINGERPRINT="uncertainty_recipe_fingerprint"
MODELED={"model","model_estimate","simulation","forecast"}


def prepare(context,config):
    context,_=prepare_original_area(context,label="QP for independent output-error weighting")
    raw=context.sources[0].dataset
    target=context.parameters["target_grid"]
    obs=context.observations
    # Native cuts, support, fixed observing network and all effective solver
    # settings are recipe; application values/timestamps are not.
    f=raw[context.variable]
    registration=tuple(sorted({(str(row.station_id),float(row.latitude),float(row.longitude))
                          for row in obs.itertuples()}))
    data=dict(recipe="native-spherical-QP-independent-output-error-v1",config=asdict(config),
              source_geometry={ax:grid_edges(raw,ax).tolist() for ax in ("lat","lon")},
              target_geometry={ax:grid_edges(target,ax).tolist() for ax in ("lat","lon")},
              station_geometry=registration,fields={k:f.attrs.get(k) for k in (
                  "units","physical_variable","physical_definition","spatial_semantics","temporal_semantics")})
    signature=sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False,
                               default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()).encode()).hexdigest()
    return context,{RECEIPT:tuple(sorted(_identity(d) for d in (raw,obs,target))),FINGERPRINT:signature}


def contributing(event,source,variable):
    ds=source.dataset
    f=ds[variable]
    ids=event.parameters.get(RECEIPT) if event and event.method.startswith("downscale.") else None
    if (not isinstance(ids,(tuple,list)) or len(set(ids))!=3 or _identity(ds) not in ids
            or not event.parameters.get(FINGERPRINT) or event.parameters.get("solver")!="OSQP"
            or set(event.parameters.get("solver_statuses",()))!={"optimal"}
            or ds.attrs.get("coarse_consistency_operator")!="verified_spherical_cell_area"
            or not 0<=ds.attrs.get("coarse_consistency_max_abs_error",np.inf)<=1e-5
            or f.dims!=("time","lat","lon") or not _utc_declared(ds,f)
            or f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("source_role")!="model_estimate"
            or _protected(ds.attrs,f.attrs)):
        raise SchemaError("Weighted QP requires the actual live converged spherical model and original contributors")
    for ax in ("lat","lon"):
        if not (name:=ds[ax].attrs.get("bounds") or ds[ax].encoding.get("bounds")) or name not in ds:
            raise SchemaError("Weighted QP requires verified fine-cell bounds")
        grid_edges(ds,ax)
    return tuple(ids)
