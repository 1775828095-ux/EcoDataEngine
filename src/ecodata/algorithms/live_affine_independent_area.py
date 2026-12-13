"""A live uniform affine of actual modeled cell averages can retain modeled area support."""
import numpy as np
import xarray as xr

from .calibrated_area_support import live_station_model_area
from .coarse_station_affine_restore import _held, _edges
from .native_nearest_edk import _identity
from .workflow_station_ports import MEASURED


def check(context,coarse):
    v=context.variable
    source=context.sources[0]
    d=source.dataset
    f=d[v]
    if d.attrs.get("algorithm_id")!="bias.station_affine":
        return False
    if not live_station_model_area(source):
        raise ValueError("Affine coarse projection needs a live certified modeled-area fit, not a detached or centre-estimated field")
    shape=context.parameters.get("target_grid")
    obs=context.parameters.get("calibration_observations")
    obs_id=_identity(obs)
    ids=(_identity(d),_identity(coarse),_identity(shape),obs_id)
    cf=coarse[v]
    if (not isinstance(shape,xr.Dataset) or not obs_id or not all(ids) or len(set(ids))!=4
            or any(_held(ds,field) for ds,field in ((d,f),(coarse,cf),(shape,None),(obs,None)))
            or coarse.attrs.get("source_role") not in MEASURED
            or cf.attrs.get("source_role",coarse.attrs["source_role"]) not in MEASURED
            or any(coarse.attrs.get(k) for k in ("algorithm_id","fusion_method","processing_stage"))
            or f.attrs.get("source_role")!="model_estimate"
            or any(f.attrs.get(k)!=cf.attrs.get(k) for k in ("physical_definition","temporal_semantics"))):
        raise ValueError("Affine coarse projection needs distinct approved geometry, original measured coarse cells and independently fitted modeled values")
    accepted=set()
    for axis in ("lat","lon"):
        n,ge=_edges(shape,axis);accepted.add(n)
        _,fe=_edges(d,axis);_,ce=_edges(coarse,axis)
        if (not np.array_equal(shape[axis],d[axis]) or not np.array_equal(fe,ge)
                or not np.allclose(ce[[0,-1]],fe[[0,-1]],atol=1e-10,rtol=0)):
            raise ValueError("Affine model cell edges and independent coarse actual coverage must match")
    if set(shape.data_vars)!=accepted or "time" in shape.coords or shape.attrs.get("crs")!="EPSG:4326":
        raise ValueError("Affine coarse projection target must describe actual geometry only")
    return True
