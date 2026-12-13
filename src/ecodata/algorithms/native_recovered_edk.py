"""Certified actual surface interior recovery supplies external drift, never an interval."""
import numpy as np

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _grid, measured_surface_at_epoch

B = "fusion.kriging_edk"
METHODS = {"reconstruction.grid_gap_linear": "linear", "reconstruction.grid_gap_cubic": "cubic"}
KEY = "_direct_live_native_interior_edk"
LABEL = "Native interior recovery→EDK"


def scope(context):
    if context.parameters.get(KEY) is not True:
        return context,None,None
    bundle,=context.sources
    ds=bundle.dataset
    f=_grid(ds,context.variable,label=LABEL)
    history=bundle.history
    r=history[-1] if history else None
    mode=METHODS.get(r.method) if r else None
    report=r.parameters if r else {}
    proof=report.get(f"verified_single_utc_{mode}_interior",{})
    n=proof.get("reconstructed")
    mask=ds.get("grid_gap_recovered")
    if (not mode or f.sizes["time"]!=1 or not isinstance(n,int) or not 1<=n<=16
            or proof.get("epoch")!=str(f.time.values[0]) or report.get("grid_gap_recovered_cells")!=n
            or report.get("boundary_nearest_cells")!=0 or report.get("visible_values_preserved") is not True
            or report.get("analytic_identity") or mask is None or mask.dims!=f.dims or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,(0,1)).all() or int(mask.sum())!=n
            or context.auxiliaries or context.validation_reference is not None):
        raise SchemaError(f"{LABEL} requires the actual verified native interior gap mask and UTC, no substituted model, scoring, or extrapolation")
    values=mask.values.astype(bool)
    if (values[:,0,:].any() or values[:,-1,:].any() or values[:,:,0].any() or values[:,:,-1].any()):
        raise SchemaError(f"{LABEL} cannot pass any modeled boundary extension as an actual interior estimate")
    checked, clock=measured_surface_at_epoch(context,ds,f,label=LABEL)
    return checked,clock,dict(actual_verified_interior_drift=mode,upstream_interior_recovered_cells=n)
