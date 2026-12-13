"""An actual particulate centre estimate within its known sign bound needs no new kernel."""
import numpy as np
from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import UnitEngine
from .gp_observation_interpolation_parent import RECEIPT
from .metpy_original_cohort import NATURAL
from .raster_reconstruction_task import _utc_declared
from .raster_ordinary_total_error import protected

KEY="_executor_checked_metpy_physical_successor"
PM={"pm25","mass_concentration_of_pm2p5_ambient_aerosol_in_air"}


def already_valid(context, parent):
    raw=context.sources[0].dataset
    f=raw.get(context.variable)
    receipt=parent.get(RECEIPT) or {}
    if not receipt.get("station_keys") or not receipt.get("source_fingerprint"):
        raise SchemaError("A MetPy projection needs the actual independent measured fitting receipt")
    if (f is None or f.dims!=("lat","lon") or set(f.coords)!={"time","lat","lon"}
            or f.time.ndim or f.time.dtype.kind!="M" or np.isnat(f.time.values)
            or not _utc_declared(raw,f) or f.attrs.get("temporal_semantics")!="instantaneous"
            or protected(raw,f) or f.attrs.get("spatial_semantics")!="point_estimate"
            or f.attrs.get("source_role")!="model_estimate" or not np.isfinite(f).all()
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or parent.get("verified_observation_epoch")!=str(f.time.values)):
        raise SchemaError("A MetPy projection needs actual finite same-UTC instantaneous model centres")
    quantity=f.attrs.get("physical_variable","")
    if not isinstance(quantity,str) or ("signed" in quantity or "anomaly" in quantity):
        raise SchemaError("MetPy projection cannot substitute a nonnegative physical particulate concentration for signed data")
    if quantity not in PM:
        return None  # No new rule for other explicitly declared physical quantities.
    if context.model_constraints.get("nonnegative") is not True or not UnitEngine().equivalent(f.attrs.get("units"),"ug m-3"):
        raise SchemaError("MetPy projection needs an explicitly nonnegative physical particulate concentration")
    target=context.parameters.get("target_grid")
    times=context.parameters.get("raster_target_times")
    if (any(q is None or not np.array_equal(f[axis],q) for axis,q in (("lat",context.target_lat),("lon",context.target_lon)))
            or target is not None and any(axis not in target or not np.array_equal(f[axis],target[axis]) for axis in ("lat","lon"))):
        raise SchemaError("The nonnegative check cannot replace the actual MetPy grid coordinates")
    if (target is not None and "time" in target.coords and (target.time.ndim or not _utc_declared(target,target.time)
            or target.time.values!=f.time.values)
            or times is not None and not np.array_equal(np.asarray(times,dtype="datetime64[ns]"),np.atleast_1d(f.time.values))):
        raise SchemaError("The nonnegative check cannot replace the actual MetPy UTC instant")
    if not bool((f>=0).all()):
        return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                retained_values=f.size,reason_code="METPY_MEASURED_CENTRES_ALREADY_NONNEGATIVE",
                reason="实际 MetPy 浓度中心值都已非负；保留 A 产物，不重复投影。")
