"""Validate the instantaneous actual EDK estimate before a physical zero floor."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import UnitEngine
from .native_nearest_edk import _protected
from .raster_reconstruction_task import _utc_declared
from .station_rf_surface_edk import A,RECEIPT

B="constraint.series_nonnegative"
KEY="_compiled_EDK_nonnegative_native_snapshot"


def physical_pm(f):
    return (f is not None and f.attrs.get("physical_variable")=="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
            and bool(f.attrs.get("units")) and UnitEngine().equivalent(f.attrs["units"],"ug m-3"))


def prepare(ctx,metadata):
    source,=ctx.sources
    ds=source.dataset;f=ds.get(ctx.variable)
    audit=metadata.get("report") or {}
    fit=audit.get(RECEIPT)
    old=source.history[-1] if source.history else None
    if (not physical_pm(f) or ctx.model_constraints.get("nonnegative") is False
            or metadata.get("algorithm")!=A or not old or old.method!=A or old.parameters.get(RECEIPT)!=fit
            or not isinstance(fit,dict) or not fit.get("station_keys") or not fit.get("source_fingerprint")
            or audit.get("parent_numeric_values_used") is not True
            or audit.get("conditional_kriging_uncertainty_not_published") is not True
            or f.dims!=("lat","lon") or "time" not in f.coords or f.time.ndim or f.time.dtype.kind!="M"
            or np.isnat(f.time.values) or fit.get("epoch")!=str(f.time.values) or not _utc_declared(ds,f)
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.attrs.get("source_role")!="model_estimate" or _protected(ds.attrs,f.attrs)
            or not np.isfinite(f).all() or "time_bounds" in ds or f.time.attrs.get("bounds")):
        raise SchemaError("EDK zero-floor requires live same-UTC modeled PM2.5 mass concentration, not measurements or signed anomalies")
    out=ds.drop_vars(ctx.variable)
    out[ctx.variable]=f.expand_dims(time=np.atleast_1d(f.time.values))
    out.time.attrs.update(f.time.attrs)
    return replace(ctx,sources=(replace(source,dataset=out),),model_constraints={**ctx.model_constraints,"nonnegative":True})


def noop(ctx):
    f=ctx.sources[0].dataset[ctx.variable]
    if bool((f>=0).all()):
        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                    reason_code="ACTUAL_EDK_PM25_NONNEGATIVE",retained_values=f.size,
                    reason="The actual same-UTC modeled PM2.5 estimate already meets its physical zero floor.")
