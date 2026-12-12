"""Monthly QA must consume independently measured matching interval means, not same-label instants."""
from dataclasses import replace
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.engines.units import UnitEngine
from .raster_reconstruction_task import _utc_declared
from .xclim_monthly_support import _one_month


def _verified_mean(bundle, variable):
    ds=bundle.dataset
    f=ds.get(variable)
    event=bundle.history[-1] if bundle.history else None
    if not (event and event.method=="temporal.xclim_statistics"):
        return None
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1
            or f.attrs.get("temporal_semantics")!="interval_mean"
            or not _one_month(event.parameters.get("target_frequency")) or event.parameters.get("statistic")!="mean"
            or not _utc_declared(ds,f) or f.time.dtype.kind!="M" or np.isnat(f.time.values).any()
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate"}
            or not np.isfinite(f).all()):
        raise SchemaError("Monthly QA needs actual single native UTC complete xclim interval means")
    key=f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
    if not key or key not in ds or ds[key].shape!=(1,2) or ds[key].dims[0]!="time" or ds[key].dtype.kind!="M":
        raise SchemaError("Monthly QA needs exact actual xclim interval bounds")
    start,end=map(pd.Timestamp,ds[key].values[0])
    if (start.day!=1 or start!=start.normalize() or start!=pd.Timestamp(f.time.values[0])
            or end!=start+pd.offsets.MonthBegin(1) or "contributing_sample_count" not in ds
            or not (ds.contributing_sample_count==int((end-start).days)).all()):
        raise SchemaError("Monthly QA needs a completely sampled actual calendar period on each grid")
    return start,end,key


def scoped_monthly_qa(context):
    if not any(s.history and s.history[-1].method=="temporal.xclim_statistics" for s in context.sources):
        return context,None
    # Independent peers are both actually aggregated in this graph. Do not
    # learn roles from a filename or reuse model fields as the validation table.
    checked=[_verified_mean(s,context.variable) for s in context.sources]
    if len(checked)<2 or any(t is None for t in checked):
        raise SchemaError("Monthly QA requires each independent parent to supply an actual complete matching mean interval")
    start,end,key=checked[0]
    fields=[s.dataset[context.variable] for s in context.sources]
    ids=[str(s.dataset.attrs.get("source_id") or "").strip().casefold() for s in context.sources]
    phys={f.attrs.get("physical_variable") for f in fields}
    if (any(x[:2]!=(start,end) for x in checked) or not all(ids) or len(set(ids))!=len(ids)
            or len(phys)!=1 or None in phys or "" in phys or len({f.attrs.get("units") for f in fields})!=1):
        raise SchemaError("Monthly QA requires same actual month, same physical quantity and distinct identified model input sources")
    observations=context.observations
    required={"period_start","period_end","time","temporal_semantics","contributing_sample_count","variable","unit","split","qc_flag"}
    if (not isinstance(observations,pd.DataFrame) or not required<=set(observations)
            or observations.attrs.get("source_role")!="measured" or observations.attrs.get("temporal_semantics")!="interval_mean"
            or str(observations.attrs.get("time_basis","")).strip().casefold() not in {"utc","etc/utc","z","+00:00"}
            or observations.attrs.get("quality_validation_scope")!="development_only"
            or not observations.split.isin({"train","validation"}).all() or not observations.qc_flag.eq("VALID").all()
            or not observations.temporal_semantics.eq("interval_mean").all()
            or not observations.contributing_sample_count.eq((end-start).days).all()
            or not observations.variable.eq(next(iter(phys))).all()):
        raise SchemaError("Monthly QA requires independently measured matching interval means for every development station")
    obs_id=str(observations.attrs.get("source_id") or "").strip().casefold()
    if not obs_id or obs_id in ids:
        raise SchemaError("Monthly QA requires independently identified measured development stations")
    for tag,expect in [("period_start",start),("period_end",end),("time",start)]:
        t=pd.to_datetime(observations[tag],errors="coerce",utc=True)
        if t.isna().any() or not t.eq(expect.tz_localize("UTC")).all():
            raise SchemaError("Monthly QA measured period bounds disagree with actual model time support")
    obs=observations.copy(deep=True)
    obs.attrs=dict(observations.attrs)
    target_unit=fields[0].attrs["units"]
    for native in obs.unit.unique():
        scale,offset=UnitEngine().affine(native,target_unit)
        mask=obs.unit.eq(native)
        obs.loc[mask,"value"]=obs.loc[mask,"value"]*scale+offset
        obs.loc[mask,"unit"]=target_unit
    local=tuple(replace(s,dataset=s.dataset.isel(time=0,drop=False)) for s in context.sources)
    return replace(context,sources=local,observations=obs,parameters={**context.parameters,
             "require_verified_quality_observations":True}),dict(
             starts=start.to_datetime64(),ends=end.to_datetime64(),bound=key,
             actual_month_days=int((end-start).days))
