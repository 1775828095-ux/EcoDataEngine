"""Preserve the actual source-grid day mask without calling repairs observations."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError


def retain_forest_days(context, output, periods):
    if periods is None or len(context.sources)!=1:
        return output,{}
    bundle=context.sources[0]
    event=bundle.history[-1] if bundle.history else None
    if event is None or event.method!="reconstruction.prior_grid_forest":
        return output,{}
    source=bundle.dataset
    f=source[context.variable]
    from .raster_reconstruction_task import _utc_declared

    fit=pd.Timestamp(event.parameters.get("training_end"))
    label=f.attrs.get("prior_grid_forest_recovery_mask")
    mask=source.get(label)
    if (event.parameters.get("visible_values_preserved") is not True or label!="prior_grid_forest_recovered"
            or mask is None or f.dims!=("time","lat","lon") or mask.dims!=f.dims or f.size>2_000_000
            or mask.dtype.kind not in "biu" or not np.isin(mask.values,[0,1]).all()
            or int(mask.sum())!=event.parameters.get("forest_recovered_cells")
            or not _utc_declared(source,f) or "time_bounds" not in source
            or pd.isna(fit) or fit.tz is not None or fit>=pd.Timestamp(f.time.values[0])):
        raise SchemaError("Forest daily statistics require the original actual recoveries and strictly earlier grid fitting")
    starts,ends,counts=periods
    t=f.time.values
    lo=np.searchsorted(t,starts.values)
    hi=np.searchsorted(t,ends.values)
    if not np.array_equal(hi-lo,counts):
        raise SchemaError("Forest daily estimate markers must correspond to actual UTC days inside each completed period")
    clock="forest_xclim_original_utc_day"
    original="forest_xclim_original_recovered_cells"
    bounds="forest_xclim_original_day_bounds"
    used="forest_xclim_estimated_days_per_period"
    if any(k in source or k in output for k in (clock,original,bounds,used)):
        raise SchemaError("Cannot replace existing forest day ancestry")
    from .raster_linear_baseline_successor import maintain_footprint
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    output=maintain_footprint(source,output)
    output[original]=mask.rename({"time":clock}).astype("uint8")
    output[bounds]=((clock,"forest_xclim_day_edge"),source.time_bounds.values)
    original_clock=output[clock]
    original_clock.attrs.update(time_basis="UTC",bounds=bounds)
    original_clock.encoding.pop("bounds",None)
    units=f"days since {str(source.time_bounds.values[0,0].astype('datetime64[D]'))}"
    original_clock.encoding["units"]=output[bounds].encoding["units"]=units
    contributing=np.stack([np.sum(mask.values[left:right],axis=0,dtype=np.int32) for left,right in zip(lo,hi)])
    output[used]=(("time","lat","lon"),contributing)
    field=output[context.variable]
    field.attrs.pop("prior_grid_forest_recovery_mask",None)
    if field.attrs.get("recovery_mask")==label:
        field.attrs.pop("recovery_mask")
    field.attrs.update(forest_original_daily_recovery_mask=original,forest_actual_estimated_day_count=used,
                       source_role="model_estimate")
    output.attrs["source_role"]="model_estimate"
    if f.attrs.get("spatial_semantics") in {"cell_mean","flux"} or f.attrs.get("areal_support_status")==UNVERIFIED_CENTRE_SUPPORT:
        for meta in (output.attrs,field.attrs):
            meta.update(areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    return output,{"forest_daily_estimates_consumed":int(contributing.sum()),"estimated_day_count_variable":used}
